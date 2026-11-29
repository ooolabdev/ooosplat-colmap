# SPDX-License-Identifier: BSD-3-Clause
"""Offline tests for source profiles, explicit compatibility and dependency repair."""

import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HERE, LOCK, PROFILE, compatible_key, digest, write_json
from compat import get_adapter
from config import canonical_bytes, load_profile, sha256_bytes
from oiio_patch import (
    check_provenance,
    create_overlay,
    installed_port,
    patch_file,
    patch_identity,
)
from runtime import Build

BASELINE_LOCK_SHA256 = (
    "e7f51f4d4cc0f53a2a1ca7ad16bb59bfdd405e1b9c1549023b601e3914580602"
)
PROFILE_ID = "4.2.1-runtime.2"


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "runtime"
        self.root.mkdir()
        shutil.copytree(HERE / "config", self.root / "config")
        shutil.copytree(HERE / "patches", self.root / "patches")

    @property
    def profile_file(self):
        return self.root / "config/profiles" / (PROFILE_ID + ".json")

    def update(self, path, changes):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        write_json(path, data)

    def load(self):
        return load_profile(self.root)

    def test_runtime2_resolved_lock_matches_original_baseline(self):
        profile = self.load()
        self.assertEqual(profile.id, PROFILE_ID)
        self.assertEqual(profile.compatibility_adapter, "colmap_4_2")
        self.assertEqual(
            sha256_bytes(canonical_bytes(profile.lock)), BASELINE_LOCK_SHA256
        )
        self.assertEqual(profile.lock, LOCK)
        self.assertEqual(profile.snapshot_bytes(), PROFILE.snapshot_bytes())
        self.assertEqual(
            profile.identity()["resolvedProfileSha256"],
            sha256_bytes(profile.snapshot_bytes()),
        )
        self.assertEqual(
            profile.identity()["toolchainLockSha256"], BASELINE_LOCK_SHA256
        )
        self.assertEqual(
            profile.vcpkg_registry_baseline,
            "127402f1c75bb3d5ff6bce04b285faa4930a5aca",
        )
        self.assertEqual(
            profile.vcpkg_registry_baseline, profile.lock["vcpkgCommit"]
        )

    def test_json_layout_and_checkout_line_endings_do_not_change_identity(self):
        original = self.load().identity()
        data = json.loads(self.profile_file.read_text(encoding="utf-8"))
        self.profile_file.write_bytes(
            json.dumps(data, sort_keys=True, indent=4)
            .replace("\n", "\r\n")
            .encode("utf-8")
        )
        self.assertEqual(self.load().identity(), original)

    def next_profile(self):
        # Synthetic configuration only; it is not a claim that this future
        # upstream version exists or has passed a real build.
        next_id = "4.2.99-runtime.1"
        data = json.loads(self.profile_file.read_text(encoding="utf-8"))
        data.update(
            id=next_id,
            colmapVersion="4.2.99",
            upstreamCommit="a" * 40,
            runtimeRevision=1,
        )
        write_json(self.root / "config/profiles" / (next_id + ".json"), data)
        return next_id

    def test_new_source_profile_reuses_toolchain_and_cache_family(self):
        before = self.load()
        next_id = self.next_profile()
        candidate = load_profile(self.root, next_id)
        self.assertEqual(
            self.load().id, PROFILE_ID
        )  # explicit read is not a switch
        self.update(
            self.root / "config/active-profile.json", {"profileId": next_id}
        )
        self.assertEqual(self.load().id, next_id)
        self.assertNotEqual(candidate.identity(), before.identity())
        self.assertEqual(
            candidate.dependency_identity(), before.dependency_identity()
        )
        for name in (
            "cuda",
            "tools",
            "macosDependencies",
            "offlineVocabulary",
            "openImageIOPatch",
        ):
            self.assertEqual(candidate.lock[name], before.lock[name])

        def key(profile):
            return compatible_key(
                "linux",
                {"compiler": "gcc-12"},
                {"dependencyRecipe": digest(profile.dependency_identity())},
                "x64-linux",
                lock=profile.lock,
            )

        self.assertEqual(key(before), key(candidate))
        path = self.root / "config/profiles" / (next_id + ".json")
        self.update(path, {"vcpkgRegistryBaseline": "b" * 40})
        self.assertNotEqual(key(before), key(self.load()))
        self.update(
            path,
            {
                "vcpkgRegistryBaseline": before.vcpkg_registry_baseline,
                "patchIds": [],
            },
        )
        self.assertNotEqual(key(before), key(self.load()))

    def test_unknown_or_invalid_profiles_fail_closed(self):
        original = self.profile_file.read_bytes()
        for changes in (
            {"runtimeRevision": 3},
            {"schemaVersion": 99},
            {"compatibilityAdapter": "colmap_4_3"},
            {"upstreamCommit": "main"},
            {
                "upstreamRepository": "https://github.com/ooolabdev/ooosplat-colmap.git"
            },
            {"toolchainId": "../toolchain"},
            {"resourcesId": "unknown-resources"},
            {"disabledFeatures": ["CUDA_ENABLED"]},
            {"vcpkgRegistryBaseline": "HEAD"},
            {"openImageIOPort": {}},
            {"unexpectedField": True},
        ):
            with self.subTest(changes=changes):
                self.profile_file.write_bytes(original)
                self.update(self.profile_file, changes)
                with self.assertRaises(RuntimeError):
                    self.load()
        self.profile_file.write_bytes(original)
        self.profile_file.write_text(
            '{"schemaVersion":1,"schemaVersion":1}', encoding="utf-8"
        )
        with self.assertRaisesRegex(
            RuntimeError, "Duplicate configuration key"
        ):
            self.load()
        self.profile_file.write_bytes(original)
        self.update(
            self.root / "config/active-profile.json", {"profileId": "../escape"}
        )
        with self.assertRaisesRegex(
            RuntimeError, "Invalid configuration identifier"
        ):
            self.load()

    def test_patch_ids_and_exact_applicability(self):
        patch_id = self.load().patch_ids[0]
        original = self.profile_file.read_bytes()
        for ids in (["unknown"], [patch_id, patch_id]):
            self.profile_file.write_bytes(original)
            self.update(self.profile_file, {"patchIds": ids})
            with self.assertRaises(RuntimeError):
                self.load()
        self.profile_file.write_bytes(original)
        series = self.root / "patches/series.json"
        base = series.read_bytes()
        for changes in (
            {"version": "3.9.0"},
            {"basePortTree": "0" * 40},
            {"basePortVersion": 9},
            {"vcpkgCommit": "1" * 40},
            {"target": "colmap/source"},
            {"portVersion": 1},
            {"platforms": ["windows"]},
            {"requiredChecks": []},
            {"patchSha256": "0" * 64},
            {"patch": "patches/../external.patch"},
        ):
            with self.subTest(changes=changes):
                data = json.loads(base)
                data["patches"][patch_id].update(changes)
                write_json(series, data)
                with self.assertRaises(RuntimeError):
                    self.load()

    def test_inactive_patch_retains_locked_unmodified_port(self):
        base = self.load().openimageio_port
        self.update(self.profile_file, {"patchIds": []})
        profile = self.load()
        self.assertIsNone(patch_identity("windows", profile))
        self.assertIsNone(patch_file("windows", profile))
        port = self.root / "original-port"
        port.mkdir()
        write_json(
            port / "vcpkg.json",
            {
                "name": "openimageio",
                "version": base["version"],
                "port-version": base["basePortVersion"],
            },
        )
        (port / "portfile.cmake").write_text(
            f"# Existing unmodified recipe\nSHA512 {base['sourceSha512']}\n",
            encoding="utf-8",
        )
        (port / "original.patch").write_bytes(b"original\n")
        # Copy even a clean port, so vcpkg cannot silently pick another
        # version from the registry after we retire a local patch.
        overlay = (
            create_overlay(port, self.root / "overlay", profile) / "openimageio"
        )
        self.assertEqual(
            {p.name: p.read_bytes() for p in port.iterdir()},
            {p.name: p.read_bytes() for p in overlay.iterdir()},
        )
        status = f"Package: openimageio\nVersion: {base['version']}\nPort-Version: {base['basePortVersion']}\nArchitecture: x64-windows-release\nAbi: abc\nStatus: install ok installed\n"
        self.assertEqual(
            installed_port(status, "x64-windows-release", profile)[
                "portVersion"
            ],
            base["basePortVersion"],
        )
        with self.assertRaises(RuntimeError):
            installed_port(
                status.replace("Port-Version: 1", "Port-Version: 2"),
                "x64-windows-release",
                profile,
            )
        check_provenance({"openImageIOPatch": None}, "windows", profile)
        with self.assertRaises(RuntimeError):
            check_provenance({}, "windows", profile)
        with self.assertRaises(RuntimeError):
            check_provenance(
                {"openImageIOPatch": patch_identity("windows")},
                "windows",
                profile,
            )

    def test_registry_baseline_is_verified_separately_from_vcpkg_tool(self):
        profile = self.load()
        source = self.root / "source"
        source.mkdir()
        registry = {
            "kind": "git",
            "repository": "https://github.com/Microsoft/vcpkg",
            "baseline": profile.vcpkg_registry_baseline,
        }
        path = source / "vcpkg-configuration.json"
        write_json(path, {"default-registry": registry})
        profile.verify_source_registry(source)
        for changes in (
            {"baseline": "c748cb44f2a435fcf015c35225c9d5545fe0021c"},
            {"kind": "builtin"},
            {"repository": "https://github.com/other/vcpkg"},
        ):
            write_json(path, {"default-registry": {**registry, **changes}})
            with self.assertRaisesRegex(RuntimeError, "registry baseline"):
                profile.verify_source_registry(source)
        # A newer official source may declare a different registry baseline
        # without upgrading the pinned vcpkg tool itself.
        self.update(self.profile_file, {"vcpkgRegistryBaseline": "b" * 40})
        candidate = self.load()
        self.assertEqual(
            candidate.lock["vcpkgCommit"], profile.lock["vcpkgCommit"]
        )
        write_json(
            path,
            {
                "default-registry": {
                    **registry,
                    "baseline": candidate.vcpkg_registry_baseline,
                }
            },
        )
        candidate.verify_source_registry(source)
        write_json(path, {"default-registry": registry})
        with self.assertRaisesRegex(RuntimeError, "registry baseline"):
            candidate.verify_source_registry(source)

    def test_build_stages_reject_profile_drift_or_tampered_snapshot(self):
        root = self.root / "build-root"
        build = Build("linux", root)
        build.logs.mkdir(parents=True)
        build.profile_snapshot.write_bytes(PROFILE.snapshot_bytes())
        build.state = {**PROFILE.identity(), "tools": {}}
        build.save()
        Build("linux", root)  # later stage can reuse exactly this profile
        next_id = self.next_profile()
        with (
            patch("runtime.PROFILE", load_profile(self.root, next_id)),
            self.assertRaisesRegex(RuntimeError, "profile identity mismatch"),
        ):
            Build("linux", root)
        build.profile_snapshot.write_bytes(PROFILE.snapshot_bytes() + b" ")
        with self.assertRaisesRegex(
            RuntimeError, "Resolved runtime profile changed"
        ):
            Build("linux", root)
        build.profile_snapshot.write_bytes(PROFILE.snapshot_bytes())
        state = json.loads(build.state_file.read_text(encoding="utf-8"))
        state.pop("resolvedProfileSha256")
        write_json(build.state_file, state)
        with self.assertRaisesRegex(RuntimeError, "profile identity mismatch"):
            Build("linux", root)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = get_adapter(
            PROFILE.compatibility_adapter, LOCK["colmapVersion"]
        )

    def test_dynamic_source_version_without_accepting_unknown_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = {
                **LOCK,
                "colmapVersion": "4.2.99",
                "upstreamCommit": "a" * 40,
            }
            (root / "CMakeLists.txt").write_text(
                'set(COLMAP_VERSION "4.2.99")\n', encoding="utf-8"
            )
            self.adapter.verify_source_version(root, lock)
            self.adapter.check_executable_help(
                "COLMAP 4.2.99 aaaaaaa with CUDA", lock, "linux"
            )
            with self.assertRaises(RuntimeError):
                self.adapter.verify_source_version(root, LOCK)
            for text in (
                "COLMAP 4.2.990 aaaaaaa with CUDA",
                "COLMAP 4.2.99 bbbbbbb with CUDA",
                "COLMAP 4.2.99 aaaaaaa",
            ):
                with self.assertRaises(RuntimeError):
                    self.adapter.check_executable_help(text, lock, "linux")
        for name, version in (("colmap_4_2", "4.3.0"), ("unknown", "4.2.1")):
            with self.assertRaisesRegex(RuntimeError, "Unsupported COLMAP"):
                get_adapter(name, version)

    def test_all_three_cmake_feature_sets_match_pre_refactor(self):
        for platform in ("windows", "linux", "macos"):
            enabled = "OFF" if platform == "macos" else "ON"
            expected = {
                **{k: "OFF" for k in LOCK["disabledFeatures"]},
                "CUDA_ENABLED": enabled,
                "CASPAR_ENABLED": enabled,
                "CASPAR_USE_DOUBLE": "OFF",
                "COLMAP_HASH_MAP_BACKEND": "STD",
                "CCACHE_ENABLED": "ON",
                "HIP_ENABLED": "OFF",
            }
            self.assertEqual(
                dict(
                    flag[2:].split("=", 1)
                    for flag in self.adapter.cmake_flags(LOCK, platform)
                ),
                expected,
            )
            self.adapter.check_cmake_features(expected, LOCK, platform)

    def test_cli_options_match_pre_refactor_and_preserve_calibration_precedence(
        self,
    ):
        def options(args):
            self.assertEqual(len(args) % 2, 0)
            result = dict(zip(args[::2], args[1::2], strict=True))
            self.assertEqual(len(result) * 2, len(args))
            return result

        focal = {
            "--ImageReader.camera_model": "SIMPLE_RADIAL",
            "--ImageReader.single_camera": "1",
            "--FeatureExtraction.use_gpu": "0",
            "--FeatureExtraction.num_threads": "1",
            "--FeatureExtraction.max_image_size": "512",
            "--SiftExtraction.max_num_features": "512",
        }
        self.assertEqual(
            options(
                self.adapter.cpu_extraction_options(
                    "SIMPLE_RADIAL", max_image_size=512, max_num_features=512
                )
            ),
            focal,
        )
        self.assertEqual(
            options(
                self.adapter.cpu_extraction_options(
                    "SIMPLE_RADIAL",
                    "900,256,171,0",
                    max_image_size=512,
                    max_num_features=512,
                )
            ),
            {**focal, "--ImageReader.camera_params": "900,256,171,0"},
        )
        common = options(
            self.adapter.cpu_extraction_options("PINHOLE", "600,600,320,240")
        )
        self.assertEqual(
            common,
            {
                k: v
                for k, v in {
                    **focal,
                    "--ImageReader.camera_model": "PINHOLE",
                    "--ImageReader.camera_params": "600,600,320,240",
                }.items()
                if k
                not in (
                    "--FeatureExtraction.max_image_size",
                    "--SiftExtraction.max_num_features",
                )
            },
        )
        self.assertEqual(
            self.adapter.mask_options("中文 mask"),
            ["--ImageReader.mask_path", "中文 mask"],
        )
        matching = {
            "--FeatureMatching.use_gpu": "0",
            "--FeatureMatching.num_threads": "1",
        }
        self.assertEqual(options(self.adapter.cpu_matching_options()), matching)
        self.assertEqual(
            options(self.adapter.offline_loop_options("tree.bin")),
            {
                **matching,
                "--SequentialMatching.overlap": "1",
                "--SequentialMatching.quadratic_overlap": "0",
                "--SequentialMatching.loop_detection": "1",
                "--SequentialMatching.loop_detection_period": "1",
                "--SequentialMatching.loop_detection_min_index_distance": "2",
                "--SequentialMatching.loop_detection_num_images": "6",
                "--SequentialMatching.loop_detection_max_num_features": "1500",
                "--SequentialMatching.num_threads": "1",
                "--SequentialMatching.vocab_tree_path": "tree.bin",
            },
        )
        self.assertEqual(
            options(
                self.adapter.cpu_mapper_options(
                    min_num_matches=10,
                    init_min_num_inliers=15,
                    init_min_tri_angle=1,
                )
            ),
            {
                "--Mapper.ba_use_gpu": "0",
                "--Mapper.ba_local_backend": "CERES",
                "--Mapper.ba_global_backend": "CERES",
                "--Mapper.num_threads": "1",
                "--Mapper.min_num_matches": "10",
                "--Mapper.init_min_num_inliers": "15",
                "--Mapper.init_min_tri_angle": "1",
            },
        )
        self.assertEqual(
            options(self.adapter.cpu_bundle_options()),
            {
                "--BundleAdjustment.backend": "CERES",
                "--BundleAdjustmentCeres.use_gpu": "0",
            },
        )

    def test_future_camera_schema_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown.db"
            db = sqlite3.connect(path)
            try:
                db.execute(
                    "CREATE TABLE cameras (model INTEGER,width INTEGER,height INTEGER,params BLOB,source INTEGER)"
                )
                db.commit()
            finally:
                db.close()
            with self.assertRaisesRegex(
                RuntimeError, "Unsupported COLMAP 4.2 camera database schema"
            ):
                self.adapter.read_focal_camera(path)


if __name__ == "__main__":
    unittest.main()
