# SPDX-License-Identifier: BSD-3-Clause
import copy
import hashlib
import io
import json
import os
import sqlite3
import struct
import sys
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vocab_blas
import vocab_unix
from bundle import (
    LINUX_SYSTEM,
    Collector,
    collect,
    linux_rpath,
    package,
    runtime_type,
    shared_runtime,
)
from common import (
    HERE,
    LOCK,
    PLATFORMS,
    PROFILE,
    check_cmake,
    check_cuda,
    check_cuda_commands,
    check_paths,
    check_vocabulary,
    checked_msvc_license,
    checksum_lines,
    compatible_key,
    extract,
    read_json,
    safe_member,
    sha256,
    verify_checksums,
    write_json,
)
from compiler_launcher import normalize_argument
from config import load_profile
from focal_smoke import expected_cases
from oiio_patch import patch_identity
from release import (
    CHECKS,
    archive_metadata,
    assert_new_release,
    validate_manifests,
)
from runtime import (
    Build,
    linux_chainload_toolchain,
    normalize_windows_environment,
    windows_vcpkg_toolset,
)
from smoke import (
    check_loop_matches,
    check_mask,
    check_msvc_component,
    create_model,
    images,
    inspect_package,
    keypoints,
    macos_sandbox_profile,
    prepare_linux_validation_image,
    read_acceptance_report,
    sanitized_env,
)
from smoke import (
    execute as smoke_execute,
)


class CudaIdentityTests(unittest.TestCase):
    def test_official_snapshots_and_line_endings(self):
        for platform in ("windows", "linux"):
            data = (
                HERE / "tests/fixtures" / ("cuda-" + platform + ".json")
            ).read_bytes()
            self.assertEqual(
                hashlib.sha256(data).hexdigest(),
                LOCK["cuda"]["metadata"][platform]["sha256"],
            )
            for ending in (b"\n", b"\r\n"):
                parsed = json.loads(
                    data.replace(b"\r\n", b"\n").replace(b"\n", ending)
                )
                self.assertEqual(
                    check_cuda(parsed, platform, "release 13.2, V13.2.51")[
                        "cuda"
                    ],
                    LOCK["cuda"]["sdk"][platform],
                )

    def test_missing_and_mixed_components(self):
        for platform in ("windows", "linux"):
            original = read_json(
                HERE / "tests/fixtures" / ("cuda-" + platform + ".json")
            )
            for key in ("cuda", *LOCK["cuda"]["components"]):
                missing = copy.deepcopy(original)
                del missing[key]
                with (
                    self.subTest(platform=platform, missing=key),
                    self.assertRaises(RuntimeError),
                ):
                    check_cuda(missing, platform, "V13.2.51")
                mixed = copy.deepcopy(original)
                mixed[key]["version"] = "13.1.80"
                with (
                    self.subTest(platform=platform, mixed=key),
                    self.assertRaises(RuntimeError),
                ):
                    check_cuda(mixed, platform, "V13.2.51")

    def test_wrong_actual_nvcc(self):
        data = read_json(HERE / "tests/fixtures/cuda-linux.json")
        for output in ("V13.1.80", "release 13.2", "V13.2.51 V12.9.1"):
            with self.assertRaises(RuntimeError):
                check_cuda(data, "linux", output)


class CompilerTests(unittest.TestCase):
    def test_windows_launcher_unquotes_only_forced_include_arguments(self):
        self.assertEqual(
            normalize_argument('/FI"D:/c/header.h"'), "/FID:/c/header.h"
        )
        self.assertEqual(
            normalize_argument('--pre-include="D:/c/cuda_header.h"'),
            "--pre-include=D:/c/cuda_header.h",
        )
        self.assertEqual(
            normalize_argument('/I"D:/ordinary include"'),
            '/I"D:/ordinary include"',
        )

    def setUp(self):
        self.nvcc = Path("D:/c/cuda/bin/nvcc.exe").as_posix()
        self.cache = (
            "\n".join(f"{name}:BOOL=OFF" for name in LOCK["disabledFeatures"])
            + "\n"
            + "\n".join(
                [
                    "CUDA_ENABLED:BOOL=ON",
                    "CASPAR_ENABLED:BOOL=ON",
                    "CASPAR_USE_DOUBLE:BOOL=OFF",
                    "CMAKE_CUDA_ARCHITECTURES:STRING=75;80;86;89;90;100;120",
                    "CMAKE_CUDA_COMPILER:FILEPATH=" + str(self.nvcc),
                    "CUDAToolkit_ROOT:PATH="
                    + Path(self.nvcc).parent.parent.as_posix(),
                ]
            )
        )
        self.compiler = f'set(CMAKE_CUDA_COMPILER "{self.nvcc}")\nset(CMAKE_CUDA_COMPILER_VERSION "13.2.51")'
        self.command = (
            str(self.nvcc)
            + " -Xcompiler=/Zc:preprocessor "
            + " ".join(
                f"--generate-code=arch=compute_{a},code=[sm_{a},compute_{a}]"
                for a in LOCK["architectures"]
            )
        )

    def test_actual_configuration(self):
        check_cmake(self.cache, self.compiler, "windows", self.nvcc)
        check_cuda_commands([{"command": self.command}], "windows", self.nvcc)

    def test_wrong_selected_path_version_architecture_and_feature(self):
        cases = [
            (self.cache.replace("cuda/bin", "other/bin"), self.compiler),
            (self.cache, self.compiler.replace("cuda/bin", "other/bin")),
            (self.cache, self.compiler.replace("13.2.51", "13.1.80")),
            (self.cache.replace("75;80;86;89;90;100;120", "75"), self.compiler),
            (
                self.cache.replace(
                    "GUI_ENABLED:BOOL=OFF", "GUI_ENABLED:BOOL=ON"
                ),
                self.compiler,
            ),
            (
                self.cache.replace(
                    "CASPAR_ENABLED:BOOL=ON", "CASPAR_ENABLED:BOOL=OFF"
                ),
                self.compiler,
            ),
        ]
        for cache, compiler in cases:
            with self.assertRaises(RuntimeError):
                check_cmake(cache, compiler, "windows", self.nvcc)

    def test_actual_command_rejects_missing_preprocessor_and_wrong_nvcc_arch(
        self,
    ):
        for command in (
            self.command.replace("-Xcompiler=/Zc:preprocessor", ""),
            self.command.replace("/Zc:preprocessor", "/Zc:preprocessor-"),
            self.command.replace("cuda/bin", "other/bin"),
            self.command.replace("cuda/bin", "other/bin")
            + " -DFALSE_COMPILER="
            + str(self.nvcc),
            self.command.replace("compute_120", "compute_121"),
            self.command + " -allow-unsupported-compiler",
            self.command + " @response.rsp",
        ):
            with self.assertRaises(RuntimeError):
                check_cuda_commands(
                    [{"command": command}], "windows", self.nvcc
                )

    def test_long_source_object_dependency_and_temp_paths(self):
        for kind in (
            "source.cu",
            "source.cu.obj",
            "source.cu.obj.d",
            "source.cudafe1.cpp",
        ):
            with self.assertRaises(RuntimeError):
                check_paths(["D:/c/" + "a" * 240 + kind], "D:/c/t", "windows")
        with self.assertRaises(RuntimeError):
            check_paths(["D:/c/s/short.cu"], "D:/c/" + "a" * 40, "windows")
        check_paths(
            ["D:/c/s/file.cu", "D:/c/b/file.cu.obj"], "D:/c/t", "windows"
        )

    def test_windows_environment_copy_restores_visual_studio_key_case(self):
        environment = {
            "PATH": "D:/toolchain",
            "VCTOOLSVERSION": "14.44.35207\\",
            "VSINSTALLDIR": "C:/Visual Studio/",
            "WINDOWSSDKVERSION": "10.0.26100.0\\",
        }
        normalized = normalize_windows_environment(environment)
        self.assertEqual(normalized["VCToolsVersion"], "14.44.35207\\")
        self.assertEqual(normalized["WindowsSDKVersion"], "10.0.26100.0\\")
        self.assertEqual(normalized["VSINSTALLDIR"], "C:/Visual Studio/")

    def test_windows_vcpkg_selector_uses_prefix_and_canonical_path(self):
        version, path = windows_vcpkg_toolset(
            {
                "VCToolsVersion": "14.44.35207\\",
                "VSINSTALLDIR": (
                    "C:\\Program Files\\Microsoft Visual Studio\\2022"
                    "\\Enterprise\\"
                ),
            }
        )
        self.assertEqual(version, "14.44")
        self.assertEqual(
            path,
            "C:\\\\Program Files\\\\Microsoft Visual Studio\\\\2022"
            "\\\\Enterprise",
        )
        self.assertFalse(path.endswith(("/", "\\")))

    def test_linux_chainload_keeps_vcpkg_architecture_toolchain(self):
        text = linux_chainload_toolchain(Path("/tmp/c/v"))
        self.assertIn("VCPKG_TARGET_ARCHITECTURE", text)
        self.assertIn('scripts/toolchains/linux.cmake")', text)
        self.assertIn('CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"', text)
        self.assertIn("/usr/bin/gcc-12", text)
        self.assertIn("/usr/bin/gfortran-12", text)
        self.assertIn("FORCE", text)

        changed = text.replace("gcc-12", "gcc-13")
        self.assertNotEqual(
            compatible_key("linux", {}, {"recipe": text}, "x64-linux"),
            compatible_key("linux", {}, {"recipe": changed}, "x64-linux"),
        )


class CacheAndArchiveTests(unittest.TestCase):
    def test_msvc_runtime_license_is_official_and_digest_locked(self):
        license_entry = LOCK["msvcRuntimeLicense"]
        self.assertEqual(
            license_entry["url"],
            "https://visualstudio.microsoft.com/wp-content/uploads/2021/09/Visual-C-Runtime-2015-2022-License-1.docx",
        )
        self.assertEqual(
            license_entry["sha256"],
            "f1e3d56ceb2ad68aae0711b910375009e651ac5530fa0760f0dea6e81e54fae1",
        )
        self.assertEqual(license_entry["bytes"], 39644)
        self.assertEqual(
            sha256(checked_msvc_license()), license_entry["sha256"]
        )

    def test_msvc_license_collection_and_zip_verification_are_offline(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ),
        ):
            build = Build("windows", d)
            collector = Collector(build)
            collector.collect_msvc_license("14.44.35207")
            record = collector.components["MSVC"]
            source = record["source"]
            self.assertEqual(
                HERE.parent.parent / source["repositoryPath"],
                checked_msvc_license(),
            )
            check_msvc_component(build.stage, [record])
            (name,) = record["licenseFiles"]
            archive = build.root / "test.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.write(build.stage / name, name)
            unpacked = build.root / "unpacked"
            extract(archive, unpacked)
            check_msvc_component(unpacked, [record])
            for components in (
                [],
                [record, record],
                [{**record, "source": {}}],
            ):
                with self.assertRaisesRegex(RuntimeError, "license record"):
                    check_msvc_component(unpacked, components)
            path = unpacked / name
            for data in (b"truncated", bytes(path.stat().st_size)):
                path.write_bytes(data)
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    check_msvc_component(unpacked, [record])

    def test_missing_msvc_license_stops_before_tool_download(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("runtime.host.system", return_value="Windows"),
            patch("runtime.host.machine", return_value="AMD64"),
            patch("runtime.git", return_value=""),
            patch("common.HERE", Path(d)),
            patch("runtime.download") as download,
        ):
            build = Build("windows", d)
            with self.assertRaisesRegex(
                RuntimeError, "Missing MSVC runtime license"
            ):
                build.prepare()
            download.assert_not_called()
            with self.assertRaisesRegex(
                RuntimeError, "Missing MSVC runtime license"
            ):
                Collector(build).collect_msvc_license("14.44.35207")

    def test_compatible_family_changes_only_for_real_inputs(self):
        a = compatible_key(
            "windows",
            {"version": "19.39"},
            {"manifest": "abc"},
            "x64-windows-release",
        )
        self.assertEqual(
            a,
            compatible_key(
                "windows",
                {"version": "19.39"},
                {"manifest": "abc"},
                "x64-windows-release",
            ),
        )
        self.assertNotEqual(
            a,
            compatible_key(
                "windows",
                {"version": "19.40"},
                {"manifest": "abc"},
                "x64-windows-release",
            ),
        )
        self.assertNotEqual(
            a,
            compatible_key(
                "windows",
                {"version": "19.39"},
                {"manifest": "xyz"},
                "x64-windows-release",
            ),
        )
        self.assertNotEqual(
            a,
            compatible_key(
                "linux", {"version": "19.39"}, {"manifest": "abc"}, "x64-linux"
            ),
        )

    def test_no_runtime_uploaded_without_acceptance(self):
        class Fake:
            state = {}

        with self.assertRaises(RuntimeError):
            collect(Fake())
        with self.assertRaises(RuntimeError):
            package(Fake())

    def test_elf_classification_excludes_static_archive_and_objects(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "object"
            file.write_bytes(b"!<arch>\n" + bytes(64))
            self.assertIsNone(runtime_type(file))
            header = bytearray(64)
            header[:6] = b"\x7fELF\x02\x01"
            struct.pack_into("<H", header, 18, 62)
            for value, expected in ((1, None), (2, "elf"), (3, "elf")):
                struct.pack_into("<H", header, 16, value)
                file.write_bytes(header)
                self.assertEqual(runtime_type(file), expected)
            struct.pack_into("<H", header, 18, 183)
            file.write_bytes(header)
            with self.assertRaises(RuntimeError):
                runtime_type(file)

    def test_linux_base_runtime_is_external_but_cpp_runtime_is_bundled(self):
        self.assertIsNotNone(LINUX_SYSTEM.match("libgcc_s.so.1"))
        self.assertIsNotNone(LINUX_SYSTEM.match("libc.so.6"))
        self.assertIsNone(LINUX_SYSTEM.match("libstdc++.so.6"))
        self.assertIsNone(linux_rpath(Path("lib/libstdc++.so.6"), []))
        with self.assertRaises(RuntimeError):
            linux_rpath(Path("lib/libstdc++.so.6"), ["libunexpected.so"])
        self.assertEqual(linux_rpath(Path("lib/libjpeg.so.8"), []), "$ORIGIN")

    def test_unknown_shared_object_and_relocated_reuse_keep_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stage = root / "stage"
            build = SimpleNamespace(
                root=root, stage=stage, platform="linux", triplet="x64-linux"
            )
            collector = Collector(build)
            source = root / "unknown-runtime"
            header = bytearray(64)
            header[:6] = b"\x7fELF\x02\x01"
            struct.pack_into("<HH", header, 16, 3, 62)
            source.write_bytes(header)
            self.assertTrue(shared_runtime(source, runtime_type(source)))
            license_file = root / "LICENSE"
            license_file.write_text("fixture license")
            collector.license("fixture", [license_file])
            collector.owners[str(source.resolve())] = "fixture"
            target = collector.copy(source)
            target.write_bytes(target.read_bytes() + b"relocated")
            self.assertEqual(collector.owner(target), "fixture")
            self.assertEqual(collector.copy(target), target)
            self.assertTrue(target.read_bytes().endswith(b"relocated"))

    def test_checksum_inventory_detects_changes_and_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "LICENSE").write_text("license")
            (root / "SHA256SUMS").write_text(
                "\n".join(checksum_lines(root)) + "\n"
            )
            verify_checksums(root)
            (root / "LICENSE").write_text("tampered")
            with self.assertRaises(RuntimeError):
                verify_checksums(root)
            (root / "LICENSE").unlink()
            with self.assertRaises(RuntimeError):
                verify_checksums(root)

    def test_archive_traversal(self):
        for path in (
            "../escape",
            "/absolute",
            "C:\\escape",
            "safe/../../escape",
        ):
            with self.assertRaises(RuntimeError):
                safe_member(path)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "bad.zip"
            with zipfile.ZipFile(file, "w") as archive:
                archive.writestr("../escape", "bad")
            with self.assertRaises(RuntimeError):
                extract(file, Path(d) / "output")


def lock_small_vocabulary(test):
    # Tiny gate fixture only. The actual official 72 MB asset is downloaded by
    # collect; tests never claim that these bytes are a usable FAISS index.
    payload = struct.pack("<3i", 1, 128, 64) + b"vocabulary gate fixture"
    patcher = patch.dict(
        LOCK["offlineVocabulary"],
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
    )
    patcher.start()
    test.addCleanup(patcher.stop)
    return payload


class RuntimeGateTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = lock_small_vocabulary(self)

    def fixture(self, root):
        (root / "bin").mkdir()
        (root / "licenses").mkdir()
        (root / "lib").mkdir()
        (root / "licenses/license.txt").write_text("fixture license")
        header = bytearray(64)
        header[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<HH", header, 16, 3, 62)
        for path in (root / "bin/colmap", root / "lib/png.imageio.so"):
            path.write_bytes(header)
        vocabulary = root / LOCK["offlineVocabulary"]["path"]
        vocabulary.parent.mkdir(parents=True)
        vocabulary.write_bytes(self.vocabulary)
        info = {
            "schemaVersion": 1,
            **PROFILE.identity(),
            "sourceCommit": LOCK["upstreamCommit"],
            "colmapVersion": LOCK["colmapVersion"],
            "runtimeRevision": LOCK["runtimeRevision"],
            "platform": "linux",
            "openImageIOPatch": patch_identity("linux"),
            "features": {
                **{k: False for k in LOCK["disabledFeatures"]},
                "CASPAR_ENABLED": True,
                "CASPAR_USE_DOUBLE": False,
                "offlineLoopDetection": True,
                "vocabTreeMatching": True,
            },
            "gpuArchitectures": LOCK["architectures"],
            "offlineVocabulary": dict(LOCK["offlineVocabulary"]),
        }
        write_json(root / "BUILD-INFO.json", info)
        write_json(
            root / "BUNDLED-COMPONENTS.json",
            {
                "components": [
                    {
                        "name": "openimageio",
                        "openImageIOPatch": patch_identity("linux"),
                        "licenseFiles": ["licenses/license.txt"],
                        "runtimeFiles": [
                            "bin/colmap",
                            "lib/png.imageio.so",
                            LOCK["offlineVocabulary"]["path"],
                        ],
                    }
                ]
            },
        )

    def test_failed_command_reports_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as d:
            build_root = Path(d)
            package = build_root / "stage"
            package.mkdir()
            log = build_root / "verify" / "mapper.log"
            log.parent.mkdir()
            with self.assertRaisesRegex(
                RuntimeError, "actionable mapper error"
            ):
                smoke_execute(
                    sys.executable,
                    [
                        "-c",
                        "import sys; print('actionable mapper error'); sys.exit(7)",
                    ],
                    package,
                    os.environ.copy(),
                    log,
                    "macos",
                )
            copied = build_root / "logs/acceptance-failure/mapper.log"
            self.assertEqual(
                copied.read_text().strip(), "actionable mapper error"
            )

    def test_acceptance_report_is_found_below_real_unicode_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            report = root / "中文 路径 CPU 验收/acceptance.json"
            write_json(report, {"passed": True})
            self.assertEqual(read_acceptance_report(root), {"passed": True})
            write_json(root / "duplicate/acceptance.json", {"passed": False})
            with self.assertRaisesRegex(RuntimeError, "exactly one report"):
                read_acceptance_report(root)

    def test_missing_runtime_plugin_and_license_block_delivery(self):
        for missing in (
            "bin/colmap",
            "lib/png.imageio.so",
            "licenses/license.txt",
            LOCK["offlineVocabulary"]["path"],
        ):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.fixture(root)
                (root / missing).unlink()
                with self.assertRaises(RuntimeError):
                    inspect_package(root, "linux")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            file = root / "BUNDLED-COMPONENTS.json"
            components = read_json(file)
            components["components"][0]["runtimeFiles"].remove(
                LOCK["offlineVocabulary"]["path"]
            )
            write_json(file, components)
            with self.assertRaisesRegex(
                RuntimeError, "license/component provenance"
            ):
                inspect_package(root, "linux")

    def test_missing_or_wrong_focal_patch_identity_blocks_delivery(self):
        for metadata in ("BUILD-INFO.json", "BUNDLED-COMPONENTS.json"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.fixture(root)
                file = root / metadata
                data = read_json(file)
                entry = (
                    data
                    if metadata == "BUILD-INFO.json"
                    else data["components"][0]
                )
                entry["openImageIOPatch"]["patchSha256"] = "0" * 64
                write_json(file, data)
                with self.assertRaisesRegex(RuntimeError, "patch provenance"):
                    inspect_package(root, "linux")

    def test_profile_identity_blocks_wrong_or_incomplete_package_metadata(self):
        for field, value in (
            ("resolvedProfileSha256", "0" * 64),
            ("profileId", "4.2.99-runtime.1"),
            ("compatibilityAdapter", None),
        ):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.fixture(root)
                path = root / "BUILD-INFO.json"
                info = read_json(path)
                info[field] = value
                write_json(path, info)
                with self.assertRaisesRegex(
                    RuntimeError, "profile identity mismatch"
                ):
                    inspect_package(root, "linux")

    def test_development_suffix_is_allowed_only_for_declared_license_text(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            license_file = root / "licenses/license.h"
            (root / "licenses/license.txt").rename(license_file)
            components_file = root / "BUNDLED-COMPONENTS.json"
            components = read_json(components_file)
            components["components"][0]["licenseFiles"] = ["licenses/license.h"]
            write_json(components_file, components)
            with patch("smoke.run", return_value=""):
                inspect_package(root, "linux")

            undeclared = root / "lib/development.a"
            undeclared.write_bytes(b"archive")
            with (
                patch("smoke.run", return_value=""),
                self.assertRaisesRegex(
                    RuntimeError,
                    r"Development file was bundled: lib/development\.a",
                ),
            ):
                inspect_package(root, "linux")

    def test_missing_dependency_or_unrelocated_library_blocks_delivery(self):
        for response in (
            "libpng.so => not found",
            "libpng.so => /outside/libpng.so (0x1)",
        ):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.fixture(root)
                with (
                    patch("smoke.run", return_value=response),
                    self.assertRaises(RuntimeError),
                ):
                    inspect_package(root, "linux")

    def test_mask_and_image_failures(self):
        original = [(20, 30), (400, 40)]
        check_mask(original, [(400, 40)])
        for invalid in (original, [(20, 30)], []):
            with self.assertRaises(RuntimeError):
                check_mask(original, invalid)
        with tempfile.TemporaryDirectory() as d:
            database = Path(d) / "empty.db"
            with closing(sqlite3.connect(database)) as db:
                db.executescript(
                    "CREATE TABLE images(image_id INTEGER,name TEXT);"
                    "CREATE TABLE keypoints(image_id INTEGER,rows INTEGER,cols INTEGER,data BLOB);"
                )
            with self.assertRaises(RuntimeError):
                keypoints(database, "broken.jpg")

    def test_failed_extracted_acceptance_does_not_emit_usable_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stage = root / "stage"
            stage.mkdir()
            self.fixture(stage)
            build = SimpleNamespace(
                root=root,
                stage=stage,
                platform="windows",
                state={
                    "verified": True,
                    **PROFILE.identity(),
                    "scriptCommit": "a" * 40,
                    "runId": "42",
                    "runAttempt": "1",
                },
            )
            output = root / "outputs.txt"
            with (
                patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}),
                patch(
                    "smoke.verify",
                    side_effect=RuntimeError(
                        "isolated image/plugin validation failed"
                    ),
                ),
                self.assertRaises(RuntimeError),
            ):
                package(build)
            self.assertFalse(output.exists())
            self.assertFalse(list((root / "dist").glob("*.manifest.json")))


class VocabularyTests(unittest.TestCase):
    def test_official_sift_asset_lock(self):
        asset = LOCK["offlineVocabulary"]
        self.assertEqual(
            asset["sha256"],
            "96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc",
        )
        self.assertEqual(asset["bytes"], 72412636)
        self.assertTrue(
            asset["url"].startswith(
                "https://github.com/colmap/colmap/releases/download/3.11.1/"
            )
        )
        self.assertEqual(asset["featureType"], "SIFT")

    def test_required_tree_size_hash_and_faiss_format(self):
        payload = lock_small_vocabulary(self)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "vocabulary.bin"
            with self.assertRaisesRegex(RuntimeError, "Missing required"):
                check_vocabulary(file)
            file.write_bytes(payload)
            check_vocabulary(file)
            file.write_bytes(payload[:-1])
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                check_vocabulary(file)
            file.write_bytes(payload[:-1] + b"!")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                check_vocabulary(file)
            for header in ((262144, 128, 64), (1, 256, 64), (1, 128, 32)):
                wrong = struct.pack("<3i", *header) + payload[12:]
                file.write_bytes(wrong)
                with (
                    patch.dict(LOCK["offlineVocabulary"], sha256=sha256(file)),
                    self.assertRaisesRegex(RuntimeError, "FAISS/SIFT"),
                ):
                    check_vocabulary(file)

    def test_adjacent_matches_cannot_claim_loop_detection(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "loops.db"
            with closing(sqlite3.connect(file)) as db:
                db.executescript(
                    "CREATE TABLE images(image_id INTEGER,name TEXT);"
                    "CREATE TABLE two_view_geometries(pair_id INTEGER,rows INTEGER);"
                    "INSERT INTO images VALUES(10,'third'),(2,'first'),(7,'second');"
                )
                db.execute(
                    "INSERT INTO two_view_geometries VALUES(?,50)",
                    (2 * 2147483647 + 7,),
                )
                db.commit()
                with self.assertRaisesRegex(RuntimeError, "non-adjacent"):
                    check_loop_matches(file)
                db.execute(
                    "INSERT INTO two_view_geometries VALUES(?,50)",
                    (2 * 2147483647 + 10,),
                )
                db.commit()
                self.assertEqual(check_loop_matches(file), 1)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = lock_small_vocabulary(self)

    def make_archives(self, root, *, with_profile=True, profile=PROFILE):
        for platform, arch in PLATFORMS.items():
            includes_profile = with_profile is True or (
                isinstance(with_profile, set) and platform in with_profile
            )
            info = {
                "schemaVersion": 1,
                **(profile.identity(platform) if includes_profile else {}),
                "repository": "ooolabdev/ooosplat-colmap",
                "platform": platform,
                "architecture": arch,
                "runtimeRevision": profile.lock["runtimeRevision"],
                "runId": "42",
                "runAttempt": "1",
                "scriptCommit": "a" * 40,
                "sourceCommit": LOCK["upstreamCommit"],
                "openImageIOPatch": patch_identity(platform),
                "cpuValidation": {
                    "passed": True,
                    "checks": sorted(CHECKS),
                    "xmpFocalLength": {
                        "passed": True,
                        "cases": [
                            {
                                "name": name,
                                "focalLengthPixels": focal,
                                "priorFocalLength": prior,
                                "keypoints": 1,
                                "passed": True,
                            }
                            for name, (focal, prior) in expected_cases().items()
                        ],
                    },
                },
                "features": {
                    **{k: False for k in LOCK["disabledFeatures"]},
                    "CASPAR_ENABLED": platform != "macos",
                    "CASPAR_USE_DOUBLE": False,
                    "offlineLoopDetection": True,
                    "vocabTreeMatching": True,
                },
                "gpuArchitectures": LOCK["architectures"]
                if platform != "macos"
                else [],
                "offlineVocabulary": dict(LOCK["offlineVocabulary"]),
            }
            executable = b"fixture"
            if edit := profile.source_patch(platform):
                executable += edit["id"].encode() + b"\0"
                validation = info["cpuValidation"]
                info["dependencyRecipe"] = profile.dependency_identity(platform)
                validation["checks"].append("vocab-index-parity")
                validation["vocabIndex"] = {
                    n: {"indexSha256": "1" * 64, "candidatesSha256": "2" * 64}
                    for n in ("1", "2", "-1")
                }
                validation["vocabIndex"]["-1"]["autoBudget"] = {
                    "target": 1,
                    "hardware": 4,
                    "affinity": 4,
                    "omp_max": 1,
                    "phys_mib": 8192,
                    "commit_mib": 8192,
                }
                if platform == "windows":
                    blas = b"OpenBLAS release validation fixture"
                    info["vocabOpenBLAS"] = {
                        **vocab_blas.EXPECTED,
                        "sha256": hashlib.sha256(blas).hexdigest(),
                    }
                    validation["vocabOpenBLAS"] = info["vocabOpenBLAS"]
                    validation["checks"].append(vocab_blas.CHECK)
                else:
                    self.unix_evidence(info, executable)
            folder = root / platform
            folder.mkdir()
            # Metadata gate fixtures never execute a pretend COLMAP binary.
            archive = folder / (
                "runtime.zip" if platform == "windows" else "runtime.tar.xz"
            )
            metadata = json.dumps(info).encode()
            entries = {
                "BUILD-INFO.json": metadata,
                LOCK["offlineVocabulary"]["path"]: self.vocabulary,
                "bin/colmap.exe"
                if platform == "windows"
                else "bin/colmap": executable,
            }
            if platform == "windows" and profile.source_patch(platform):
                entries["bin/openblas.dll"] = blas
            entries["SHA256SUMS"] = (
                "\n".join(
                    f"{hashlib.sha256(content).hexdigest()}  {name}"
                    for name, content in sorted(entries.items())
                )
                + "\n"
            ).encode()
            if platform == "windows":
                with zipfile.ZipFile(archive, "w") as z:
                    for name, content in entries.items():
                        z.writestr(name, content)
            else:
                with tarfile.open(archive, "w:xz") as z:
                    for name, content in entries.items():
                        member = tarfile.TarInfo(name)
                        member.size = len(content)
                        z.addfile(member, io.BytesIO(content))
            digest = sha256(archive)
            manifest = {
                **info,
                "version": LOCK["colmapVersion"],
                "verified": True,
                "validation": info["cpuValidation"],
                "archive": archive.name,
                "sha256": digest,
                "compressedBytes": archive.stat().st_size,
                "buildInfoSha256": hashlib.sha256(metadata).hexdigest(),
            }
            write_json(folder / "runtime.manifest.json", manifest)
            (folder / (archive.name + ".sha256")).write_text(
                f"{digest}  {archive.name}\n"
            )

    def unix_evidence(self, info, executable):
        platform = info["platform"]
        binary = hashlib.sha256(executable).hexdigest()
        info["vocabBuild"] = {
            **vocab_unix.identity(platform),
            "executableSha256": binary,
            "archiveSha256": "a" * 64,
            "linkSha256": "b" * 64,
            "faissCompileSha256": "c" * 64,
            "visualCompileSha256": "d" * 64,
            "symbolCheck": "static-openblas"
            if platform == "linux"
            else "weak-threading-accelerate",
            "symbols": [
                "0001 T sgemm_",
                "0002 T openblas_get_config",
                "0003 T openblas_get_num_threads",
                "0004 T openblas_get_parallel",
            ]
            if platform == "linux"
            else [
                "(undefined) weak external _BLASSetThreading (from Accelerate)",
                "(undefined) weak external _BLASGetThreading (from Accelerate)",
                "(undefined) external _sgemm_ (from Accelerate)",
            ],
        }
        validation = info["cpuValidation"]
        validation["checks"].append(vocab_unix.CHECK)
        runs = validation["vocabIndex"]
        for key in ("reference", "runtime2"):
            runs[key] = runs["1"].copy()
        runs["-1"]["autoBudget"] = {
            "target": 3,
            "hardware": 4,
            "affinity": 4,
            "quota": 4,
            "normal": 1,
            "omp_max": 4,
            "available_mib": 4096,
        }
        validation["environment"] = {
            "developmentSearchPathsRemoved": True,
            "cudaVisibleDevices": "-1",
            "testedSystem": "offline fixture",
        }
        native = validation["vocabNative"] = {
            "workers": {
                key: [[count, slices, 512]] * 6
                for key, count, slices in (
                    ("1", 1, 1),
                    ("2", 2, 2),
                    ("-1", 3, 4),
                    ("reference", 2, 2),
                )
            },
            "ndis": [1024] * 6,
            "autoNdis": [1024] * 6,
            "boundary": {"workers": [[2, 2, 39]] * 6, "ndis": [78] * 6},
            "runtime2Sha256": vocab_unix.RUNTIME2[platform],
            "executableSha256": binary,
        }
        if platform == "linux":
            symbols = ["0000 0140 T blas_memory_alloc", "1000 2000 b memory"]
            info["vocabBuild"]["workspace"] = {
                "slots": 128,
                "executable": symbols,
                "archive": ["libopenblas.a:memory.c.o:" + s for s in symbols],
            }
            native["openblasWarmup"] = 128
            native["openblasConfig"] = (
                "OpenBLAS 0.3.33 DYNAMIC_ARCH USE_LOCKING Haswell SINGLE_THREADED"
            )
        omp = "libgomp.so.1" if platform == "linux" else "libomp.dylib"
        native["referenceLoadedFiles"] = [f"/runtime2/lib/{omp}"]
        validation["loadedFiles"] = [f"/package/lib/{omp}"]
        if platform == "macos":
            for files in (
                native["referenceLoadedFiles"],
                validation["loadedFiles"],
            ):
                files.append(
                    "/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib"
                )

    def validate(self, root, profile=PROFILE):
        return validate_manifests(
            root,
            "ooolabdev/ooosplat-colmap",
            42,
            1,
            "a" * 40,
            profile.lock["runtimeRevision"],
        )

    def test_candidate_archive_requires_patch_and_parity_evidence(self):
        profile = load_profile(profile_id="4.2.1-runtime.3")
        profile.lock["offlineVocabulary"] = LOCK["offlineVocabulary"]
        with (
            patch("release.PROFILE", profile),
            patch("release.LOCK", profile.lock),
            tempfile.TemporaryDirectory() as directory,
        ):
            root = Path(directory)
            self.make_archives(root, profile=profile)
            self.validate(root, profile)
            path = root / "windows/runtime.manifest.json"
            manifest = read_json(path)
            for fault in ("no-default", "wrong-target", "different-index"):
                data = copy.deepcopy(manifest)
                runs = data["validation"]["vocabIndex"]
                if fault == "no-default":
                    del runs["-1"]
                elif fault == "wrong-target":
                    runs["-1"]["autoBudget"]["target"] = 3
                else:
                    runs["-1"]["indexSha256"] = "3" * 64
                write_json(path, data)
                with (
                    self.subTest(fault=fault),
                    self.assertRaisesRegex(RuntimeError, "vocabulary indexing"),
                ):
                    self.validate(root, profile)
            for key in ("sourcePatch", "vocabIndex", "vocabOpenBLAS"):
                data = copy.deepcopy(manifest)
                if key == "sourcePatch":
                    data.pop(key)
                else:
                    data["validation"].pop(key)
                write_json(path, data)
                with self.assertRaises(RuntimeError):
                    self.validate(root, profile)

    def test_unix_candidate_requires_old_package_native_and_repeated_parity(
        self,
    ):
        profile = load_profile(profile_id="4.2.1-runtime.3")
        profile.lock["offlineVocabulary"] = LOCK["offlineVocabulary"]
        with (
            patch("release.PROFILE", profile),
            patch("release.LOCK", profile.lock),
            tempfile.TemporaryDirectory() as directory,
        ):
            root = Path(directory)
            self.make_archives(root, profile=profile)
            self.validate(root, profile)
            for platform in ("linux", "macos"):
                path = root / platform / "runtime.manifest.json"
                original = read_json(path)
                for error in (
                    "runtime2",
                    "reference",
                    "workers",
                    "ndis",
                    "executableSha256",
                    "runtime2Sha256",
                    "stage",
                    "env",
                    "check",
                ):
                    data = copy.deepcopy(original)
                    validation = data["validation"]
                    native = validation["vocabNative"]
                    runs = validation["vocabIndex"]
                    if error in ("runtime2", "reference"):
                        runs[error]["candidatesSha256"] = "f" * 64
                    elif error == "workers":
                        native["workers"]["2"][0][0] = 1
                    elif error == "ndis":
                        native["ndis"][0] += 1
                    elif error == "stage":
                        for trial in runs.values():
                            trial["indexSha256"] = "e" * 64
                    elif error == "env":
                        validation.pop("environment")
                    elif error == "check":
                        validation["checks"].remove(vocab_unix.CHECK)
                    else:
                        del native[error]
                    write_json(path, data)
                    with (
                        self.subTest(platform=platform, error=error),
                        self.assertRaises(RuntimeError),
                    ):
                        self.validate(root, profile)
                write_json(path, original)

    def test_candidate_requires_the_exact_exercised_openblas_dll(self):
        profile = load_profile(profile_id="4.2.1-runtime.3")
        profile.lock["offlineVocabulary"] = LOCK["offlineVocabulary"]
        with (
            patch("release.PROFILE", profile),
            patch("release.LOCK", profile.lock),
            tempfile.TemporaryDirectory() as directory,
        ):
            root = Path(directory)
            self.make_archives(root, profile=profile)
            with zipfile.ZipFile(root / "windows/runtime.zip") as original:
                entries = {
                    name: original.read(name)
                    for name in original.namelist()
                    if name != "SHA256SUMS"
                }
            for fault in ("missing", "replaced", "duplicate"):
                files = entries.copy()
                if fault == "missing":
                    del files["bin/openblas.dll"]
                elif fault == "replaced":
                    files["bin/openblas.dll"] = b"unverified DLL"
                else:
                    files["bin/OPENBLAS.DLL"] = files["bin/openblas.dll"]
                # Even a valid internal checksum cannot override which DLL
                # ran in the original Windows acceptance.
                sums = "".join(
                    f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                    for name, data in sorted(files.items())
                )
                archive = root / (fault + ".zip")
                with zipfile.ZipFile(archive, "w") as z:
                    for name, data in files.items():
                        z.writestr(name, data)
                    z.writestr("SHA256SUMS", sums)
                with (
                    self.subTest(fault=fault),
                    self.assertRaisesRegex(RuntimeError, "OpenBLAS"),
                ):
                    archive_metadata(archive, "windows")

    def test_all_three_same_original_archives(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            assets, data = self.validate(root)
            self.assertEqual(len(assets), 9)
            self.assertEqual(len(data), 3)

    def test_legacy_metadata_remains_accepted_and_mixed_metadata_is_rejected(
        self,
    ):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root, with_profile=False)
            assets, data = self.validate(root)
            self.assertEqual(len(assets), 9)
            self.assertEqual(len(data), 3)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root, with_profile={"windows"})
            with self.assertRaisesRegex(
                RuntimeError, "Mixed runtime profile metadata"
            ):
                self.validate(root)

    def test_release_rejects_wrong_profile_even_with_original_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            file = root / "windows/runtime.manifest.json"
            data = read_json(file)
            data["resolvedProfileSha256"] = "0" * 64
            write_json(file, data)
            with self.assertRaisesRegex(
                RuntimeError, "profile identity mismatch"
            ):
                self.validate(root)

    def test_missing_platform_mixed_identity_and_failed_acceptance(self):
        changes = [
            ("verified", False),
            ("scriptCommit", "b" * 40),
            ("runAttempt", "2"),
            ("runtimeRevision", LOCK["runtimeRevision"] - 1),
            ("platform", "linux"),
            ("validation", {"passed": True, "checks": ["cpu-sift"]}),
            ("validation", {"passed": True, "checks": sorted(CHECKS)}),
        ]
        for key, value in changes:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.make_archives(root)
                file = root / "windows/runtime.manifest.json"
                data = read_json(file)
                data[key] = value
                write_json(file, data)
                with self.assertRaises(RuntimeError):
                    self.validate(root)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            (root / "windows/runtime.manifest.json").unlink()
            with self.assertRaises(RuntimeError):
                self.validate(root)

    def test_hash_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            with (root / "linux/runtime.tar.xz").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaises(RuntimeError):
                self.validate(root)

    def test_release_rejects_wrong_focal_result_even_with_all_check_labels(
        self,
    ):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            file = root / "windows/runtime.manifest.json"
            data = read_json(file)
            case = next(
                c
                for c in data["validation"]["xmpFocalLength"]["cases"]
                if c["name"] == "rational"
            )
            case["focalLengthPixels"] = 2015748.031496063
            write_json(file, data)
            with self.assertRaisesRegex(RuntimeError, "Incorrect focal-length"):
                self.validate(root)

    def test_existing_tag_or_release(self):
        for values in (({}, None), (None, {})):
            with (
                patch("release.api", side_effect=values),
                self.assertRaises(RuntimeError),
            ):
                assert_new_release(
                    "ooolabdev/ooosplat-colmap", "colmap-4.2.1-runtime.1"
                )

    def test_internal_tampering_rejected_even_with_updated_outer_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            archive = root / "windows/runtime.zip"
            with zipfile.ZipFile(archive) as container:
                entries = {
                    i.filename: container.read(i.filename)
                    for i in container.infolist()
                }
            entries["bin/colmap.exe"] = b"changed runtime"
            with zipfile.ZipFile(archive, "w") as container:
                for name, content in entries.items():
                    container.writestr(name, content)
            file = root / "windows/runtime.manifest.json"
            manifest = read_json(file)
            manifest.update(
                sha256=sha256(archive), compressedBytes=archive.stat().st_size
            )
            write_json(file, manifest)
            archive.with_name(archive.name + ".sha256").write_text(
                f"{manifest['sha256']}  {archive.name}\n"
            )
            with self.assertRaisesRegex(
                RuntimeError, "internal file set / checksum mismatch"
            ):
                self.validate(root)

    def test_release_rejects_missing_tree_even_with_consistent_checksums(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_archives(root)
            archive = root / "windows/runtime.zip"
            with zipfile.ZipFile(archive) as container:
                entries = {
                    i.filename: container.read(i.filename)
                    for i in container.infolist()
                }
            del entries[LOCK["offlineVocabulary"]["path"]]
            del entries["SHA256SUMS"]
            entries["SHA256SUMS"] = (
                "\n".join(
                    f"{hashlib.sha256(content).hexdigest()}  {name}"
                    for name, content in sorted(entries.items())
                )
                + "\n"
            ).encode()
            with zipfile.ZipFile(archive, "w") as container:
                for name, content in entries.items():
                    container.writestr(name, content)
            file = root / "windows/runtime.manifest.json"
            manifest = read_json(file)
            manifest.update(
                sha256=sha256(archive), compressedBytes=archive.stat().st_size
            )
            write_json(file, manifest)
            archive.with_name(archive.name + ".sha256").write_text(
                f"{manifest['sha256']}  {archive.name}\n"
            )
            with self.assertRaisesRegex(
                RuntimeError, "locked offline vocabulary"
            ):
                self.validate(root)


class WorkflowAndFixtureTests(unittest.TestCase):
    def test_transient_tool_bootstrap_is_retried(self):
        build = Build.__new__(Build)
        results = iter((RuntimeError("503"), RuntimeError("503"), "ok"))

        def execute(_args, _name):
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

        build.execute = execute
        with patch("runtime.time.sleep") as sleep:
            self.assertEqual(
                build.execute_with_retry(["bootstrap"], "dependencies"),
                "ok",
            )
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list], [5, 10]
        )

    def test_linux_validation_image_uses_ubuntu_mirror_fallback(self):
        build = SimpleNamespace(execute=lambda *_: None)
        with (
            patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}),
            patch.object(
                build, "execute", side_effect=[RuntimeError("timeout"), "ok"]
            ) as execute,
        ):
            self.assertEqual(
                prepare_linux_validation_image(build),
                "colmap-runtime-validation:22.04",
            )
        first, second = [call.args[0] for call in execute.call_args_list]
        self.assertIn("UBUNTU_ARCHIVE_MIRROR=azure.archive.ubuntu.com", first)
        self.assertIn("UBUNTU_SECURITY_MIRROR=azure.archive.ubuntu.com", first)
        self.assertIn("UBUNTU_ARCHIVE_MIRROR=archive.ubuntu.com", second)
        self.assertIn("UBUNTU_SECURITY_MIRROR=security.ubuntu.com", second)

    def test_linux_validation_image_failure_is_not_accepted(self):
        build = SimpleNamespace(execute=lambda *_: None)
        with (
            patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}),
            patch.object(
                build, "execute", side_effect=RuntimeError("APT failed")
            ) as execute,
            self.assertRaisesRegex(RuntimeError, "APT failed"),
        ):
            prepare_linux_validation_image(build)
        self.assertEqual(execute.call_count, 2)
        self.assertIn(
            "UBUNTU_ARCHIVE_MIRROR=archive.ubuntu.com",
            execute.call_args_list[0].args[0],
        )

    def test_windows_manifest_enables_utf8_active_code_page(self):
        manifest = (HERE / "windows-utf8.manifest").read_text(encoding="utf-8")
        self.assertIn(
            "schemas.microsoft.com/SMI/2019/WindowsSettings", manifest
        )
        self.assertRegex(
            manifest,
            r"<activeCodePage[^>]*>UTF-8</activeCodePage>",
        )

    def test_windows_sanitized_environment_accepts_native_key_casing(self):
        with patch.dict(
            os.environ,
            {
                "SYSTEMROOT": r"C:\Windows",
                "Cuda_Path": r"C:\CUDA",
                "vcpkg_root": r"C:\vcpkg",
            },
            clear=True,
        ):
            env = sanitized_env("windows")
        self.assertEqual(
            env["PATH"],
            str(Path(r"C:\Windows") / "System32") + os.pathsep + r"C:\Windows",
        )
        self.assertNotIn("Cuda_Path", env)
        self.assertNotIn("vcpkg_root", env)
        self.assertEqual(env["SystemRoot"], r"C:\Windows")
        self.assertNotIn("SYSTEMROOT", env)

    def test_cache_miss_restore_and_failed_run_save_contract(self):
        import yaml

        data = yaml.load(
            (
                HERE.parents[1] / ".github/workflows/runtime-build.yml"
            ).read_text(),
            Loader=yaml.BaseLoader,
        )
        steps = data["jobs"]["build"]["steps"]
        restore = [
            s for s in steps if "actions/cache/restore@" in s.get("uses", "")
        ]
        self.assertEqual(len(restore), 2)
        for step in restore:
            self.assertIn("outputs.family", step["with"]["restore-keys"])
            self.assertNotIn("\n", step["with"]["restore-keys"])
            self.assertIn("github.run_id", step["with"]["key"])
            self.assertIn("github.run_attempt", step["with"]["key"])
        # A miss follows the same preflight, dependency and compiler audits;
        # no cache-hit expression can skip them or bypass a failed verification.
        self.assertNotIn("cache-hit", json.dumps(steps))
        preflight = next(
            i for i, s in enumerate(steps) if s.get("id") == "preflight"
        )
        self.assertLess(
            preflight, next(i for i, s in enumerate(steps) if s in restore)
        )
        save = [s for s in steps if "actions/cache/save@" in s.get("uses", "")]
        self.assertTrue(
            all(
                "always()" in s["if"] and s.get("continue-on-error") == "true"
                for s in save
            )
        )

    def test_only_manual_full_builds_and_default_disabled_publication(self):
        import yaml

        workflows = HERE.parents[1] / ".github/workflows"
        for path in list(workflows.glob("build-*.yml")) + [
            workflows / "runtime-build.yml",
            workflows / "runtime-release.yml",
        ]:
            data = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            self.assertEqual(set(data["on"]), {"workflow_dispatch"}, path)
        release = yaml.load(
            (workflows / "runtime-release.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        self.assertEqual(
            release["on"]["workflow_dispatch"]["inputs"]["publish"]["default"],
            "false",
        )
        self.assertEqual(
            release["on"]["workflow_dispatch"]["inputs"]["runtime_revision"][
                "default"
            ],
            "",
        )
        build = yaml.load(
            (workflows / "runtime-build.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        workflow_text = (workflows / "runtime-build.yml").read_text()
        from config import build_matrix

        self.assertEqual(
            build_matrix(PROFILE, "macos"),
            {"include": [{"platform": "macos", "runner": "macos-15"}]},
        )
        for workflow in (build, release):
            self.assertEqual(
                workflow["on"]["workflow_dispatch"]["inputs"]["profile"][
                    "default"
                ],
                PROFILE.id,
            )
        self.assertIn("gfortran-12", workflow_text)
        self.assertNotIn("g++-12 gfortran pkg-config", workflow_text)
        self.assertEqual(
            build["jobs"]["build"]["strategy"]["fail-fast"], "false"
        )
        save = [
            s
            for s in build["jobs"]["build"]["steps"]
            if "actions/cache/save@" in s.get("uses", "")
        ]
        self.assertEqual(len(save), 2)
        for step in save:
            self.assertIn("always()", step["if"])
            self.assertIn("github.run_attempt", step["with"]["key"])

    def test_authored_fixtures_and_alpha_mask(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mask = images(root / "images")
            rgba = Image.open(root / "images/rgba.png")
            reference = Image.open(root / "images/view0.png")
            self.assertEqual(rgba.convert("RGB").tobytes(), reference.tobytes())
            self.assertEqual(
                rgba.getchannel("A").tobytes(),
                Image.open(mask / "rgba.png.png").tobytes(),
            )
            create_model(root / "model")
            self.assertEqual(
                len((root / "model/images.txt").read_text().splitlines()), 6
            )

    def test_development_paths_removed(self):
        with patch.dict(
            os.environ,
            {
                "LD_LIBRARY_PATH": "/cuda/lib",
                "CUDA_PATH": "D:/cuda",
                "LIB": "dev",
                "OPENIMAGEIO_PLUGIN_PATH": "dev",
            },
        ):
            env = sanitized_env("linux")
            self.assertNotIn("LD_LIBRARY_PATH", env)
            self.assertNotIn("LIB", env)
            self.assertNotIn("CUDA_PATH", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")

    def test_macos_isolation_denies_homebrew_without_moving_it(self):
        build = SimpleNamespace(state={"brewPrefix": "/opt/homebrew"})
        with (
            patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}),
            patch("smoke.shutil.which", return_value="/usr/bin/sandbox-exec"),
        ):
            profile = macos_sandbox_profile(build)
        self.assertIn('(deny file-read* (subpath "/opt/homebrew"))', profile)
        self.assertNotIn("file-write", profile)


if __name__ == "__main__":
    unittest.main()
