# SPDX-License-Identifier: BSD-3-Clause
"""Experimental HIP profiles must not weaken stable release/identity gates."""

import copy
import hashlib
import io
import json
import sqlite3
import struct
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hip
import hip_smoke
import release
from common import PROFILE, compatible_key, sha256, write_json
from compat import get_adapter
from config import build_matrix, load_profile, validate_hip_lock
from focal_smoke import check_report as check_focal_report
from focal_smoke import expected_cases
from oiio_patch import patch_identity
from runtime import final_link_command

PROFILE_ID = "4.3.0.dev0-66c958b2-hip-experimental.1"


class HipProfileTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(profile_id=PROFILE_ID)
        self.lock = self.profile.lock

    def test_real_gpu_acceptance_does_not_inherit_cpu_visibility_masks(self):
        environment = {
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "GPU_DEVICE_ORDINAL": "",
            "CUDA_VISIBLE_DEVICES": "-1",
            "PATH": "isolated-runtime-path",
        }
        self.assertEqual(
            hip_smoke.unmask_gpu_devices(environment),
            {"PATH": "isolated-runtime-path"},
        )

    def test_stable_is_default_and_hip_is_opt_in(self):
        self.assertEqual(PROFILE.id, "4.2.1-runtime.2")
        self.assertEqual(len(build_matrix(PROFILE, "all")["include"]), 3)
        self.assertEqual(self.profile.platforms, ("windows", "linux"))
        self.assertEqual(self.profile.artifact_prefix, "colmap-" + PROFILE_ID)
        self.assertEqual(len(build_matrix(self.profile, "all")["include"]), 2)
        self.assertEqual(
            build_matrix(self.profile, "windows")["include"][0]["runner"],
            "windows-2022",
        )
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            build_matrix(self.profile, "macos")
        self.assertEqual(self.profile.backend("linux"), "hip")
        adapter = get_adapter(
            self.profile.compatibility_adapter, self.lock["colmapVersion"]
        )
        for platform in self.profile.platforms:
            features = adapter.required_cmake_features(self.lock, platform)
            self.assertEqual(features["HIP_ENABLED"], "ON")
            self.assertEqual(features["CUDA_ENABLED"], "OFF")
            self.assertEqual(features["CASPAR_ENABLED"], "OFF")
            adapter.check_executable_help(
                "COLMAP 4.3.0.dev0 (Commit 66c958b on 2026-11-29 with HIP)",
                self.lock,
                platform,
            )
            with self.assertRaises(RuntimeError):
                adapter.check_executable_help(
                    "COLMAP 4.3.0.dev0 (Commit 66c958b with CUDA)",
                    self.lock,
                    platform,
                )
        self.assertEqual(
            patch_identity("linux", self.profile),
            patch_identity("linux", PROFILE),
        )
        self.assertNotEqual(
            compatible_key("linux", {}, {}, "x64-linux", lock=self.lock),
            compatible_key("linux", {}, {}, "x64-linux", lock=PROFILE.lock),
        )

    def test_sdk_lock_rejects_mixed_missing_or_unsafe_data(self):
        for change in (
            "wrong-url",
            "missing-device",
            "bad-device-path",
            "wrong-hash",
            "missing-source",
        ):
            with self.subTest(change=change):
                lock = copy.deepcopy(self.lock)
                data = lock["hip"]["wheels"]["windows"]
                if change == "wrong-url":
                    data["core"]["url"] = lock["hip"]["wheels"]["linux"][
                        "core"
                    ]["url"]
                elif change == "missing-device":
                    data.pop("device-gfx1200")
                elif change == "bad-device-path":
                    data["device-gfx1200"]["deviceFiles"][0]["path"] = (
                        "../rand_lib_gfx1200.kpack"
                    )
                elif change == "wrong-hash":
                    data["libraries"]["sha256"] = "bad"
                else:
                    lock["hip"]["identities"]["linux"]["sourceCommits"].pop(
                        "rocm-systems"
                    )
                with self.assertRaises(RuntimeError):
                    validate_hip_lock(lock)

    def test_actual_compile_commands_not_only_config_arguments(self):
        clang = "D:/h/hip/_rocm_sdk_devel/lib/llvm/bin/clang++.exe"
        command = (
            clang
            + " -DCOLMAP_HIP_ENABLED "
            + " ".join(
                "--offload-arch=" + arch for arch in self.lock["architectures"]
            )
            + " -c ProgramCU.cu"
        )
        item = {
            "file": "D:/h/s/src/thirdparty/SiftGPU/ProgramCU.cu",
            "command": command,
        }
        hip.check_commands(
            [item], "windows", clang, self.lock["architectures"], sift=True
        )
        for changed in (
            command.replace(clang, "clang++"),
            command.replace("--offload-arch=gfx1201", ""),
            command + " @unexpanded.rsp",
            command.replace("-DCOLMAP_HIP_ENABLED", ""),
        ):
            with self.assertRaises(RuntimeError):
                hip.check_commands(
                    [{**item, "command": changed}],
                    "windows",
                    clang,
                    self.lock["architectures"],
                    sift=True,
                )

    def test_device_file_and_wheel_identity(self):
        payload = b"KPAK" + b"fixture"
        path = "_rocm_sdk_libraries/.kpack/rand_lib_gfx1030.kpack"
        entry = {
            "path": path,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
        lock = {
            "hip": {
                "wheels": {
                    "windows": {"device-gfx1030": {"deviceFiles": [entry]}}
                }
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "sdk.whl"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(
                    "sdk.dist-info/METADATA",
                    "Name: rocm-sdk-device-gfx1030\nVersion: 10.1.0\n",
                )
                z.writestr(path, payload)
                z.writestr("unrelated.dll", b"fixture")
            extracted = root / "extracted"
            hip.unpack_wheel(
                archive, extracted, "device-gfx1030", "10.1.0", [entry]
            )
            hip.check_device_data(extracted, lock, "windows", packaged=False)
            self.assertFalse((extracted / "unrelated.dll").exists())
            with self.assertRaisesRegex(RuntimeError, "component/version"):
                hip.unpack_wheel(
                    archive, root / "mixed", "device-gfx1030", "10.0.0", [entry]
                )
            (extracted / path).write_bytes(payload[:-1] + b"!")
            with self.assertRaisesRegex(RuntimeError, "Missing or changed"):
                hip.check_device_data(
                    extracted, lock, "windows", packaged=False
                )
            self.assertTrue(hip.external_driver("AMDhip64_7.DLL", "windows"))
            self.assertFalse(hip.external_driver("libamdhip64.so.7", "linux"))

    def test_compiled_device_images_require_nonempty_all_architectures(self):
        rows = [
            f"hip-amdgcn-amd-amdhsa--{arch}\tfile://probe.obj#offset=100&size=123"
            for arch in self.lock["architectures"]
        ]
        self.assertEqual(
            set(
                hip.offload_images("\n".join(rows), self.lock["architectures"])
            ),
            set(self.lock["architectures"]),
        )
        for output in (
            "\n".join(rows[:-1]),
            "\n".join(rows).replace("size=123", "size=0", 1),
        ):
            with self.assertRaises(RuntimeError):
                hip.offload_images(output, self.lock["architectures"])

    def test_packaging_only_support_files_do_not_invalidate_dependency_cache(
        self,
    ):
        old = copy.deepcopy(self.lock)
        old["hip"].pop("runtimeSupportFiles")
        self.assertEqual(
            compatible_key("windows", {}, {}, "x64-windows-release", lock=old),
            compatible_key(
                "windows", {}, {}, "x64-windows-release", lock=self.lock
            ),
        )

    def test_response_file_expanded_executable_link_rule(self):
        command = "D:/h/hip/clang++.exe input.obj D:/h/omp/lib/libomp.lib D:/h/i/x64-windows-release/lib/OpenImageIO.lib -o colmap.exe"
        entry = {"output": "src/colmap/exe/colmap.exe", "command": command}
        self.assertEqual(final_link_command([entry], "windows"), command)
        with self.assertRaisesRegex(RuntimeError, "Unexpanded"):
            final_link_command(
                [
                    {
                        **entry,
                        "command": "clang++ @CMakeFiles/colmap_main.rsp -o colmap.exe",
                    }
                ],
                "windows",
            )
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            final_link_command([entry, entry], "windows")

    def test_poselib_build_option_audit_rejects_pic_and_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hook = root / "windows-hip-poselib.cmake"
            hook.write_text("# fixture\n")
            build = SimpleNamespace(
                state={
                    "windowsHipPoseLibCompatibility": {
                        "path": str(hook),
                        "sha256": sha256(hook),
                    }
                }
            )
            command = {
                "file": "D:/h/b/_deps/poselib-src/PoseLib/solvers/gp3p.cc",
                "command": "clang++ -O3 -Wall -c gp3p.cc",
            }
            hip.check_windows_poselib(build, [command])
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                hip.check_windows_poselib(
                    build,
                    [{**command, "command": command["command"] + " -fPIC"}],
                )
            hook.write_text("# changed\n")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                hip.check_windows_poselib(build, [command])

    def test_linux_openmp_does_not_accept_rocm_libgomp_alias(self):
        gcc = "/usr/lib/gcc/x86_64-linux-gnu/12/libgomp.so"
        amd = "/tmp/h/hip/_rocm_sdk_devel/lib/llvm/lib/libgomp.so.1"
        hip.check_linux_openmp_link(f"clang++ a.o {gcc} -o colmap", gcc)
        for command in (
            f"clang++ a.o {amd} -o colmap",
            f"clang++ a.o {gcc} {amd} -o colmap",
        ):
            with self.assertRaisesRegex(RuntimeError, "GNU OpenMP"):
                hip.check_linux_openmp_link(command, gcc)

    def test_faiss_active_dispatch_requires_every_simd_group(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hook = root / "faiss.cmake"
            hook.write_text("# fixture\n")
            build = SimpleNamespace(
                build=root,
                state={
                    "windowsHipFaissCompatibility": {
                        "path": str(hook),
                        "sha256": sha256(hook),
                    }
                },
            )
            groups = {
                "AVX2": "-mavx2",
                "AVX512": "-mavx512f",
                "AVX512_VPOPCNT": "-mavx512vpopcntdq",
                "AVX512_SPR": "-mavx512fp16",
            }
            definitions = "-DFAISS_ENABLE_DD " + " ".join(
                "-DCOMPILE_SIMD_" + g for g in groups
            )
            commands = []
            rows = []
            for group, flag in groups.items():
                source = f"D:/h/b/_deps/faiss-src/faiss/{group}.cpp"
                rows.append(f"{source}\t{group}\t{flag}")
                commands.append(
                    {
                        "file": source,
                        "command": f"clang++ {definitions} -mno-avx -mno-avx2 {flag} -o _deps/faiss-build/faiss/CMakeFiles/faiss.dir/{group}.obj -c {source}",
                    }
                )
            (root / "ooosplat-faiss-simd-contract.tsv").write_text(
                "\n".join(rows) + "\n"
            )
            with patch.object(hip, "check_windows_faiss_abi"):
                hip.check_windows_faiss(build, commands)
                self.assertEqual(
                    build.state["windowsHipFaissSimd"], {g: 1 for g in groups}
                )
                commands[0]["command"] = commands[0]["command"].replace(
                    " -mavx2 ", " /arch:AVX2 "
                )
                with self.assertRaisesRegex(RuntimeError, "incompatible"):
                    hip.check_windows_faiss(build, commands)

    def test_faiss_abi_overlay_is_exact_and_scoped_to_two_units(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            build = SimpleNamespace(build=root, state={})
            source = root / "_deps/faiss-src"
            overlay = root / "faiss-abi"
            original = b"void fixture(float* __restrict a);\n"
            generated = original.replace(b"* __restrict", b"* const __restrict")
            locked = {
                **hip.FAISS_ABI,
                "originalSha256": hashlib.sha256(original).hexdigest(),
                "overlaySha256": hashlib.sha256(generated).hexdigest(),
                "declarationQualifiers": 1,
            }
            for directory, data in ((source, original), (overlay, generated)):
                header = directory / locked["header"]
                header.parent.mkdir(parents=True)
                header.write_bytes(data)
            included = f'clang++ -I"{overlay}" -I"{source}"'
            without = f'clang++ -I"{source}"'
            active = {
                hip.canonical_path(str(source / name), "windows"): included
                for name in locked["translationUnits"]
            }
            unaffected = hip.canonical_path(
                str(source / "other.cpp"), "windows"
            )
            active[unaffected] = without
            affected = next(iter(active))
            with patch.object(hip, "FAISS_ABI", locked):
                hip.check_windows_faiss_abi(build, active)
                self.assertEqual(
                    build.state["windowsHipFaissAbiOverlay"], locked
                )
                for changed in (
                    {**active, affected: without},
                    {**active, affected: f'{without} -I"{overlay}"'},
                    {**active, unaffected: included},
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "scope or precedence"
                    ):
                        hip.check_windows_faiss_abi(build, changed)
                (overlay / locked["header"]).write_bytes(b"tampered")
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    hip.check_windows_faiss_abi(build, active)

    def test_faiss_abi_checks_actual_mangled_template_references(self):
        names = [
            f"??$accum_and_{operation}_tab@MSVC_ABI"
            for operation in ("store", "add", "finalize")
        ]
        caller = "\n".join(f"                 U {name}" for name in names)
        implementation = "\n".join(f"00000000 T {name}" for name in names)
        self.assertEqual(
            hip.faiss_abi_symbols(caller, implementation),
            {"required": 3, "provided": 3, "missing": 0},
        )
        with self.assertRaisesRegex(
            RuntimeError, "unresolved template symbols"
        ):
            hip.faiss_abi_symbols(
                caller, implementation.replace(names[0], names[0] + "_wrong")
            )
        with self.assertRaisesRegex(
            RuntimeError, "unresolved template symbols"
        ):
            hip.faiss_abi_symbols("", implementation)

    def test_licenses_skip_only_the_known_empty_zstd_placeholder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "source.tar"
            entries = {
                "zstd-1.5.7/LICENSE": b"BSD fixture",
                "zstd-1.5.7/COPYING": b"GPL fixture",
                "zstd-1.5.7/build/LICENSE": b"",
                "empty/LICENSE": b"",
            }
            with tarfile.open(archive, "w") as z:
                for name, content in entries.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    z.addfile(member, io.BytesIO(content))
            result, placeholders = hip.extract_private_notices(
                archive, root, "zstd", list(entries)[:3]
            )
            self.assertEqual(placeholders, ["zstd-1.5.7/build/LICENSE"])
            self.assertEqual(
                [p.read_bytes() for p in result],
                [b"BSD fixture", b"GPL fixture"],
            )
            with self.assertRaisesRegex(
                RuntimeError, "Unexpected empty license"
            ):
                hip.extract_private_notices(
                    archive, root, "zstd", list(entries)
                )

    def test_4_3_camera_source_schema_and_exact_calibration_origin(self):
        adapter = get_adapter(
            self.profile.compatibility_adapter, self.lock["colmapVersion"]
        )
        with tempfile.TemporaryDirectory() as temp:
            database = Path(temp) / "camera.db"
            db = sqlite3.connect(database)
            try:
                db.execute(
                    "CREATE TABLE cameras(camera_id INTEGER NOT NULL,model INTEGER NOT NULL,width INTEGER NOT NULL,height INTEGER NOT NULL,params BLOB,source INTEGER NOT NULL,PRIMARY KEY(camera_id,source))"
                )
                db.execute("CREATE TABLE keypoints(rows INTEGER)")
                db.execute("INSERT INTO keypoints VALUES (42)")
                blob = struct.pack("<4d", 1420.0, 256.0, 171.0, 0.0)
                for value, expected, prior in (
                    (1, "USER", 1),
                    (2, "GUESS", 0),
                    (3, "EXIF", 1),
                ):
                    db.execute("DELETE FROM cameras")
                    db.execute(
                        "INSERT INTO cameras VALUES (1,2,512,342,?,?)",
                        (blob, value),
                    )
                    db.commit()
                    camera = adapter.read_focal_camera(database)
                    self.assertEqual(
                        (
                            camera.calibration_source,
                            camera.prior,
                            camera.features,
                        ),
                        (expected, prior, 42),
                    )
                db.execute("UPDATE cameras SET source=4")
                db.commit()
                with self.assertRaisesRegex(RuntimeError, "CameraSource"):
                    adapter.read_focal_camera(database)
            finally:
                db.close()
        self.assertEqual(
            adapter.expected_calibration_source("explicit-precedence", 1),
            "USER",
        )
        self.assertEqual(
            adapter.expected_calibration_source("rational", 1), "EXIF"
        )
        self.assertEqual(
            adapter.expected_calibration_source("no-metadata", 0), "GUESS"
        )
        report = {
            "passed": True,
            "cases": [
                {
                    "name": n,
                    "focalLengthPixels": f,
                    "priorFocalLength": p,
                    "cameraSource": adapter.expected_calibration_source(n, p),
                    "keypoints": 42,
                    "passed": True,
                }
                for n, (f, p) in expected_cases().items()
            ],
        }
        with patch("focal_smoke.ADAPTER", adapter):
            check_focal_report(report)
            next(
                c for c in report["cases"] if c["name"] == "explicit-precedence"
            )["cameraSource"] = "EXIF"
            with self.assertRaisesRegex(RuntimeError, "calibration source"):
                check_focal_report(report)


class HipReleaseTests(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(profile_id=PROFILE_ID)
        self.lock = copy.deepcopy(self.profile.lock)
        # These are archive/identity gate fixtures, not hardware validation.
        self.vocabulary = b"synthetic-vocabulary"
        self.device = b"KPAK" + b"synthetic-device"
        self.lock["offlineVocabulary"].update(
            sha256=hashlib.sha256(self.vocabulary).hexdigest(),
            bytes=len(self.vocabulary),
        )
        for platform in self.profile.platforms:
            for entry in hip.device_entries(self.lock, platform):
                entry.update(
                    sha256=hashlib.sha256(self.device).hexdigest(),
                    bytes=len(self.device),
                )
            for entry in self.lock["hip"]["runtimeSupportFiles"][platform]:
                entry.update(
                    sha256=hashlib.sha256(self.device).hexdigest(),
                    bytes=len(self.device),
                )
        for target, value in (
            ("release.PROFILE", self.profile),
            ("release.LOCK", self.lock),
            ("hip.LOCK", self.lock),
            (
                "focal_smoke.ADAPTER",
                get_adapter(
                    self.profile.compatibility_adapter,
                    self.lock["colmapVersion"],
                ),
            ),
        ):
            mock = patch(target, value)
            mock.start()
            self.addCleanup(mock.stop)

    def make(self, root, missing_device=False, missing_support=False):
        for platform in self.profile.platforms:
            acceptance = {
                "passed": True,
                "checks": sorted(release.CHECKS),
                "xmpFocalLength": {
                    "passed": True,
                    "cases": [
                        {
                            "name": name,
                            "focalLengthPixels": focal,
                            "priorFocalLength": prior,
                            "cameraSource": "USER"
                            if name == "explicit-precedence"
                            else "EXIF"
                            if prior
                            else "GUESS",
                            "keypoints": 1,
                            "passed": True,
                        }
                        for name, (focal, prior) in expected_cases().items()
                    ],
                },
            }
            sdk = self.lock["hip"]
            info = {
                **self.profile.identity(),
                "schemaVersion": 1,
                "repository": "ooolabdev/ooosplat-colmap",
                "platform": platform,
                "architecture": "x64",
                "runtimeRevision": 1,
                "runId": "42",
                "runAttempt": "1",
                "scriptCommit": "a" * 40,
                "sourceCommit": self.lock["upstreamCommit"],
                "gpuBackend": "hip",
                "channel": "experimental",
                "rocmRelease": sdk["release"],
                "cudaRelease": None,
                "hipIdentity": {
                    "release": sdk["release"],
                    "components": sdk["components"],
                    **sdk["identities"][platform],
                    "compilerSha256": "a" * 64,
                    "compilerVersion": "AMD clang version 24.0.0git",
                },
                "hipAssembly": {
                    k: v["sha256"] for k, v in sdk["wheels"][platform].items()
                },
                "features": {
                    **{k: False for k in self.lock["disabledFeatures"]},
                    "CUDA_ENABLED": False,
                    "HIP_ENABLED": True,
                    "CASPAR_ENABLED": False,
                    "CASPAR_USE_DOUBLE": False,
                    "cpuSift": True,
                    "ceresCpuBA": True,
                    "offlineLoopDetection": True,
                    "vocabTreeMatching": True,
                },
                "gpuArchitectures": self.lock["architectures"],
                "hipDeviceCode": {
                    name: {arch: 123 for arch in self.lock["architectures"]}
                    for name in ("siftObject", "installedExecutable")
                },
                "cmakeConfiguration": {
                    "CMAKE_HIP_ARCHITECTURES": ";".join(
                        self.lock["architectures"]
                    ),
                    "HIP_ENABLED": "ON",
                    "CUDA_ENABLED": "OFF",
                    "CASPAR_ENABLED": "OFF",
                },
                "gpuValidation": {
                    "hipSift": "未验证",
                    "cudaSift": "不适用",
                    "casparBA": "不适用",
                },
                "offlineVocabulary": self.lock["offlineVocabulary"],
                "openImageIOPatch": patch_identity(platform, self.profile),
                "cpuValidation": acceptance,
            }
            if platform == "windows":
                info.update(
                    libomp=sdk["windowsOpenMP"],
                    hipWindowsAbiProbe="linked",
                    hipOpenMPProbe="executed",
                    windowsHipFaissSimd={
                        g: 1
                        for g in (
                            "AVX2",
                            "AVX512",
                            "AVX512_VPOPCNT",
                            "AVX512_SPR",
                        )
                    },
                    windowsHipFaissAbiOverlay=hip.FAISS_ABI,
                    windowsHipFaissSymbols={
                        "required": 16,
                        "provided": 24,
                        "missing": 0,
                    },
                )
            else:
                info["linuxOpenMPRuntime"] = {
                    "origin": "/usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0",
                    "sha256": "a" * 64,
                }
            metadata = json.dumps(info).encode()
            files = {
                "BUILD-INFO.json": metadata,
                self.lock["offlineVocabulary"]["path"]: self.vocabulary,
                "bin/colmap.exe"
                if platform == "windows"
                else "bin/colmap": b"fixture",
            }
            for entry in hip.device_entries(self.lock, platform):
                files[hip.device_archive_path(entry)] = self.device
            for entry in self.lock["hip"]["runtimeSupportFiles"][platform]:
                if not (missing_support and platform == "windows"):
                    files[entry["archivePath"]] = self.device
            if missing_device and platform == "windows":
                files.pop(
                    hip.device_archive_path(
                        hip.device_entries(self.lock, platform)[0]
                    )
                )
            files["SHA256SUMS"] = (
                "\n".join(
                    f"{hashlib.sha256(content).hexdigest()}  {name}"
                    for name, content in sorted(files.items())
                )
                + "\n"
            ).encode()
            folder = root / platform
            folder.mkdir()
            archive = folder / (
                "runtime.zip" if platform == "windows" else "runtime.tar.xz"
            )
            if platform == "windows":
                with zipfile.ZipFile(archive, "w") as container:
                    for name, content in files.items():
                        container.writestr(name, content)
            else:
                with tarfile.open(archive, "w:xz") as container:
                    for name, content in files.items():
                        member = tarfile.TarInfo(name)
                        member.size = len(content)
                        container.addfile(member, io.BytesIO(content))
            digest = sha256(archive)
            write_json(
                folder / "runtime.manifest.json",
                {
                    **info,
                    "version": self.lock["colmapVersion"],
                    "verified": True,
                    "validation": acceptance,
                    "archive": archive.name,
                    "sha256": digest,
                    "compressedBytes": archive.stat().st_size,
                    "buildInfoSha256": hashlib.sha256(metadata).hexdigest(),
                },
            )
            (folder / (archive.name + ".sha256")).write_text(
                f"{digest}  {archive.name}\n"
            )

    def validate(self, root):
        return release.validate_manifests(
            root, "ooolabdev/ooosplat-colmap", 42, 1, "a" * 40, 1
        )

    def test_two_platforms_and_mixed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make(root)
            self.assertEqual(len(self.validate(root)[0]), 6)
            file = root / "windows/runtime.manifest.json"
            original = json.loads(file.read_text(encoding="utf8"))
            write_json(file, {**original, "gpuBackend": "cuda"})
            with self.assertRaisesRegex(RuntimeError, "Mixed HIP"):
                self.validate(root)
            file.unlink()
            with self.assertRaisesRegex(RuntimeError, "exactly 2"):
                self.validate(root)

    def test_missing_device_data_even_with_new_checksums(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make(root, missing_device=True)
            with self.assertRaisesRegex(
                RuntimeError, "lacks locked HIP device data"
            ):
                self.validate(root)

    def test_missing_dynamic_manifest_even_with_new_checksums(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make(root, missing_support=True)
            with self.assertRaisesRegex(
                RuntimeError, "lacks locked HIP runtime support data"
            ):
                self.validate(root)

    def test_release_rejects_missing_faiss_abi_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make(root)
            file = root / "windows/runtime.manifest.json"
            info = json.loads(file.read_text(encoding="utf8"))
            info.pop("windowsHipFaissAbiOverlay")
            with self.assertRaisesRegex(RuntimeError, "declaration overlay"):
                hip.check_metadata(info, "windows")
            info["windowsHipFaissAbiOverlay"] = hip.FAISS_ABI
            info["windowsHipFaissSymbols"]["missing"] = 1
            with self.assertRaisesRegex(RuntimeError, "template symbol audit"):
                hip.check_metadata(info, "windows")
