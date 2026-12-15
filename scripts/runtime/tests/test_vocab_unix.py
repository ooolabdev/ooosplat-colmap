# SPDX-License-Identifier: BSD-3-Clause
"""Offline regression cases for Unix candidate evidence, never a native pass."""

import copy
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smoke
import vocab_smoke
import vocab_unix
from common import HERE
from config import load_profile

CONFIG = "OpenBLAS 0.3.33 DYNAMIC_ARCH NO_AFFINITY USE_LOCKING Haswell SINGLE_THREADED"


class UnixTests(unittest.TestCase):
    def test_local_verify_keeps_runtime2_path_separate_from_rgb_keypoints(self):
        profile = load_profile(profile_id="4.2.1-runtime.3")

        def execute(exe, args, package, env, log, platform):
            if args[0] == "feature_extractor":
                args[args.index("--database_path") + 1].touch()
            elif args[0] == "mapper":
                (args[args.index("--output_path") + 1] / "0").mkdir()
            return "Points\ndyld[1]: loaded /lib/test.dylib\n", ["/lib/test.so"]

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(smoke, "PROFILE", profile),
            patch.object(
                smoke, "inspect_package", return_value={"gpuValidation": {}}
            ),
            patch.object(smoke, "execute", execute),
            patch.object(smoke, "verify_focal"),
            patch.object(smoke, "ADAPTER") as adapter,
            patch.object(
                vocab_unix, "check_reference", wraps=vocab_unix.check_reference
            ) as check_reference,
        ):
            root = Path(temp).resolve()
            reference = root / "runtime.2"
            reference.mkdir()
            adapter.read_verified_pairs.return_value = ([1, 2, 3], [(1, 3)])
            adapter.verified_geometry_count.return_value = 1
            points = [(120, 10), (420, 20)]

            def keypoints(database, image):
                if database.name == "masked.db":
                    return points[1:]
                if image == "view0.png" and mismatch:
                    return [(121, 10), (420, 20)]
                return points

            adapter.read_keypoints.side_effect = keypoints
            for platform in ("linux", "macos"):
                for mismatch in (False, True):
                    with self.subTest(platform=platform, mismatch=mismatch):
                        check_reference.reset_mock()
                        # A matching RGB control reaches the real package gate.
                        # The deliberately empty reference must fail there.
                        error = (
                            "RGBA decoding"
                            if mismatch
                            else "Missing SHA256SUMS"
                        )
                        with self.assertRaisesRegex(RuntimeError, error):
                            smoke.local_verify(
                                root / "runtime.3",
                                root / f"{platform}-{mismatch}",
                                platform,
                                reference=str(reference),
                            )
                        if mismatch:
                            check_reference.assert_not_called()
                        else:
                            check_reference.assert_called_once_with(
                                reference, platform
                            )

    def test_budget_caps_and_failure(self):
        base = dict(
            hardware=32,
            affinity=32,
            quota=32,
            omp_max=32,
            available_mib=16384,
            normal=1,
        )
        for expected, changes in (
            (12, {}),
            (1, {"hardware": 0}),
            (1, {"omp_max": 1}),
            (6, {"quota": 8}),
            (3, {"affinity": 4}),
            (1, {"normal": 0}),
            (1, {"available_mib": 1024}),
            (1, {"available_mib": 1535}),
            (2, {"available_mib": 1536}),
        ):
            with self.subTest(changes=changes):
                budget = {"target": expected, **base, **changes}
                line = "Vocab index auto " + " ".join(
                    f"{k}={v}" for k, v in budget.items()
                )
                self.assertEqual(
                    vocab_smoke.read_budget(line, unix=True), budget
                )
                for invalid in (
                    {"target": expected + 1},
                    {"quota": True},
                    {"normal": 2},
                    {"omp_max": 0},
                ):
                    with self.assertRaises(RuntimeError):
                        vocab_unix.check_budget({**budget, **invalid})
                with self.assertRaises(RuntimeError):
                    vocab_smoke.read_budget(line + "\n" + line, unix=True)

    def test_per_child_limits_and_controls(self):
        base = {
            "OMP_NUM_THREADS": "1",
            "OMP_THREAD_LIMIT": "1",
            "VECLIB_MAXIMUM_THREADS": "4",
            "COLMAP_VERIFY_VOCAB": "1",
            "CUDA_VISIBLE_DEVICES": "-1",
        }
        for key, expected in (
            ("1", "1"),
            ("2", "2"),
            ("-1", None),
            ("runtime2", "1"),
            ("reference", "2"),
            ("boundary", "2"),
        ):
            env = vocab_unix.trial_environment(base, key, True)
            self.assertEqual(env.get("OMP_NUM_THREADS"), expected)
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "-1")
            self.assertNotIn("OMP_THREAD_LIMIT", env)
            self.assertNotIn("VECLIB_MAXIMUM_THREADS", env)
            self.assertEqual(
                "COLMAP_VERIFY_VOCAB" in env,
                key in ("reference", "boundary", "-1"),
            )
            self.assertEqual("COLMAP_LOG_VOCAB" in env, key != "runtime2")
            query = vocab_unix.trial_environment(base, key, False)
            self.assertEqual(query["OMP_NUM_THREADS"], "1")
            self.assertNotIn("COLMAP_LOG_VOCAB", query)
            self.assertNotIn("COLMAP_VERIFY_VOCAB", query)
        self.assertEqual(base["OMP_NUM_THREADS"], "1")

    def test_native_observations_are_mandatory(self):
        worker = (
            "Vocab index workers=2 slices=2 rows=39 blas_threads=1 restored=1\n"
        )
        reference = "Vocab reference exact rows=39 ndis=123\n"
        config = f"Vocab index BLAS parallel=0 threads=1 warmup=128 config={CONFIG}\n"
        log = config + (worker + reference) * 6
        native = {"workers": {}}
        vocab_unix.record_trial("reference", log, native, "linux")
        self.assertEqual(native["ndis"], [123] * 6)
        vocab_unix.record_trial("boundary", log[len(config) :], native, "macos")
        self.assertEqual(native["boundary"]["workers"], [[2, 2, 39]] * 6)
        for bad in (
            log.replace("USE_LOCKING", "NO_USE_LOCKING"),
            log.replace("warmup=128 ", ""),
            log.replace("threads=1", "threads=2"),
            log.replace("parallel=0", "parallel=1"),
            log.replace("restored=1", "restored=0"),
            log.replace("DYNAMIC_ARCH", "generic"),
            log.replace("0.3.33", "0.3.32"),
            log.replace("rows=39", "rows=40", 1),
            log.replace(reference, "", 1),
            log.replace(worker, ""),
            log + config,
        ):
            with self.assertRaises(RuntimeError):
                vocab_unix.record_trial(
                    "reference", bad, {"workers": {}}, "linux"
                )
        with self.assertRaises(RuntimeError):
            vocab_unix.record_trial("runtime2", log, {}, "linux")

    def test_workspace_capacity_must_match_the_allocator_object(self):
        library = "/tmp/c/i/x64-linux/lib/libopenblas.a:memory.c.o:"
        alloc = "0000000000000000 0000000000000752 T blas_memory_alloc"
        pool = "0000000000000300 0000000000002000 b memory"
        for prefix in ("", library):
            records = [prefix + alloc, prefix + pool]
            text = "\n".join(records)
            self.assertEqual(
                vocab_unix.workspace_symbols(text, archive=bool(prefix)),
                records,
            )
            for bad in (
                text.replace("2000", "0c80"),
                text.replace("2000", "1000"),
                text.replace(" T ", " U "),
                text.replace(" b ", " B "),
                text + "\n" + text,
            ):
                with self.assertRaises(RuntimeError):
                    vocab_unix.workspace_symbols(bad, archive=bool(prefix))
        with self.assertRaises(RuntimeError):
            vocab_unix.workspace_symbols(
                text.replace("memory.c.o", "other.c.o", 1), archive=True
            )

    def test_symbol_origins_and_weak_deployment(self):
        darwin = "\n".join(
            f" (undefined) {kind}external _{name} (from Accelerate)"
            for kind, name in (
                ("weak ", "BLASGetThreading"),
                ("weak ", "BLASSetThreading"),
                ("", "sgemm_"),
            )
        )
        vocab_unix.check_symbols("macos", darwin)
        for bad in (
            darwin.replace("weak ", "", 1),
            darwin.replace("Accelerate", "OpenBLAS"),
            darwin.replace("sgemm_", "dgemm_"),
            darwin + "\n" + darwin,
        ):
            with self.assertRaises(RuntimeError):
                vocab_unix.check_symbols("macos", bad)
        linux = "\n".join(
            "00001234 T " + s
            for s in (
                "sgemm_",
                "openblas_get_config",
                "openblas_get_parallel",
                "openblas_get_num_threads",
            )
        )
        vocab_unix.check_symbols("linux", linux)
        with self.assertRaises(RuntimeError):
            vocab_unix.check_symbols(
                "linux", linux.replace(" T sgemm_", " U sgemm_")
            )

    def test_actual_loaded_locations(self):
        for platform, library in (
            ("linux", "libgomp.so.1.0.0"),
            ("macos", "libomp.dylib"),
        ):
            root = HERE.resolve()
            mapped = [str(root / "lib" / library)]
            if platform == "macos":
                with self.assertRaises(RuntimeError):
                    vocab_unix.check_loaded(root, platform, mapped)
                mapped += [
                    "/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib"
                ]
            vocab_unix.check_loaded(root, platform, mapped)
            for bad in (
                [],
                [str(root / library)],
                mapped + ["/tmp/libomp.dylib"],
                mapped + ["/tmp/libopenblas.so"],
            ):
                with self.assertRaises(RuntimeError):
                    vocab_unix.check_loaded(root, platform, bad)

    def test_compilation_and_link_inputs(self):
        profile = load_profile(profile_id="4.2.1-runtime.3")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            stage, build, prefix = root / "a", root / "b", root / "i"
            faiss = build / "_deps/faiss-src"
            for platform in ("linux", "macos"):
                edit = profile.source_patch(platform)
                rules = []
                for path, obj in (
                    (
                        stage / edit["file"],
                        "colmap_retrieval.dir/visual_index.cc.o",
                    ),
                    (faiss / "faiss/IndexIVF.cpp", "faiss.dir/IndexIVF.cpp.o"),
                ):
                    rules.append(
                        {
                            "file": str(path),
                            "output": "CMakeFiles/" + obj,
                            "directory": str(build),
                            "command": f'c++ -fopenmp -c "{path.as_posix()}"',
                        }
                    )
                omp = root / (
                    "gcc/libgomp.so"
                    if platform == "linux"
                    else "omp/lib/libomp.dylib"
                )
                omp.parent.mkdir(parents=True, exist_ok=True)
                omp.touch()
                cache = {
                    "CMAKE_HOME_DIRECTORY": str(stage),
                    "OPENMP_ENABLED": "ON",
                    "faiss_SOURCE_DIR": str(faiss),
                    "CMAKE_OSX_DEPLOYMENT_TARGET": "14.0",
                    "OpenMP_gomp_LIBRARY": str(omp),
                    "OpenMP_omp_LIBRARY": str(omp),
                }
                blas = (
                    f'"{prefix.as_posix()}/lib/libopenblas.a"'
                    if platform == "linux"
                    else "-framework Accelerate"
                )
                link = f'c++ _deps/faiss-build/faiss/libfaiss.a src/colmap/retrieval/libcolmap_retrieval.a "{omp.as_posix()}" {blas}'

                audit = partial(
                    vocab_unix.check_configuration,
                    platform,
                    stage,
                    edit,
                    cache,
                    prefix=prefix,
                )

                with patch(
                    "vocab_unix.sha256", return_value=vocab_unix.FAISS_IVF
                ):
                    self.assertEqual(audit(rules, link)["platform"], platform)
                    for bad in (
                        link.replace("libfaiss.a", "libfaiss_avx2.a"),
                        link.replace(blas, "-lblas"),
                        link + " -liomp",
                        link.replace("libcolmap_retrieval.a", "archive.a"),
                    ):
                        with self.assertRaises(RuntimeError):
                            audit(rules, bad)
                    for bad in ("-fno-openmp", ""):
                        changed = copy.deepcopy(rules)
                        changed[0]["command"] = changed[0]["command"].replace(
                            "-fopenmp", bad
                        )
                        with self.assertRaises(RuntimeError):
                            audit(changed, link)
                with (
                    patch("vocab_unix.sha256", return_value="f" * 64),
                    self.assertRaises(RuntimeError),
                ):
                    audit(rules, link)

    def test_release_opt_in_and_reference_lock(self):
        workflow = HERE.parents[1] / ".github/workflows/runtime-release.yml"
        source = workflow.read_text(encoding="utf8")
        self.assertIn("4.2.1-runtime.3", source)
        self.assertIn("default: 4.2.1-runtime.2", source)
        self.assertIn(
            "default: false",
            source.split("      publish:", 1)[1].split("permissions:", 1)[0],
        )
        for platform, arch in (("linux", "x64"), ("macos", "arm64")):
            ref = vocab_unix.reference_lock(platform)
            self.assertIn("github.com/ooolabdev/ooosplat-colmap/", ref["url"])
            self.assertTrue(
                ref["url"].endswith(
                    f"-{platform}-{arch}-f5438334-run46248639027-attempt1.tar.xz"
                )
            )
            self.assertEqual(len(ref["sha256"]), 64)
