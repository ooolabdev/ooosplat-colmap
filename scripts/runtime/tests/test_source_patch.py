# SPDX-License-Identifier: BSD-3-Clause
"""Offline gates for the opt-in platform vocabulary indexing patches."""

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import release
import runtime
import smoke
import source_patch
import vocab_blas
import vocab_smoke
from common import (
    ADAPTER,
    HERE,
    PROFILE,
    compatible_key,
    digest,
    read_json,
    sha256,
    write_json,
)
from config import load_profile, sha256_bytes

CANDIDATE = "4.2.1-runtime.3"
COMMIT = "bd1fcf654d2dd8fefa1466999c190a246f83f4b9"


class SourcePatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.profile = load_profile(profile_id=CANDIDATE)
        self.edit = self.profile.source_patch("windows")

    def test_only_candidate_compiles_an_export(self):
        hip = load_profile(profile_id="4.3.0.dev0-66c958b2-hip-experimental.1")
        self.assertEqual(PROFILE.id, "4.2.1-runtime.2")
        self.assertEqual(
            hip.identity()["toolchainLockSha256"],
            "263fae6d60d2d9c239cede9994645814ca0ed4ff9d8297855552e76e20dce423",
        )
        self.assertEqual(self.edit["upstreamCommit"], COMMIT)
        self.assertEqual(self.edit["id"], "colmap-4.2.1-windows-vocab-index-v4")
        self.assertEqual(
            self.profile.lock,
            {
                **PROFILE.lock,
                "runtimeRevision": 3,
                "sourcePatch": self.edit,
                "unixSourcePatches": {
                    p: self.profile.source_patch(p) for p in ("linux", "macos")
                },
            },
        )
        self.assertEqual(
            self.profile.dependency_identity(), PROFILE.dependency_identity()
        )
        for profile in (PROFILE, hip, self.profile):
            for platform in profile.platforms:
                with patch.object(runtime, "PROFILE", profile):
                    build = runtime.Build(platform, self.root)
                active = profile == self.profile
                self.assertEqual(build.cmake_source != build.source, active)
                self.assertEqual(build.source_patch is not None, active)
                if profile != self.profile:
                    self.assertNotIn("sourcePatch", profile.identity(platform))

    def test_reject_missing_mixed_or_unsafe_patch(self):
        for name in ("config", "patches"):
            shutil.copytree(HERE / name, self.root / name)
        series = self.root / "patches/series.json"
        for bad in (
            {"upstreamCommit": "1" * 40},
            {"platforms": ["windows", "linux"]},
            {"target": "vcpkg/openimageio"},
            {"file": "../outside.cc"},
            {"patch": "patches/../outside.patch"},
            {"beforeSha256": "bad"},
            {"afterSha256": self.edit["beforeSha256"]},
            {"stagedTreeSha256": None},
            {"patchSha256": "0" * 64},
            {"requiredChecks": []},
        ):
            with self.subTest(bad=bad):
                catalog = read_json(HERE / "patches/series.json")
                catalog["patches"][self.edit["id"]].update(bad)
                write_json(series, catalog)
                with self.assertRaises(RuntimeError):
                    load_profile(self.root, CANDIDATE)
        shutil.copyfile(HERE / "patches/series.json", series)
        profile = self.root / "config/profiles" / (CANDIDATE + ".json")
        data = read_json(profile)
        for revision in (1, 2, 3):
            previous = f"colmap-4.2.1-windows-vocab-index-v{revision}"
            entry = read_json(series)["patches"][previous]
            self.assertEqual(
                sha256(self.root / entry["patch"]), entry["patchSha256"]
            )
            data["sourcePatchId"] = previous
            write_json(profile, data)
            with self.assertRaisesRegex(RuntimeError, "guarded vocabulary"):
                load_profile(self.root, CANDIDATE)
        data.pop("sourcePatchId")
        write_json(profile, data)
        with self.assertRaises(RuntimeError):
            load_profile(self.root, CANDIDATE)
        self.assertEqual(load_profile(self.root).identity(), PROFILE.identity())

    def test_only_candidate_invalidates_old_dependency_cache(self):
        hip = load_profile(profile_id="4.3.0.dev0-66c958b2-hip-experimental.1")
        for profile in (PROFILE, hip, self.profile):
            for platform in profile.platforms:
                recipe = profile.dependency_identity(platform)
                if profile != self.profile:
                    self.assertEqual(recipe, profile.dependency_identity())
                    self.assertNotIn("openblas", recipe)
                elif platform != "windows":
                    self.assertNotEqual(recipe, profile.dependency_identity())
                    self.assertEqual(
                        recipe["vocabIndex"],
                        profile.source_patch(platform)["id"],
                    )
                    if platform == "macos":
                        self.assertNotIn("openblas", recipe)
                    else:
                        self.assertEqual(
                            recipe["openblas"], vocab_blas.recipe("linux")
                        )
                        options = vocab_blas.triplet_options("linux")
                        for flag in (
                            "USE_LOCKING=ON",
                            "USE_THREAD=OFF",
                            "NUM_THREADS=64",
                            "NUM_PARALLEL=1",
                            "DYNAMIC_ARCH=ON",
                        ):
                            self.assertIn("-D" + flag, options)
                        self.assertNotIn("TARGET=GENERIC", options)
        candidate = self.profile.dependency_identity("windows")
        self.assertEqual(candidate["openblas"], vocab_blas.recipe())

        def key(recipe):
            return compatible_key(
                "windows",
                {"compiler": "cl.exe"},
                {"generated-dependency-recipe": digest(recipe)},
                "x64-windows-release",
                lock=self.profile.lock,
            )

        self.assertNotEqual(key(candidate), key(PROFILE.dependency_identity()))
        options = candidate["openblas"]["cmakeOptions"]
        triplet = vocab_blas.triplet_options()
        self.assertTrue(
            triplet.strip().startswith('if(PORT STREQUAL "openblas")')
        )
        self.assertIn("list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS", triplet)
        self.assertTrue(triplet.strip().endswith("endif()"))
        for option in (
            "-DUSE_LOCKING=ON",
            "-DUSE_THREAD=OFF",
            "-DNUM_THREADS=64",
            "-DTARGET=GENERIC",
        ):
            self.assertIn(option, options)
            self.assertEqual(triplet.split().count(option), 1)

    def test_blas_requires_exact_dll_and_serial_locked_generic_config(self):
        dll = self.root / "bin/openblas.dll"
        dll.parent.mkdir()
        dll.write_bytes(b"test file for path and digest checks")
        record = {**vocab_blas.EXPECTED, "sha256": sha256(dll)}
        info = {
            "dependencyRecipe": self.profile.dependency_identity("windows"),
            "vocabOpenBLAS": record,
        }
        vocab_blas.check_metadata(info, sha256(dll))
        vocab_blas.check_loaded(self.root, [str(dll)])
        for paths in ([], [str(dll), str(self.root / "old/openblas.dll")]):
            with self.assertRaisesRegex(RuntimeError, "bundled OpenBLAS"):
                vocab_blas.check_loaded(self.root, paths)
        for bad in (
            {"config": record["config"].replace("USE_LOCKING ", "")},
            {
                "config": record["config"].replace(
                    "USE_LOCKING", "NO_USE_LOCKING"
                )
            },
            {"config": record["config"].replace("0.3.33", "0.3.32")},
            {"config": record["config"].replace(" SINGLE_THREADED", "")},
            {"threads": 2},
            {"threads": True},
            {"parallel": 1},
            {"core": "unknown"},
            {"sha256": "a" * 64},
        ):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                vocab_blas.check_metadata(
                    {**info, "vocabOpenBLAS": {**record, **bad}}, sha256(dll)
                )
        with self.assertRaisesRegex(RuntimeError, "dependency recipe"):
            vocab_blas.check_metadata(
                {**info, "dependencyRecipe": PROFILE.dependency_identity()},
                sha256(dll),
            )

    def test_patch_provenance_required_even_without_profile_fields(self):
        for platform in self.profile.platforms:
            info = {
                **self.profile.identity(platform),
                "platform": platform,
                "schemaVersion": 1,
                "sourceCommit": COMMIT,
                "colmapVersion": "4.2.1",
                "runtimeRevision": 3,
            }
            self.profile.check_identity(info)
            for bad in (
                {"sourceCommit": "b" * 40},
                {"sourcePatch": {**self.edit, "id": "wrong"}},
                {"sourcePatch": {**self.edit, "afterSha256": "f" * 64}},
                {"sourcePatch": None if platform == "windows" else self.edit},
            ):
                with self.assertRaises(RuntimeError):
                    self.profile.check_identity({**info, **bad})
            info.pop("sourcePatch")
            with self.assertRaises(RuntimeError):
                self.profile.check_identity(info)
            for field in self.profile.identity():
                info.pop(field)
            write_json(self.root / "BUILD-INFO.json", info)
            with (
                patch.object(smoke, "PROFILE", self.profile),
                patch.object(smoke, "LOCK", self.profile.lock),
                self.assertRaisesRegex(RuntimeError, "profile identity"),
            ):
                smoke.inspect_package(self.root, platform)

    def test_hunks_are_exact_and_never_choose_a_filesystem_target(self):
        diff = b"--- a/a.cc\n+++ b/a.cc\n@@ -1,2 +1,2 @@\n x\n-y\n+z\n"
        original = b"x\ny\n"
        edit = {
            "file": "a.cc",
            "beforeSha256": sha256_bytes(original),
            "afterSha256": sha256_bytes(b"x\nz\n"),
            "patchSha256": sha256_bytes(diff),
        }
        apply = source_patch.apply_exact
        self.assertEqual(apply(original, diff, edit), b"x\nz\n")
        for bad in (
            diff.replace(b"b/a.cc", b"b/../a.cc"),
            diff.replace(b"-1,2", b"-2,2"),
            diff.replace(b"+1,2", b"+1,4"),
            diff.replace(b"-y", b"-w"),
            diff + b"--- a/b.cc\n",
        ):
            with self.assertRaises(RuntimeError):
                apply(original, bad, {**edit, "patchSha256": sha256_bytes(bad)})
        for field in ("beforeSha256", "afterSha256", "patchSha256"):
            with self.assertRaises(RuntimeError):
                apply(original, diff, {**edit, field: "0" * 64})

    def test_real_locked_archive_when_available_offline(self):
        repo = HERE.parents[1]
        with patch.dict(os.environ, GIT_NO_LAZY_FETCH="1"):
            present = subprocess.run(
                ["git", "-C", repo, "cat-file", "-e", COMMIT],
                capture_output=True,
            )
            if present.returncode:
                self.skipTest("Locked Git object absent in shallow checkout")
            stage = self.root / "export"
            source_patch.stage_source(repo, stage, self.profile)
            for platform in ("linux", "macos"):
                unix = self.root / platform
                edit = self.profile.source_patch(platform)
                source_patch.stage_source(repo, unix, self.profile, platform)
                self.profile.verify_source_registry(unix)
                ADAPTER.verify_source_version(unix, self.profile.lock)
                self.assertEqual(
                    sha256(unix / edit["file"]), edit["afterSha256"]
                )
                code = (unix / edit["file"]).read_text(encoding="utf8")
                self.assertIn(edit["id"] + '"', code)
                self.assertEqual(code.count("/*indexing=*/true"), 1)
                self.assertIn("/*indexing=*/true", code.split("void Query(")[0])
                self.assertIn("index.search_preassigned(", code)
                self.assertIn("faiss::indexIVF_stats.add(stat)", code)
                self.assertIn("BLASSetThreading(prior)", code)
                self.assertIn("__builtin_available(macOS 15.0, *)", code)
                self.assertIn('tokens.find(" USE_LOCKING ")', code)
                guard = code.index(
                    "static const bool supported = IndexBackend()"
                )
                for condition in (
                    "index.parallel_mode != 0",
                    "!params.nprobe",
                    "typeid(index) != typeid(faiss::IndexIVFSpectralHash)",
                    "typeid(*index.quantizer) != typeid(faiss::IndexFlatL2)",
                    "index.quantizer->metric_type != faiss::METRIC_L2",
                    "index.ntotal != 255531",
                    "index.nlist != 1011",
                    "index).nbit != 64",
                ):
                    self.assertLess(code.index(condition), guard)
                self.assertIn("indexing && num_checks > 0", code)
                self.assertIn("threads <= 0 ? AutoIndexWorkers()", code)
                self.assertLess(code.index("sgemm_(&t"), guard)
                self.assertLess(
                    guard, code.index("omp parallel num_threads(workers)")
                )
                self.assertIn("catch (const std::exception& e)", code)
                fail = code.index("FAISS_THROW_MSG(error.c_str())")
                self.assertLess(code.index("BLASSetThreading(prior)"), fail)
                self.assertLess(
                    fail, code.index("faiss::indexIVF_stats.add(stat)")
                )
                self.assertIn("index_->search(descriptors.rows()", code)
        self.assertFalse((stage / ".git").exists())
        self.profile.verify_source_registry(stage)
        ADAPTER.verify_source_version(stage, self.profile.lock)
        target = stage / self.edit["file"]
        self.assertEqual(sha256(target), self.edit["afterSha256"])
        code = target.read_text(encoding="utf-8")
        self.assertEqual(code.count("/*indexing=*/true"), 1)
        self.assertIn(self.edit["id"], code)
        self.assertIn(self.edit["id"] + '";', code)
        self.assertIn("static const bool compatible", code)
        self.assertIn("openblas_get_parallel() == 0", code)
        self.assertIn("openblas_get_num_threads() == 1", code)
        self.assertIn(
            vocab_blas.EXPECTED["config"],
            code.replace('"\n               "', ""),
        )
        self.assertLess(
            code.index("CheckIndexOpenBLAS();"), code.index("omp_set_nested(0)")
        )
        self.assertEqual(code.count("GetProcessAffinityMask("), 1)
        self.assertEqual(code.count("GlobalMemoryStatusEx("), 1)
        self.assertIn("static const int budget", code)
        self.assertIn("num_threads == -1", code)
        self.assertIn("AutoIndexThreads(previous_threads_)", code)
        self.assertIn("faiss::distance_compute_blas_threshold", code)
        self.assertIn("num_descriptors / std::max(original, workers)", code)
        self.assertIn("omp_set_num_threads(previous_threads_)", code)
        self.assertIn("omp_set_nested(previous_nested_)", code)
        self.assertIn("/*indexing=*/true", code.split("void Query(")[0])
        src = stage / "src/colmap"
        self.assertIn(
            b"visual_index_->Add(",
            (src / "controllers/pairing.cc").read_bytes(),
        )
        self.assertIn(
            b"visual_index->Add(", (src / "exe/vocab_tree.cc").read_bytes()
        )
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            source_patch.stage_source(repo, stage, self.profile)
        # The upstream configure_file() uses only these six substitutions.
        version = stage / source_patch.VERSION_FILE
        text = version.with_suffix(".cc.in").read_text(encoding="utf-8")
        for key, value in {
            "COLMAP_VERSION": "4.2.1",
            "COLMAP_VERSION_MAJOR": "4",
            "COLMAP_VERSION_MINOR": "2",
            "COLMAP_VERSION_PATCH": "1",
            "GIT_COMMIT_ID": COMMIT[:7],
            "GIT_COMMIT_DATE": "2026-09-29",
        }.items():
            text = text.replace("${" + key + "}", value)
        version.write_bytes(text.replace("\n", "\r\n").encode())
        source_patch.check_stage(stage, self.edit, configured=True)
        for platform in ("linux", "macos"):
            unix = self.root / platform
            (unix / source_patch.VERSION_FILE).write_bytes(text.encode())
            source_patch.check_stage(
                unix, self.profile.source_patch(platform), configured=True
            )
        (stage / "unexpected.cc").write_bytes(b"extra")
        with self.assertRaisesRegex(RuntimeError, "tree mismatch"):
            source_patch.check_stage(stage, self.edit, configured=True)
        version.write_bytes(b"wrong")
        with self.assertRaisesRegex(RuntimeError, "Wrong version"):
            source_patch.check_stage(stage, self.edit, configured=True)

    def test_clean_checkout_and_cmake_source_are_distinct(self):
        with patch.object(runtime, "PROFILE", self.profile):
            build = runtime.Build("windows", self.root)
        for results in (["b" * 40], [COMMIT, " M source.cc"]):
            with (
                patch.object(runtime, "git", side_effect=results),
                self.assertRaises(RuntimeError),
            ):
                build.check_upstream()
        build.state = {
            "tools": {
                k: k for k in ("cmake", "ninja", "ccache", "compilerLauncher")
            },
            "toolchain": {"compiler": "cl.exe"},
        }
        with (
            patch.object(runtime, "git", return_value="2026-09-29"),
            patch.object(build, "execute") as execute,
            patch.object(build, "check_configuration"),
            patch.object(build, "save"),
        ):
            build.configure()
        command = execute.call_args.args[0]
        self.assertEqual(command[command.index("-S") + 1], build.cmake_source)
        self.assertIn("-DGIT_COMMIT_ID:STRING=bd1fcf6", command)
        self.assertIn("-DGIT_COMMIT_DATE:STRING=2026-09-29", command)

    def test_actual_ninja_rules_cannot_bypass_staging_or_openmp(self):
        source = self.root / self.edit["file"]
        faiss = self.root / "_deps/faiss-src"
        cache = {
            "CMAKE_HOME_DIRECTORY": str(self.root),
            "faiss_SOURCE_DIR": str(faiss),
            "OPENMP_ENABLED": "ON",
        }
        rules = [
            {
                "directory": str(self.root),
                "file": str(path),
                "output": f"obj/{obj}.dir/{path.name}.obj",
                "command": f"cl -openmp -c {path}",
            }
            for obj, path in (
                ("colmap_retrieval", source),
                ("faiss", faiss / "faiss/IndexIVF.cpp"),
            )
        ]
        prefix = self.root / "dependency prefix"
        retrieval = "src/colmap/retrieval/colmap_retrieval.lib"
        generic_faiss = "_deps/faiss-build/faiss/faiss.lib"
        avx2_faiss = "_deps/faiss-build/faiss/faiss_avx2.lib"
        libraries = (
            f'{retrieval} {generic_faiss} "{prefix / "lib/openblas.lib"}"'
        )

        def audit(commands, libs=libraries, postprocess=""):
            link = (
                'cmd.exe /C "cd . && cmake -E vs_link_exe -- '
                r'"C:\Build Tools\MSVC\bin\link.exe" /nologo '
                f'{libs} && cmd.exe /C "vcpkg z-applocal {postprocess}""'
            )
            source_patch.check_configuration(
                self.root, self.edit, cache, commands, link, prefix
            )

        audit(rules)
        for bad in ({"file": "s/visual_index.cc"}, {"command": f"cl {source}"}):
            with self.assertRaises(RuntimeError):
                audit([{**rules[0], **bad}, rules[1]])
        with self.assertRaisesRegex(RuntimeError, "locked OpenBLAS"):
            audit(rules, f"{retrieval} {generic_faiss} other.lib")
        without_retrieval = libraries.removeprefix(f"{retrieval} ")
        for invalid_link in (
            f"{libraries} {avx2_faiss}",
            libraries.replace(generic_faiss, avx2_faiss),
            without_retrieval,
        ):
            with (
                self.subTest(link=invalid_link),
                self.assertRaisesRegex(
                    RuntimeError, "FAISS and COLMAP retrieval"
                ),
            ):
                audit(rules, invalid_link)
        with self.assertRaisesRegex(RuntimeError, "FAISS and COLMAP retrieval"):
            audit(rules, without_retrieval, postprocess=retrieval)
        with self.assertRaises(RuntimeError):
            audit(rules[:1])

    def test_release_archive_content_must_match_platform(self):
        tar_as_zip = self.root / "windows.zip"
        zip_as_tar = self.root / "linux.tar.xz"
        with tarfile.open(tar_as_zip, "w:xz") as archive:
            archive.addfile(tarfile.TarInfo("BUILD-INFO.json"))
        with zipfile.ZipFile(zip_as_tar, "w") as archive:
            archive.writestr("BUILD-INFO.json", "{}")
        for archive, platform in (
            (tar_as_zip, "windows"),
            (zip_as_tar, "linux"),
        ):
            with (
                self.subTest(platform=platform),
                self.assertRaisesRegex(
                    RuntimeError, "Archive contents.*platform"
                ),
            ):
                release.archive_metadata(archive, platform)

    def test_binary_marker_detects_stock_and_mismatched_executables(self):
        marker = self.edit["id"].encode()
        stream = io.BytesIO(b"x" * (1024 * 1024 - 4) + marker + b"\0")
        vocab_smoke.check_executable(stream, self.edit)
        for bad in (b"stock", marker + b"0\0", marker[:-1] + b"3\0"):
            with self.assertRaisesRegex(RuntimeError, "Missing vocabulary"):
                vocab_smoke.check_executable(io.BytesIO(bad), self.edit)

    def test_auto_budget_limits_and_failed_probes(self):
        for hardware, affinity, omp, phys, commit, expected in (
            (20, 20, 20, 8192, 8192, 12),
            (20, 8, 20, 8192, 8192, 6),
            (7, 20, 20, 8192, 8192, 5),
            (20, 20, 4, 8192, 8192, 4),
            (20, 20, 1, 8192, 8192, 1),
            (20, 20, 20, 1535, 8192, 1),
            (20, 20, 20, 8192, 1536, 2),
            (20, 20, 20, 4095, 8192, 11),
            (20, 20, 20, 8192, 4096, 12),
            (20, 20, 20, 0, 0, 1),
            (20, 0, 20, 8192, 8192, 1),
            (0, 20, 20, 8192, 8192, 1),
        ):
            line = (
                f"Vocab index auto target={expected} hardware={hardware} "
                f"affinity={affinity} omp_max={omp} phys_mib={phys} "
                f"commit_mib={commit}\r\n"
            )
            budget = vocab_smoke.read_budget("I123] " + line)
            self.assertEqual(budget["target"], expected)
            for bad in (
                {"target": expected + 1},
                {"target": True},
                {"affinity": 65},
                {"omp_max": 0},
                {"phys_mib": -1},
            ):
                with self.assertRaises(RuntimeError):
                    vocab_smoke.check_budget({**budget, **bad})

    def test_retriever_acceptance_compares_bytes_and_ranked_results(self):
        vocabulary = self.root / "tree.bin"
        vocabulary.write_bytes(b"tree")
        changed = None

        def cli(command, *args):
            self.assertEqual(command, "vocab_tree_retriever")
            options = dict(zip(args[::2], args[1::2], strict=True))
            if "--output_index_path" in options:
                threads = options.get("--num_threads")
                self.assertIn(threads, ("1", "2", None))
                data = b"tree+entries"
                if (changed == "index" and threads == "2") or (
                    changed == "auto-index" and threads is None
                ):
                    data += b"!"
                options["--output_index_path"].write_bytes(data)
                line = (
                    "Vocab index auto target=1 hardware=20 affinity=20 "
                    "omp_max=1 phys_mib=8192 commit_mib=8192\n"
                )
                log = ""
                if threads is None:
                    log = line
                    if changed == "missing":
                        log = ""
                    if changed == "twice":
                        log += line
                    if changed == "ignored":
                        log = line.replace("target=1 ", "target=12 ")
                elif changed == "explicit":
                    log = line
                return log + "Indexing image [6/6]"
            self.assertEqual(options["--num_threads"], "1")
            ids = [1, 2]
            index = options["--vocab_tree_path"].name
            if (changed == "ranking" and index == "index-2.bin") or (
                changed == "auto-ranking" and index == "index--1.bin"
            ):
                ids.reverse()
            rows = "".join(
                f"image_id={i}, image_name=view{i}.png, score=1\n" for i in ids
            )
            extra = " in 0.001s" if changed == "skip" else ""
            queries = "".join(
                f"Querying for image view{i}.png [{i + 1}/6]\n{rows}"
                for i in range(6)
            )
            return f"Indexing image [6/6]{extra}\n{queries}"

        def verify():
            return vocab_smoke.verify_indexes(cli, self.root, "db", vocabulary)

        runs = verify()
        report = {"checks": [vocab_smoke.CHECK], "vocabIndex": runs}
        vocab_smoke.check_report(report, self.edit)
        self.assertEqual(runs["-1"]["autoBudget"]["target"], 1)
        for bad in (
            {"checks": []},
            {"vocabIndex": {}},
            {"vocabIndex": {"1": {}, "2": {}}},
            {"vocabIndex": {"1": runs["1"], "2": runs["2"]}},
            {"vocabIndex": {**runs, "-1": runs["1"]}},
            {
                "vocabIndex": {
                    **runs,
                    "-1": {**runs["-1"], "indexSha256": "0" * 64},
                }
            },
        ):
            with self.assertRaises(RuntimeError):
                vocab_smoke.check_report({**report, **bad}, self.edit)
        for changed in ("index", "ranking", "auto-index", "auto-ranking"):
            with (
                self.subTest(changed=changed),
                self.assertRaisesRegex(RuntimeError, "drift"),
            ):
                verify()
        for changed in ("skip", "missing", "twice", "ignored", "explicit"):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                verify()
