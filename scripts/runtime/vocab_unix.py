# SPDX-License-Identifier: BSD-3-Clause
"""Build and runtime evidence for the Unix Add-only vocabulary scheduler."""

import re
import shlex
import subprocess
from pathlib import Path

import vocab_blas
from common import (
    LOCK,
    PLATFORMS,
    download,
    extract,
    read_json,
    require,
    sha256,
    verify_checksums,
)
from config import load_profile, sha256_bytes

CHECK = "vocab-native-parity"
FAISS_IVF = "b5083c96cb2336597211623554fef611dac52aa4d0470750922a01b614da0b4b"
RUNTIME2 = {
    "linux": "3a4f3c3196e0884d4051e04230407a35765de106eb8c95d18bad8f6662b630e5",
    "macos": "b8941b0573d4f00e0523dedc92ab5b93759d92266b65918d8ea5bdbbb3b075e7",
}


def reference_lock(platform):
    name = f"colmap-4.2.1-runtime.2-{platform}-{PLATFORMS[platform]}-f5438334-run46248639027-attempt1.tar.xz"
    return {
        "url": "https://github.com/ooolabdev/ooosplat-colmap/releases/download/colmap-4.2.1-runtime.2/"
        + name,
        "sha256": RUNTIME2[platform],
    }


def check_reference(root, platform):
    verify_checksums(root)
    info = read_json(root / "BUILD-INFO.json")
    load_profile(profile_id="4.2.1-runtime.2").check_identity(info)
    tree = LOCK["offlineVocabulary"]
    require(
        info.get("platform") == platform
        and info.get("architecture") == PLATFORMS[platform]
        and info.get("sourceCommit") == LOCK["upstreamCommit"]
        and info.get("scriptCommit")
        == "f5438334e18f011d4c8e8525fb697dcfd3bc34da"
        and info.get("repository") == "ooolabdev/ooosplat-colmap"
        and info.get("runId") == "46248639027"
        and info.get("runAttempt") == "1"
        and info.get("runtimeRevision") == 2
        and info.get("cpuValidation", {}).get("passed") is True
        and (root / "bin/colmap").is_file()
        and sha256(root / tree["path"]) == tree["sha256"],
        "Wrong runtime.2 vocabulary reference package",
    )


def prepare_reference(build, phase):
    # Deliberately outside the deliverable and diagnostic directories.
    dest = build.root / "vocab-reference"
    if phase == "stage":
        require(not dest.exists(), "Expected a fresh reference directory")
        archive = download(
            reference_lock(build.platform), build.root / "downloads"
        )
        extract(archive, dest)
        build.state["referenceChecksumsSha256"] = sha256(dest / "SHA256SUMS")
    require(
        build.state.get("referenceChecksumsSha256")
        == sha256(dest / "SHA256SUMS"),
        "Runtime.2 reference changed after verified extraction",
    )
    check_reference(dest, build.platform)
    return dest


def identity(platform):
    linux = platform == "linux"
    return {
        "platform": platform,
        "faissVersion": "1.14.1",
        "faissIndexIVFSha256": FAISS_IVF,
        "openmp": "libgomp" if linux else "libomp",
        "blas": "OpenBLAS" if linux else "Accelerate",
        "runtime2": reference_lock(platform),
    }


def check_configuration(platform, stage, patch, cache, commands, link, prefix):
    faiss = Path(cache["faiss_SOURCE_DIR"]) / "faiss/IndexIVF.cpp"
    require(
        Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() == stage.resolve()
        and cache.get("OPENMP_ENABLED") == "ON"
        and sha256(faiss) == FAISS_IVF,
        "Unexpected Unix build source, FAISS version or OpenMP setting",
    )
    proof = identity(platform)
    directory = stage.parent / "b"
    for key, suffix, source in (
        (
            "visualCompileSha256",
            "colmap_retrieval.dir/visual_index.cc.o",
            stage / patch["file"],
        ),
        ("faissCompileSha256", "faiss.dir/IndexIVF.cpp.o", faiss),
    ):
        rules = [c for c in commands if c["output"].endswith("/" + suffix)]
        require(len(rules) == 1, f"Expected one compile rule for {suffix}")
        rule = rules[0]
        tokens = shlex.split(rule["command"])
        require(
            Path(rule["directory"]).resolve() == directory.resolve()
            and (directory / rule["file"]).resolve() == source.resolve()
            and any(
                (directory / t).resolve() == source.resolve()
                for t in tokens
                if t.endswith(source.name)
            )
            and "-fopenmp" in tokens
            and "-fno-openmp" not in tokens,
            f"Unexpected Unix source or OpenMP flags for {suffix}",
        )
        proof[key] = sha256_bytes(rule["command"].encode())
    tokens = shlex.split(link)
    archives = {
        (directory / t).resolve()
        for t in tokens
        if Path(t).name.startswith(("libfaiss", "libcolmap_retrieval"))
    }
    require(
        archives
        == {
            (directory / "_deps/faiss-build/faiss/libfaiss.a").resolve(),
            (
                directory / "src/colmap/retrieval/libcolmap_retrieval.a"
            ).resolve(),
        },
        "Unexpected Unix FAISS or retrieval library",
    )
    omp = "OpenMP_gomp_LIBRARY" if platform == "linux" else "OpenMP_omp_LIBRARY"
    libs = [
        t
        for t in tokens
        if re.search(r"(?:^|/)(?:lib(?:i?omp|gomp)[.])|^-l(?:i?omp|gomp)$", t)
    ]
    require(
        libs
        and all(Path(t).resolve() == Path(cache[omp]).resolve() for t in libs),
        "Unexpected OpenMP input",
    )
    if platform == "linux":
        blas = prefix / "lib/libopenblas.a"
        require(
            Path(cache[omp]).name == "libgomp.so"
            and blas.as_posix() in tokens
            and not any(
                "blas" in Path(t).name.lower() and t != blas.as_posix()
                for t in tokens
            ),
            "Expected the static Linux OpenBLAS link input",
        )
        proof["archiveSha256"] = sha256(blas)
    else:
        expected = (stage.parent / "omp/lib/libomp.dylib").resolve()
        require(
            Path(cache[omp]).resolve() == expected
            and expected.is_file()
            and "Accelerate" in link
            and "openblas" not in link.lower()
            and cache.get("CMAKE_OSX_DEPLOYMENT_TARGET") == "14.0",
            "Expected the local libomp and system Accelerate on macOS 14+",
        )
        proof["archiveSha256"] = sha256(expected)
    proof["linkSha256"] = sha256_bytes(link.encode())
    return proof


def workspace_symbols(symbols, *, archive):
    """Verify the LP64 OpenBLAS 0.3.33 pool, including on a vcpkg cache hit.

    memory.c has one static volatile memory[NUM_BUFFERS]. The 64-bit slot
    has an 8-byte lock and pointer, optional position, used flag and 40
    bytes of padding. With either layout sizeof(slot) is 64. NUM_THREADS=64
    and NUM_PARALLEL=1 must yield 128 slots, never the 50-slot minimum.
    """
    prefix = r"(?P<owner>.+:)" if archive else r"(?P<owner>)"
    records = list(
        re.finditer(
            "^"
            + prefix
            + r"[0-9a-fA-F]+[ \t]+([0-9a-fA-F]+)[ \t]+(T blas_memory_alloc|b memory)$",
            symbols,
            re.M,
        )
    )
    alloc = [r for r in records if r[3] == "T blas_memory_alloc"]
    require(len(alloc) == 1, "Missing or ambiguous OpenBLAS allocator")
    pool = [
        r
        for r in records
        if r[3] == "b memory"
        and r["owner"] == alloc[0]["owner"]
        and int(r[2], 16) == 64 * 128
    ]
    require(len(pool) == 1, "Expected 128 OpenBLAS workspace slots")
    return [alloc[0].group(), pool[0].group()]


def check_symbols(platform, symbols):
    lines = []
    if platform == "linux":
        for name in (
            "sgemm_",
            "openblas_get_config",
            "openblas_get_num_threads",
            "openblas_get_parallel",
        ):
            match = re.search(
                r"^[a-fA-F0-9]+(?:[ \t]+[a-fA-F0-9]+)?[ \t]+T[ \t]+"
                + name
                + r"$",
                symbols,
                re.M,
            )
            require(match, f"Missing static {name}")
            lines.append(match.group())
        return lines
    for name in ("_BLASSetThreading", "_BLASGetThreading", "_sgemm_"):
        entries = [
            line
            for line in symbols.splitlines()
            if re.search(r"\s" + name + r"\s", line)
        ]
        require(
            len(entries) == 1
            and "(undefined)" in entries[0]
            and "(from Accelerate)" in entries[0]
            and (name == "_sgemm_" or "weak external" in entries[0]),
            f"Expected Accelerate binding and weak macOS 15 API import for {name}",
        )
        lines.append(entries[0].strip())
    return lines


def audit_executable(build):
    exe = build.stage / "bin/colmap"
    args = (
        ["nm", "-S", "--defined-only"]
        if build.platform == "linux"
        else ["nm", "-m", "-u"]
    )
    symbols = subprocess.check_output([*args, exe], text=True)
    proof = build.state["vocabBuild"]
    if build.platform == "linux":
        library = build.root / "i" / build.triplet / "lib/libopenblas.a"
        require(
            sha256(library) == proof["archiveSha256"],
            "OpenBLAS changed since configuration",
        )
        objects = subprocess.check_output(
            ["nm", "-A", "-S", "--defined-only", library], text=True
        )
        proof["workspace"] = {
            "slots": 128,
            "archive": workspace_symbols(objects, archive=True),
            "executable": workspace_symbols(symbols, archive=False),
        }
    proof["symbols"] = check_symbols(build.platform, symbols)
    proof["executableSha256"] = sha256(exe)
    proof["symbolCheck"] = (
        "static-openblas"
        if build.platform == "linux"
        else "weak-threading-accelerate"
    )
    check_metadata(build.state, proof["executableSha256"])


def check_metadata(info, executable_sha):
    platform = info["platform"]
    proof = info.get("vocabBuild")
    expected = identity(platform)
    expected["symbolCheck"] = (
        "static-openblas"
        if platform == "linux"
        else "weak-threading-accelerate"
    )
    recipe = info.get("dependencyRecipe", {})
    require(
        isinstance(proof, dict)
        and all(proof.get(k) == v for k, v in expected.items())
        and proof.get("executableSha256") == executable_sha
        and all(
            re.fullmatch("[a-f0-9]{64}", str(proof.get(k, "")))
            for k in (
                "visualCompileSha256",
                "faissCompileSha256",
                "linkSha256",
                "executableSha256",
                "archiveSha256",
            )
        )
        and isinstance(info.get("sourcePatch"), dict)
        and recipe.get("vocabIndex") == info["sourcePatch"]["id"]
        and recipe.get("openblas")
        == (vocab_blas.recipe("linux") if platform == "linux" else None),
        "Invalid Unix vocabulary build evidence",
    )
    evidence = proof.get("symbols")
    require(
        isinstance(evidence, list)
        and all(isinstance(line, str) for line in evidence)
        and check_symbols(platform, "\n".join(evidence)) == evidence,
        "Missing Unix symbol evidence",
    )
    if platform == "linux":
        workspace = proof.get("workspace", {})
        require(workspace.get("slots") == 128, "Missing OpenBLAS pool capacity")
        for key in ("archive", "executable"):
            lines = workspace.get(key)
            require(
                isinstance(lines, list)
                and all(isinstance(line, str) for line in lines)
                and workspace_symbols(
                    "\n".join(lines), archive=key == "archive"
                )
                == lines,
                "Missing OpenBLAS allocator evidence",
            )


BUDGET_FIELDS = (
    "target",
    "hardware",
    "affinity",
    "quota",
    "omp_max",
    "available_mib",
    "normal",
)
TRIALS = ("1", "2", "-1", "reference")


def trial_environment(env, label, indexing):
    settings = {
        k: v
        for k, v in env.items()
        if not k.startswith(
            (
                "OMP_",
                "KMP_",
                "GOMP_",
                "VECLIB_",
                "COLMAP_VERIFY_VOCAB",
                "COLMAP_LOG_VOCAB",
            )
        )
    }
    settings["OMP_DYNAMIC"] = "FALSE"
    if not indexing or label != "-1":
        settings["OMP_NUM_THREADS"] = (
            "1" if not indexing or label in ("1", "runtime2") else "2"
        )
    if indexing and label != "runtime2":
        settings["COLMAP_LOG_VOCAB"] = "1"
        if label in ("reference", "boundary", "-1"):
            settings["COLMAP_VERIFY_VOCAB"] = "1"
    return settings


def check_budget(b):
    require(
        isinstance(b, dict)
        and set(b) == set(BUDGET_FIELDS)
        and all(type(v) is int and v >= 0 for v in b.values())
        and b["normal"] in (0, 1)
        and b["omp_max"] >= 1,
        "Invalid Unix worker budget",
    )
    cpus = min(b["hardware"], b["affinity"], b["quota"])
    available = (b["available_mib"] - 1024) // 256
    target = (
        max(1, min(12, b["omp_max"], cpus * 3 // 4, available))
        if b["normal"]
        else 1
    )
    require(b["target"] == target, "Unexpected Unix automatic worker target")


def check_config(config):
    require(
        isinstance(config, str)
        and config.startswith("OpenBLAS 0.3.33 ")
        and {"USE_LOCKING", "DYNAMIC_ARCH", "SINGLE_THREADED"}
        <= set(config.split())
        and not {"USE_OPENMP", "USE64BITINT"}.intersection(config.split()),
        "Expected workspace-locked single-threaded Linux OpenBLAS",
    )


def record_trial(label, text, native, platform):
    if label == "runtime2":
        require(
            "Vocab index workers=" not in text
            and "Vocab reference exact" not in text,
            "Modified runtime.2 control",
        )
        return
    samples = re.findall(
        r"Vocab index workers=(\d+) slices=(\d+) rows=(\d+) blas_threads=1 restored=1\s*$",
        text,
        re.M,
    )
    require(
        len(samples) == 6, "Missing real vocabulary worker/BLAS observations"
    )
    teams = [list(map(int, sample)) for sample in samples]
    if label != "boundary":
        native["workers"][label] = teams
    if platform == "linux":
        configs = re.findall(
            r"Vocab index BLAS parallel=0 threads=1 warmup=128 config=([^\r\n]+)",
            text,
        )
        require(len(configs) == 1, "Missing OpenBLAS runtime configuration")
        check_config(configs[0])
        native["openblasWarmup"] = 128
        require(
            native.setdefault("openblasConfig", configs[0]) == configs[0],
            "OpenBLAS changed between runs",
        )
    exact = re.findall(
        r"Vocab reference exact rows=(\d+) ndis=(\d+)\s*$", text, re.M
    )
    if label in ("reference", "boundary", "-1"):
        require(
            len(exact) == 6
            and [r for r, _ in exact] == [s[2] for s in samples],
            "Missing exact original-path comparison",
        )
        counts = [int(n) for _, n in exact]
        if label == "boundary":
            native["boundary"] = {"workers": teams, "ndis": counts}
        else:
            native["ndis" if label == "reference" else "autoNdis"] = counts
    else:
        require(not exact, "Unexpected verification mode")


def check_loaded(root, platform, mapped):
    prefix = "libgomp.so" if platform == "linux" else "libomp.dylib"
    runtimes = {
        Path(x).resolve()
        for x in mapped
        if Path(x).name.startswith(("libgomp.", "libomp.", "libiomp"))
    }
    require(
        len(runtimes) == 1
        and all(
            p.parent == (root / "lib").resolve() and p.name.startswith(prefix)
            for p in runtimes
        )
        and not any("libopenblas" in Path(x).name.lower() for x in mapped),
        "Unexpected Unix vocabulary OpenMP/BLAS mapping",
    )
    if platform == "macos":
        require(
            any(
                x.startswith("/System/Library/Frameworks/Accelerate.framework/")
                and x.endswith("/libBLAS.dylib")
                for x in mapped
            ),
            "Missing Apple Accelerate BLAS",
        )


def check_report(info, report):
    platform = info["platform"]
    native = report.get("vocabNative")
    env = report.get("environment", {})
    require(
        CHECK in report.get("checks", [])
        and isinstance(native, dict)
        and native.get("runtime2Sha256") == RUNTIME2[platform]
        and native.get("executableSha256")
        == info["vocabBuild"]["executableSha256"]
        and env.get("developmentSearchPathsRemoved") is True
        and env.get("cudaVisibleDevices") == "-1"
        and isinstance(env.get("testedSystem"), str)
        and env["testedSystem"].strip(),
        "Missing native vocabulary verification",
    )
    if platform == "linux":
        check_config(native.get("openblasConfig"))
        require(
            native.get("openblasWarmup") == 128,
            "Missing serial SGEMM initialization",
        )
    old = native.get("referenceLoadedFiles")
    current = report.get("loadedFiles")
    require(
        isinstance(old, list) and isinstance(current, list),
        "Missing candidate or reference library evidence",
    )
    runtime = "/lib/libgomp.so" if platform == "linux" else "/lib/libomp.dylib"
    old_omp = {s for s in old if runtime in s}
    new_omp = {s for s in current if runtime in s}
    require(
        old_omp and new_omp and old_omp.isdisjoint(new_omp),
        "Mixed candidate and reference OpenMP evidence",
    )
    if platform == "macos":
        require(
            all(
                any(
                    s.startswith(
                        "/System/Library/Frameworks/Accelerate.framework/"
                    )
                    and s.endswith("/libBLAS.dylib")
                    for s in files
                )
                for files in (old, current)
            ),
            "Missing Accelerate runtime evidence",
        )
    budget = report["vocabIndex"]["-1"]["autoBudget"]
    check_budget(budget)
    workers = native.get("workers")
    require(
        isinstance(workers, dict) and set(workers) == set(TRIALS),
        "Missing Unix trials",
    )
    boundary = native.get("boundary")
    require(isinstance(boundary, dict), "Missing mixed 19/20-row control")
    for ndis in (
        native.get("ndis"),
        native.get("autoNdis"),
        boundary.get("ndis"),
    ):
        require(
            isinstance(ndis, list)
            and len(ndis) == 6
            and all(type(n) is int and n > 0 for n in ndis),
            "Missing original-path ndis",
        )
    sizes = None
    for key in TRIALS:
        samples = workers[key]
        require(
            isinstance(samples, list)
            and len(samples) == 6
            and all(
                isinstance(s, list)
                and len(s) == 3
                and all(type(x) is int and x >= 1 for x in s)
                for s in samples
            ),
            "Missing per-frame worker evidence",
        )
        rows = [s[2] for s in samples]
        if sizes is None:
            sizes = rows
        expected = {"1": 1, "2": 2, "reference": 2, "-1": budget["target"]}[key]
        require(
            rows == sizes
            and max(rows) >= 2
            and all(
                team == min(expected, count)
                and slices
                == min(
                    (budget["hardware"] or 1) if key == "-1" else expected,
                    count,
                )
                and count <= 512
                for team, slices, count in samples
            ),
            "Unexpected actual vocabulary workers or IVF slices",
        )
    require(
        max(sizes) >= 39
        and boundary.get("workers")
        == [[min(2, n), min(2, n), min(n, 39)] for n in sizes],
        "Invalid mixed 19/20-row control",
    )


def check_roundtrip(info, report):
    stage = info["cpuValidation"]
    check_report(info, stage)
    check_report(info, report)
    require(
        stage["vocabIndex"]["1"] == report["vocabIndex"]["1"]
        and all(
            stage["vocabNative"][k] == report["vocabNative"][k]
            for k in ("ndis", "autoNdis", "boundary")
        ),
        "Vocabulary stage/archive drift",
    )
