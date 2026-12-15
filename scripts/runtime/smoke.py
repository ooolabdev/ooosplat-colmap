# SPDX-License-Identifier: BSD-3-Clause
"""CPU acceptance on the installed and re-extracted runtime, never the build binary."""

import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import hip
import vocab_blas
import vocab_smoke
import vocab_unix
from common import (
    ADAPTER,
    LOCK,
    PROFILE,
    check_vocabulary,
    checked_msvc_license,
    read_json,
    require,
    run,
    sha256,
    verify_checksums,
    write_json,
)
from focal_smoke import CHECK as FOCAL_CHECK
from focal_smoke import check_report as check_focal_report
from focal_smoke import verify_focal
from oiio_patch import check_provenance as check_oiio_provenance

UNICODE_WORK_DIR = "中文 路径 CPU 验收"


def create_model(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    points = [
        (x * 0.3, y * 0.3, 4 + ((x + y) % 3) * 0.3)
        for y in range(-2, 3)
        for x in range(-3, 4)
    ]
    (directory / "cameras.txt").write_text(
        "1 PINHOLE 640 480 600 600 320 240\n"
    )
    images = []
    for image, center in enumerate((-0.3, 0, 0.3), 1):
        observations = []
        for point, (x, y, z) in enumerate(points, 1):
            observations += [
                str(600 * (x - center) / z + 320),
                str(600 * y / z + 240),
                str(point),
            ]
        images += [
            f"{image} 1 0 0 0 {-center} 0 0 1 view{image}.png",
            " ".join(observations),
        ]
    (directory / "images.txt").write_text("\n".join(images) + "\n")
    tracks = []
    for point, (x, y, z) in enumerate(points, 1):
        tracks.append(
            f"{point} {x + 0.015} {y - 0.01} {z + 0.02} 128 128 128 1.0 "
            + " ".join(f"{image} {point - 1}" for image in range(1, 4))
        )
    (directory / "points3D.txt").write_text("\n".join(tracks) + "\n")


def images(directory):
    from PIL import Image, ImageFilter

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(421)
    patches = []
    for y in range(6):
        for x in range(8):
            texture = Image.frombytes(
                "L", (48, 48), bytes(rng.randrange(256) for _ in range(48 * 48))
            )
            texture = texture.filter(ImageFilter.GaussianBlur(0.6)).convert(
                "RGB"
            )
            patches.append(
                (45 + x * 75, 40 + y * 75, 3 + rng.random() * 3, texture)
            )
    for index, center in enumerate((-0.18, -0.06, 0.06, 0.18)):
        image = Image.new("RGB", (640, 480), (40, 40, 40))
        for x, y, z, texture in patches:
            image.paste(texture, (round(x - 600 * center / z - 24), y - 24))
        image.save(directory / f"view{index}.png")
    reference = Image.open(directory / "view0.png").convert("RGB")
    reference.save(directory / "jpeg.jpg", quality=95)
    alpha = Image.new("L", reference.size, 255)
    alpha.paste(0, (0, 0, 320, 480))
    rgba = reference.convert("RGBA")
    rgba.putalpha(alpha)
    rgba.save(directory / "rgba.png")
    # COLMAP drops the image alpha channel; the separate mask explicitly carries
    # its semantics. No image decoder success is mistaken for mask application.
    mask = directory.parent / "masks"
    mask.mkdir(exist_ok=True)
    rgba.getchannel("A").save(mask / "rgba.png.png")
    return mask


def sanitized_env(platform):
    env = os.environ.copy()
    for key in list(env):
        normalized = key.upper()
        if normalized.startswith(
            (
                "CUDA",
                "HIP",
                "ROCM",
                "ROCR",
                "HSA_",
                "VCPKG",
                "CCACHE",
                "DYLD_",
                "LD_",
                "QT_",
            )
        ) or normalized in (
            "CMAKE_PREFIX_PATH",
            "OPENIMAGEIO_PLUGIN_PATH",
            "OIIO_LIBRARY_PATH",
            "INCLUDE",
            "LIB",
            "LIBPATH",
            "LLVM_PATH",
            "GPU_DEVICE_ORDINAL",
            "AMDGPU_ASIC_ID_TABLE_PATHS",
        ):
            env.pop(key, None)
    if platform == "windows":
        system_root_keys = [key for key in env if key.upper() == "SYSTEMROOT"]
        system_root = env[system_root_keys[0]] if system_root_keys else None
        require(system_root, "Windows SystemRoot is unavailable")
        for key in system_root_keys:
            env.pop(key)
        env["SystemRoot"] = system_root
        env["PATH"] = (
            str(Path(system_root) / "System32") + os.pathsep + system_root
        )
    else:
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    if PROFILE.experimental:
        env.update(
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            GPU_DEVICE_ORDINAL="",
        )
    env["LC_ALL"] = "C.UTF-8" if platform == "linux" else "en_US.UTF-8"
    env["OMP_NUM_THREADS"] = "1"
    return env


def check_msvc_component(root, components):
    entry = LOCK["msvcRuntimeLicense"]
    records = [c for c in components if c["name"] == "MSVC"]
    name = "licenses/MSVC/0-" + entry["url"].rsplit("/", 1)[-1]
    require(
        len(records) == 1
        and records[0].get("licenseFiles") == [name]
        and isinstance(records[0].get("source"), dict)
        and records[0]["source"].get("document") == entry["url"]
        and records[0]["source"].get("sha256") == entry["sha256"],
        "Missing or inconsistent MSVC runtime license record",
    )
    checked_msvc_license(root / name)


def inspect_package(root, platform):
    from bundle import DRIVERS, LINUX_SYSTEM, pe_imports, runtime_type

    root = Path(root).resolve()
    info = read_json(root / "BUILD-INFO.json")
    require(
        info["schemaVersion"] == 1
        and info["sourceCommit"] == LOCK["upstreamCommit"],
        "Wrong source identity",
    )
    require(
        info["colmapVersion"] == LOCK["colmapVersion"]
        and info["platform"] == platform,
        "Wrong version/platform",
    )
    require(
        info["runtimeRevision"] == LOCK["runtimeRevision"],
        "Wrong runtime revision",
    )
    if PROFILE.has_identity(info) or "sourcePatch" in LOCK:
        PROFILE.check_identity(info)
    if PROFILE.experimental:
        PROFILE.check_identity(info)
        hip.check_metadata(info, platform)
        hip.check_device_data(root, LOCK, platform, packaged=True)
        hip.check_support_data(root, LOCK, platform, packaged=True)
    check_oiio_provenance(info, platform)
    require(
        info.get("offlineVocabulary") == LOCK["offlineVocabulary"],
        "Wrong offline vocabulary identity",
    )
    require(
        info["features"].get("offlineLoopDetection") is True
        and info["features"].get("vocabTreeMatching") is True,
        "Missing offline loop capability",
    )
    check_vocabulary(root / LOCK["offlineVocabulary"]["path"])
    for feature in LOCK["disabledFeatures"]:
        require(
            info["features"].get(feature) is False,
            f"Wrong feature metadata: {feature}",
        )
    require(
        info["features"]["CASPAR_ENABLED"]
        is (PROFILE.backend(platform) == "cuda"),
        "Wrong Caspar capability",
    )
    require(
        info["features"]["CASPAR_USE_DOUBLE"] is False, "Wrong Caspar precision"
    )
    require(
        info["gpuArchitectures"]
        == (LOCK["architectures"] if platform != "macos" else []),
        "Wrong GPU architectures",
    )
    components = read_json(root / "BUNDLED-COMPONENTS.json")
    if platform == "windows":
        check_msvc_component(root, components["components"])
    if "sourcePatch" in LOCK:
        colmap = [c for c in components["components"] if c["name"] == "COLMAP"]
        require(
            len(colmap) == 1
            and colmap[0].get("source") == LOCK["upstreamCommit"]
            and "sourcePatch" in colmap[0]
            and colmap[0]["sourcePatch"] == info["sourcePatch"],
            "Wrong COLMAP component provenance",
        )
        if patch := PROFILE.source_patch(platform):
            exe = root / (
                "bin/colmap.exe" if platform == "windows" else "bin/colmap"
            )
            with exe.open("rb") as stream:
                vocab_smoke.check_executable(stream, patch)
            if platform != "windows":
                vocab_unix.check_metadata(info, sha256(exe))
        if platform == "windows" and patch:
            blas = [
                c for c in components["components"] if c["name"] == "openblas"
            ]
            require(
                len(blas) == 1
                and blas[0].get("version") == vocab_blas.recipe()["version"]
                and blas[0].get("source") == LOCK["vcpkgCommit"]
                and "bin/openblas.dll" in blas[0].get("runtimeFiles", []),
                "Wrong OpenBLAS component provenance",
            )
            vocab_blas.check_metadata(info, sha256(root / "bin/openblas.dll"))
    oiio = [c for c in components["components"] if c["name"] == "openimageio"]
    require(len(oiio) == 1, "Missing OpenImageIO component provenance")
    check_oiio_provenance(oiio[0], platform)
    covered = set()
    license_texts = set()
    for component in components["components"]:
        require(
            component["licenseFiles"], f"No license for {component['name']}"
        )
        for name in component["licenseFiles"]:
            require(
                Path(name).parts and Path(name).parts[0] == "licenses",
                f"License text is outside licenses/: {name}",
            )
            path = root / name
            require(
                path.is_relative_to(root)
                and path.is_file()
                and path.stat().st_size > 0,
                f"Missing license text: {name}",
            )
            license_texts.add(name)
        for name in component["runtimeFiles"]:
            require((root / name).is_file(), f"Missing component file: {name}")
            covered.add(name)
    require(
        LOCK["offlineVocabulary"]["path"] in covered,
        "Offline vocabulary has no license/component provenance",
    )
    if PROFILE.experimental:
        require(
            all(
                hip.device_archive_path(entry) in covered
                for entry in hip.device_entries(LOCK, platform)
            ),
            "ROCm device data lacks license provenance",
        )
        require(
            all(
                entry["archivePath"] in covered
                for entry in LOCK["hip"]["runtimeSupportFiles"][platform]
            ),
            "ROCm runtime support files lack license provenance",
        )
        if platform == "windows":
            require(
                components.get("systemDependencies", {}).get(
                    hip.WINDOWS_DRIVER_RUNTIME
                )
                == hip.WINDOWS_DRIVER_REQUIREMENT,
                "HIP driver runtime must be declared external",
            )
        else:
            require(
                "lib/libgomp.so.1" in covered
                and (root / "lib/libgomp.so.1").is_file(),
                "Missing packaged GNU OpenMP runtime",
            )
    env = sanitized_env(platform)
    runtime_files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        require(not DRIVERS.match(path.name), "NVIDIA driver was bundled")
        require(
            not hip.external_driver(path.name, platform),
            "AMD driver runtime was bundled",
        )
        development_suffix = path.suffix.lower() in (
            ".a",
            ".lib",
            ".h",
            ".hpp",
            ".pdb",
            ".obj",
            ".o",
        )
        require(
            not development_suffix or relative in license_texts,
            f"Development file was bundled: {relative}",
        )
        require(
            path.name.lower()
            not in (
                "ffmpeg",
                "ffmpeg.exe",
                "ffprobe",
                "ffprobe.exe",
                "brush_app",
                "brush_app.exe",
            ),
            "Unrelated executable was bundled",
        )
        kind = runtime_type(path)
        if not kind:
            continue
        require(
            relative in covered,
            f"Runtime has no license provenance: {path}",
        )
        runtime_files.append(path)
        if platform == "linux":
            require(kind == "elf", "Wrong runtime architecture/type")
            text = run(["ldd", path], env=env)
            require(
                "not found" not in text,
                f"Missing relocated runtime dependency: {path}",
            )
            for name, origin in re.findall(
                r"^\s*(\S+) => (.*?) \(", text, re.M
            ):
                require(
                    LINUX_SYSTEM.match(name)
                    or DRIVERS.match(name)
                    or Path(origin).resolve().is_relative_to(root),
                    f"Runtime loaded an unbundled development library: {origin}",
                )
        elif platform == "windows":
            for name in pe_imports(path):
                require(
                    DRIVERS.match(name)
                    or (
                        PROFILE.experimental
                        and hip.external_driver(name, platform)
                    )
                    or (root / "bin" / name).is_file()
                    or name.lower().startswith(("api-ms-win-", "ext-ms-win-"))
                    or (Path(env["SystemRoot"]) / "System32" / name).is_file(),
                    f"Missing DLL: {name}",
                )
        else:
            require(kind == "macho", "Wrong runtime architecture/type")
            run(["codesign", "--verify", "--strict", path], env=env)
            text = run(["otool", "-L", path], env=env)
            for line in text.splitlines()[1:]:
                name = line.strip().split(" (", 1)[0]
                require(
                    name.startswith(("/usr/lib/", "/System/Library/"))
                    or (
                        name.startswith("@rpath/")
                        and (root / "lib" / name[7:]).is_file()
                    ),
                    f"Unrelocated Mach-O dependency: {name}",
                )
    require(runtime_files, "Empty runtime")
    if (root / "SHA256SUMS").exists():
        verify_checksums(root)
    return info


def execute(executable, args, root, env, log, platform):
    import psutil

    stream = log.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [str(executable), *map(str, args)],
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
    )
    mapped = set()
    return_code = None
    try:
        while process.poll() is None:
            if (
                platform != "macos"
            ):  # psutil memory_maps is unavailable on Darwin.
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    mapped.update(
                        x.path
                        for x in psutil.Process(process.pid).memory_maps()
                        if x.path
                    )
            time.sleep(0.05)
        return_code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        stream.close()
    output = log.read_text(encoding="utf-8", errors="replace")
    if return_code != 0:
        diagnostic = Path(root).parent / "logs" / "acceptance-failure"
        diagnostic.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, diagnostic / log.name)
    require(
        return_code == 0,
        f"CPU acceptance failed ({return_code}): {' '.join(map(str, args))}; "
        f"see {log}\nLast command output:\n{output[-8000:]}",
    )
    for name in mapped:
        normalized = name.replace("\\", "/").casefold()
        require(
            not any(
                p in normalized
                for p in (
                    "/cellar/",
                    "/vcpkg/",
                    "/cuda/",
                    "/i/x64-",
                    "/hip/",
                    "/hip.colmap-hidden/",
                )
            ),
            f"CPU process loaded a development library: {name}",
        )
    return output, sorted(mapped)


def keypoints(database, image):
    return ADAPTER.read_keypoints(database, image)


def check_mask(original, masked):
    require(
        masked
        and len(masked) < len(original)
        and all(x >= 320 for x, _ in masked),
        "Alpha-derived mask did not filter keypoints",
    )


def check_loop_matches(database):
    ordered, pairs = ADAPTER.read_verified_pairs(database)
    rank = {image: index for index, image in enumerate(ordered)}
    require(
        all(a in rank and b in rank for a, b in pairs),
        "Verified pair references an unknown image",
    )
    loops = [(a, b) for a, b in pairs if abs(rank[a] - rank[b]) >= 2]
    require(
        loops,
        "Offline vocabulary loop detection produced no verified non-adjacent image pair",
    )
    return len(loops)


def local_verify(root, work, platform, external_runtime=None, reference=None):
    root = Path(root).resolve()
    work = Path(work).resolve() / UNICODE_WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    info = inspect_package(root, platform)
    env = sanitized_env(platform)
    if external_runtime is not None:
        require(
            PROFILE.experimental and platform == "windows",
            "Unexpected external test runtime",
        )
        external_runtime = Path(external_runtime).resolve()
        require(
            sha256(external_runtime / hip.WINDOWS_DRIVER_RUNTIME)
            == info["hipExternalTestRuntime"]["sha256"],
            "Wrong isolated AMD runtime test fixture",
        )
        env["PATH"] += os.pathsep + str(external_runtime)
    if platform == "macos":
        env["DYLD_PRINT_LIBRARIES"] = "1"
    exe = root / "bin" / ("colmap.exe" if platform == "windows" else "colmap")
    calls = []
    loaded = set()
    retriever_modules = set()
    reference_modules = set()

    def invoke(package, environment, command, *args):
        log = f"{len(calls):02}-{command}.log"
        if package != root:
            log = (
                "runtime2-index.log"
                if "--output_index_path" in args
                else "runtime2-query.log"
            )
        text, mapped = execute(
            exe if package == root else package / "bin/colmap",
            [command, *args],
            package,
            environment,
            work / log,
            platform,
        )
        if platform == "macos":
            require(
                "/opt/homebrew/" not in text,
                "Runtime loaded a Homebrew library",
            )
            mapped = re.findall(r"dyld\[\d+\]:.*? (/.*)$", text, re.M)
        if package != root:
            reference_modules.update(mapped)
            return text
        if command == "vocab_tree_retriever":
            retriever_modules.update(mapped)
        loaded.update(mapped)
        calls.append(command)
        return text

    def cli(command, *args):
        return invoke(root, env, command, *args)

    text = cli("-h")
    ADAPTER.check_executable_help(text, LOCK, platform)
    help_ba = cli("bundle_adjuster", "-h")
    ADAPTER.check_bundle_help(help_ba, platform)
    focal_report = verify_focal(cli, work / "焦距 xmp focal")
    images_dir = work / "图像 images"
    masks = images(images_dir)
    database = work / "features 数据库.db"
    common = ADAPTER.cpu_extraction_options("PINHOLE", "600,600,320,240")
    cli(
        "feature_extractor",
        "--database_path",
        database,
        "--image_path",
        images_dir,
        *common,
    )
    for name in ("jpeg.jpg", "rgba.png", "view0.png"):
        keypoints(database, name)
    rgba = keypoints(database, "rgba.png")
    reference = keypoints(database, "view0.png")
    require(
        rgba == reference,
        "RGBA decoding changed RGB values / implicitly applied alpha",
    )
    only = work / "rgba-only"
    only.mkdir(exist_ok=True)
    shutil.copy2(images_dir / "rgba.png", only / "rgba.png")
    masked_db = work / "masked.db"
    cli(
        "feature_extractor",
        "--database_path",
        masked_db,
        "--image_path",
        only,
        *ADAPTER.mask_options(masks),
        *common,
    )
    masked = keypoints(masked_db, "rgba.png")
    check_mask(rgba, masked)
    # Start from unmatched features. Adjacent-only matching cannot satisfy this
    # check; at least one non-adjacent verified pair must come from retrieval.
    loop_database = work / "offline loops.db"
    shutil.copy2(database, loop_database)
    source_patch = PROFILE.source_patch(platform)
    vocabulary = root / LOCK["offlineVocabulary"]["path"]
    loop_text = cli(
        "sequential_matcher",
        "--database_path",
        loop_database,
        *ADAPTER.offline_loop_options(
            vocabulary, num_threads=2 if source_patch else 1
        ),
    )
    ADAPTER.check_loop_retrieval(loop_text)
    loop_pairs = check_loop_matches(loop_database)
    cli(
        "exhaustive_matcher",
        "--database_path",
        database,
        *ADAPTER.cpu_matching_options(),
    )
    require(
        ADAPTER.verified_geometry_count(database) > 0,
        "CPU matching produced no verified geometries",
    )
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    cli(
        "mapper",
        "--database_path",
        database,
        "--image_path",
        images_dir,
        "--output_path",
        sparse,
        # The authored fixture uses a deliberately small baseline so every
        # projected patch remains visible.  Exercise real initialization while
        # using a threshold appropriate for that known synthetic geometry.
        *ADAPTER.cpu_mapper_options(
            min_num_matches=10, init_min_num_inliers=15, init_min_tri_angle=1
        ),
    )
    models = [p for p in sparse.iterdir() if p.is_dir()]
    require(models, "CPU sparse reconstruction produced no model")
    cli("model_analyzer", "--path", models[0])
    adjusted = work / "ceres-ba"
    adjusted.mkdir(exist_ok=True)
    cli(
        "bundle_adjuster",
        "--input_path",
        root / "lib/validation/model",
        "--output_path",
        adjusted,
        *ADAPTER.cpu_bundle_options(),
    )
    text = cli("model_analyzer", "--path", adjusted)
    require(
        "Points" in text or "points" in text,
        "Ceres BA output is not a valid model",
    )
    require(loaded, "No actual runtime library mappings were observed")
    if external_runtime is not None:
        driver_paths = [
            Path(p).resolve()
            for p in loaded
            if hip.external_driver(Path(p).name, platform)
        ]
        require(
            driver_paths
            and all(
                p == external_runtime / hip.WINDOWS_DRIVER_RUNTIME
                for p in driver_paths
            ),
            "CPU acceptance did not load the locked external HIP runtime fixture",
        )
    report = {
        "passed": True,
        "checks": [
            "source-identity",
            "runtime-closure",
            "licenses",
            "jpeg",
            "rgba-png",
            "alpha-mask",
            "unicode-space-path",
            "cpu-sift",
            "cpu-matching",
            "cpu-sparse-reconstruction",
            "ceres-cpu-ba",
            "offline-vocabulary",
            "cpu-loop-detection",
            FOCAL_CHECK,
        ],
        "environment": {
            "developmentSearchPathsRemoved": True,
            "cudaVisibleDevices": "-1",
            "testedSystem": __import__("platform").platform(),
        },
        "loadedFiles": sorted(loaded),
        "commands": calls,
        "gpuValidation": info["gpuValidation"],
        "xmpFocalLength": focal_report,
        "offlineVocabulary": {
            "sha256": LOCK["offlineVocabulary"]["sha256"],
            "path": LOCK["offlineVocabulary"]["path"],
            "verifiedLoopPairs": loop_pairs,
        },
    }
    if source_patch and platform != "windows":
        require(reference, "Missing runtime.2 comparison package")
        reference = Path(reference).resolve()
        require(reference != root, "Reference must be an independent package")
        vocab_unix.check_reference(reference, platform)
        native = {
            "workers": {},
            "runtime2Sha256": vocab_unix.RUNTIME2[platform],
            "executableSha256": sha256(exe),
        }

        def trial(label):
            def run_trial(command, *args):
                indexing = "--output_index_path" in args
                settings = vocab_unix.trial_environment(env, label, indexing)
                package = reference if label == "runtime2" else root
                output = invoke(package, settings, command, *args)
                if indexing:
                    vocab_unix.record_trial(label, output, native, platform)
                else:
                    require(
                        "Vocab index workers=" not in output,
                        "Query used Add scheduler",
                    )
                return output

            return run_trial

        report["vocabIndex"] = vocab_smoke.verify_indexes(
            cli, work, database, vocabulary, native=trial
        )
        vocab_unix.check_loaded(reference, platform, reference_modules)
        native["referenceLoadedFiles"] = sorted(reference_modules)
        report["checks"].extend([vocab_smoke.CHECK, vocab_unix.CHECK])
        report["vocabNative"] = native
        report["loadedFiles"] = sorted(loaded)
        vocab_unix.check_loaded(root, platform, retriever_modules)
        vocab_unix.check_report(info, report)
    elif source_patch:
        report["vocabIndex"] = vocab_smoke.verify_indexes(
            cli, work, database, vocabulary
        )
        report["checks"].append(vocab_smoke.CHECK)
        vocab_blas.check_loaded(root, retriever_modules)
        report["loadedFiles"] = sorted(loaded)
        report["vocabOpenBLAS"] = vocab_blas.probe(root / "bin/openblas.dll")
        report["checks"].append(vocab_blas.CHECK)
        vocab_blas.check_report(info, report)
    if PROFILE.experimental:
        report["environment"]["hipVisibleDevices"] = ""
        if external_runtime is not None:
            report["environment"]["hipExternalTestRuntime"] = info[
                "hipExternalTestRuntime"
            ]
    write_json(work / "acceptance.json", report)
    return report


@contextmanager
def isolate(build):
    candidates = [
        build.root / name for name in ("i", "cuda", "omp", "install", "hip")
    ]
    renamed = []
    try:
        for source in candidates:
            if not source.exists():
                continue
            require(
                source.resolve().is_relative_to(build.root),
                "Unsafe isolation target",
            )
            target = source.with_name(source.name + ".colmap-hidden")
            require(
                not target.exists(),
                f"Isolation destination already exists: {target}",
            )
            source.rename(target)
            renamed.append((source, target))
        yield
    finally:
        for source, target in reversed(renamed):
            require(
                not source.exists(),
                f"Cannot restore development directory: {source}",
            )
            target.rename(source)


def macos_sandbox_profile(build):
    require(
        os.environ.get("GITHUB_ACTIONS") == "true",
        "Homebrew isolation is restricted to GitHub Actions",
    )
    prefix = Path(build.state["brewPrefix"])
    require(
        prefix.as_posix() == "/opt/homebrew",
        "Unexpected Homebrew prefix",
    )
    require(shutil.which("sandbox-exec"), "sandbox-exec is unavailable")
    return (
        "(version 1)\n(allow default)\n"
        '(deny file-read* (subpath "/opt/homebrew"))\n'
    )


def read_acceptance_report(work):
    reports = list(Path(work).rglob("acceptance.json"))
    require(
        len(reports) == 1,
        "Acceptance must produce exactly one report: "
        + ", ".join(map(str, reports)),
    )
    return read_json(reports[0])


def prepare_linux_validation_image(build):
    image = "colmap-runtime-validation:22.04"
    mirrors = [
        ("archive.ubuntu.com", "security.ubuntu.com"),
        ("azure.archive.ubuntu.com", "azure.archive.ubuntu.com"),
    ]
    # The GitHub Ubuntu runner itself successfully uses the Azure Ubuntu
    # mirror, including jammy-security. Keep the public mirror as fallback.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        mirrors.reverse()
    for index, (archive, security) in enumerate(mirrors):
        try:
            build.execute(
                [
                    "docker",
                    "build",
                    "-t",
                    image,
                    "--build-arg",
                    "UBUNTU_ARCHIVE_MIRROR=" + archive,
                    "--build-arg",
                    "UBUNTU_SECURITY_MIRROR=" + security,
                    "-f",
                    Path(__file__).parent / "validation.Dockerfile",
                    Path(__file__).parent,
                ],
                "validation-environment",
            )
            return image
        except RuntimeError:
            if index == len(mirrors) - 1:
                raise
            print(
                f"Ubuntu validation image preparation failed using {archive}; trying the other Ubuntu mirror",
                flush=True,
            )


def verify(build, root):
    require(
        build.state.get("collected"), "Collect dependencies before verification"
    )
    PROFILE.check_identity(build.state)
    PROFILE.check_identity(read_json(Path(root) / "BUILD-INFO.json"))
    index = "archive" if Path(root).name == "extracted" else "stage"
    work = build.root / ("verify-" + index)
    require(not work.exists(), "Verification requires a fresh work directory")
    work.mkdir()
    reference = None
    if build.platform != "windows" and PROFILE.source_patch(build.platform):
        reference = vocab_unix.prepare_reference(build, index)
    if build.platform == "linux":
        image = prepare_linux_validation_image(build)
        build.execute(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--security-opt=no-new-privileges",
                "-e",
                "COLMAP_RUNTIME_PROFILE=" + PROFILE.id,
                "-v",
                str(Path(__file__).parent.resolve()) + ":/verify:ro",
                "-v",
                str(Path(root).resolve()) + ":/package:ro",
                "-v",
                str(work) + ":/work",
                *(
                    ["-v", str(reference) + ":/runtime2:ro"]
                    if reference
                    else []
                ),
                image,
                "python3",
                "/verify/smoke.py",
                "--package",
                "/package",
                "--work",
                "/work",
                "--platform",
                "linux",
                *(["--reference", "/runtime2"] if reference else []),
            ],
            "acceptance-" + index,
        )
        report = read_acceptance_report(work)
    else:
        with isolate(build):
            if build.platform == "macos":
                build.execute(
                    [
                        "sandbox-exec",
                        "-p",
                        macos_sandbox_profile(build),
                        sys.executable,
                        Path(__file__).resolve(),
                        "--package",
                        Path(root).resolve(),
                        "--work",
                        work,
                        "--platform",
                        "macos",
                        *(["--reference", reference] if reference else []),
                    ],
                    "acceptance-" + index,
                )
                report = read_acceptance_report(work)
            else:
                report = local_verify(
                    root,
                    work,
                    build.platform,
                    build.root / "hip-driver-test"
                    if PROFILE.experimental
                    else None,
                )
    shutil.copytree(
        work, build.logs / ("acceptance-" + index), dirs_exist_ok=True
    )
    require(report.get("passed") is True, "CPU runtime acceptance did not pass")
    check_focal_report(report.get("xmpFocalLength", {}))
    vocab_smoke.check_report(report, PROFILE.source_patch(build.platform))
    if reference:
        vocab_unix.check_report(
            read_json(Path(root) / "BUILD-INFO.json"), report
        )
    if index == "stage":
        info = read_json(Path(root) / "BUILD-INFO.json")
        info["cpuValidation"] = report
        write_json(Path(root) / "BUILD-INFO.json", info)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--reference")
    parser.add_argument(
        "--platform", choices=("windows", "linux", "macos"), required=True
    )
    args = parser.parse_args()
    local_verify(
        args.package, args.work, args.platform, reference=args.reference
    )
