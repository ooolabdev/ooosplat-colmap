# SPDX-License-Identifier: BSD-3-Clause
"""Install and verify the locked AMD SDK; retain its runtime device data."""

import email.parser
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from common import (
    HERE,
    LOCK,
    canonical_path,
    check_paths,
    download,
    extract,
    parse_cache,
    read_json,
    require,
    run,
    safe_member,
    sha256,
    write_json,
)

WINDOWS_DRIVER_RUNTIME = "amdhip64_7.dll"
WINDOWS_DRIVER_REQUIREMENT = (
    "AMD driver-provided HIP runtime required (including CPU CLI startup)"
)
WINDOWS_RUNTIME_FILES = (
    "hiprand.dll",
    "rocrand.dll",
    "rocm_kpack.dll",
    "amd_comgr.dll",
    "hiprtc0716.dll",
    "hiprtc-builtins0716.dll",
)
LINUX_RUNTIME_FILES = (
    "libamdhip64.so.7",
    "libhiprand.so.1",
    "librocrand.so.1",
    # HIP's runtime-loaded compiler and profiling interfaces.
    "libhiprtc.so.7",
    "libhiprtc-builtins.so.7",
    "libhsa-amd-aqlprofile64.so.1",
)

# FAISS 1.15.1: the Windows Clang/MSVC ABI mangles top-level pointer const
# differently in these template declarations and their existing definitions.
# Pin both exact headers so a dependency update requires an explicit review.
FAISS_ABI = {
    "header": "faiss/impl/approx_topk/rq_beam_search_tab.h",
    "originalSha256": "77b2ee87fa8d4fae858ec830a92ce0fafcc6af212801dac65063fa6335349cdd",
    "overlaySha256": "03c9293584b1708a175257ed23d9d6317a6a99112c9909c8d4a72c055b72428a",
    "declarationQualifiers": 14,
    "translationUnits": [
        "faiss/impl/residual_quantizer_encode_steps.cpp",
        "faiss/impl/approx_topk/avx2.cpp",
    ],
}


def site(root):
    return Path(root) / "hip"


def prefix(root):
    return site(root) / "_rocm_sdk_devel"


def compiler(root, platform):
    return (
        prefix(root)
        / "lib/llvm/bin"
        / ("clang++.exe" if platform == "windows" else "clang++")
    )


def c_compiler(root, platform):
    return compiler(root, platform).with_name(
        "clang.exe" if platform == "windows" else "clang"
    )


def external_driver(name, platform):
    return platform == "windows" and name.casefold() == WINDOWS_DRIVER_RUNTIME


def library_path(root):
    sdk = prefix(root)
    return os.pathsep.join(
        map(
            str,
            (sdk / "lib", sdk / "lib/llvm/lib", sdk / "lib/rocm_sysdeps/lib"),
        )
    )


def linux_gomp_library():
    """GCC-built COLMAP must use its actual GNU OpenMP runtime, not the
    AMD SDK's libgomp.so.1 alias to LLVM libomp.
    """
    selected = subprocess.check_output(
        ["/usr/bin/g++-12", "-print-file-name=libgomp.so"], text=True
    ).strip()
    path = Path(selected)
    require(
        path.is_absolute() and path.is_file(),
        "Cannot locate GCC 12 GNU OpenMP runtime",
    )
    resolved = path.resolve()
    require(
        resolved.is_relative_to(Path("/usr/lib"))
        and resolved.name.startswith("libgomp.so.1"),
        "Wrong GNU OpenMP runtime identity",
    )
    return path, resolved


def linux_library_path(root):
    # Prioritize only the actual GNU OpenMP alias. Do not prepend all host
    # libraries, which could shadow the locked AMD SDK components.
    _, actual = linux_gomp_library()
    directory = Path(root) / "gcc-runtime"
    directory.mkdir(exist_ok=True)
    alias = directory / "libgomp.so.1"
    if not alias.exists():
        alias.symlink_to(actual)
    require(
        alias.is_symlink() and alias.resolve() == actual,
        "Mixed Linux GNU OpenMP runtime",
    )
    return str(directory) + os.pathsep + library_path(root)


def check_linux_openmp_link(command, gcc_library):
    libraries = set(
        re.findall(
            r'(?:^|\s)["\']?([^\s"\']*/lib(?:gomp|omp)\.so(?:\.[0-9]+)*)(?=["\']?(?:\s|$))',
            command,
        )
    )
    require(
        libraries == {gcc_library},
        "Actual Linux link did not use only the selected GCC GNU OpenMP runtime",
    )


def apply_environment(build):
    sdk = prefix(build.root)
    for key in list(build.env):
        if key.upper().startswith(
            ("CUDA", "HIP", "ROCM", "ROCR", "HSA_", "LLVM_PATH")
        ):
            build.env.pop(key)
    build.env.update(
        ROCM_PATH=str(sdk),
        HIP_PATH=str(sdk),
        HIP_PLATFORM="amd",
        HIPCXX=str(compiler(build.root, build.platform)),
        HIP_DEVICE_LIB_PATH=str(sdk / "lib/llvm/amdgcn/bitcode"),
        LLVM_PATH=str(sdk / "lib/llvm"),
    )
    build.env["PATH"] = os.pathsep.join(
        (str(sdk / "bin"), str(sdk / "lib/llvm/bin"), build.env["PATH"])
    )
    if build.platform == "linux":
        build.env["LD_LIBRARY_PATH"] = linux_library_path(build.root)


def checked_download(entry, directory):
    path = download(entry, directory)
    require(path.stat().st_size == entry["bytes"], "Wrong ROCm archive size")
    return path


def wheel_identity(container, component, release):
    metadata = [
        n for n in container.namelist() if n.endswith(".dist-info/METADATA")
    ]
    require(len(metadata) == 1, "Unexpected ROCm wheel metadata")
    message = email.parser.BytesParser().parsebytes(container.read(metadata[0]))
    require(
        message["Name"].lower().replace("_", "-") == "rocm-sdk-" + component
        and message["Version"] == release,
        "Wrong ROCm wheel component/version",
    )


def unpack_wheel(archive, destination, component, release, device_files=None):
    """The device wheels also contain unrelated ML libraries. Keep their
    locked rocRAND kernel archives, in the vendor's original relative layout.
    """
    with zipfile.ZipFile(archive) as container:
        wheel_identity(container, component, release)
        if device_files is not None:
            for entry in device_files:
                relative = safe_member(entry["path"])
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                require(
                    not target.exists(),
                    f"Duplicate ROCm device file: {relative}",
                )
                with (
                    container.open(entry["path"]) as source,
                    target.open("wb") as dest,
                ):
                    shutil.copyfileobj(source, dest)
                require(
                    target.stat().st_size == entry["bytes"]
                    and sha256(target) == entry["sha256"],
                    "Wrong ROCm device file identity",
                )
            return
        for info in container.infolist():
            relative = safe_member(info.filename)
            mode = info.external_attr >> 16
            require(
                mode & 0o170000 != 0o120000, "Unexpected symlink in ROCm wheel"
            )
            target = destination / relative
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            require(not target.exists(), f"ROCm wheel collision: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with container.open(info) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if os.name != "nt" and mode:
                target.chmod(mode & 0o777)


def device_entries(lock, platform):
    return [
        file
        for component, entry in lock["hip"]["wheels"][platform].items()
        if component.startswith("device-")
        for file in entry["deviceFiles"]
    ]


def device_archive_path(entry):
    # TheRock embeds ../.kpack/ search paths in its host libraries.
    return ".kpack/" + Path(entry["path"]).name


def check_device_data(root, lock, platform, *, packaged):
    for entry in device_entries(lock, platform):
        target = Path(root) / (
            device_archive_path(entry) if packaged else entry["path"]
        )
        require(
            target.is_file()
            and target.stat().st_size == entry["bytes"]
            and sha256(target) == entry["sha256"],
            f"Missing or changed ROCm device archive: {target.name}",
        )
        with target.open("rb") as stream:
            require(
                stream.read(4) == b"KPAK",
                f"Invalid ROCm device archive: {target.name}",
            )


def check_support_data(root, lock, platform, *, packaged):
    for entry in lock["hip"]["runtimeSupportFiles"][platform]:
        path = Path(root) / entry["archivePath" if packaged else "sourcePath"]
        require(
            path.is_file()
            and path.stat().st_size == entry["bytes"]
            and sha256(path) == entry["sha256"],
            f"Missing or changed ROCm support file: {path.name}",
        )


def check_metadata(info, platform):
    locked = LOCK["hip"]
    require(
        info.get("gpuBackend") == "hip"
        and info.get("channel") == "experimental"
        and info.get("rocmRelease") == locked["release"]
        and info.get("cudaRelease") is None,
        "Wrong HIP runtime metadata",
    )
    identity = info.get("hipIdentity", {})
    require(
        identity.get("release") == locked["release"]
        and identity.get("components") == locked["components"]
        and all(
            identity.get(k) == v
            for k, v in locked["identities"][platform].items()
        ),
        "Wrong ROCm SDK identity in runtime metadata",
    )
    require(
        re.fullmatch(r"[0-9a-f]{64}", identity.get("compilerSha256", ""))
        and "clang version " + locked["components"]["llvm"]
        in identity.get("compilerVersion", ""),
        "Missing verified HIP compiler identity",
    )
    require(
        info.get("hipAssembly")
        == {k: v["sha256"] for k, v in locked["wheels"][platform].items()},
        "Wrong ROCm SDK archive provenance",
    )
    features = info.get("features", {})
    for name, expected in {
        "HIP_ENABLED": True,
        "CUDA_ENABLED": False,
        "CASPAR_ENABLED": False,
        "CASPAR_USE_DOUBLE": False,
        "ceresCpuBA": True,
        "cpuSift": True,
    }.items():
        require(
            features.get(name) is expected,
            f"Wrong HIP runtime capability: {name}",
        )
    config = info.get("cmakeConfiguration", {})
    require(
        config.get("CMAKE_HIP_ARCHITECTURES") == ";".join(LOCK["architectures"])
        and config.get("HIP_ENABLED") == "ON"
        and config.get("CUDA_ENABLED") == "OFF"
        and config.get("CASPAR_ENABLED") == "OFF",
        "Missing audited HIP configuration",
    )
    require(
        info.get("gpuArchitectures") == LOCK["architectures"],
        "Wrong HIP architecture metadata",
    )
    images = info.get("hipDeviceCode", {})
    require(
        set(images) == {"siftObject", "installedExecutable"}
        and all(
            set(v) == set(LOCK["architectures"])
            and all(type(n) is int and n > 0 for n in v.values())
            for v in images.values()
        ),
        "Missing verified compiled HIP device code",
    )
    if platform == "windows":
        omp = info.get("libomp", {})
        require(
            all(omp.get(k) == v for k, v in locked["windowsOpenMP"].items())
            and info.get("hipWindowsAbiProbe")
            and info.get("hipOpenMPProbe"),
            "Missing verified Windows Clang/MSVC ABI and OpenMP provenance",
        )
        simd = info.get("windowsHipFaissSimd", {})
        require(
            set(simd) == {"AVX2", "AVX512", "AVX512_VPOPCNT", "AVX512_SPR"}
            and all(type(v) is int and v > 0 for v in simd.values()),
            "Missing actual Windows FAISS dynamic SIMD audit",
        )
        abi = info.get("windowsHipFaissAbiOverlay", {})
        require(
            abi == FAISS_ABI,
            "Missing verified FAISS ABI declaration overlay",
        )
        symbols = info.get("windowsHipFaissSymbols", {})
        needed = symbols.get("required", 0)
        available = symbols.get("provided", 0)
        require(
            type(needed) is int
            and type(available) is int
            and available >= needed > 0
            and symbols.get("missing") == 0,
            "Missing verified FAISS ABI template symbol audit",
        )
    else:
        omp = info.get("linuxOpenMPRuntime", {})
        require(
            omp.get("origin", "").startswith("/usr/lib/")
            and Path(omp["origin"]).name.startswith("libgomp.so.1")
            and re.fullmatch(r"[0-9a-f]{64}", omp.get("sha256", "")),
            "Missing actual GNU OpenMP runtime provenance",
        )
    require(
        info.get("gpuValidation")
        == {"hipSift": "未验证", "cudaSift": "不适用", "casparBA": "不适用"},
        "Unexpected GPU claim in experimental runtime",
    )


def prepare_sdk(build):
    locked = LOCK["hip"]
    sdk_site = site(build.root)
    sdk_site.mkdir()
    downloads = build.root / "downloads/rocm"
    entries = locked["wheels"][build.platform]
    for component in ("core", "libraries", "devel"):
        archive = checked_download(entries[component], downloads)
        unpack_wheel(archive, sdk_site, component, locked["release"])
        archive.unlink()
    manager = checked_download(locked["manager"], downloads)
    unpack = build.root / "hip-manager"
    extract(manager, unpack)
    source = unpack / f"rocm-{locked['release']}/src"
    for name in ("rocm_sdk", "rocm.egg-info"):
        shutil.copytree(source / name, sdk_site / name)
    manager.unlink()
    env = dict(build.env)
    env.update(
        PYTHONPATH=str(sdk_site),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    command = [sys.executable, "-m", "rocm_sdk"]
    run([*command, "init"], env=env, log=build.logs / "rocm-init.log")
    resolved = run(
        [*command, "path", "--root"], env=env, log=build.logs / "rocm-init.log"
    ).strip()
    require(
        Path(resolved).resolve() == prefix(build.root).resolve(),
        "Unexpected ROCm SDK root",
    )
    for component, entry in entries.items():
        if not component.startswith("device-"):
            continue
        archive = checked_download(entry, downloads)
        unpack_wheel(
            archive,
            sdk_site,
            component,
            locked["release"],
            entry["deviceFiles"],
        )
        archive.unlink()
    check_device_data(sdk_site, LOCK, build.platform, packaged=False)
    check_support_data(sdk_site, LOCK, build.platform, packaged=False)
    for entry in device_entries(LOCK, build.platform):
        target = prefix(build.root) / device_archive_path(entry)
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            target.hardlink_to(sdk_site / entry["path"])
        require(
            sha256(target) == entry["sha256"], "Incorrect SDK device data link"
        )
    apply_environment(build)
    build.state["hipIdentity"] = check_sdk(build)

    # Associate every SDK shared-library candidate with the verified original
    # wheel before CMake or the dependency collector consumes the installation.
    files = {}
    for component in ("core", "libraries"):
        package = sdk_site / f"_rocm_sdk_{component}"
        for path in package.rglob("*"):
            if path.is_file() and re.search(
                r"(?:\.dll$|\.so(?:\.|$))", path.name, re.I
            ):
                if path.is_relative_to(package / "include"):
                    continue
                files[path.relative_to(sdk_site).as_posix()] = {
                    "sha256": sha256(path),
                    "wheel": component,
                }
    write_json(sdk_site / "assembly.json", files)
    build.state["hipAssembly"] = {k: v["sha256"] for k, v in entries.items()}
    if build.platform == "windows":
        # A GPU-less hosted runner has no AMD driver. Supply exactly the SDK
        # runtime DLL for CPU testing, external to the distributable archive.
        driver = build.root / "hip-driver-test"
        driver.mkdir()
        shutil.copy2(
            sdk_site / "_rocm_sdk_core/bin" / WINDOWS_DRIVER_RUNTIME, driver
        )
        build.state["hipExternalTestRuntime"] = {
            "name": WINDOWS_DRIVER_RUNTIME,
            "sha256": sha256(driver / WINDOWS_DRIVER_RUNTIME),
            "source": entries["core"]["sha256"],
        }


def version_define(text, name):
    match = re.search(
        r"^\s*#define\s+" + re.escape(name) + r'\s+"?([^"\s]+)"?', text, re.M
    )
    require(match, f"Missing SDK version macro {name}")
    return match.group(1)


def check_sdk(build):
    lock = LOCK["hip"]
    root = prefix(build.root)
    expected = lock["identities"][build.platform]
    manifest = read_json(
        site(build.root) / "_rocm_sdk_core/share/therock/therock_manifest.json"
    )
    require(
        manifest["rocm_version"] == lock["release"]
        and manifest["rocm_package_version"] == lock["release"]
        and manifest["the_rock_commit"] == expected["theRockCommit"],
        "Wrong official ROCm build identity",
    )
    pins = {m["submodule_name"]: m["pin_sha"] for m in manifest["submodules"]}
    require(
        all(pins.get(k) == v for k, v in expected["sourceCommits"].items()),
        "Mixed ROCm sources",
    )
    header = (root / "include/hip/hip_version.h").read_text()
    hip_version = ".".join(
        version_define(header, f"HIP_VERSION_{part}")
        for part in ("MAJOR", "MINOR", "PATCH")
    )
    require(
        hip_version == expected["hipVersion"]
        and version_define(header, "HIP_VERSION_GITHASH")
        == expected["hipGitHash"],
        "Wrong HIP header identity",
    )
    for name in ("hiprand", "rocrand"):
        macro = int(
            version_define(
                (root / f"include/{name}/{name}_version.h").read_text(),
                name.upper() + "_VERSION",
            )
        )
        version = f"{macro // 100000}.{macro // 100 % 1000}.{macro % 100}"
        require(version == lock["components"][name], f"Mixed {name} version")
    clang = compiler(build.root, build.platform)
    require(clang.is_file(), "Missing locked HIP compiler")
    output = build.execute([clang, "--version"], "hip-identity")
    require(
        re.search(
            r"\bclang version "
            + re.escape(lock["components"]["llvm"])
            + r"(?!\d)",
            output,
        )
        and expected["sourceCommits"]["llvm-project"] in output,
        "Wrong HIP Clang compiler version",
    )
    for name in ("hip", "hip-lang", "hiprand", "rocrand"):
        require(
            (root / f"lib/cmake/{name}/{name}-config.cmake").is_file(),
            f"Missing locked {name} CMake package",
        )
    return {
        "release": lock["release"],
        "components": lock["components"],
        **expected,
        "compiler": str(clang),
        "compilerSha256": sha256(clang),
        "compilerVersion": output.strip(),
    }


def flags(build, launcher):
    root = prefix(build.root)
    result = [
        "-DROCM_PATH:PATH=" + str(root),
        "-DCMAKE_PREFIX_PATH=" + str(root),
        "-DCMAKE_HIP_COMPILER_ROCM_ROOT:PATH=" + str(root),
        "-DCMAKE_HIP_COMPILER:FILEPATH="
        + str(compiler(build.root, build.platform)),
        "-DCMAKE_HIP_PLATFORM=amd",
        "-DCMAKE_HIP_STANDARD=17",
        "-DCMAKE_HIP_STANDARD_REQUIRED=ON",
        "-DCMAKE_HIP_ARCHITECTURES:STRING=" + ";".join(LOCK["architectures"]),
        "-DCMAKE_HIP_COMPILER_LAUNCHER:STRING=" + launcher,
    ]
    for name in ("hip", "hiprand", "rocrand"):
        result.append(f"-D{name}_DIR:PATH=" + str(root / "lib/cmake" / name))
    if build.platform == "windows":
        result += [
            "-DCMAKE_C_COMPILER:FILEPATH="
            + str(c_compiler(build.root, build.platform)),
            "-DCMAKE_CXX_COMPILER:FILEPATH="
            + str(compiler(build.root, build.platform)),
            "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
            "-DIPO_ENABLED=OFF",
            "-DCMAKE_CXX_FLAGS:STRING=-DNOMINMAX -DWIN32_LEAN_AND_MEAN -DGLOG_USE_GLOG_EXPORT -DGLOG_NO_ABBREVIATED_SEVERITIES -DGL_GLEXT_PROTOTYPES",
            "-DCMAKE_HIP_FLAGS:STRING=-DNOMINMAX -DWIN32_LEAN_AND_MEAN -DGL_GLEXT_PROTOTYPES",
        ]
    return result


def hits(text):
    return sum(
        int(n)
        for key, n in re.findall(r"^(\w+)\s+(\d+)$", text, re.M)
        if key
        in (
            "cache_hit_direct",
            "cache_hit_preprocessed",
            "direct_cache_hit",
            "preprocessed_cache_hit",
        )
    )


def check_commands(commands, platform, clang, arches, *, sift=False):
    require(commands, "No HIP compile commands")
    expected = str(clang).replace("\\", "/")
    for item in commands:
        command = item["command"].replace("\\", "/")
        require(
            re.search(
                r'(?:^|\s)["\']?' + re.escape(expected) + r'["\']?(?:\s|$)',
                command,
                re.I,
            ),
            "Actual HIP command uses another compiler",
        )
        require(
            not re.search(r"(?:^|\s)@", command), "Unexpanded HIP response file"
        )
        selected = set(
            re.findall(r"--offload-arch(?:=|\s+)[\"']?(gfx[0-9a-f]+)", command)
        )
        require(
            selected == set(arches),
            f"Wrong actual HIP architectures: {sorted(selected)}",
        )
        if sift:
            require(
                "COLMAP_HIP_ENABLED" in command,
                "SIFT command did not enable HIP",
            )
    if sift:
        require(
            any(Path(item["file"]).name == "ProgramCU.cu" for item in commands),
            "Missing real SiftGPU HIP kernel compilation",
        )


def offload_images(output, arches):
    images = {}
    for arch, size in re.findall(
        r"^hip-amdgcn-amd-amdhsa--(gfx[0-9a-f]+)(?:[^\s]*)\s+.*?#offset=\d+&size=(\d+)",
        output,
        re.M,
    ):
        size = int(size)
        require(size > 0, f"Empty HIP device image: {arch}")
        images[arch] = images.get(arch, 0) + size
    require(
        set(images) == set(arches),
        f"Wrong compiled HIP device images: {sorted(images)}",
    )
    return images


def audit_device_images(build):
    tool = compiler(build.root, build.platform).with_name(
        "llvm-readobj.exe" if build.platform == "windows" else "llvm-readobj"
    )
    require(tool.is_file(), "Missing locked LLVM object reader")
    suffix = ".obj" if build.platform == "windows" else ".o"
    objects = list(build.build.rglob("ProgramCU.cu" + suffix))
    require(len(objects) == 1, "Missing/ambiguous actual HIP SIFT object")
    executable = (
        build.root
        / "install/bin"
        / ("colmap.exe" if build.platform == "windows" else "colmap")
    )
    require(executable.is_file(), "Missing installed HIP executable")
    build.state["hipDeviceCode"] = {
        name: offload_images(
            build.execute([tool, "--offloading", path], "hip-device-images"),
            LOCK["architectures"],
        )
        for name, path in (
            ("siftObject", objects[0]),
            ("installedExecutable", executable),
        )
    }


def check_configuration(build):
    cache = parse_cache((build.build / "CMakeCache.txt").read_text())
    files = list((build.build / "CMakeFiles").glob("*/CMakeHIPCompiler.cmake"))
    require(len(files) == 1, "Missing actual HIP compiler information")
    info = files[0].read_text()
    selected = re.search(r'set\(CMAKE_HIP_COMPILER "([^"]+)"\)', info)
    version = re.search(r'set\(CMAKE_HIP_COMPILER_VERSION "([^"]+)"\)', info)
    clang = compiler(build.root, build.platform)
    require(
        selected
        and version
        and version.group(1) == LOCK["hip"]["components"]["llvm"],
        "Wrong actual CMake HIP compiler version",
    )
    for value in (cache.get("CMAKE_HIP_COMPILER", ""), selected.group(1)):
        require(
            canonical_path(value, build.platform)
            == canonical_path(str(clang), build.platform),
            "CMake selected another HIP compiler",
        )
    require(
        cache.get("CMAKE_HIP_ARCHITECTURES") == ";".join(LOCK["architectures"]),
        "Wrong CMake HIP architectures",
    )
    for key in ("ROCM_PATH", "CMAKE_HIP_COMPILER_ROCM_ROOT"):
        require(
            canonical_path(cache.get(key, ""), build.platform)
            == canonical_path(str(prefix(build.root)), build.platform),
            f"Wrong {key}",
        )
    for name in ("hip", "hiprand", "rocrand"):
        require(
            canonical_path(cache.get(name + "_DIR", ""), build.platform)
            == canonical_path(
                str(prefix(build.root) / "lib/cmake" / name), build.platform
            ),
            f"CMake selected an external {name}",
        )
    build.state["actualHipCompiler"] = info
    if build.platform == "linux":
        requested, actual = linux_gomp_library()
        selected = Path(cache.get("OpenMP_gomp_LIBRARY", ""))
        require(
            selected.is_absolute() and selected.resolve() == actual,
            "CMake did not select the locked GCC GNU OpenMP runtime",
        )
        build.state["linuxOpenMPLinkLibrary"] = str(selected)
        build.state["linuxOpenMPRuntime"] = {
            "compilerLibrary": str(requested),
            "origin": str(actual),
            "sha256": sha256(actual),
        }
    if build.platform == "windows":
        for lang, expected in (
            ("C", c_compiler(build.root, build.platform)),
            ("CXX", clang),
            ("HIP", clang),
        ):
            candidates = list(
                (build.build / "CMakeFiles").glob(
                    f"*/CMake{lang}Compiler.cmake"
                )
            )
            require(
                len(candidates) == 1,
                f"Missing Windows {lang} compiler information",
            )
            text = candidates[0].read_text()
            values = dict(
                re.findall(r"set\(CMAKE_" + lang + r'_(\w+) "([^"]*)"\)', text)
            )
            require(
                canonical_path(values.get("COMPILER", ""), build.platform)
                == canonical_path(str(expected), build.platform)
                and values.get("COMPILER_ID") == "Clang"
                and values.get("COMPILER_VERSION")
                == LOCK["hip"]["components"]["llvm"]
                and values.get("SIMULATE_ID") == "MSVC"
                and values.get("COMPILER_FRONTEND_VARIANT") == "GNU",
                f"Wrong actual Windows {lang} Clang/MSVC ABI",
            )
        require(
            cache.get("CMAKE_MSVC_RUNTIME_LIBRARY") == "MultiThreadedDLL",
            "Wrong Windows HIP CRT selection",
        )
        require(
            cache.get("IPO_ENABLED") == "OFF",
            "Windows experimental HIP IPO must be disabled",
        )
        if "libomp" in build.state:
            expected = (
                build.root / "omp" / build.state["libomp"]["importLibrary"]
            )
            require(
                canonical_path(
                    cache.get("OpenMP_omp_LIBRARY", ""), build.platform
                )
                == canonical_path(str(expected), build.platform),
                "Wrong actual Windows OpenMP library",
            )
        if "windowsHipPoseLibCompatibility" in build.state:
            hook = build.state["windowsHipPoseLibCompatibility"]
            require(
                canonical_path(
                    cache.get("CMAKE_PROJECT_PoseLib_INCLUDE", ""),
                    build.platform,
                )
                == canonical_path(hook["path"], build.platform)
                and cache.get("WERROR") == "OFF",
                "Wrong actual Windows PoseLib compatibility configuration",
            )
        if "windowsHipFaissCompatibility" in build.state:
            hook = build.state["windowsHipFaissCompatibility"]
            require(
                canonical_path(
                    cache.get("CMAKE_PROJECT_faiss_INCLUDE", ""), build.platform
                )
                == canonical_path(hook["path"], build.platform),
                "Wrong actual Windows FAISS compatibility configuration",
            )


def preflight(build):
    require(
        check_sdk(build) == build.state["hipIdentity"],
        "ROCm SDK identity changed",
    )
    check_device_data(site(build.root), LOCK, build.platform, packaged=False)
    probe = build.root / "hp"
    probe.mkdir()
    bridge = ""
    host_check = ""
    if build.platform == "windows":
        # A C++ object built by the vcpkg MSVC compiler must link into the
        # Clang/HIP executable with matching MSVC CRT and C++ ABI.
        source = probe / "bridge.cc"
        source.write_text(
            '#include <string>\nstd::string msvc_abi(std::string s) { return s + "ok"; }\n',
            encoding="utf8",
        )
        obj = probe / "bridge.obj"
        build.execute(
            [
                build.state["toolchain"]["dependencyCompiler"]["compiler"],
                "/nologo",
                "/MD",
                "/EHsc",
                "/O2",
                "/c",
                source,
                "/Fo" + str(obj),
            ],
            "hip-msvc-abi",
        )
        bridge = f'target_link_libraries(probe PRIVATE "{obj.as_posix()}")\n'
        host_check = "#include <string>\nstd::string msvc_abi(std::string);\n"
    (probe / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.21)\n"
        "project(hip_probe LANGUAGES C CXX HIP)\n"
        "find_package(hip REQUIRED CONFIG)\n"
        "find_package(hiprand REQUIRED CONFIG)\n"
        "find_package(rocrand REQUIRED CONFIG)\n"
        "add_executable(probe probe.hip host.cc)\n"
        "target_compile_definitions(probe PRIVATE COLMAP_HIP_ENABLED)\n"
        f'target_include_directories(probe PRIVATE "{(build.source / "src").as_posix()}")\n'
        "target_link_libraries(probe PRIVATE hip::host hip::hiprand roc::rocrand)\n"
        + bridge,
        encoding="utf-8",
    )
    (probe / "probe.hip").write_text(
        '#include "colmap/util/cuda_to_hip.h"\n'
        "__global__ void probe_kernel(float* a) { curandState s; curand_init(7,0,0,&s); *a=curand_uniform(&s); }\n"
        "void probe_gpu(float* a) { probe_kernel<<<1,1>>>(a); }\n",
        encoding="utf-8",
    )
    # COLMAP compiles most host translation units with the ordinary C++
    # compiler; make sure the actual Clang/GCC can also consume the HIP headers.
    (probe / "host.cc").write_text(
        '#include "colmap/util/cuda_to_hip.h"\n'
        + host_check
        + "int main() { int count=0; "
        + ('if (msvc_abi("") != "ok") return 1; ' if bridge else "")
        + "return int(cudaGetDeviceCount(&count)); }\n",
        encoding="utf-8",
    )
    cmake = build.tool("cmake")
    cc = build.tool("ccache")
    before = hits(build.execute([cc, "--print-stats"], "hip-cache-probe"))
    launcher = cc
    for attempt in range(2):
        output = probe / ("cached" if attempt == 0 else "native")
        try:
            build.execute(
                [
                    cmake,
                    "-S",
                    probe,
                    "-B",
                    output,
                    "-GNinja",
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + build.tool("ninja"),
                    "-DCMAKE_CXX_COMPILER:FILEPATH="
                    + build.state["toolchain"]["compiler"],
                    *flags(build, launcher),
                ],
                "hip-preflight",
            )
            build.execute(
                [cmake, "--build", output, "--verbose"], "hip-preflight"
            )
            commands = [
                c
                for c in read_json(output / "compile_commands.json")
                if c["file"].endswith(".hip")
            ]
            check_commands(
                commands,
                build.platform,
                compiler(build.root, build.platform),
                LOCK["architectures"],
            )
            if launcher:
                build.execute(
                    [cmake, "--build", output, "--clean-first", "--verbose"],
                    "hip-preflight",
                )
                after = hits(
                    build.execute([cc, "--print-stats"], "hip-cache-probe")
                )
                if after == before:
                    launcher = ""
                    continue
            break
        except RuntimeError:
            if not launcher:
                raise
            launcher = ""
    build.state["hipCacheLauncher"] = launcher
    build.state["hipCacheProbe"] = (
        "hit" if launcher else "HIP compiler uncached; native probe passed"
    )
    if bridge:
        build.state["hipWindowsAbiProbe"] = (
            "MSVC /MD C++ object linked by AMD Clang (MSVC x64 ABI)"
        )
    check_paths(
        list(probe.rglob("*")) + list(build.temp.rglob("*")),
        build.temp,
        build.platform,
    )


def build_openmp(build, jobs):
    """VS's experimental LLVM OpenMP is non-redistributable. Build from
    locked LLVM sources, rather than copy it out of debug_nonredist.
    """
    recipe = LOCK["hip"]["windowsOpenMP"]
    sources = build.root / "llvm-src"
    sources.mkdir()
    for component in ("openmp", "cmake"):
        archive = download(recipe[component], build.root / "downloads")
        extract(archive, sources)
        (sources / f"{component}-{recipe['version']}.src").rename(
            sources / component
        )
    prefix_dir = build.root / "omp"
    binary = build.root / "omp-build"
    cmake = build.tool("cmake")
    # Upstream libomp's Windows/MSVC compatibility typedefs and flags depend
    # on the CL frontend. This separate C/C++ project can use clang-cl while
    # COLMAP/HIP uses the GNU frontend of the same locked compiler.
    clang_cl = compiler(build.root, build.platform).with_name("clang-cl.exe")
    require(clang_cl.is_file(), "Missing locked Windows OpenMP compiler")
    build.execute(
        [
            cmake,
            "-S",
            sources / "openmp",
            "-B",
            binary,
            "-GNinja",
            "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + build.tool("ninja"),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=" + str(prefix_dir),
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DCMAKE_C_COMPILER:FILEPATH=" + str(clang_cl),
            "-DCMAKE_CXX_COMPILER:FILEPATH=" + str(clang_cl),
            "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
            "-DLIBOMP_ENABLE_SHARED=ON",
            "-DLIBOMP_INSTALL_ALIASES=OFF",
            "-DLIBOMP_ENABLE_ASSERTIONS=OFF",
            "-DOPENMP_ENABLE_LIBOMPTARGET=OFF",
            "-DOPENMP_ENABLE_OMPT_TOOLS=OFF",
        ],
        "hip-openmp-configure",
    )
    build.execute(
        [cmake, "--build", binary, "--parallel", jobs], "hip-openmp-build"
    )
    build.execute([cmake, "--install", binary], "hip-openmp-install")
    dlls = list(prefix_dir.rglob("libomp.dll"))
    libs = list(prefix_dir.rglob("libomp.lib"))
    require(
        len(dlls) == len(libs) == 1
        and (prefix_dir / "include/omp.h").is_file(),
        "Missing source-built Windows OpenMP runtime",
    )
    build.state["libomp"] = {
        **recipe,
        "compilerSha256": sha256(clang_cl),
        "compilerVersion": build.execute(
            [clang_cl, "--version"], "hip-openmp-identity"
        ).strip(),
        "runtime": dlls[0].relative_to(prefix_dir).as_posix(),
        "importLibrary": libs[0].relative_to(prefix_dir).as_posix(),
        "sha256": sha256(dlls[0]),
    }
    probe = build.root / "omp-probe"
    probe.mkdir()
    (probe / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.21)\nproject(omp_probe LANGUAGES C CXX)\n"
        "find_package(OpenMP REQUIRED COMPONENTS C CXX)\nadd_executable(probe probe.cc)\n"
        "target_link_libraries(probe PRIVATE OpenMP::OpenMP_CXX)\n",
        encoding="utf8",
    )
    (probe / "probe.cc").write_text(
        "#include <omp.h>\nint main(){int n=0; omp_set_dynamic(0); omp_set_num_threads(2);\n"
        "#pragma omp parallel reduction(+:n)\n { n+=1; } return n==2 ? 0 : 1;}\n",
        encoding="utf8",
    )
    output = probe / "b"
    build.execute(
        [
            cmake,
            "-S",
            probe,
            "-B",
            output,
            "-GNinja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_MAKE_PROGRAM:FILEPATH=" + build.tool("ninja"),
            "-DCMAKE_C_COMPILER:FILEPATH="
            + str(c_compiler(build.root, build.platform)),
            "-DCMAKE_CXX_COMPILER:FILEPATH="
            + str(compiler(build.root, build.platform)),
            *windows_openmp_flags(build),
        ],
        "hip-openmp-probe",
    )
    build.execute([cmake, "--build", output, "--verbose"], "hip-openmp-probe")
    env = dict(build.env)
    env["PATH"] = str(dlls[0].parent) + os.pathsep + env["PATH"]
    run(
        [output / "probe.exe"], env=env, log=build.logs / "hip-openmp-probe.log"
    )
    build.state["hipOpenMPProbe"] = (
        "source-built libomp; Clang host executed two-thread OpenMP reduction"
    )


def windows_openmp_flags(build):
    omp = build.root / "omp"
    require(
        sha256(omp / build.state["libomp"]["runtime"])
        == build.state["libomp"]["sha256"],
        "Windows OpenMP runtime changed",
    )
    return [
        "-DOpenMP_ROOT=" + str(omp),
        "-DOpenMP_C_FLAGS:STRING=-fopenmp=libomp",
        "-DOpenMP_CXX_FLAGS:STRING=-fopenmp=libomp",
        "-DOpenMP_C_LIB_NAMES=omp",
        "-DOpenMP_CXX_LIB_NAMES=omp",
        "-DOpenMP_omp_LIBRARY:FILEPATH="
        + str(omp / build.state["libomp"]["importLibrary"]),
        "-DOpenMP_C_INCLUDE_DIR=" + str(omp / "include"),
        "-DOpenMP_CXX_INCLUDE_DIR=" + str(omp / "include"),
    ]


def windows_poselib_flags(build):
    source = HERE / "cmake/windows-hip-poselib.cmake"
    target = build.root / "tools/windows-hip-poselib.cmake"
    shutil.copy2(source, target)
    build.state["windowsHipPoseLibCompatibility"] = {
        "path": str(target),
        "sha256": sha256(source),
        "removedOption": "-fPIC",
        "WERROR": False,
    }
    return [
        "-DCMAKE_PROJECT_PoseLib_INCLUDE:FILEPATH=" + str(target),
        "-DWERROR=OFF",
    ]


def windows_faiss_flags(build):
    source = HERE / "cmake/windows-hip-faiss.cmake"
    target = build.root / "tools/windows-hip-faiss.cmake"
    shutil.copy2(source, target)
    build.state["windowsHipFaissCompatibility"] = {
        "path": str(target),
        "sha256": sha256(source),
        "dispatch": "dd",
    }
    return [
        "-DCMAKE_PROJECT_faiss_INCLUDE:FILEPATH=" + str(target),
        "-DOOOSPLAT_FAISS_ABI_SOURCE_SHA256:STRING="
        + FAISS_ABI["originalSha256"],
        "-DOOOSPLAT_FAISS_ABI_OVERLAY_SHA256:STRING="
        + FAISS_ABI["overlaySha256"],
        "-DOOOSPLAT_FAISS_ABI_REPLACEMENTS:STRING="
        + str(FAISS_ABI["declarationQualifiers"]),
    ]


def check_windows_faiss(build, commands):
    hook = build.state["windowsHipFaissCompatibility"]
    require(
        sha256(hook["path"]) == hook["sha256"],
        "FAISS compatibility hook changed",
    )
    contract = build.build / "ooosplat-faiss-simd-contract.tsv"
    require(contract.is_file(), "Missing actual FAISS SIMD source contract")
    active = {
        canonical_path(c["file"], "windows"): c["command"]
        for c in commands
        if "/CMakeFiles/faiss.dir/" in c["command"].replace("\\", "/")
        and "/faiss-src/" in c["file"].replace("\\", "/")
    }
    require(active, "Missing active FAISS dynamic dispatch compile rules")
    groups = {"AVX2", "AVX512", "AVX512_VPOPCNT", "AVX512_SPR"}
    for command in active.values():
        require(
            not re.search(r"(?:^|\s)/(?:arch:|bigobj)", command, re.I)
            and "FAISS_ENABLE_DD" in command
            and all("COMPILE_SIMD_" + group in command for group in groups)
            and "-mno-avx" in command
            and "-mno-avx2" in command,
            "Actual FAISS dynamic dispatch flags are incompatible with Windows Clang",
        )
    audited = {}
    for row in contract.read_text(encoding="utf8").splitlines():
        source, group, flags = row.split("\t")
        command = active.get(canonical_path(source, "windows"), "")
        require(
            command
            and group in groups
            and all(
                re.search(r"(?:^|\s)" + re.escape(flag) + r"(?:\s|$)", command)
                for flag in flags.split(";")
            ),
            f"Missing actual FAISS {group} source flags: {source}",
        )
        audited[group] = audited.get(group, 0) + 1
    require(set(audited) == groups, "FAISS SIMD dispatch group was lost")
    build.state["windowsHipFaissSimd"] = audited
    check_windows_faiss_abi(build, active)


def check_windows_faiss_abi(build, active):
    source = build.build / "_deps/faiss-src"
    overlay = build.build / "faiss-abi"
    original_header = source / FAISS_ABI["header"]
    overlay_header = overlay / FAISS_ABI["header"]
    require(
        original_header.is_file()
        and overlay_header.is_file()
        and sha256(original_header) == FAISS_ABI["originalSha256"]
        and sha256(overlay_header) == FAISS_ABI["overlaySha256"],
        "Missing or changed FAISS ABI declaration header",
    )
    original = original_header.read_bytes()
    require(
        original.count(b"* __restrict") == FAISS_ABI["declarationQualifiers"]
        and original.replace(b"* __restrict", b"* const __restrict")
        == overlay_header.read_bytes(),
        "FAISS ABI overlay changes more than locked declaration qualifiers",
    )
    original_include = canonical_path(str(source), "windows")
    overlay_include = canonical_path(str(overlay), "windows")
    affected = {
        canonical_path(str(source / name), "windows")
        for name in FAISS_ABI["translationUnits"]
    }
    require(affected <= active.keys(), "Missing FAISS ABI translation units")
    for file, command in active.items():
        includes = [
            canonical_path(quoted or plain, "windows")
            for quoted, plain in re.findall(
                r'(?:^|\s)(?:-I\s*|-isystem\s+)(?:"([^"]+)"|(\S+))', command
            )
        ]
        require(
            (file in affected) == (overlay_include in includes)
            and (
                file not in affected
                or (
                    original_include in includes
                    and includes.index(overlay_include)
                    < includes.index(original_include)
                )
            ),
            f"Wrong FAISS ABI overlay include scope or precedence: {file}",
        )
    build.state["windowsHipFaissAbiOverlay"] = dict(FAISS_ABI)


def faiss_abi_symbols(caller, implementation):
    def parse(output, kind):
        return {
            parts[-1]
            for line in output.splitlines()
            if len(parts := line.split()) >= 2
            and parts[-2] == kind
            and "accum_and_" in parts[-1]
        }

    required = parse(caller, "U")
    provided = parse(implementation, "T")
    require(
        all(
            any("accum_and_" + operation + "_tab" in s for s in required)
            for operation in ("store", "add", "finalize")
        )
        and required <= provided,
        "FAISS ABI unresolved template symbols: "
        + ", ".join(sorted(required - provided)),
    )
    return {"required": len(required), "provided": len(provided), "missing": 0}


def audit_windows_faiss_symbols(build):
    tool = compiler(build.root, "windows").with_name("llvm-nm.exe")
    require(tool.is_file(), "Missing locked LLVM symbol reader")
    objects = []
    for file in FAISS_ABI["translationUnits"]:
        suffix = "/CMakeFiles/faiss.dir/" + file.removeprefix("faiss/") + ".obj"
        paths = [
            path
            for path in build.build.rglob(Path(file).name + ".obj")
            if path.as_posix().endswith(suffix)
        ]
        require(
            len(paths) == 1,
            f"Missing/ambiguous actual FAISS ABI object: {file}",
        )
        objects.append(paths[0])
    build.state["windowsHipFaissSymbols"] = faiss_abi_symbols(
        build.execute(
            [tool, "--no-demangle", "--undefined-only", objects[0]],
            "hip-faiss-abi-caller",
        ),
        build.execute(
            [
                tool,
                "--no-demangle",
                "--defined-only",
                "--extern-only",
                objects[1],
            ],
            "hip-faiss-abi-implementation",
        ),
    )


def check_windows_poselib(build, commands):
    compatibility = build.state["windowsHipPoseLibCompatibility"]
    require(
        sha256(compatibility["path"]) == compatibility["sha256"],
        "PoseLib compatibility hook changed",
    )
    matches = [
        c["command"]
        for c in commands
        if "/poselib-src/" in c["file"].replace("\\", "/")
        and Path(c["file"]).suffix in (".cc", ".cpp", ".cxx")
    ]
    require(
        matches
        and all(
            not re.search(r"(?:^|\s)-(?:fPIC|Werror|Wfatal-errors)(?:\s|$)", c)
            for c in matches
        ),
        "Actual PoseLib compile command still has incompatible Windows Clang flags",
    )


def sdk_candidates(build):
    root = site(build.root)
    return [root / p for p in read_json(root / "assembly.json")]


def sdk_file_identity(build, path):
    path = Path(path).resolve()
    inventory = read_json(site(build.root) / "assembly.json")
    digest = sha256(path)
    matches = [
        (relative, entry)
        for relative, entry in inventory.items()
        if Path(relative).name == path.name and entry["sha256"] == digest
    ]
    require(
        matches and len({entry["wheel"] for _, entry in matches}) == 1,
        f"Unverified or ambiguous ROCm library: {path}",
    )
    return matches[0][1]


def runtime_component(name):
    lower = name.lower()
    if "rocm_sysdeps_" in lower:
        stem = lower.split("rocm_sysdeps_", 1)[1].split(".so", 1)[0]
        return {
            "z": "zlib",
            "zstd": "zstd",
            "elf": "elfutils",
            "dw": "elfutils",
            "asm": "elfutils",
            "drm": "libdrm",
            "drm_amdgpu": "libdrm",
            "numa": "numactl",
            "liblzma": "liblzma",
            "bz2": "bzip2",
        }.get(stem)
    for patterns, component in (
        (("hiprand",), "hiprand"),
        (("rocrand",), "rocrand"),
        (("amdhip64", "hiprtc"), "hip"),
        (("amd_comgr",), "comgr"),
        (("hsa-runtime64",), "hsa"),
        (("rocm_kpack",), "kpack"),
        (("libllvm.so", "libclang-cpp.so"), "llvm"),
        (("rocprofiler-register",), "rocprofiler-register"),
        (("hsa-amd-aqlprofile",), "hsa-amd-aqlprofile"),
    ):
        if any(pattern in lower for pattern in patterns):
            return component
    return None


def extract_private_notices(archive, directory, component, entries):
    texts, placeholders = [], []
    with tarfile.open(archive) as container:
        for index, member in enumerate(entries):
            safe_member(member)
            info = container.getmember(member)
            require(
                info.isfile(),
                f"Invalid private dependency license entry: {member}",
            )
            if info.size == 0:
                # The exact zstd 1.5.7 source tar has an empty build/LICENSE
                # placeholder. Its actual root LICENSE and COPYING are retained.
                require(
                    component == "zstd"
                    and member == "zstd-1.5.7/build/LICENSE",
                    f"Unexpected empty license: {member}",
                )
                placeholders.append(member)
                continue
            target = Path(directory) / f"{index}-{Path(member).name}"
            with (
                container.extractfile(info) as source,
                target.open("wb") as dest,
            ):
                shutil.copyfileobj(source, dest)
            require(
                target.stat().st_size == info.size,
                f"Incomplete license extraction: {member}",
            )
            texts.append(target)
    require(texts, f"No substantive licenses for {component}")
    return texts, placeholders


def add_license(collector, component, wheel):
    name = "rocm-" + component
    if name in collector.components:
        return name
    build = collector.build
    locked = LOCK["hip"]
    sources = {
        "sdkRelease": locked["release"],
        "wheel": locked["wheels"][build.platform][wheel],
    }
    directory = build.root / "downloads/rocm-licenses" / component
    version = locked["components"].get(component)
    if component in locked["sysdeps"]:
        entry = locked["sysdeps"][component]
        match = re.search(r"-(\d+(?:\.\d+)+)\.tar\.", entry["url"])
        require(match, f"Missing private dependency version: {component}")
        version = match.group(1)
        archive = checked_download(entry, directory)
        texts, placeholders = extract_private_notices(
            archive, directory, component, entry["licenseFiles"]
        )
        sources["correspondingSource"] = entry
        if placeholders:
            sources["ignoredEmptyNoticePlaceholders"] = placeholders
    elif component in locked["licenses"]:
        entry = locked["licenses"][component]
        texts = [checked_download(entry, directory)]
        sources["license"] = entry
        if component == "hip":
            # The HIP API and CLR implementation both have their own notices.
            texts.append(
                checked_download(locked["licenses"]["clr"], directory / "clr")
            )
        # Keep the actual notices from the verified SDK where they exist.
        notice = prefix(build.root) / "share/doc" / component
        texts.extend(
            p
            for p in notice.glob("*")
            if p.is_file()
            and re.search("license|notice|copyright", p.name, re.I)
        )
    else:
        notice = prefix(build.root) / "share/doc" / component
        texts = [
            p
            for p in notice.glob("*")
            if p.is_file()
            and re.search("license|notice|copyright", p.name, re.I)
        ]
        require(texts, f"Missing SDK license for {component}")
    if version is None:
        sdk = prefix(build.root)
        package = {
            "comgr": "amd_comgr",
            "hsa": "hsa-runtime64",
            "kpack": "rocm_kpack",
        }.get(component, component)
        configs = list(
            (sdk / "lib/cmake" / package).glob("*config-version.cmake")
        )
        versions = {
            m.group(1)
            for p in configs
            if (
                m := re.search(
                    r'set\(PACKAGE_VERSION "([\d.]+)"\)', p.read_text()
                )
            )
        }
        if len(versions) == 1:
            version = versions.pop()
        else:
            modules = [
                p.name
                for p in (sdk / "share/modulefiles" / package).glob("*")
                if re.fullmatch(r"\d+(?:\.\d+)+", p.name)
            ]
            version = (
                modules[0]
                if len(modules) == 1
                else "ROCm SDK " + locked["release"]
            )
    collector.license(
        name,
        texts,
        version,
        sources,
    )
    return name


def owner(collector, path):
    identity = sdk_file_identity(collector.build, path)
    component = runtime_component(path.name)
    require(component, f"Unattributed ROCm runtime component: {path}")
    require(
        not external_driver(path.name, collector.platform),
        "Driver HIP runtime must remain external",
    )
    return add_license(collector, component, identity["wheel"])


def collect_runtime(collector):
    build = collector.build
    names = (
        WINDOWS_RUNTIME_FILES
        if build.platform == "windows"
        else LINUX_RUNTIME_FILES
    )
    for name in names:
        candidates = collector.files.get(name.lower(), [])
        require(
            candidates and len({sha256(p) for p in candidates}) == 1,
            f"Missing or mixed ROCm runtime library: {name}",
        )
        collector.copy(candidates[0])
    rand = add_license(collector, "rocrand", "libraries")
    for entry in device_entries(LOCK, build.platform):
        relative = device_archive_path(entry)
        target = collector.root / relative
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(site(build.root) / entry["path"], target)
        collector.components[rand]["runtimeFiles"].append(relative)
    check_device_data(collector.root, LOCK, build.platform, packaged=True)
    check_support_data(site(build.root), LOCK, build.platform, packaged=False)
    for entry in LOCK["hip"]["runtimeSupportFiles"][build.platform]:
        relative = entry["archivePath"]
        target = collector.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(site(build.root) / entry["sourcePath"], target)
        component = add_license(collector, entry["component"], "core")
        collector.components[component]["runtimeFiles"].append(relative)
    check_support_data(collector.root, LOCK, build.platform, packaged=True)
    if build.platform == "windows":
        collector.external[WINDOWS_DRIVER_RUNTIME] = WINDOWS_DRIVER_REQUIREMENT
    else:
        _, actual = linux_gomp_library()
        info = build.state["linuxOpenMPRuntime"]
        require(
            str(actual) == info["origin"] and sha256(actual) == info["sha256"],
            "GNU OpenMP runtime changed after compile",
        )
        owner = collector.owner(actual)
        require(
            owner.split(":", 1)[0] == "libgomp1",
            "GNU OpenMP runtime lacks Ubuntu libgomp1 provenance",
        )
        target = collector.copy(actual)
        alias = collector.root / "lib/libgomp.so.1"
        if alias != target:
            alias.symlink_to(target.name)
            collector.components[owner]["runtimeFiles"].append(
                alias.relative_to(collector.root).as_posix()
            )
        collector.external["AMD amdgpu kernel driver and /dev/kfd"] = (
            "External AMD GPU execution prerequisite"
        )
