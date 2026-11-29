# SPDX-License-Identifier: BSD-3-Clause
"""Build runtime libraries for the original macOS 14 deployment target on 15."""

import re
import shutil
from pathlib import Path

from common import LOCK, download, extract, read_json, require, write_json


def manifest_for_macos(source, destination):
    return manifest_with_dependencies(
        source, destination, LOCK["macosDependencies"]["extraDependencies"]
    )


def manifest_with_dependencies(source, destination, extra):
    source, destination = Path(source), Path(destination)
    destination.mkdir()
    manifest = read_json(source / "vcpkg.json")
    # COLMAP 4.2.1 still discovers GLEW even in a CPU-only configuration.
    # The official source manifest normally brings it in via the CUDA feature.
    for name in extra:
        require(
            name not in manifest["dependencies"],
            f"Unexpected pre-existing dependency: {name}",
        )
        manifest["dependencies"].append(name)
    write_json(destination / "vcpkg.json", manifest)
    shutil.copy2(
        source / "vcpkg-configuration.json",
        destination / "vcpkg-configuration.json",
    )
    for subdir in ("cmake/vcpkg/ports", "cmake/vcpkg/triplets"):
        if (source / subdir).is_dir():
            shutil.copytree(source / subdir, destination / subdir)
    return destination


def macos_triplet(content):
    target = LOCK["macosDependencies"]["deploymentTarget"]
    return (
        content
        + f'\nset(VCPKG_BUILD_TYPE release)\nset(VCPKG_OSX_DEPLOYMENT_TARGET "{target}")\n'
    )


def check_macos_link_commands(commands, brew_prefix):
    """Do not accept either static or dynamic Homebrew runtime libraries."""
    target = LOCK["macosDependencies"]["deploymentTarget"]
    require(
        f"-mmacosx-version-min={target}" in commands,
        "Missing actual macOS deployment flag",
    )
    forbidden = re.findall(
        re.escape(brew_prefix.rstrip("/"))
        + r'/[^\s";]*\.(?:dylib|a)(?:\.[0-9.]+)?',
        commands,
    )
    require(
        not forbidden,
        "Linking host Homebrew runtime libraries: "
        + ", ".join(sorted(set(forbidden))),
    )


def build_libomp(build, jobs):
    recipe = LOCK["macosDependencies"]["libomp"]
    sources = build.root / "llvm-src"
    sources.mkdir()
    for component in ("openmp", "cmake"):
        archive = download(recipe[component], build.root / "downloads")
        extract(archive, sources)
        unpacked = sources / f"{component}-{recipe['version']}.src"
        require(unpacked.is_dir(), f"Wrong LLVM {component} archive layout")
        unpacked.rename(sources / component)
    prefix = build.root / "omp"
    binary = build.root / "omp-build"
    cmake = build.tool("cmake")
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
            "-DCMAKE_INSTALL_PREFIX=" + str(prefix),
            "-DCMAKE_OSX_ARCHITECTURES=arm64",
            "-DCMAKE_OSX_DEPLOYMENT_TARGET="
            + LOCK["macosDependencies"]["deploymentTarget"],
            "-DCMAKE_C_COMPILER:FILEPATH=/usr/bin/clang",
            "-DCMAKE_CXX_COMPILER:FILEPATH="
            + build.state["toolchain"]["compiler"],
            "-DLIBOMP_ENABLE_SHARED=ON",
            "-DLIBOMP_INSTALL_ALIASES=OFF",
            "-DLIBOMP_ENABLE_ASSERTIONS=OFF",
            "-DOPENMP_ENABLE_LIBOMPTARGET=OFF",
            "-DOPENMP_ENABLE_OMPT_TOOLS=OFF",
        ],
        "libomp-configure",
    )
    build.execute(
        [cmake, "--build", binary, "--parallel", jobs], "libomp-build"
    )
    build.execute([cmake, "--install", binary], "libomp-install")
    require(
        (prefix / "lib/libomp.dylib").is_file()
        and (prefix / "include/omp.h").is_file(),
        "Missing source-built LLVM OpenMP runtime",
    )
    build.state["libomp"] = recipe
