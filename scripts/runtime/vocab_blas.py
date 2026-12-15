# SPDX-License-Identifier: BSD-3-Clause
"""Windows vocabulary indexing uses concurrent callers of a serial OpenBLAS."""

import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path

from common import require, sha256

CHECK = "openblas-workspace-locking"
PORT_TREE = "b4ba53624e1a75c970d95454b637ed4d4784371c"
# NUM_THREADS sizes the workspace table independently of the build machine.
# USE_THREAD stays off: only FAISS is allowed to create a worker team.
OPTIONS = (
    "-DUSE_LOCKING=ON",
    "-DUSE_THREAD=OFF",
    "-DNUM_THREADS=64",
    "-DTARGET=GENERIC",
    "-DDYNAMIC_ARCH=OFF",
    "-DUSE_OPENMP=OFF",
    "-DNO_AFFINITY=ON",
)
EXPECTED = {
    "config": (
        "OpenBLAS 0.3.33 NO_LAPACK NO_LAPACKE NO_AFFINITY "
        "USE_LOCKING generic SINGLE_THREADED"
    ),
    "core": "generic",
    "parallel": 0,
    "threads": 1,
}


def recipe(platform="windows"):
    require(platform in ("windows", "linux"), "Unexpected OpenBLAS platform")
    options = list(OPTIONS)
    if platform == "linux":
        # Keep the locked Linux manifest's dynamic CPU dispatch.
        options.remove("-DTARGET=GENERIC")
        options[options.index("-DDYNAMIC_ARCH=OFF")] = "-DDYNAMIC_ARCH=ON"
        options.append("-DNUM_PARALLEL=1")
    return {
        "version": "0.3.33",
        "portTree": PORT_TREE,
        "cmakeOptions": options,
    }


def triplet_options(platform="windows"):
    return (
        '\nif(PORT STREQUAL "openblas")\n'
        "  list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS\n"
        + "".join(
            f"    {option}\n" for option in recipe(platform)["cmakeOptions"]
        )
        + "  )\nendif()\n"
    )


def _read_dll(path):
    # Search only this DLL's directory and System32. Resolve the actual
    # module handle, since a requested path by itself is not load evidence.
    dll = ctypes.CDLL(str(path), winmode=0x00000100 | 0x00000800)
    module = ctypes.create_unicode_buffer(32768)
    size = ctypes.windll.kernel32.GetModuleFileNameW(
        ctypes.c_void_p(dll._handle), module, len(module)
    )
    require(
        0 < size < len(module) and Path(module.value).samefile(path),
        "Loaded a different OpenBLAS DLL",
    )
    dll.openblas_get_config.restype = ctypes.c_char_p
    dll.openblas_get_corename.restype = ctypes.c_char_p
    # The config export returns a shared buffer. Copy it before any other call.
    return {
        "config": dll.openblas_get_config().decode("ascii"),
        "core": dll.openblas_get_corename().decode("ascii"),
        "parallel": dll.openblas_get_parallel(),
        "threads": dll.openblas_get_num_threads(),
    }


def check_identity(record, checksum):
    require(
        isinstance(checksum, str)
        and re.fullmatch("[0-9a-f]{64}", checksum)
        and isinstance(record, dict)
        and type(record.get("parallel")) is int
        and type(record.get("threads")) is int
        and record == {**EXPECTED, "sha256": checksum},
        "Expected the locked generic single-threaded OpenBLAS with USE_LOCKING",
    )


def probe(path):
    # Keep the build process free of loaded DLLs during directory isolation.
    path = path.resolve(strict=True)
    checksum = sha256(path)
    result = subprocess.check_output(
        [sys.executable, "-B", Path(__file__).resolve(), path]
    )
    record = {**json.loads(result), "sha256": checksum}
    check_identity(record, sha256(path))
    return record


def check_metadata(info, checksum):
    require(
        info.get("dependencyRecipe", {}).get("openblas") == recipe(),
        "Wrong OpenBLAS dependency recipe",
    )
    check_identity(info.get("vocabOpenBLAS"), checksum)


def check_loaded(root, mapped):
    expected = (root / "bin/openblas.dll").resolve(strict=True)
    actual = {
        Path(p).resolve()
        for p in mapped
        if Path(p).name.casefold() == "openblas.dll"
    }
    require(actual == {expected}, "Retriever did not load the bundled OpenBLAS")


def check_report(info, report):
    require(
        CHECK in report.get("checks", [])
        and "vocabOpenBLAS" in info
        and report.get("vocabOpenBLAS") == info["vocabOpenBLAS"],
        "Missing or inconsistent OpenBLAS acceptance",
    )


if __name__ == "__main__":
    print(json.dumps(_read_dll(Path(sys.argv[1]))))
