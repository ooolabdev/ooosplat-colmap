# SPDX-License-Identifier: BSD-3-Clause
"""Optional real-device HIP SIFT and matching acceptance (no publication)."""

import argparse
import ctypes
import json
import os
import platform as host
import shutil
from pathlib import Path

from config import load_profile

GPU_VISIBILITY_VARIABLES = (
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    # HIP on AMD also honors the CUDA-compatible visibility variable.
    "CUDA_VISIBLE_DEVICES",
)


def unmask_gpu_devices(env):
    for key in GPU_VISIBILITY_VARIABLES:
        env.pop(key, None)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    root = args.package.resolve()
    metadata = json.loads((root / "BUILD-INFO.json").read_text(encoding="utf8"))
    profile = load_profile(profile_id=metadata["profileId"])
    if not profile.experimental:
        raise RuntimeError("Select an experimental HIP runtime package")
    os.environ["COLMAP_RUNTIME_PROFILE"] = profile.id

    # Import only after binding the exact profile contained in the package.
    import hip
    from common import ADAPTER, require, verify_checksums, write_json
    from smoke import (
        check_mask,
        execute,
        images,
        inspect_package,
        sanitized_env,
    )

    platform = {"Windows": "windows", "Linux": "linux"}.get(host.system())
    require(platform in profile.platforms, "Unsupported HIP validation host")
    inspect_package(root, platform)
    verify_checksums(root)
    require(args.gpu_index >= 0, "Select a non-negative GPU device index")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)

    # Give the HIP runtime the package's relocated dependencies, not an SDK.
    # AMD documents the Windows HIP runtime as a driver-supplied DLL.
    unmask_gpu_devices(os.environ)
    if platform == "windows":
        dll_search = os.add_dll_directory(str(root / "bin"))
        runtime = ctypes.CDLL(hip.WINDOWS_DRIVER_RUNTIME)
    else:
        dll_search = None
        runtime = ctypes.CDLL(str(root / "lib/libamdhip64.so.7"))
    try:
        count = ctypes.c_int()
        version = ctypes.c_int()
        name = ctypes.create_string_buffer(256)
        require(
            runtime.hipGetDeviceCount(ctypes.byref(count)) == 0
            and args.gpu_index < count.value,
            "No usable AMD HIP device at the selected index",
        )
        require(
            runtime.hipRuntimeGetVersion(ctypes.byref(version)) == 0,
            "Cannot identify actual HIP runtime",
        )
        require(
            runtime.hipDeviceGetName(name, len(name), args.gpu_index) == 0,
            "Cannot identify AMD GPU",
        )
    finally:
        if dll_search is not None:
            dll_search.close()

    env = unmask_gpu_devices(sanitized_env(platform))
    exe = root / "bin" / ("colmap.exe" if platform == "windows" else "colmap")
    loaded = set()
    calls = []

    def cli(command, *options):
        output, mapped = execute(
            exe,
            [command, *options],
            root,
            env,
            work / f"{len(calls):02}-{command}.log",
            platform,
        )
        loaded.update(mapped)
        calls.append(command)
        return output

    def gpu_options(options, namespace):
        result = list(options)
        result[result.index(f"--{namespace}.use_gpu") + 1] = "1"
        return result + [f"--{namespace}.gpu_index", str(args.gpu_index)]

    inputs = work / "中文 GPU images"
    masks = images(inputs)
    database = work / "features.db"
    extraction = gpu_options(
        ADAPTER.cpu_extraction_options("PINHOLE", "600,600,320,240"),
        "FeatureExtraction",
    )
    text = cli(
        "feature_extractor",
        "--database_path",
        database,
        "--image_path",
        inputs,
        *extraction,
    )
    require(
        "Creating SIFT GPU feature extractor" in text
        and "Creating SIFT CPU feature extractor" not in text,
        "HIP feature extraction did not actually use GPU SIFT",
    )
    original = ADAPTER.read_keypoints(database, "rgba.png")
    masked_input = work / "rgba-only"
    masked_input.mkdir()
    shutil.copy2(inputs / "rgba.png", masked_input / "rgba.png")
    masked_database = work / "masked.db"
    cli(
        "feature_extractor",
        "--database_path",
        masked_database,
        "--image_path",
        masked_input,
        *extraction,
        *ADAPTER.mask_options(masks),
    )
    check_mask(original, ADAPTER.read_keypoints(masked_database, "rgba.png"))
    matching = gpu_options(ADAPTER.cpu_matching_options(), "FeatureMatching")
    text = cli("exhaustive_matcher", "--database_path", database, *matching)
    require(
        "Creating SIFT GPU feature matcher" in text
        and "Creating SIFT CPU feature matcher" not in text,
        "HIP matching did not actually use GPU SIFT",
    )
    verified = ADAPTER.verified_geometry_count(database)
    require(verified > 0, "No HIP SIFT verified image pairs")
    sparse = work / "sparse"
    sparse.mkdir()
    cli(
        "mapper",
        "--database_path",
        database,
        "--image_path",
        inputs,
        "--output_path",
        sparse,
        *ADAPTER.cpu_mapper_options(
            min_num_matches=10, init_min_num_inliers=15, init_min_tri_angle=1
        ),
    )
    models = [p for p in sparse.iterdir() if p.is_dir()]
    require(models, "No sparse model using HIP SIFT and Ceres CPU")
    cli("model_analyzer", "--path", models[0])
    report = {
        "passed": True,
        **profile.identity(),
        "gpuIndex": args.gpu_index,
        "gpuName": name.value.decode(errors="replace"),
        "hipRuntimeVersion": version.value,
        "gpuCount": count.value,
        "testedSystem": host.platform(),
        "verifiedPairs": verified,
        "hipSift": "已验证",
        "casparBA": "不适用",
        "loadedFiles": sorted(loaded),
        "commands": calls,
    }
    write_json(work / "hip-gpu-acceptance.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
