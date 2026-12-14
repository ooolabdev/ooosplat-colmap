# SPDX-License-Identifier: BSD-3-Clause
"""COLMAP 4.2 CLI, CMake and SQLite interface details.

Acceptance criteria live in the callers, independently of these wire formats.
"""

import re
import sqlite3
import struct
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def supports_version(version):
    return (
        isinstance(version, str)
        and re.fullmatch(r"4\.2\.\d+", version) is not None
    )


def source_license(source):
    return source / "COPYING.txt"


def verify_source_version(source, lock):
    versions = re.findall(
        r'^\s*set\(\s*COLMAP_VERSION\s+"([^"]+)"\s*\)',
        (Path(source) / "CMakeLists.txt").read_text(encoding="utf-8"),
        re.M,
    )
    require(
        versions == [lock["colmapVersion"]],
        f"Unexpected COLMAP source version: {versions!r}; expected {lock['colmapVersion']}",
    )


def required_cmake_features(lock, platform):
    enabled = "OFF" if platform == "macos" else "ON"
    return {
        **{name: "OFF" for name in lock["disabledFeatures"]},
        "CUDA_ENABLED": enabled,
        "CASPAR_ENABLED": enabled,
        "CASPAR_USE_DOUBLE": "OFF",
    }


def cmake_flags(lock, platform):
    options = {
        **required_cmake_features(lock, platform),
        "COLMAP_HASH_MAP_BACKEND": "STD",
        "CCACHE_ENABLED": "ON",
        "HIP_ENABLED": "OFF",
    }
    return [f"-D{name}={value}" for name, value in options.items()]


def check_cmake_features(cache, lock, platform):
    for name, expected in required_cmake_features(lock, platform).items():
        message = (
            "Caspar must be single precision"
            if name == "CASPAR_USE_DOUBLE"
            else f"Feature must be OFF: {name}"
            if name in lock["disabledFeatures"]
            else f"Wrong {name}"
        )
        require(cache.get(name) == expected, message)


def check_executable_help(text, lock, platform):
    version = re.escape(lock["colmapVersion"])
    require(
        re.search(rf"\bCOLMAP {version}(?![\w.])", text)
        and lock["upstreamCommit"][:7] in text,
        "Executable version/source identity mismatch",
    )
    require(
        ("with CUDA" in text) is (platform != "macos"),
        "Executable CUDA capability mismatch",
    )


def check_bundle_help(text, platform):
    require(
        ("BundleAdjustmentCaspar." in text) is (platform != "macos"),
        "Executable Caspar capability mismatch",
    )


def cpu_extraction_options(
    camera_model,
    camera_params=None,
    *,
    max_image_size=None,
    max_num_features=None,
):
    args = ["--ImageReader.camera_model", camera_model]
    if camera_params is not None:
        args += ["--ImageReader.camera_params", camera_params]
    args += [
        "--ImageReader.single_camera",
        "1",
        "--FeatureExtraction.use_gpu",
        "0",
        "--FeatureExtraction.num_threads",
        "1",
    ]
    if max_image_size is not None:
        args += ["--FeatureExtraction.max_image_size", str(max_image_size)]
    if max_num_features is not None:
        args += ["--SiftExtraction.max_num_features", str(max_num_features)]
    return args


def cpu_matching_options():
    return [
        "--FeatureMatching.use_gpu",
        "0",
        "--FeatureMatching.num_threads",
        "1",
    ]


def mask_options(mask_path):
    return ["--ImageReader.mask_path", mask_path]


def offline_loop_options(vocabulary, *, num_threads=1):
    return [
        *cpu_matching_options(),
        "--SequentialMatching.overlap",
        "1",
        "--SequentialMatching.quadratic_overlap",
        "0",
        "--SequentialMatching.loop_detection",
        "1",
        "--SequentialMatching.loop_detection_period",
        "1",
        "--SequentialMatching.loop_detection_min_index_distance",
        "2",
        "--SequentialMatching.loop_detection_num_images",
        "6",
        "--SequentialMatching.loop_detection_max_num_features",
        "1500",
        "--SequentialMatching.num_threads",
        str(num_threads),
        "--SequentialMatching.vocab_tree_path",
        vocabulary,
    ]


def check_loop_retrieval(text):
    require(
        "Generating image pairs with vocabulary tree" in text,
        "Vocabulary retrieval did not run",
    )


def cpu_mapper_options(
    *, min_num_matches, init_min_num_inliers, init_min_tri_angle
):
    return [
        "--Mapper.ba_use_gpu",
        "0",
        "--Mapper.ba_local_backend",
        "CERES",
        "--Mapper.ba_global_backend",
        "CERES",
        "--Mapper.num_threads",
        "1",
        "--Mapper.min_num_matches",
        str(min_num_matches),
        "--Mapper.init_min_num_inliers",
        str(init_min_num_inliers),
        "--Mapper.init_min_tri_angle",
        str(init_min_tri_angle),
    ]


def cpu_bundle_options():
    return [
        "--BundleAdjustment.backend",
        "CERES",
        "--BundleAdjustmentCeres.use_gpu",
        "0",
    ]


def connect(database):
    """Read the exact database produced by the executable, never create one."""
    return sqlite3.connect(
        Path(database).resolve().as_uri() + "?mode=ro", uri=True
    )


@dataclass(frozen=True)
class FocalCamera:
    width: int
    height: int
    params: tuple[float, ...]
    prior: int
    features: int | None
    calibration_source: str | None = None


def expected_calibration_source(case, prior):
    # 4.2 persists only the boolean prior, not its origin.
    return None


def read_focal_camera(database):
    try:
        with closing(connect(database)) as db:
            rows = db.execute(
                "SELECT model,width,height,params,prior_focal_length FROM cameras"
            ).fetchall()
            features = db.execute("SELECT SUM(rows) FROM keypoints").fetchone()[
                0
            ]
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Unsupported COLMAP 4.2 camera database schema: {error}"
        ) from error
    require(
        len(rows) == 1,
        "Focal validation requires exactly one freshly initialized camera",
    )
    model, width, height, blob, prior = rows[0]
    require(
        model == 2 and isinstance(blob, bytes) and len(blob) == 32,
        "Unexpected SIMPLE_RADIAL camera schema",
    )
    require(prior in (0, 1), "Unexpected COLMAP 4.2 focal prior value")
    return FocalCamera(
        width, height, struct.unpack("<4d", blob), prior, features
    )


def read_keypoints(database, image):
    try:
        with closing(connect(database)) as db:
            row = db.execute(
                "SELECT k.rows,k.cols,k.data FROM keypoints k JOIN images i ON k.image_id=i.image_id WHERE i.name=?",
                (image,),
            ).fetchone()
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Unsupported COLMAP 4.2 keypoint schema: {error}"
        ) from error
    require(
        row and row[0] > 0 and row[1] >= 2, f"No CPU SIFT keypoints: {image}"
    )
    require(
        isinstance(row[2], bytes) and len(row[2]) == 4 * row[0] * row[1],
        f"Invalid keypoint matrix: {image}",
    )
    return [v[:2] for v in struct.iter_unpack("<" + "f" * row[1], row[2])]


def read_verified_pairs(database):
    # The 4.2 database encodes pair IDs with int32_t::max().
    try:
        with closing(connect(database)) as db:
            ordered = [
                row[0]
                for row in db.execute(
                    "SELECT image_id FROM images ORDER BY name"
                )
            ]
            pairs = [
                row[0]
                for row in db.execute(
                    "SELECT pair_id FROM two_view_geometries WHERE rows>0"
                )
            ]
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Unsupported COLMAP 4.2 match database schema: {error}"
        ) from error
    return ordered, [divmod(pair, 2147483647) for pair in pairs]


def verified_geometry_count(database):
    try:
        with closing(connect(database)) as db:
            return db.execute(
                "SELECT COUNT(*) FROM two_view_geometries WHERE rows>0"
            ).fetchone()[0]
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Unsupported COLMAP 4.2 geometry database schema: {error}"
        ) from error
