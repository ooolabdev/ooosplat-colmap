# SPDX-License-Identifier: BSD-3-Clause
"""Interfaces checked against the official 4.3.0.dev0 HIP source profile."""

import re
import sqlite3
import struct
from contextlib import closing

from .colmap_4_2 import (
    FocalCamera,
    connect,
    require,
)
from .colmap_4_2 import (
    check_loop_retrieval as check_loop_retrieval,
)
from .colmap_4_2 import (
    cpu_bundle_options as cpu_bundle_options,
)
from .colmap_4_2 import (
    cpu_extraction_options as cpu_extraction_options,
)
from .colmap_4_2 import (
    cpu_mapper_options as cpu_mapper_options,
)
from .colmap_4_2 import (
    cpu_matching_options as cpu_matching_options,
)
from .colmap_4_2 import (
    mask_options as mask_options,
)
from .colmap_4_2 import (
    offline_loop_options as offline_loop_options,
)
from .colmap_4_2 import (
    read_keypoints as read_keypoints,
)
from .colmap_4_2 import (
    read_verified_pairs as read_verified_pairs,
)
from .colmap_4_2 import (
    verified_geometry_count as verified_geometry_count,
)
from .colmap_4_2 import (
    verify_source_version as verify_source_version,
)


def supports_version(version):
    return version == "4.3.0.dev0"


def required_cmake_features(lock, platform):
    require(platform in ("windows", "linux"), "HIP requires Windows or Linux")
    return {
        **{name: "OFF" for name in lock["disabledFeatures"]},
        "CUDA_ENABLED": "OFF",
        "HIP_ENABLED": "ON",
        "CASPAR_ENABLED": "OFF",
        "CASPAR_USE_DOUBLE": "OFF",
    }


def cmake_flags(lock, platform):
    return [
        f"-D{name}={value}"
        for name, value in required_cmake_features(lock, platform).items()
    ] + ["-DCCACHE_ENABLED=ON", "-DFETCH_BOOST=OFF"]


def check_cmake_features(cache, lock, platform):
    for name, expected in required_cmake_features(lock, platform).items():
        require(cache.get(name) == expected, f"Wrong {name}")


def check_executable_help(text, lock, platform):
    match = re.search(r"\bCommit ([0-9a-f]{7,40})\b", text)
    require(
        re.search(
            r"\bCOLMAP " + re.escape(lock["colmapVersion"]) + r"(?![\w.])", text
        )
        and match
        and lock["upstreamCommit"].startswith(match.group(1)),
        "Executable version/source identity mismatch",
    )
    require(
        "with HIP" in text and "with CUDA" not in text,
        "Executable HIP capability mismatch",
    )


def check_bundle_help(text, platform):
    require(
        "BundleAdjustmentCaspar." not in text,
        "Executable must not contain Caspar",
    )


def source_license(source):
    return source / "LICENSE"


def expected_calibration_source(case, prior):
    return (
        "USER"
        if case == "explicit-precedence"
        else "EXIF"
        if prior
        else "GUESS"
    )


def read_focal_camera(database):
    """The locked 4.3 database uses (camera_id, source), not the 4.2 prior bit.

    See the upstream CameraSource enum and ImageReader::Next. Fresh feature
    extraction produces exactly one camera with USER, GUESS, or EXIF source;
    do not silently pick a later reconstruction calibration or guess a schema.
    """
    try:
        with closing(connect(database)) as db:
            rows = db.execute(
                "SELECT model,width,height,params,source FROM cameras"
            ).fetchall()
            features = db.execute("SELECT SUM(rows) FROM keypoints").fetchone()[
                0
            ]
    except sqlite3.Error as error:
        raise RuntimeError(
            f"Unsupported COLMAP 4.3 camera database schema: {error}"
        ) from error
    require(
        len(rows) == 1,
        "Fresh focal validation requires exactly one camera calibration",
    )
    model, width, height, blob, source = rows[0]
    require(
        model == 2 and isinstance(blob, bytes) and len(blob) == 32,
        "Unexpected COLMAP 4.3 SIMPLE_RADIAL camera schema",
    )
    names = {1: "USER", 2: "GUESS", 3: "EXIF"}
    require(
        source in names, "Unexpected COLMAP 4.3 image extraction CameraSource"
    )
    return FocalCamera(
        width,
        height,
        struct.unpack("<4d", blob),
        int(source in (1, 3)),
        features,
        names[source],
    )
