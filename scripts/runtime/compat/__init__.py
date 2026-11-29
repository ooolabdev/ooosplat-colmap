# SPDX-License-Identifier: BSD-3-Clause
"""Explicitly supported upstream interfaces; never infer an unknown version."""

from . import colmap_4_2, colmap_4_3_dev_hip


def get_adapter(name, version):
    adapters = {
        "colmap_4_2": colmap_4_2,
        "colmap_4_3_dev_hip": colmap_4_3_dev_hip,
    }
    adapter = adapters.get(name)
    if adapter is None or not adapter.supports_version(version):
        raise RuntimeError(
            f"Unsupported COLMAP compatibility adapter {name!r} for {version!r}"
        )
    return adapter
