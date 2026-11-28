# SPDX-License-Identifier: BSD-3-Clause
"""Select the exact OpenImageIO source repair without modifying COLMAP."""

import re
import shutil
from pathlib import Path

from common import (
    HERE,
    LOCK,
    canonical_path,
    read_json,
    require,
    run,
    sha256,
    write_json,
)


def patch_identity(platform):
    require(
        platform in ("windows", "linux", "macos"), "Unknown OpenImageIO target"
    )
    return dict(LOCK["openImageIOPatch"]["vcpkg"])


def patch_file(platform):
    identity = patch_identity(platform)
    path = HERE / identity["patch"]
    require(
        path.is_file() and sha256(path) == identity["patchSha256"],
        "OpenImageIO XMP focal-length patch is missing or changed",
    )
    return path


def create_overlay(original, overlays):
    """Keep all original port features and patches; append only this repair."""
    identity = patch_identity("windows")
    source = patch_file("windows")
    original = Path(original)
    manifest = read_json(original / "vcpkg.json")
    require(
        manifest.get("name") == "openimageio"
        and manifest.get("version") == identity["version"]
        and manifest.get("port-version") == identity["basePortVersion"],
        "Unexpected base OpenImageIO port version",
    )
    recipe = (original / "portfile.cmake").read_text(encoding="utf-8")
    require(
        recipe.count("set(PATCHES\n") == 1
        and recipe.count("PATCHES ${PATCHES}") == 1
        and f"SHA512 {identity['sourceSha512']}" in recipe,
        "Unexpected OpenImageIO port recipe",
    )
    target = Path(overlays) / "openimageio"
    require(not target.exists(), "OpenImageIO overlay must be fresh")
    shutil.copytree(original, target)
    shutil.copy2(source, target / source.name)
    (target / "portfile.cmake").write_text(
        recipe.replace("set(PATCHES\n", f"set(PATCHES\n    {source.name}\n", 1),
        encoding="utf-8",
        newline="\n",
    )
    manifest["port-version"] = identity["portVersion"]
    write_json(target / "vcpkg.json", manifest)
    require(
        sha256(target / source.name) == identity["patchSha256"],
        "Copied OpenImageIO patch digest mismatch",
    )
    return target.parent


def prepare_vcpkg_overlay(vcpkg, overlays):
    identity = patch_identity("windows")
    prefix = ["git", "-C", vcpkg]
    require(
        run([*prefix, "rev-parse", "HEAD"]).strip() == LOCK["vcpkgCommit"],
        "Wrong vcpkg checkout for the OpenImageIO overlay",
    )
    require(
        run([*prefix, "rev-parse", "HEAD:ports/openimageio"]).strip()
        == identity["basePortTree"]
        and not run(
            [*prefix, "status", "--porcelain", "--", "ports/openimageio"]
        ).strip(),
        "Base OpenImageIO port is not the locked, clean upstream tree",
    )
    return create_overlay(Path(vcpkg) / "ports/openimageio", overlays)


def installed_port(status, triplet):
    identity = patch_identity("windows")
    records = []
    for stanza in status.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1)
            for line in stanza.splitlines()
            if ": " in line and not line.startswith(" ")
        )
        if (
            fields.get("Package") == "openimageio"
            and fields.get("Architecture") == triplet
            and "Feature" not in fields
        ):
            records.append(fields)
    require(len(records) == 1, "Missing/ambiguous installed OpenImageIO port")
    record = records[0]
    require(
        record.get("Version") == identity["version"]
        and record.get("Port-Version") == str(identity["portVersion"])
        and record.get("Status") == "install ok installed"
        and record.get("Abi"),
        "vcpkg did not install the patched OpenImageIO port",
    )
    return {
        "version": record["Version"],
        "portVersion": int(record["Port-Version"]),
        "abi": record["Abi"],
        "triplet": triplet,
    }


def check_configuration(cache, expected_dir, platform):
    require(
        canonical_path(cache.get("OpenImageIO_DIR", ""), platform)
        == canonical_path(str(expected_dir), platform),
        "CMake selected an unpatched OpenImageIO package",
    )


def check_link_commands(commands, prefix, platform):
    # Audit actual linker input paths, including versioned shared libraries
    # and the static archives used by the Linux triplet. Every OIIO input
    # must originate in the selected, patched dependency prefix.
    lib = r"(?:lib)?OpenImageIO(?:_Util)?(?:\.[0-9]+)*\.(?:lib|a|so|dylib)(?:\.[0-9]+)*"
    found = re.findall(
        rf'"([^"\r\n]*[/\\]{lib})"|([^\s";]*[/\\]{lib})',
        commands,
        re.I,
    )
    paths = sorted({a or b for a, b in found})
    require(
        any(
            re.search(r"[/\\](?:lib)?OpenImageIO(?:\.|$)", p, re.I)
            for p in paths
        ),
        "Actual link commands lack OpenImageIO",
    )
    expected = (
        canonical_path(str(prefix), platform).replace("\\", "/").rstrip("/")
    )
    for path in paths:
        selected = canonical_path(path, platform).replace("\\", "/")
        require(
            selected.startswith(expected + "/"),
            f"Actual link uses an unpatched OpenImageIO: {path}",
        )
    return paths


def check_provenance(info, platform):
    require(
        info.get("openImageIOPatch") == patch_identity(platform),
        "Missing/wrong OpenImageIO focal-length patch provenance",
    )
