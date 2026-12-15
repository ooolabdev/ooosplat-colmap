# SPDX-License-Identifier: BSD-3-Clause
"""One pinned platform edit in a separate, fully verified COLMAP tree."""

import io
import ntpath
import re
import subprocess
import tarfile
from pathlib import Path

from common import canonical_path, require, safe_member, sha256
from config import canonical_bytes, checked_patch_path, sha256_bytes

VERSION_FILE = "src/colmap/util/version.cc"


def apply_exact(original, diff, patch):
    """Apply just this single-file unified diff, without offsets or fuzz."""
    require(sha256_bytes(diff) == patch["patchSha256"], "Source patch changed")
    require(
        sha256_bytes(original) == patch["beforeSha256"],
        "Wrong COLMAP source before patch",
    )
    name = patch["file"].encode()
    lines = diff.splitlines(keepends=True)
    require(
        lines[:2] == [b"--- a/" + name + b"\n", b"+++ b/" + name + b"\n"],
        "Unexpected source patch target",
    )
    source = original.splitlines(keepends=True)
    output = []
    cursor = 0
    i = 2
    while i < len(lines):
        match = re.fullmatch(rb"@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n", lines[i])
        require(match, "Expected exact source patch hunk")
        start, old, dest, new = map(int, match.groups())
        require(cursor < start <= len(source), "Out-of-order patch hunk")
        output.extend(source[cursor : start - 1])
        require(len(output) == dest - 1, "Wrong patch output offset")
        cursor = start - 1
        i += 1
        while i < len(lines) and lines[i][:1] in (b" ", b"-", b"+"):
            op, data = lines[i][:1], lines[i][1:]
            if op != b"+":
                require(
                    cursor < len(source) and source[cursor] == data,
                    "Source patch context mismatch",
                )
                cursor += 1
            if op != b"-":
                output.append(data)
            i += 1
        require(
            cursor == start - 1 + old and len(output) == dest - 1 + new,
            "Wrong source patch hunk size",
        )
    result = b"".join(output + source[cursor:])
    require(
        sha256_bytes(result) == patch["afterSha256"],
        "Wrong COLMAP source after patch",
    )
    return result


def stage_source(upstream, stage, profile, platform="windows"):
    """Export Git objects, independent of Windows checkout CRLF conversion."""
    patch = profile.source_patch(platform)
    diff = checked_patch_path(
        profile.root, patch["patch"], patch["patchSha256"]
    ).read_bytes()
    require(not stage.exists(), "Patched source directory must be fresh")
    archive = subprocess.check_output(
        [
            "git",
            "-C",
            upstream,
            "-c",
            "core.autocrlf=false",
            "archive",
            "--format=tar",
            patch["upstreamCommit"],
        ]
    )
    stage.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        for member in tree:
            if member.isdir():
                continue
            require(member.isfile(), "Unexpected upstream link or special file")
            target = stage / safe_member(member.name)
            content = tree.extractfile(member).read()
            if member.name == patch["file"]:
                content = apply_exact(content, diff, patch)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
    check_stage(stage, patch, configured=False)


def check_stage(stage, patch, *, configured):
    files = {}
    require(stage.resolve() == stage.absolute(), "Redirected source root")
    for path in stage.rglob("*"):
        require(
            not path.is_symlink() and not path.is_junction(),
            "Unexpected link in staged source",
        )
        if path.is_file():
            name = path.relative_to(stage).as_posix()
            if configured and name == VERSION_FILE:
                # CMake writes version.cc into the source directory and may
                # use native newlines. Only this exact generated file is valid.
                digest = sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
                require(digest == patch["versionSha256"], "Wrong version.cc")
            else:
                files[name] = sha256(path)
    require(
        not configured or (stage / VERSION_FILE).is_file(),
        "Missing generated version.cc",
    )
    require(
        files.get(patch["file"]) == patch["afterSha256"]
        and sha256_bytes(canonical_bytes(files)) == patch["stagedTreeSha256"],
        "Patched COLMAP source tree mismatch",
    )


def check_configuration(stage, patch, cache, compilations, link, prefix):
    """Audit the selected CMake tree and actual expanded Ninja commands."""

    def normalized(path):
        return canonical_path(str(path), "windows").replace("\\", "/")

    require(
        normalized(cache.get("CMAKE_HOME_DIRECTORY", "")) == normalized(stage)
        and cache.get("OPENMP_ENABLED") == "ON",
        "Wrong CMake source or missing OpenMP",
    )
    build_dirs = set()
    for obj, source in (
        ("colmap_retrieval.dir/visual_index.cc.obj", stage / patch["file"]),
        (
            "faiss.dir/indexivf.cpp.obj",
            Path(cache["faiss_SOURCE_DIR"]) / "faiss/IndexIVF.cpp",
        ),
    ):
        rules = [
            c
            for c in compilations
            if normalized(c["output"]).endswith("/" + obj)
        ]
        require(len(rules) == 1, f"Missing or ambiguous compile rule: {obj}")
        rule = rules[0]
        build_dirs.add(normalized(rule["directory"]))
        command = rule["command"].replace("\\", "/").casefold()
        require(
            normalized(ntpath.join(rule["directory"], rule["file"]))
            == normalized(source)
            and normalized(source) in command
            and re.search(r"(?:^|\s)[/-]openmp(?:\s|$)", command),
            f"Wrong source or OpenMP flags: {obj}",
        )
    # The same Ninja graph also emits AVX and SVE variants. Compiling
    # IndexIVF.cpp for the generic target does not mean we linked that target.
    require(len(build_dirs) == 1, "Inconsistent Ninja build directories")
    root = build_dirs.pop()
    # Ninja wraps the CMake link and the vcpkg post-build command in a
    # single cmd /C "... && ...". Only the MSVC linker takes library inputs.
    invocations = re.findall(
        r'(?:^|\s)(?:"(?:[^"]*[/\\])?link\.exe"|(?:[^\s"]*[/\\])?link\.exe)'
        r"\s+([^&|]+)",
        link,
        re.IGNORECASE,
    )
    require(len(invocations) == 1, "Expected a single MSVC linker command")
    libraries = {
        normalized(ntpath.join(root, token.strip('"')))
        for token in re.findall(r'"[^"]+"|\S+', invocations[0])
        if token.strip('"').casefold().endswith(".lib")
    }
    require(
        normalized(prefix / "lib/openblas.lib") in libraries,
        "Expected the locked OpenBLAS link input",
    )
    require(
        {
            lib
            for lib in libraries
            if ntpath.basename(lib).startswith(("faiss", "colmap_retrieval"))
        }
        == {
            f"{root}/_deps/faiss-build/faiss/faiss.lib",
            f"{root}/src/colmap/retrieval/colmap_retrieval.lib",
        },
        "Expected only the audited FAISS and COLMAP retrieval link inputs",
    )
