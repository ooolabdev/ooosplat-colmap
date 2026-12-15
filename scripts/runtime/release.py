# SPDX-License-Identifier: BSD-3-Clause
"""Validate an existing build's archives; publication requires --publish."""

import argparse
import hashlib
import json
import os
import re
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import build_route
import hip
import vocab_blas
import vocab_smoke
import vocab_unix
from common import (
    LOCK,
    PLATFORMS,
    PROFILE,
    read_json,
    require,
    run,
    safe_member,
    sha256,
    write_json,
)
from focal_smoke import CHECK as FOCAL_CHECK
from focal_smoke import check_report as check_focal_report
from oiio_patch import check_provenance as check_oiio_provenance

CHECKS = {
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
}


def api(repo, path, *, payload=None, missing=False):
    token = os.environ.get("GH_TOKEN")
    require(
        token,
        "The maintainer workflow needs GH_TOKEN; public Release downloads do not",
    )
    request = urllib.request.Request(
        "https://api.github.com/repos/" + repo + "/" + path,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        data=json.dumps(payload).encode() if payload is not None else None,
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404 and missing:
            return None
        raise RuntimeError(
            f"GitHub API rejected {path}: HTTP {error.code}"
        ) from error


def check_archive_checksums(container, files):
    require("SHA256SUMS" in files, "Archive lacks internal SHA256SUMS")
    require(len(files) == len(set(files)), "Duplicate archive entries")
    lines = []
    hashes = {}
    lengths = {}
    opener = (
        container.open
        if isinstance(container, zipfile.ZipFile)
        else container.extractfile
    )
    for name in sorted(files):
        if Path(name).name == "SHA256SUMS":
            continue
        checksum = hashlib.sha256()
        length = 0
        with opener(name) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
                length += len(block)
        lines.append(f"{checksum.hexdigest()}  {name}")
        hashes[name] = checksum.hexdigest()
        lengths[name] = length
    with opener("SHA256SUMS") as stream:
        expected = stream.read().decode("utf-8").splitlines()
    require(expected == lines, "Archive internal file set / checksum mismatch")
    vocabulary = LOCK["offlineVocabulary"]
    require(
        hashes.get(vocabulary["path"]) == vocabulary["sha256"]
        and lengths.get(vocabulary["path"]) == vocabulary["bytes"],
        "Release archive lacks the locked offline vocabulary tree",
    )
    if PROFILE.experimental:
        platform = (
            "windows" if isinstance(container, zipfile.ZipFile) else "linux"
        )
        for entry in hip.device_entries(LOCK, platform):
            name = hip.device_archive_path(entry)
            require(
                hashes.get(name) == entry["sha256"]
                and lengths.get(name) == entry["bytes"],
                f"Release archive lacks locked HIP device data: {name}",
            )
        for entry in LOCK["hip"]["runtimeSupportFiles"][platform]:
            name = entry["archivePath"]
            require(
                hashes.get(name) == entry["sha256"]
                and lengths.get(name) == entry["bytes"],
                f"Release archive lacks locked HIP runtime support data: {name}",
            )
    return hashes


def archive_metadata(archive, platform):
    require(
        zipfile.is_zipfile(archive) == (platform == "windows"),
        "Archive contents do not match the declared platform",
    )
    if platform == "windows":
        with zipfile.ZipFile(archive) as container:
            names = container.namelist()
            for entry in container.infolist():
                safe_member(entry.filename)
                require(
                    (entry.external_attr >> 16) & 0o170000 != 0o120000,
                    "ZIP contains a symlink",
                )
            hashes = check_archive_checksums(
                container,
                [i.filename for i in container.infolist() if not i.is_dir()],
            )
            require(
                names.count("BUILD-INFO.json") == 1
                and "bin/colmap.exe" in names,
                "Wrong ZIP layout",
            )
            data = container.read("BUILD-INFO.json")
            if patch := PROFILE.source_patch("windows"):
                with container.open("bin/colmap.exe") as stream:
                    vocab_smoke.check_executable(stream, patch)
                require(
                    [n for n in hashes if n.casefold() == "bin/openblas.dll"]
                    == ["bin/openblas.dll"],
                    "Missing or ambiguous OpenBLAS DLL",
                )
                vocab_blas.check_metadata(
                    json.loads(data), hashes["bin/openblas.dll"]
                )
    else:
        with tarfile.open(archive, "r:xz") as container:
            members = container.getmembers()
            for member in members:
                safe_member(member.name)
                if member.issym() or member.islnk():
                    safe_member(member.linkname)
            hashes = check_archive_checksums(
                container, [m.name for m in members if not m.isdir()]
            )
            require(
                sum(m.name == "BUILD-INFO.json" for m in members) == 1
                and any(m.name == "bin/colmap" for m in members),
                "Wrong tar layout",
            )
            data = container.extractfile("BUILD-INFO.json").read()
            if patch := PROFILE.source_patch(platform):
                with container.extractfile("bin/colmap") as stream:
                    vocab_smoke.check_executable(stream, patch)
                vocab_unix.check_metadata(
                    json.loads(data), hashes["bin/colmap"]
                )
    return json.loads(data), hashlib.sha256(data).hexdigest()


def validate_manifests(
    directory, repo, run_id, attempt, script_commit, revision
):
    require(
        revision == LOCK["runtimeRevision"],
        "Revision must match the built lock file",
    )
    manifests = list(Path(directory).rglob("*.manifest.json"))
    require(
        len(manifests) == len(PROFILE.platforms),
        f"Release requires exactly {len(PROFILE.platforms)} verified platform manifests",
    )
    seen = set()
    profile_modes = set()
    assets = []
    validated = []
    for file in manifests:
        data = read_json(file)
        platform = data.get("platform")
        require(
            platform in PROFILE.platforms and platform not in seen,
            "Duplicate/missing platform",
        )
        seen.add(platform)
        require(
            data.get("verified") is True
            and data.get("validation", {}).get("passed") is True,
            "Archive has not passed final extraction acceptance",
        )
        require(
            set(data["validation"].get("checks", [])) >= CHECKS,
            "Incomplete runtime acceptance",
        )
        check_focal_report(data["validation"].get("xmpFocalLength", {}))
        for key, value in {
            "repository": repo,
            "runId": str(run_id),
            "runAttempt": str(attempt),
            "scriptCommit": script_commit,
            "sourceCommit": LOCK["upstreamCommit"],
            "runtimeRevision": revision,
            "version": LOCK["colmapVersion"],
            "architecture": PLATFORMS[platform],
        }.items():
            require(data.get(key) == value, f"Mixed release identity: {key}")
        require(
            Path(data["archive"]).name == data["archive"],
            "Unsafe archive basename",
        )
        archive = file.parent / data["archive"]
        require(
            archive.name.endswith(
                ".zip" if platform == "windows" else ".tar.xz"
            ),
            "Wrong platform archive format",
        )
        require(
            archive.is_file() and sha256(archive) == data["sha256"],
            "Archive hash mismatch",
        )
        require(
            archive.stat().st_size == data["compressedBytes"],
            "Archive size mismatch",
        )
        info, info_hash = archive_metadata(archive, platform)
        require(
            info_hash == data["buildInfoSha256"], "BUILD-INFO identity mismatch"
        )
        # Keep the existing active-profile release entry and legacy manifests.
        # New archives must carry the same exact resolved profile in both places.
        has_profile = PROFILE.has_identity(info) or PROFILE.has_identity(data)
        profile_modes.add(has_profile)
        if has_profile or "sourcePatch" in LOCK:
            PROFILE.check_identity(info)
            PROFILE.check_identity(data)
        if PROFILE.experimental:
            require(
                has_profile,
                "Experimental release requires explicit profile identity",
            )
            hip.check_metadata(info, platform)
            require(
                data.get("gpuBackend") == "hip"
                and data.get("rocmRelease") == LOCK["hip"]["release"]
                and data.get("gpuValidation") == info["gpuValidation"],
                "Mixed HIP distribution metadata",
            )
        for key in (
            "scriptCommit",
            "sourceCommit",
            "platform",
            "architecture",
            "runtimeRevision",
            "runId",
            "runAttempt",
            "repository",
        ):
            require(info[key] == data[key], f"Archive metadata mismatch: {key}")
        require(
            info.get("cpuValidation", {}).get("passed") is True,
            "Package lacks CPU validation",
        )
        require(
            set(info["cpuValidation"].get("checks", [])) >= CHECKS,
            "Package acceptance is incomplete",
        )
        check_oiio_provenance(info, platform)
        check_focal_report(info["cpuValidation"].get("xmpFocalLength", {}))
        for report in (data["validation"], info["cpuValidation"]):
            vocab_smoke.check_report(report, PROFILE.source_patch(platform))
            if platform == "windows" and PROFILE.source_patch(platform):
                vocab_blas.check_report(info, report)
        if platform != "windows" and PROFILE.source_patch(platform):
            vocab_unix.check_roundtrip(info, data["validation"])
        for key in LOCK["disabledFeatures"]:
            require(
                info["features"].get(key) is False,
                "Archive features differ from the runtime policy",
            )
        require(
            info["features"]["CASPAR_ENABLED"]
            is (PROFILE.backend(platform) == "cuda")
            and info["features"]["CASPAR_USE_DOUBLE"] is False,
            "Wrong Caspar configuration",
        )
        require(
            info["gpuArchitectures"]
            == (LOCK["architectures"] if platform != "macos" else []),
            "Wrong GPU architectures",
        )
        require(
            info.get("offlineVocabulary") == LOCK["offlineVocabulary"]
            and info["features"].get("offlineLoopDetection") is True,
            "Release lacks verified offline loop capability",
        )
        checksum = archive.with_name(archive.name + ".sha256")
        require(
            checksum.read_text().strip() == f"{data['sha256']}  {archive.name}",
            "External checksum mismatch",
        )
        assets += [archive, file, checksum]
        validated.append(data)
    require(seen == set(PROFILE.platforms), "Release requires all platforms")
    require(len(profile_modes) == 1, "Mixed runtime profile metadata")
    return assets, validated


def assert_new_release(repo, tag):
    require(
        api(repo, "git/ref/tags/" + tag, missing=True) is None,
        "Tag already exists; refusing to overwrite",
    )
    require(
        api(repo, "releases/tags/" + tag, missing=True) is None,
        "Release already exists; refusing to overwrite",
    )


def check_automatic_attempt(repo, build, attempt_path):
    require(
        repo == build_route.REPOSITORY
        and build.get("head_branch") == "main"
        and build.get("path")
        in (
            build_route.WORKFLOW,
            build_route.WORKFLOW + "@main",
            build_route.WORKFLOW + "@" + build_route.MAIN_REF,
        )
        and PROFILE.id == build_route.AUTO_PROFILE
        and set(PROFILE.platforms) == set(PLATFORMS),
        "Only the automatic three-platform main build is eligible",
    )
    # A successful push alone does not prove the selected matrix. Ask for
    # this attempt, never the run's latest jobs or a union of its attempts.
    expected = {"select"} | {
        build_route.job_name(
            platform,
            PROFILE.id,
            build_route.AUTO_SELECTION,
            build_route.AUTO_ORIGIN,
        )
        for platform in PROFILE.platforms
    }
    response = api(repo, attempt_path + "/jobs?per_page=100")
    jobs = response.get("jobs")
    require(
        isinstance(jobs, list)
        and len(jobs) == response.get("total_count") == len(expected)
        and {job.get("name") for job in jobs} == expected,
        "Missing, mixed or unexpected automatic build jobs",
    )
    for job in jobs:
        require(
            job.get("run_id") == build["id"]
            and job.get("run_attempt") == build["run_attempt"]
            and job.get("head_branch") == "main"
            and job.get("head_sha") == build["head_sha"]
            and job.get("status") == "completed"
            and job.get("conclusion") == "success",
            "Automatic build jobs must succeed on the same run, attempt and commit",
        )


def source_build(repo, run_id, attempt):
    attempt_path = f"actions/runs/{run_id}/attempts/{attempt}"
    build = api(repo, attempt_path)
    require(
        build.get("event") in ("workflow_dispatch", "push")
        and build.get("id") == run_id
        and build.get("run_attempt") == attempt
        and build.get("status") == "completed"
        and build.get("conclusion") == "success"
        and re.fullmatch(r"[0-9a-f]{40}", build.get("head_sha") or ""),
        "Expected the requested successful runtime build attempt",
    )
    require(
        (build.get("repository") or {}).get("full_name") == repo
        and (build.get("head_repository") or {}).get("full_name") == repo,
        "Source run belongs to another repository",
    )
    workflow_id = build.get("workflow_id")
    require(type(workflow_id) is int and workflow_id > 0, "Invalid workflow ID")
    workflow = api(repo, f"actions/workflows/{workflow_id}")
    require(
        workflow.get("id") == workflow_id
        and workflow.get("path") == build_route.WORKFLOW,
        "Unexpected source build workflow",
    )
    if build["event"] == "push":
        check_automatic_attempt(repo, build, attempt_path)
    return build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument(
        "--revision",
        type=lambda s: int(s) if s else LOCK["runtimeRevision"],
        default=LOCK["runtimeRevision"],
    )
    parser.add_argument("--directory", default=".runtime/release")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Explicitly create a new tag and Release",
    )
    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY", build_route.REPOSITORY)
    require(
        re.fullmatch(r"ooolabdev/[A-Za-z0-9_.-]+", repo),
        "Unexpected target repository",
    )
    require(args.run_id > 0 and args.attempt > 0, "Invalid build run/attempt")
    require(
        args.revision == LOCK["runtimeRevision"],
        "Revision must match the selected profile",
    )
    build = source_build(repo, args.run_id, args.attempt)
    directory = Path(args.directory).resolve()
    require(
        not directory.exists(), "Release validation directory must be fresh"
    )
    directory.mkdir(parents=True)
    run(
        [
            "gh",
            "run",
            "download",
            str(args.run_id),
            "--repo",
            repo,
            "--dir",
            directory,
            "--pattern",
            f"{PROFILE.artifact_prefix}-*-run{args.run_id}-attempt{args.attempt}",
        ]
    )
    assets, data = validate_manifests(
        directory,
        repo,
        args.run_id,
        args.attempt,
        build["head_sha"],
        args.revision,
    )
    tag = PROFILE.artifact_prefix
    assert_new_release(repo, tag)
    index = directory / "RUNTIME-INDEX.json"
    write_json(
        index,
        {"schemaVersion": 1, "repository": repo, "tag": tag, "platforms": data},
    )
    notes = directory / "release-notes.md"
    body = [
        f"COLMAP {LOCK['colmapVersion']}, runtime revision {args.revision}.",
        f"Source: `{LOCK['upstreamCommit']}`. Build scripts: `{build['head_sha']}`.",
        "This runtime repairs OpenImageIO XMP rational metadata parsing. JPEG/PNG focal-length, invalid metadata fallback and calibration precedence are verified after extraction.",
        "",
        "Download one archive below, verify its adjacent SHA-256 file, then extract it.",
        "No GitHub token, CUDA Toolkit, vcpkg or local compilation is required.",
        f"Offline SIFT vocabulary is bundled at `{LOCK['offlineVocabulary']['path']}` (SHA-256 `{LOCK['offlineVocabulary']['sha256']}`).",
        "COLMAP CPU fallback does not imply other projects can train without a GPU.",
        *(
            [
                "Vocabulary indexing uses platform-specific CPU scheduling. See sourcePatch in BUILD-INFO.json.",
                "Linux and macOS compare saved indexes and ranked queries with the matching runtime.2 package. On macOS 14 the original indexing path remains in use.",
            ]
            if "unixSourcePatches" in LOCK
            else []
        ),
        "",
        *(
            [
                "Experimental AMD/HIP profile; not a stable replacement. CUDA and Caspar are disabled; BA uses Ceres CPU.",
                "Actual AMD HIP SIFT and matching: 未验证. GPU-less hosted CPU acceptance is not real GPU validation.",
                f"ROCm {LOCK['hip']['release']}; targets: {', '.join(LOCK['architectures'])}.",
                "Windows requires a compatible AMD driver-provided HIP runtime (even for CPU use). No full HIP SDK is required. Linux uses bundled user-space ROCm and an external AMD kernel driver.",
            ]
            if PROFILE.experimental
            else [
                "CUDA SIFT / actual Caspar GPU BA: 未验证. CPU acceptance is not GPU BA acceptance.",
                "Windows 10 22H2/11 are compatibility targets, not tested desktop environments.",
                "macOS 14 arm64 is the deployment target; the current hosted runner is macOS 15. Actual macOS 14 execution remains unverified.",
            ]
        ),
        "",
        "| Platform | Download | SHA-256 |",
        "|---|---|---|",
    ]
    for entry in sorted(data, key=lambda x: x["platform"]):
        url = f"https://github.com/{repo}/releases/download/{tag}/{entry['archive']}"
        body.append(
            f"| {entry['platform']} {entry['architecture']} | [archive]({url}) | `{entry['sha256']}` |"
        )
    body += [
        "",
        f"Usage, licenses, compatibility and source reproduction: https://github.com/{repo}/blob/{build['head_sha']}/doc/"
        + (
            "runtime-amd-experimental.md"
            if PROFILE.experimental
            else "runtime-distribution.md"
        ),
    ]
    notes.write_text("\n".join(body) + "\n", encoding="utf-8")
    print(
        f"Validated {len(PROFILE.platforms)} original archives for {tag}; publish={args.publish}"
    )
    if not args.publish:
        return
    # Atomically reserve the new tag. A race/existing tag is an API error, never
    # permission to adopt another publisher's tag or overwrite an asset.
    assert_new_release(repo, tag)
    api(
        repo,
        "git/refs",
        payload={"ref": "refs/tags/" + tag, "sha": build["head_sha"]},
    )
    run(
        [
            "gh",
            "release",
            "create",
            tag,
            *assets,
            index,
            "--repo",
            repo,
            "--verify-tag",
            "--draft",
            *(
                ["--prerelease", "--latest=false"]
                if PROFILE.experimental
                else []
            ),
            "--title",
            tag,
            "--notes-file",
            notes,
        ]
    )
    run(
        [
            "gh",
            "release",
            "edit",
            tag,
            "--repo",
            repo,
            "--draft=false",
            *(
                ["--prerelease", "--latest=false"]
                if PROFILE.experimental
                else []
            ),
        ]
    )


if __name__ == "__main__":
    main()
