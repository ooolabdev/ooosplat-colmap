# SPDX-License-Identifier: BSD-3-Clause
"""Resolve a runtime build once, before expanding the Actions matrix."""

import json
import os
from pathlib import Path

from config import PLATFORMS, build_matrix, load_profile, require

REPOSITORY = "ooolabdev/ooosplat-colmap"
WORKFLOW = ".github/workflows/runtime-build.yml"
MAIN_REF = "refs/heads/main"
AUTO_PROFILE = "4.2.1-runtime.3"
AUTO_SELECTION = "all"
AUTO_ORIGIN = "main-push"


def job_name(platform, profile, selection, origin):
    # The attempt-specific Jobs API exposes this name to the release gate.
    if origin == "manual":
        return f"Runtime ({platform}, {profile})"
    return f"Runtime ({platform}, {profile}, {selection}, {origin})"


def select_build(event, repository, ref, payload, sha):
    if event == "push":
        require(
            repository == REPOSITORY
            and ref == MAIN_REF
            and payload.get("ref") == MAIN_REF
            and payload.get("deleted") is False
            and payload.get("after") == sha
            and payload.get("repository", {}).get("full_name") == REPOSITORY,
            "Automatic runtime builds require a live main push in this repository",
        )
        profile_id, selection, origin = (
            AUTO_PROFILE,
            AUTO_SELECTION,
            AUTO_ORIGIN,
        )
    else:
        require(event == "workflow_dispatch", "Unexpected runtime build event")
        inputs = payload.get("inputs") or {}
        # Some dispatch clients omit inputs that use the defaults. Only the
        # manual route may use the branch's active profile.
        profile_id, selection, origin = (
            inputs.get("profile"),
            inputs.get("platform", "all"),
            "manual",
        )

    profile = load_profile(profile_id=profile_id)
    if event == "push":
        require(
            profile.platforms == PLATFORMS,
            "Automatic builds require three platforms",
        )
    matrix = build_matrix(profile, selection)
    for row in matrix["include"]:
        row["job_name"] = job_name(
            row["platform"], profile.id, selection, origin
        )
    return {"profile": profile.id, "selection": selection, "matrix": matrix}


def main():
    result = select_build(
        os.environ["GITHUB_EVENT_NAME"],
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_REF"],
        json.loads(
            Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf8")
        ),
        os.environ["GITHUB_SHA"],
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf8") as output:
        for key, value in result.items():
            print(
                f"{key}={json.dumps(value) if key == 'matrix' else value}",
                file=output,
            )


if __name__ == "__main__":
    main()
