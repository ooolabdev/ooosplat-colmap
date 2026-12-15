# SPDX-License-Identifier: BSD-3-Clause
"""Offline tests of runtime build selection and the release source boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_route
import release
from config import HERE, PLATFORMS, load_profile

REPO = "ooolabdev/ooosplat-colmap"
MAIN = "refs/heads/main"
SHA = "a" * 40
AUTO = "4.2.1-runtime.3"
STABLE = "4.2.1-runtime.2"
HIP = "4.3.0.dev0-66c958b2-hip-experimental.1"
PUSH = {
    "repository": {"full_name": REPO},
    "ref": MAIN,
    "after": SHA,
    "deleted": False,
}


def workflow(name):
    path = HERE.parents[1] / ".github/workflows" / f"runtime-{name}.yml"
    return yaml.load(path.read_text(encoding="utf8"), Loader=yaml.BaseLoader)


class RoutingTests(unittest.TestCase):
    def test_push_paths_and_job_guards(self):
        build = workflow("build")
        self.assertEqual(set(build["on"]), {"push", "workflow_dispatch"})
        push = build["on"]["push"]
        self.assertEqual(set(push), {"paths", "branches"})
        self.assertEqual(push["branches"], ["main"])
        guard = build["jobs"]["select"]["if"]
        for condition in (
            "github.event_name == 'workflow_dispatch'",
            "github.event_name == 'push'",
            f"github.repository == '{REPO}'",
            f"github.ref == '{MAIN}'",
            "!github.event.deleted",
        ):
            self.assertIn(condition, guard)

        def matches(path):
            included = False
            for pattern in push["paths"]:
                if PurePosixPath("/" + path).match(
                    "/" + pattern.removeprefix("!")
                ):
                    included = not pattern.startswith("!")
            return included

        for name in (
            ".github/workflows/runtime-build.yml",
            "scripts/runtime/runtime.py",
            "scripts/runtime/build_route.py",
            "scripts/runtime/smoke.py",
            "scripts/runtime/validation.Dockerfile",
            "scripts/runtime/windows-utf8.manifest",
            "scripts/runtime/setup-windows.ps1",
            "scripts/runtime/VALIDATION-LICENSE.txt",
            "scripts/runtime/compat/colmap_4_2.py",
            "scripts/runtime/patches/series.json",
            "scripts/runtime/patches/colmap-4.2.1-unix-vocab-index-v1.patch",
            "scripts/runtime/config/profiles/4.2.1-runtime.3.json",
            "scripts/runtime/config/resources/runtime-assets-v1.json",
            "scripts/runtime/config/toolchains/cuda-13.2-cmake-4.3.2-v1.json",
        ):
            self.assertTrue(matches(name), name)
        for name in (
            "doc/runtime-distribution.md",
            "README.md",
            "scripts/runtime/README.md",
            "scripts/runtime/tests/test_runtime.py",
            "scripts/runtime/tests/fixtures/metadata.json",
            "scripts/runtime/release.py",
            "scripts/runtime/ruff.toml",
            ".github/workflows/runtime-checks.yml",
            ".github/workflows/runtime-release.yml",
            "src/colmap/retrieval/visual_index.cc",
        ):
            self.assertFalse(matches(name), name)

    def test_push_selector_ignores_inputs_and_populates_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            event = Path(directory) / "event.json"
            output = Path(directory) / "outputs"
            event.write_text(
                json.dumps(
                    {**PUSH, "inputs": {"platform": "windows", "profile": HIP}}
                )
            )
            env = {
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_EVENT_PATH": str(event),
                "GITHUB_REPOSITORY": REPO,
                "GITHUB_REF": MAIN,
                "GITHUB_SHA": SHA,
                "GITHUB_OUTPUT": str(output),
            }
            with patch.dict(os.environ, env, clear=True):
                build_route.main()
            result = dict(
                line.split("=", 1) for line in output.read_text().splitlines()
            )
        self.assertEqual(result["profile"], AUTO)
        self.assertEqual(result["selection"], "all")
        jobs = json.loads(result["matrix"])["include"]
        self.assertEqual(
            {j["platform"]: j["runner"] for j in jobs},
            {
                "linux": "ubuntu-22.04",
                "macos": "macos-15",
                "windows": "windows-2022",
            },
        )
        self.assertEqual(
            {j["job_name"] for j in jobs},
            {f"Runtime ({p}, {AUTO}, all, main-push)" for p in PLATFORMS},
        )

    def test_other_events_repositories_refs_and_deletions_are_denied(self):
        for event, repo, ref, body in (
            ("pull_request", REPO, MAIN, PUSH),
            ("workflow_run", REPO, MAIN, PUSH),
            ("push", "fork/ooosplat-colmap", MAIN, PUSH),
            ("push", REPO, "refs/heads/feat/sfm-vocab-speed", PUSH),
            ("push", REPO, "refs/tags/main", PUSH),
            (
                "push",
                REPO,
                MAIN,
                {**PUSH, "repository": {"full_name": "fork/copy"}},
            ),
            ("push", REPO, MAIN, {**PUSH, "deleted": True}),
            ("push", REPO, MAIN, {**PUSH, "ref": "refs/tags/main"}),
            ("push", REPO, MAIN, {**PUSH, "after": "b" * 40}),
            ("push", REPO, MAIN, {}),
        ):
            with (
                self.subTest(event=event, repo=repo, ref=ref, body=body),
                self.assertRaises(RuntimeError),
            ):
                build_route.select_build(event, repo, ref, body, SHA)

    def test_manual_defaults_and_supported_choices(self):
        def manual(**inputs):
            return build_route.select_build(
                "workflow_dispatch",
                REPO,
                "refs/heads/feature",
                {"inputs": inputs},
                SHA,
            )

        self.assertEqual(manual()["profile"], STABLE)
        self.assertEqual(manual()["selection"], "all")
        for name in (STABLE, AUTO, HIP):
            for target in ("all", *PLATFORMS):
                if name == HIP and target == "macos":
                    with self.assertRaises(RuntimeError):
                        manual(profile=name, platform=target)
                    continue
                result = manual(profile=name, platform=target)
                expected = (
                    list(load_profile(profile_id=name).platforms)
                    if target == "all"
                    else [target]
                )
                self.assertEqual(result["profile"], name)
                self.assertEqual(result["selection"], target)
                self.assertEqual(
                    [j["job_name"] for j in result["matrix"]["include"]],
                    [f"Runtime ({p}, {name})" for p in expected],
                )
        for invalid in ({"profile": "../unsafe"}, {"platform": "win\nkey=1"}):
            with self.assertRaises(RuntimeError):
                manual(**invalid)

    def test_matrix_consumers_and_permissions(self):
        build, publish = workflow("build"), workflow("release")
        self.assertEqual(build["permissions"], {"contents": "read"})
        self.assertEqual(set(publish["on"]), {"workflow_dispatch"})
        for data in (build, publish):
            inputs = data["on"]["workflow_dispatch"]["inputs"]
            self.assertEqual(inputs["profile"]["default"], STABLE)
            self.assertEqual(inputs["profile"]["options"], [STABLE, AUTO, HIP])
        self.assertEqual(
            build["on"]["workflow_dispatch"]["inputs"]["platform"]["default"],
            "all",
        )
        self.assertEqual(
            publish["on"]["workflow_dispatch"]["inputs"]["publish"]["default"],
            "false",
        )
        self.assertEqual(
            publish["permissions"], {"actions": "read", "contents": "read"}
        )
        self.assertEqual(
            publish["jobs"]["publish"]["permissions"],
            {"actions": "read", "contents": "write"},
        )
        self.assertEqual(
            publish["jobs"]["publish"]["if"], "${{ inputs.publish }}"
        )
        self.assertNotIn("--publish", json.dumps(publish["jobs"]["validate"]))
        select = build["jobs"]["select"]
        self.assertEqual(
            set(select["outputs"]), {"profile", "selection", "matrix"}
        )
        self.assertEqual(select["name"], "select")
        self.assertIn(
            "scripts/runtime/build_route.py", select["steps"][-1]["run"]
        )
        job = build["jobs"]["build"]
        self.assertEqual(job["needs"], "select")
        self.assertEqual(job["name"], "${{ matrix.job_name }}")
        self.assertNotIn("inputs.", json.dumps(job))
        self.assertNotIn("permissions", job)
        self.assertIn(
            "needs.select.outputs.profile", job["env"]["COLMAP_RUNTIME_PROFILE"]
        )
        self.assertIn("needs.select.outputs.matrix", job["strategy"]["matrix"])
        self.assertIn("matrix.platform", job["env"]["PLATFORM"])
        for key in (
            "needs.select.outputs.profile",
            "needs.select.outputs.selection",
            "matrix.platform",
        ):
            self.assertIn(key, job["concurrency"]["group"])
        self.assertEqual(job["concurrency"]["cancel-in-progress"], "false")
        uploads = [
            step["with"]["name"]
            for step in job["steps"]
            if "actions/upload-artifact@" in step.get("uses", "")
        ]
        self.assertIn("steps.package.outputs.artifact", uploads[0])
        self.assertIn("needs.select.outputs.profile", uploads[1])


class SourceRunTests(unittest.TestCase):
    def setUp(self):
        self.run = {
            "id": 42,
            "run_attempt": 2,
            "head_sha": SHA,
            "head_branch": "main",
            "repository": {"full_name": REPO},
            "head_repository": {"full_name": REPO},
            "workflow_id": 13,
            "path": ".github/workflows/runtime-build.yml",
            "event": "push",
            "status": "completed",
            "conclusion": "success",
        }
        self.workflow = {"id": 13, "path": self.run["path"]}
        jobs = build_route.select_build("push", REPO, MAIN, PUSH, SHA)[
            "matrix"
        ]["include"]
        names = ["select", *(j["job_name"] for j in jobs)]
        self.jobs = [
            {
                "name": name,
                "run_id": 42,
                "run_attempt": 2,
                "head_branch": "main",
                "head_sha": SHA,
                "status": "completed",
                "conclusion": "success",
            }
            for name in names
        ]

    def verify(
        self,
        *,
        profile=AUTO,
        repo=REPO,
        run=None,
        workflow_data=None,
        jobs=None,
    ):
        attempt = "actions/runs/42/attempts/2"
        items = self.jobs if jobs is None else jobs
        responses = {
            attempt: run or self.run,
            "actions/workflows/13": workflow_data or self.workflow,
        }
        if responses[attempt]["event"] == "push":
            responses[attempt + "/jobs?per_page=100"] = {
                "jobs": items,
                "total_count": len(items),
            }

        def get(owner, path):
            self.assertEqual(owner, repo)
            return responses[path]

        with (
            patch.object(release, "api", side_effect=get),
            patch.object(release, "PROFILE", load_profile(profile_id=profile)),
        ):
            return release.source_build(repo, 42, 2)

    def test_automatic_attempt_and_original_manual_profiles(self):
        for suffix in ("", "@main", "@refs/heads/main"):
            self.verify(run={**self.run, "path": self.run["path"] + suffix})
        manual = {
            **self.run,
            "event": "workflow_dispatch",
            "head_branch": "feature",
        }
        for profile in (STABLE, AUTO, HIP):
            self.verify(profile=profile, run=manual)
        for profile in (STABLE, HIP):
            with self.assertRaises(RuntimeError):
                self.verify(profile=profile)

    def test_reject_other_run_attempt_ref_workflow_or_repo(self):
        for bad in (
            {"event": "pull_request"},
            {"event": "pull_request_target"},
            {"event": "schedule"},
            {"id": 43},
            {"run_attempt": 1},
            {"head_branch": "feature"},
            {"head_branch": None},
            {"head_sha": "bad"},
            {"status": "in_progress"},
            {"conclusion": "failure"},
            {"path": self.run["path"] + "@refs/tags/main"},
            {"path": "other/runtime-build.yml"},
            {"head_repository": None},
            {"head_repository": {"full_name": "fork/other"}},
            {"repository": {"full_name": "fork/other"}},
        ):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                self.verify(run={**self.run, **bad})
        for bad in ({"id": 12}, {"path": ".github/workflows/other.yml"}):
            with self.assertRaises(RuntimeError):
                self.verify(workflow_data={**self.workflow, **bad})
        other = "ooolabdev/other"
        with self.assertRaises(RuntimeError):
            self.verify(
                repo=other,
                run={
                    **self.run,
                    "repository": {"full_name": other},
                    "head_repository": {"full_name": other},
                },
            )

    def test_reject_skipped_partial_mixed_or_manual_jobs(self):
        for jobs in (
            [],
            self.jobs[:-1],
            self.jobs + [self.jobs[-1]],
            self.jobs[:3] + [self.jobs[1]],
        ):
            with self.assertRaises(RuntimeError):
                self.verify(jobs=jobs)
        for bad in (
            {"name": f"Runtime (macos, {AUTO})"},
            {"name": f"Runtime (macos, {STABLE}, all, main-push)"},
            {"name": f"Runtime (macos, {AUTO}, macos, main-push)"},
            {"run_id": 41},
            {"run_attempt": 1},
            {"head_branch": "other"},
            {"head_sha": "b" * 40},
            {"status": "in_progress"},
            {"conclusion": "skipped"},
            {"conclusion": "cancelled"},
        ):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                self.verify(jobs=self.jobs[:-1] + [{**self.jobs[-1], **bad}])

    def test_reject_automatic_job_missing_attempt_or_branch(self):
        for field in ("run_attempt", "head_branch"):
            job = self.jobs[-1].copy()
            del job[field]
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(
                    RuntimeError, "Automatic build jobs must succeed"
                ),
            ):
                self.verify(jobs=self.jobs[:-1] + [job])
