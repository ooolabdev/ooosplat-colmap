# SPDX-License-Identifier: BSD-3-Clause
"""Platform source-patch acceptance on the existing six-image CPU fixture."""

import re
import tempfile
from pathlib import Path

import vocab_unix
from common import require, sha256
from config import canonical_bytes, sha256_bytes

CHECK = "vocab-index-parity"
AUTO_LOG = "Vocab index auto "
AUTO_FIELDS = (
    "target",
    "hardware",
    "affinity",
    "omp_max",
    "phys_mib",
    "commit_mib",
)


def check_budget(budget):
    """Cross-check the one-time Windows sample, independent of the C++ code."""
    require(
        isinstance(budget, dict)
        and set(budget) == set(AUTO_FIELDS)
        and all(type(v) is int and v >= 0 for v in budget.values())
        and budget["affinity"] <= 64
        and budget["omp_max"] >= 1,
        "Invalid automatic vocabulary indexing budget",
    )
    cpus = min(budget["hardware"], budget["affinity"])
    memory = min(budget["phys_mib"], budget["commit_mib"])
    expected = max(
        1, min(12, budget["omp_max"], cpus * 3 // 4, (memory - 1024) // 256)
    )
    require(
        budget["target"] == expected,
        "Wrong automatic vocabulary indexing target",
    )


def read_budget(text, unix=False):
    fields = vocab_unix.BUDGET_FIELDS if unix else AUTO_FIELDS
    pattern = " ".join(field + r"=([0-9]+)" for field in fields)
    match = re.search(AUTO_LOG + pattern + r"[ \t]*\r?$", text, re.M)
    require(
        text.count(AUTO_LOG) == 1 and match,
        "Expected exactly one automatic vocabulary indexing budget",
    )
    budget = dict(zip(fields, map(int, match.groups()), strict=True))
    (vocab_unix.check_budget if unix else check_budget)(budget)
    return budget


def check_executable(stream, patch):
    # A backend diagnostic in Add carries the exact patch ID. A stock
    # binary could pass the parity tests with two serial searches.
    marker = patch["id"].encode("ascii") + b"\0"
    tail = b""
    while chunk := stream.read(1024 * 1024):
        data = tail + chunk
        if marker in data:
            return
        tail = data[-len(marker) :]
    raise RuntimeError("Missing vocabulary indexing patch in colmap executable")


def verify_indexes(cli, work, database, vocabulary, native=None):
    # Omit --num_threads for the actual CLI default. Read every saved index
    # with one query thread, exercising the already-indexed-image skip path.
    results = {}
    with tempfile.TemporaryDirectory(dir=work) as directory:
        labels = ("1", "2", "-1")
        if native:
            labels += ("reference", "runtime2")
        for label in labels:
            threads = {"reference": "2", "runtime2": "1"}.get(label, label)
            run = cli if native is None else native(label)
            index = Path(directory) / f"index-{label}.bin"
            options = () if threads == "-1" else ("--num_threads", threads)
            common = (
                "--database_path",
                database,
                "--max_num_features",
                "512",
                "--vocab_tree_path",
            )
            output = run(
                "vocab_tree_retriever",
                *common,
                vocabulary,
                *options,
                "--output_index_path",
                index,
            )
            require(
                "Indexing image [6/6]" in output
                and index.is_file()
                and index.stat().st_size > vocabulary.stat().st_size,
                "Missing or incomplete vocabulary index",
            )
            if threads == "-1":
                budget = read_budget(output, unix=native is not None)
                if native is None:
                    require(
                        budget["omp_max"] == 1, "Unexpected smoke OpenMP limit"
                    )
            else:
                require(AUTO_LOG not in output, "Explicit thread count ignored")
            text = run(
                "vocab_tree_retriever", *common, index, "--num_threads", "1"
            )
            indexing, *queries = text.split("Querying for image ")
            require(
                "Indexing image [6/6]" in indexing
                and AUTO_LOG not in text
                and not re.search(r" in \d+\.\d+s", indexing),
                "Saved vocabulary index did not skip all indexed images",
            )
            candidates = [
                (
                    query.splitlines()[0],
                    re.findall(r"image_id=\d+, image_name=[^\r\n]+", query),
                )
                for query in queries
            ]
            require(
                len(candidates) == 6 and all(rows for _, rows in candidates),
                "No ranked vocabulary query results",
            )
            results[label] = {
                "indexSha256": sha256(index),
                "candidatesSha256": sha256_bytes(canonical_bytes(candidates)),
            }
        if native:
            # Exercise both sides of FAISS's 20-row BLAS threshold in one
            # real Add call. This extra control never replaces a full trial.
            index = Path(directory) / "boundary.bin"
            output = native("boundary")(
                "vocab_tree_retriever",
                "--database_path",
                database,
                "--max_num_features",
                "39",
                "--vocab_tree_path",
                vocabulary,
                "--num_threads",
                "2",
                "--output_index_path",
                index,
            )
            require(
                "Indexing image [6/6]" in output
                and index.is_file()
                and index.stat().st_size > vocabulary.stat().st_size,
                "Missing mixed 19/20-row control",
            )
    require(
        all(r == results["1"] for r in results.values()),
        "Vocabulary index or ranking drift",
    )
    results["-1"]["autoBudget"] = budget
    return results


def check_report(report, patch):
    if not patch:
        return
    unix = patch.get("platforms") in (["linux"], ["macos"])
    expected = {"1", "2", "-1"}
    if unix:
        expected.update(("reference", "runtime2"))
    runs = report.get("vocabIndex")
    require(
        set(patch["requiredChecks"]) <= set(report.get("checks", []))
        and isinstance(runs, dict)
        and set(runs) == expected
        and all(runs["1"] == runs[key] for key in expected - {"-1"})
        and isinstance(runs["1"], dict)
        and set(runs["1"]) == {"indexSha256", "candidatesSha256"}
        and all(
            isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for v in runs["1"].values()
        )
        and isinstance(runs["-1"], dict)
        and "autoBudget" in runs["-1"]
        and runs["-1"] == {**runs["1"], "autoBudget": runs["-1"]["autoBudget"]},
        "Missing or inconsistent vocabulary indexing acceptance",
    )
    budget = runs["-1"]["autoBudget"]
    if unix:
        vocab_unix.check_budget(budget)
        return
    check_budget(budget)
    require(budget["omp_max"] == 1, "Unexpected smoke OpenMP limit")
