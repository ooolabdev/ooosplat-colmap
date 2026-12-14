# SPDX-License-Identifier: BSD-3-Clause
"""Windows source-patch acceptance on the existing six-image CPU fixture."""

import re
import tempfile
from pathlib import Path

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


def read_budget(text):
    pattern = " ".join(field + r"=([0-9]+)" for field in AUTO_FIELDS)
    match = re.search(AUTO_LOG + pattern + r"[ \t]*\r?$", text, re.M)
    require(
        text.count(AUTO_LOG) == 1 and match,
        "Expected exactly one automatic vocabulary indexing budget",
    )
    budget = dict(zip(AUTO_FIELDS, map(int, match.groups()), strict=True))
    check_budget(budget)
    return budget


def check_executable(stream, patch):
    # The OpenBLAS diagnostic in Add carries the exact patch ID. A stock
    # binary could pass the parity tests with two serial searches.
    marker = patch["id"].encode("ascii") + b"\0"
    tail = b""
    while chunk := stream.read(1024 * 1024):
        data = tail + chunk
        if marker in data:
            return
        tail = data[-len(marker) :]
    raise RuntimeError("Missing vocabulary indexing patch in colmap.exe")


def verify_indexes(cli, work, database, vocabulary):
    # Omit --num_threads for the actual CLI default. Read every saved index
    # with one query thread, exercising the already-indexed-image skip path.
    results = {}
    with tempfile.TemporaryDirectory(dir=work) as directory:
        for threads in ("1", "2", "-1"):
            index = Path(directory) / f"index-{threads}.bin"
            options = () if threads == "-1" else ("--num_threads", threads)
            common = (
                "--database_path",
                database,
                "--max_num_features",
                "512",
                "--vocab_tree_path",
            )
            output = cli(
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
                budget = read_budget(output)
                # sanitized_env fixes OMP_NUM_THREADS=1 for CPU acceptance.
                require(budget["omp_max"] == 1, "Unexpected smoke OpenMP limit")
            else:
                require(AUTO_LOG not in output, "Explicit thread count ignored")
            text = cli(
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
            results[threads] = {
                "indexSha256": sha256(index),
                "candidatesSha256": sha256_bytes(canonical_bytes(candidates)),
            }
    require(
        results["1"] == results["2"] == results["-1"],
        "Vocabulary index or ranking drift",
    )
    results["-1"]["autoBudget"] = budget
    return results


def check_report(report, patch):
    if not patch:
        return
    runs = report.get("vocabIndex")
    require(
        set(patch["requiredChecks"]) <= set(report.get("checks", []))
        and isinstance(runs, dict)
        and set(runs) == {"1", "2", "-1"}
        and runs["1"] == runs["2"]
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
    check_budget(budget)
    require(budget["omp_max"] == 1, "Unexpected smoke OpenMP limit")
