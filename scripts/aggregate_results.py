"""Summarize separate Judge/model profiles with persona-cluster bootstrap CIs."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from tangle_protocol import (DIMS, artifact_path, enrich_scores, index_rows, parse_scores, read_json, read_rows,
                             require, save_json, sha, sha_bytes, ROOT)


def summarize(rows, iterations, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["persona_id"]].append(row)
    dimensions = (*DIMS, "total")
    ordered = [group for _, group in sorted(groups.items())]
    sums = np.array([[sum(row[d] for row in group) for d in dimensions] for group in ordered], dtype=float)
    counts = np.array([len(group) for group in ordered])
    # Match the paper repository's persona_cluster_bootstrap.py draw sequence.
    draws = np.random.default_rng(seed).integers(0, len(ordered), size=(iterations, len(ordered)))
    replicates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    lower, upper = np.quantile(replicates, [.025, .975], axis=0)
    means = sums.sum(axis=0) / len(rows)
    return [{"dimension": d, "mean": float(means[i]), "ci_low": float(lower[i]), "ci_high": float(upper[i]),
             "n_responses": len(rows), "n_instances": len({r["instance_id"] for r in rows}), "n_personas": len(groups)}
            for i, d in enumerate(dimensions)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--judged", type=Path, nargs="+", help="One or more completed Judge run directories")
    source.add_argument("--scores", type=Path, help="Published long-format Oracle JSONL scores")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.bootstrap >= 2, "Use at least two bootstrap replicates")
    rows = []
    source_hashes = []
    instances = index_rows(read_rows(ROOT / "data/instances/test.jsonl"), "instance_id")
    if args.scores:
        rows = read_rows(args.scores)
        source_hashes.append({"path": str(args.scores), "sha256": sha_bytes(args.scores.read_bytes())})
    else:
        for directory in args.judged:
            run = read_json(directory / "run.json")
            require(run["stage"] == "oracle_judge" and not run["dry_run"], "Expected real Oracle Judge run")
            require(run["run_id"] == sha({k: v for k, v in run.items() if k != "run_id"}), "Judge run manifest hash mismatch")
            source_hashes.append({"run_id": run["run_id"], "path": str(directory)})
            for iid in run["instance_ids"]:
                path = artifact_path(directory, iid)
                require(path.exists(), f"Missing Judge artifact: {iid}")
                item = read_json(path)
                require(item["status"] == "completed" and item["run_id"] == run["run_id"], f"Incomplete Judge run: {iid}")
                require(item["instance_id"] == iid and item["judge"] == run["model"]
                        and item["response_model"] == run["response_model"], "Judge metadata mismatch")
                require(item["response_sha256"] == run["response_hashes"][iid]
                        and item["messages_sha256"] == sha(item["messages"]), "Judge input hash mismatch")
                scores = parse_scores(item["judge_output"])
                require(scores == item["scores"] and item["total"] == sum(scores.values()), "Judge output/score mismatch")
                rows.append({k: item[k] for k in ("instance_id", "persona_id", "axis", "response_model", "judge", "total")}
                            | scores)
    require(rows, "No scores")
    rows = enrich_scores(rows, instances)
    keys = [(r["instance_id"], r["response_model"], r["judge"]) for r in rows]
    require(len(keys) == len(set(keys)), "Duplicate instance/model/Judge scores; keep separate runs separate")
    for row in rows:
        require(row["instance_id"] in instances, "Unknown scored instance")
        instance = instances[row["instance_id"]]
        require(row["axis"] == instance["axis"] and row["persona_id"] == instance["persona_id"], "Score axis/persona mismatch")
        require(all(type(row[d]) is int and 0 <= row[d] <= 4 for d in DIMS) and row["total"] == sum(row[d] for d in DIMS), "Invalid scores")
    require(all(row["response_model"] != "ALL_MODELS" for row in rows), "ALL_MODELS is reserved for pooled summaries")
    grouped = defaultdict(list)
    for row in rows:
        for model in (row["response_model"], "ALL_MODELS"):
            for axis in ("ALL", row["axis"]):
                grouped[(model, row["judge"], axis)].append(row)
    summary = []
    for (model, judge, axis), group in sorted(grouped.items()):
        for record in summarize(group, args.bootstrap, args.seed):
            summary.append(dict(response_model=model, judge=judge, axis=axis,
                                coverage="full" if record["n_instances"] == sum(axis in ("ALL", i["axis"]) for i in instances.values()) else "subset",
                                **record))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    save_json(args.output / "summary.json", summary)
    save_json(args.output / "aggregation.json", {"sources": source_hashes, "bootstrap": args.bootstrap, "seed": args.seed,
                                                "method": "Pooled instance mean; persona clusters sampled with replacement; percentile 95% CI",
                                                "bootstrap_implementation": "NumPy default_rng integers; adapted from paper scripts/persona_cluster_bootstrap.py",
                                                "numpy_version": np.__version__,
                                                "pooled_model_note": "ALL_MODELS pools observed responses; model coverage is listed separately below.",
                                                "model_coverage": {judge: {model: len({r['instance_id'] for r in rows if r['judge'] == judge and r['response_model'] == model})
                                                                          for model in sorted({r['response_model'] for r in rows if r['judge'] == judge})}
                                                                   for judge in sorted({r['judge'] for r in rows})},
                                                "paired_contrasts": "Not computed by this script", "score_rows": len(rows)})
    print(f"Summarized {len(rows)} score rows into {len(summary)} profile rows in {args.output}")


if __name__ == "__main__":
    main()
