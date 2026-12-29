"""Generate direct Oracle responses with the benchmark prompts."""

import argparse

from tangle_protocol import (ROOT, api_settings, artifact_path, call_api, common_arguments, get_key,
                             init_run, load_protocol, mixed_bank, previous_attempts, read_json, read_rows, require,
                             response_messages, save_json, sha, sha_bytes, validate_response_artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--axis", choices=("BOC", "CPC", "SCC"))
    parser.add_argument("--instance-id", action="append", help="Repeat to select specific instances")
    parser.add_argument("--limit", type=int, help="Select first N instances after filtering")
    args = parser.parse_args()
    require(args.limit is None or args.limit > 0, "--limit must be positive")
    key = get_key(args)
    settings = api_settings(args)
    protocol, assets = load_protocol()
    data_path = ROOT / "data/instances/test.jsonl"
    rows = read_rows(data_path)
    if args.instance_id:
        require(set(args.instance_id) <= {r["instance_id"] for r in rows}, "Unknown --instance-id")
        rows = [r for r in rows if r["instance_id"] in args.instance_id]
    rows = [r for r in rows if not args.axis or r["axis"] == args.axis]
    rows = rows[:args.limit]
    require(rows, "No instances selected")
    run = init_run(args.output, {"stage": "oracle_response", "protocol": protocol,
                               "dataset_sha256": sha_bytes(data_path.read_bytes()), "shuffle_seed": args.shuffle_seed,
                               "instance_ids": [r["instance_id"] for r in rows], "dry_run": args.dry_run, **settings})
    failed = 0
    for instance in rows:
        path = artifact_path(args.output, instance["instance_id"])
        existing = None
        if path.exists():
            existing = read_json(path)
            require(existing["run_id"] == run["run_id"] and existing["instance_id"] == instance["instance_id"],
                    "Existing response artifact belongs to a different run/instance")
            if existing["status"] == "completed":
                validate_response_artifact(existing, instance, run, assets)
                continue
            if args.dry_run and existing["status"] == "prepared":
                continue
        bank = mixed_bank(instance, args.shuffle_seed)
        messages = response_messages(instance, bank, assets)
        artifact = {"run_id": run["run_id"], "instance_id": instance["instance_id"],
                    "persona_id": instance["persona_id"], "axis": instance["axis"], "model": args.model,
                    "query": instance["query"], "bank": bank, "bank_sha256": sha(bank),
                    "messages": messages, "messages_sha256": sha(messages), "status": "prepared",
                    "previous_attempts": previous_attempts(existing)}
        save_json(path, artifact)
        if not args.dry_run:
            try:
                response, raw = call_api(settings, messages, key)
                artifact.update(status="completed", response=response, response_sha256=sha_bytes(response.encode("utf-8")), api_response=raw)
            except Exception as exc:
                artifact.update(status="error", error=str(exc))
                if hasattr(exc, "raw"):
                    artifact["api_response"] = exc.raw
                failed += 1
            save_json(path, artifact)
        print(f"{instance['instance_id']}: {artifact['status']}", flush=True)
    if failed:
        raise SystemExit(f"{failed} request(s) failed; artifacts saved. Rerun the same command to retry unsuccessful items.")
    print(f"Run saved in {args.output}")


if __name__ == "__main__":
    main()
