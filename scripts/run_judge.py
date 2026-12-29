"""Score completed Oracle responses independently with D1-D5 prompts."""

import argparse
from pathlib import Path

from tangle_protocol import (ROOT, api_settings, artifact_path, call_api, common_arguments, get_key,
                             index_rows, init_run, judge_messages, load_protocol, parse_scores, previous_attempts,
                             protocol_fingerprint, read_json, read_rows, require, save_json, sha, sha_bytes,
                             validate_response_artifact, validate_run)


# The D4 references were checked against this pair of published tables.
INSTANCES_SHA256 = "c87d8c9cbbffd34135a1cf0469c65be1c2e2b101da4a1089888ee361aa5faa0f"
REFERENCES_SHA256 = "545caa022869ef9eb7368ca06d7bde17c754d67e13348811ad8e5d398c4fe1de"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--responses", type=Path, required=True)
    args = parser.parse_args()
    settings = api_settings(args)
    key = get_key(args)
    protocol, assets = load_protocol()
    data_path = ROOT / "data/instances/test.jsonl"
    references_path = ROOT / "data/clarification_references/test.jsonl"
    dataset_sha256 = sha_bytes(data_path.read_bytes())
    references_sha256 = sha_bytes(references_path.read_bytes())
    require((dataset_sha256, references_sha256) == (INSTANCES_SHA256, REFERENCES_SHA256),
            "Oracle judging requires the published instances and D4 clarification references")
    instances = index_rows(read_rows(data_path), "instance_id")
    references = index_rows(read_rows(references_path), "instance_id")
    response_run = read_json(args.responses / "run.json")
    validate_run(response_run)
    require(response_run["stage"] == "oracle_response" and not response_run["dry_run"], "Provide a real Oracle response run")
    require(response_run["dataset_sha256"] == dataset_sha256
            and protocol_fingerprint(response_run["protocol"]) == protocol,
            "Response run uses a different dataset or prompt protocol")
    artifacts = []
    for iid in response_run["instance_ids"]:
        path = artifact_path(args.responses, iid)
        require(path.exists(), f"Missing response: {iid}; finish inference first")
        artifact = read_json(path)
        validate_response_artifact(artifact, instances[iid], response_run, assets)
        artifacts.append(artifact)
    run = init_run(args.output, {"stage": "oracle_judge", "protocol": protocol, "response_run_id": response_run["run_id"],
                               "dataset_sha256": response_run["dataset_sha256"],
                               "references_sha256": references_sha256,
                               "response_model": response_run["model"], "instance_ids": response_run["instance_ids"],
                               "response_hashes": {a["instance_id"]: a["response_sha256"] for a in artifacts},
                               "dry_run": args.dry_run, **settings})
    failed = 0
    for response in artifacts:
        iid = response["instance_id"]
        path = artifact_path(args.output, iid)
        messages = judge_messages(instances[iid], response["bank"], response["response"], references[iid], assets)
        existing = None
        if path.exists():
            existing = read_json(path)
            require(existing["run_id"] == run["run_id"] and existing["response_sha256"] == response["response_sha256"]
                    and existing["messages_sha256"] == sha(messages) and existing["messages"] == messages
                    and existing["reference_sha256"] == sha(references[iid])
                    and existing["bank_sha256"] == response["bank_sha256"], "Existing Judge artifact belongs to different inputs")
            if existing["status"] == "completed":
                require(parse_scores(existing["judge_output"]) == existing["scores"], "Existing Judge output/score mismatch")
                require(existing["total"] == sum(existing["scores"].values()), "Existing Judge total mismatch")
                continue
            if args.dry_run and existing["status"] == "prepared":
                continue
        artifact = {"run_id": run["run_id"], "instance_id": iid, "persona_id": response["persona_id"],
                    "axis": response["axis"], "response_model": response["model"], "judge": args.model,
                    "response_sha256": response["response_sha256"], "bank_sha256": response["bank_sha256"],
                    "reference_sha256": sha(references[iid]), "messages": messages, "messages_sha256": sha(messages),
                    "status": "prepared", "previous_attempts": previous_attempts(existing)}
        save_json(path, artifact)
        if not args.dry_run:
            try:
                output, raw = call_api(settings, messages, key)
                artifact.update(judge_output=output, api_response=raw)
                scores = parse_scores(output)
                artifact.update(status="completed", scores=scores, total=sum(scores.values()))
            except Exception as exc:
                artifact.update(status="error", error=str(exc))
                if hasattr(exc, "raw"):
                    artifact["api_response"] = exc.raw
                failed += 1
            save_json(path, artifact)
        print(f"{iid}: {artifact['status']}", flush=True)
    if failed:
        raise SystemExit(f"{failed} request(s) failed; raw outputs saved. Rerun the same command to retry unsuccessful items.")
    print(f"Judge run saved in {args.output}")


if __name__ == "__main__":
    main()
