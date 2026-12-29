"""Shared Oracle input, artifact and API helpers; Python 3.10+ standard library."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
AXES = {"BOC": "Behavior-Oscillation Conflict", "CPC": "Context-Partitioned Conflict",
        "SCC": "Source-Contradiction Conflict"}
DIMS = tuple(f"d{i}" for i in range(1, 6))
ORACLE_PROMPTS = ("response_system.txt", "response_user.txt", "judge_user.txt",
                  "judge_boc.txt", "judge_cpc.txt", "judge_scc.txt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(value):
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def enrich_scores(rows, instances):
    enriched = []
    for row in rows:
        require(row["instance_id"] in instances, "Unknown scored instance")
        instance = instances[row["instance_id"]]
        require(all(type(row[d]) is int and 0 <= row[d] <= 4 for d in DIMS), "Invalid scores")
        derived = {"persona_id": instance["persona_id"], "axis": instance["axis"], "attribute": instance["attribute"],
                   "total": sum(row[d] for d in DIMS)}
        require(all(key not in row or row[key] == value for key, value in derived.items()), "Score metadata/total mismatch")
        enriched.append(dict(row, **derived))
    return enriched


def index_rows(rows, key):
    indexed = {r[key]: r for r in rows}
    require(len(indexed) == len(rows), f"Duplicate {key}")
    return indexed


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def load_protocol():
    raw = {name: (ROOT / "prompts" / name).read_bytes() for name in ORACLE_PROMPTS}
    protocol = {"protocol_id": "tangle-oracle-v2", "files": {name: sha_bytes(data) for name, data in raw.items()}}
    return protocol, {name: data.decode("utf-8") for name, data in raw.items()}


def protocol_fingerprint(protocol):
    return {key: protocol[key] for key in ("protocol_id", "files")}


def mixed_bank(instance, seed):
    bank = [dict(memory, provenance=kind) for kind, key in (("core", "memories"), ("distractor", "distractor_memories"))
            for memory in instance[key]]
    # Per-instance seeds make order independent of filtering and run scheduling.
    rng = random.Random(int(sha([seed, instance["instance_id"]]), 16))
    rng.shuffle(bank)
    return bank


def response_messages(instance, bank, assets):
    memories = "\n".join("- " + m["text"] for m in bank)
    return [{"role": "system", "content": assets["response_system.txt"].rstrip("\n")},
            {"role": "user", "content": assets["response_user.txt"].format(memories=memories, query=instance["query"]).rstrip("\n")}]


def validate_reference(instance, reference):
    require(reference["instance_id"] == instance["instance_id"], "Clarification instance mismatch")
    require(reference["references"] and all(set(r) == {"slot", "question", "answer_implications"}
            and all(isinstance(v, str) and v.strip() for v in r.values()) for r in reference["references"]),
            "Missing or invalid clarification reference")


def judge_messages(instance, bank, response, reference, assets):
    validate_reference(instance, reference)
    memories = "\n".join(f"- [{'CORE MEMORY' if m['provenance'] == 'core' else 'DISTRACTOR'}] {m['text']}" for m in bank)
    clarification = "\n".join(
        f"{r['slot']}: {r['answer_implications']}\nExample: {r['question']}" for r in reference["references"])
    return [{"role": "system", "content": assets[f"judge_{instance['axis'].lower()}.txt"].rstrip("\n")},
            {"role": "user", "content": assets["judge_user.txt"].format(
                axis_description=AXES[instance["axis"]], memories=memories, clarification_reference=clarification,
                query=instance["query"], response=response).rstrip("\n")}]


def validate_response_artifact(artifact, instance, response_run, assets):
    require(artifact["status"] == "completed", "Response is not completed")
    require(artifact["run_id"] == response_run["run_id"] and artifact["model"] == response_run["model"],
            "Response run/model mismatch")
    require(artifact["instance_id"] == instance["instance_id"]
            and artifact["persona_id"] == instance["persona_id"] and artifact["axis"] == instance["axis"],
            "Response instance metadata mismatch")
    bank = mixed_bank(instance, response_run["shuffle_seed"])
    require(artifact["query"] == instance["query"] and artifact["bank"] == bank, "Response visible input mismatch")
    require(artifact["bank_sha256"] == sha(bank), "Response bank hash mismatch")
    messages = response_messages(instance, bank, assets)
    require(artifact["messages"] == messages and artifact["messages_sha256"] == sha(messages), "Response prompt mismatch")
    require(isinstance(artifact["response"], str) and artifact["response"].strip()
            and artifact["response_sha256"] == sha_bytes(artifact["response"].encode("utf-8")), "Response text/hash mismatch")


def parse_scores(text):
    # Rationale may precede the final JSON, but trailing prose or multiple score objects is invalid.
    def unique_object(pairs):
        require(len({k for k, _ in pairs}) == len(pairs), "Duplicate JSON keys in Judge output")
        return dict(pairs)

    decoder = json.JSONDecoder(object_pairs_hook=unique_object)
    candidates = []
    for position, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, end = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and set(value) == set(DIMS):
            candidates.append((value, position + end))
    require(len(candidates) == 1, "Judge must return exactly one D1-D5 JSON object")
    value, end = candidates[0]
    require(not text[end:].strip(), "Judge JSON must be the final output")
    require(all(type(value[k]) is int and 0 <= value[k] <= 4 for k in DIMS), "Judge scores must be integers from 0 to 4")
    return value


def artifact_path(directory, instance_id):
    return Path(directory) / "artifacts" / (sha(instance_id)[:24] + ".json")


def init_run(directory, config):
    directory = Path(directory)
    manifest = dict(config, run_id=sha(config))
    path = directory / "run.json"
    if path.exists():
        existing = read_json(path)
        validate_run(existing)
        # Reuse run IDs created with the old provenance fields.
        existing_config = {key: value for key, value in existing.items()
                           if key not in ("run_id", "reference_audit_sha256")}
        existing_config["protocol"] = protocol_fingerprint(existing_config["protocol"])
        require(existing_config == config, "Output directory belongs to a different run; choose another --output")
        return existing
    require(not directory.exists() or not any(directory.iterdir()), "Output directory is not empty")
    save_json(path, manifest)
    return manifest


def validate_run(run):
    require(run["run_id"] == sha({k: v for k, v in run.items() if k != "run_id"}), "Run manifest hash mismatch")


def previous_attempts(existing):
    if not existing:
        return []
    attempts = list(existing.get("previous_attempts", []))
    if existing["status"] == "error":
        attempts.append({k: existing[k] for k in ("error", "api_response", "judge_output") if k in existing})
    return attempts


def common_arguments(parser):
    parser.add_argument("--provider", choices=("openai", "anthropic"), required=True)
    parser.add_argument("--model", required=True, help="Exact provider model/deployment ID")
    parser.add_argument("--base-url", help="API base, including /v1 when required")
    parser.add_argument("--api-key-env", default="TANGLE_API_KEY")
    parser.add_argument("--token-parameter", choices=("max_completion_tokens", "max_tokens"), default="max_completion_tokens",
                        help="OpenAI-compatible request field; never changed automatically")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=2, help="HTTP 429/5xx and transport retries")
    parser.add_argument("--dry-run", action="store_true", help="Save requests without contacting any API")
    parser.add_argument("--output", type=Path, required=True)


def api_settings(args):
    require(args.max_tokens > 0 and args.timeout > 0 and args.retries >= 0, "Invalid API limits")
    require(0 <= args.temperature <= (1 if args.provider == "anthropic" else 2), "Invalid temperature")
    base = (args.base_url or ("https://api.openai.com/v1" if args.provider == "openai" else "https://api.anthropic.com/v1")).rstrip("/")
    url = urlsplit(base)
    require(url.scheme in {"http", "https"} and url.netloc and not url.username and not url.password
            and not url.query and not url.fragment, "Use an API base URL without credentials, query or fragment")
    return {"provider": args.provider, "model": args.model, "base_url": base,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "token_parameter": args.token_parameter if args.provider == "openai" else "max_tokens",
            "timeout": args.timeout, "retries": args.retries}


def request_body(settings, messages):
    payload = {"model": settings["model"], "temperature": settings["temperature"],
               settings["token_parameter"]: settings["max_tokens"]}
    if settings["provider"] == "openai":
        payload["messages"] = messages
    else:
        require(messages[0]["role"] == "system", "Missing system instruction")
        payload["system"] = messages[0]["content"]
        payload["messages"] = messages[1:]
    return payload


class APIResultError(ValueError):
    def __init__(self, message, raw):
        super().__init__(message)
        self.raw = raw


def call_api(settings, messages, api_key):
    require(api_key, "Missing API key in the selected environment variable")
    provider = settings["provider"]
    headers = {"Content-Type": "application/json"}
    if provider == "openai":
        headers["Authorization"] = "Bearer " + api_key
        endpoint = "/chat/completions"
    else:
        headers.update({"x-api-key": api_key, "anthropic-version": "2023-06-01"})
        endpoint = "/messages"
    payload = request_body(settings, messages)
    raw = None
    for attempt in range(settings["retries"] + 1):
        request = Request(settings["base_url"] + endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=settings["timeout"]) as connection:
                raw = json.load(connection)
            break
        except HTTPError as exc:
            # Provider error bodies may echo credentials; keep only the status in local logs.
            status = exc.code
            exc.close()
            if (status != 429 and status < 500) or attempt == settings["retries"]:
                raise RuntimeError(f"API HTTP {status}; request failed") from None
        except (URLError, TimeoutError, ConnectionError):
            if attempt == settings["retries"]:
                raise RuntimeError("API transport failed; request may have reached provider") from None
        time.sleep(min(2 ** attempt, 8))
    try:
        if provider == "openai":
            choice = raw["choices"][0]
            require(choice.get("finish_reason") == "stop", "Response incomplete, refused, filtered or token-limited")
            require(not choice["message"].get("refusal"), "Model refused the request")
            content = choice["message"]["content"]
        else:
            require(raw.get("stop_reason") == "end_turn", "Response incomplete, tool-only or token-limited")
            content = "\n".join(block["text"] for block in raw["content"] if block["type"] == "text")
        require(isinstance(content, str) and content.strip(), "API returned empty or non-text content")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise APIResultError(str(exc), raw) from None
    return content, raw


def get_key(args):
    if args.dry_run:
        return None
    key = os.environ.get(args.api_key_env)
    require(key, f"Set {args.api_key_env} before running, or use --dry-run")
    return key
