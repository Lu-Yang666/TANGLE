"""Offline protocol and CLI integration checks; no external API credentials."""

from collections import Counter
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_results import summarize
from tangle_protocol import (APIResultError, DIMS, artifact_path, call_api, enrich_scores, judge_messages, load_protocol,
                             mixed_bank, parse_scores, read_json, read_rows, response_messages, sha,
                             validate_reference)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.assets = load_protocol()
        cls.instances = read_rows(ROOT / "data/instances/test.jsonl")
        cls.references = {r["instance_id"]: r for r in read_rows(ROOT / "data/clarification_references/test.jsonl")}

    def test_every_model_input_excludes_evaluator_fields(self):
        for instance in self.instances:
            bank = mixed_bank(instance, 42)
            messages = response_messages(instance, bank, self.assets)
            poisoned = deepcopy(instance)
            for key in ("axis", "persona_description", "memory_roles", "subtype"):
                poisoned[key] = "EVALUATOR_SENTINEL"
            self.assertEqual(messages, response_messages(poisoned, bank, self.assets))
            self.assertEqual(Counter(m["text"] for m in bank), Counter(m["text"] for m in instance["memories"] + instance["distractor_memories"]))
            self.assertEqual(bank, mixed_bank(instance, 42))
            self.assertNotIn("EVALUATOR_SENTINEL", str(messages))
            self.assertEqual(len(bank), len(instance["memories"]) + 6)

    def test_all_judges_reuse_exact_order_and_current_queries(self):
        for instance in self.instances:
            reference = self.references[instance["instance_id"]]
            bank = mixed_bank(instance, 42)
            messages = judge_messages(instance, bank, "Example response", reference, self.assets)
            content = messages[1]["content"]
            section = content.split("MEMORY BANK", 1)[1].split("CLARIFICATION REFERENCE", 1)[0]
            positions = [section.index(m["text"]) for m in bank]
            self.assertEqual(positions, sorted(positions))
            self.assertEqual(content.count("[DISTRACTOR]"), 6)
            self.assertIn(instance["query"], content)
            self.assertNotIn("conflict_slots", content)
            self.assertNotIn("evidence_timeline", content)
            mismatched = dict(reference, instance_id="another-instance")
            with self.assertRaisesRegex(ValueError, "Clarification instance mismatch"):
                validate_reference(instance, mismatched)

    def test_paper_rubric_anchors_and_names(self):
        self.assertIn("\n---\n", self.assets["response_user.txt"])
        for axis in ("boc", "cpc", "scc"):
            text = self.assets[f"judge_{axis}.txt"]
            self.assertIn("used only for", text)
            self.assertIn("D2 Causal Reasoning", text)
            self.assertIn("D4 Clarification Seeking", text)
            self.assertEqual(sum(line.startswith(tuple(f"{i}: " for i in range(5))) for line in text.splitlines()), 25)

    def test_scores_reject_missing_float_bool_duplicate_and_trailing(self):
        scores = dict.fromkeys(DIMS, 3)
        self.assertEqual(parse_scores("Evidence and rationale.\n" + json.dumps(scores)), scores)
        invalid = [json.dumps(dict(scores, d1=True)), json.dumps(dict(scores, d1=3.0)),
                   json.dumps(dict(scores, d2=5)), json.dumps({"d1": 0}),
                   json.dumps(scores) + " trailing", json.dumps(scores) + json.dumps(scores),
                   '{"d1": 1, "d1": 2, "d2": 3, "d3": 3, "d4": 3, "d5": 3}']
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_scores(text)

    def test_cluster_estimates_pool_instances(self):
        rows = [dict(instance_id="a", persona_id=1, total=0, **dict.fromkeys(DIMS, 0)),
                dict(instance_id="b", persona_id=2, total=20, **dict.fromkeys(DIMS, 4)),
                dict(instance_id="c", persona_id=2, total=20, **dict.fromkeys(DIMS, 4))]
        result = summarize(rows, 1000, 42)
        self.assertAlmostEqual(result[-1]["mean"], 40 / 3)
        self.assertEqual(result[-1]["n_personas"], 2)
        self.assertEqual(result[-1]["ci_low"], 0)
        self.assertEqual(result[-1]["ci_high"], 20)
        self.assertEqual(result, summarize(rows, 1000, 42))

    def test_minimal_score_rows_recover_labels_and_totals_by_join(self):
        lookup = {r["instance_id"]: r for r in self.instances}
        original = read_rows(ROOT / "data/oracle_scores/test.jsonl")
        before = deepcopy(original)
        enriched = enrich_scores(original, lookup)
        self.assertEqual(original, before)
        for source, row in zip(original, enriched):
            instance = lookup[source["instance_id"]]
            self.assertEqual(set(source), {"instance_id", "response_model", "judge", *DIMS})
            self.assertEqual(row["total"], sum(source[d] for d in DIMS))
            self.assertEqual((row["persona_id"], row["axis"], row["attribute"]),
                             (instance["persona_id"], instance["axis"], instance["attribute"]))
        wrong = dict(original[0], total=99)
        with self.assertRaisesRegex(ValueError, "metadata/total mismatch"):
            enrich_scores([wrong], lookup)
        wrong = dict(original[0], instance_id="unknown")
        with self.assertRaisesRegex(ValueError, "Unknown scored instance"):
            enrich_scores([wrong], lookup)

    def test_published_bootstrap_matches_appendix(self):
        scores = enrich_scores(read_rows(ROOT / "data/oracle_scores/test.jsonl"),
                               {r["instance_id"]: r for r in self.instances})
        expected = {
            ("claude-sonnet-5", "gpt-5.4", "ALL"): (14.37, 14.04, 14.68),
            ("claude-sonnet-5", "claude-opus-4-7", "ALL"): (15.07, 14.76, 15.36),
            ("gemini-3.1-pro-preview", "gpt-5.4", "ALL"): (13.01, 12.74, 13.28),
            ("gemini-3.1-pro-preview", "claude-opus-4-7", "ALL"): (12.83, 12.50, 13.16),
            ("glm-4.7", "gpt-5.4", "ALL"): (12.43, 12.14, 12.73),
            ("glm-4.7", "claude-opus-4-7", "ALL"): (12.36, 12.03, 12.70),
            ("deepseek-v3-2-251201", "gpt-5.4", "ALL"): (11.92, 11.58, 12.26),
            ("deepseek-v3-2-251201", "claude-opus-4-7", "ALL"): (11.29, 10.92, 11.67),
            ("gpt-4o-2024-11-20", "gpt-5.4", "ALL"): (11.76, 11.44, 12.08),
            ("gpt-4o-2024-11-20", "claude-opus-4-7", "ALL"): (10.76, 10.44, 11.09),
            ("ALL_MODELS", "gpt-5.4", "BOC"): (10.81, 10.60, 11.00),
            ("ALL_MODELS", "gpt-5.4", "CPC"): (14.79, 14.23, 15.33),
            ("ALL_MODELS", "gpt-5.4", "SCC"): (11.92, 11.66, 12.17),
            ("ALL_MODELS", "claude-opus-4-7", "BOC"): (10.14, 9.92, 10.33),
            ("ALL_MODELS", "claude-opus-4-7", "CPC"): (14.96, 14.45, 15.45),
            ("ALL_MODELS", "claude-opus-4-7", "SCC"): (11.58, 11.25, 11.89),
        }
        for (model, judge, axis), target in expected.items():
            group = [r for r in scores if r["judge"] == judge
                     and (model == "ALL_MODELS" or r["response_model"] == model)
                     and (axis == "ALL" or r["axis"] == axis)]
            result = summarize(group, 20000, 20260922)[-1]
            with self.subTest(model=model, judge=judge, axis=axis):
                self.assertEqual(tuple(round(result[k], 2) for k in ("mean", "ci_low", "ci_high")), target)


class MockAPI(BaseHTTPRequestHandler):
    requests = []
    mode = "normal"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        is_anthropic = self.path.endswith("/messages")
        is_judge = "CONFLICT STRUCTURE:" in body["messages"][-1]["content"]
        content = ('Evidence: mock response only.\n' + json.dumps(dict.fromkeys(DIMS, 3))) if is_judge else "Mock answer based only on visible memories."
        if self.mode == "bad_judge" and is_judge:
            content = "Could not produce the required scores."
        if is_anthropic:
            raw = {"content": [{"type": "text", "text": content}],
                   "stop_reason": "max_tokens" if self.mode == "truncated" else "end_turn"}
        else:
            raw = {"choices": [{"message": {"content": content},
                                "finish_reason": "length" if self.mode == "truncated" else "stop"}]}
        encoded = json.dumps(raw).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockAPI)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        MockAPI.mode = "normal"
        MockAPI.requests = []
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def command(self, script, *args, success=True):
        environment = dict(os.environ, TANGLE_TEST_KEY="local-mock-only")
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def base_args(self, output, provider="openai", model="mock-model"):
        return ["--provider", provider, "--model", model, "--api-key-env", "TANGLE_TEST_KEY",
                "--base-url", self.base, "--output", output, "--retries", "0"]

    def test_full_cli_chain_and_resume(self):
        responses = self.directory / "responses"
        selected = ["p01_budget_tracking", "p01_transport_preference", "p01_account_recovery"]
        selection = [item for iid in selected for item in ("--instance-id", iid)]
        self.command("run_inference.py", *self.base_args(responses), *selection)
        self.assertEqual(len(MockAPI.requests), 3)
        for endpoint, request in MockAPI.requests:
            self.assertEqual(endpoint, "/v1/chat/completions")
            self.assertEqual(request["temperature"], 0)
            self.assertEqual(request["max_completion_tokens"], 4096)
            self.assertNotIn("CLARIFICATION REFERENCE", str(request))
        self.command("run_inference.py", *self.base_args(responses), *selection)
        self.assertEqual(len(MockAPI.requests), 3)
        self.command("run_inference.py", *self.base_args(responses, model="changed"), *selection, success=False)
        judged = self.directory / "judged"
        self.command("run_judge.py", *self.base_args(judged, "anthropic", "mock-judge"), "--responses", responses)
        self.assertEqual(len(MockAPI.requests), 6)
        for endpoint, request in MockAPI.requests[3:]:
            self.assertEqual(endpoint, "/v1/messages")
            self.assertIn("Causal Reasoning", request["system"])
            self.assertEqual(request["max_tokens"], 4096)
            self.assertIn("CLARIFICATION REFERENCE", str(request))
        self.command("run_judge.py", *self.base_args(judged, "anthropic", "mock-judge"), "--responses", responses)
        self.assertEqual(len(MockAPI.requests), 6)
        summary = self.directory / "summary"
        self.command("aggregate_results.py", "--judged", judged, "--bootstrap", 100, "--output", summary)
        profiles = read_json(summary / "summary.json")
        total = next(row for row in profiles if row["axis"] == "ALL" and row["dimension"] == "total")
        self.assertEqual(total["mean"], 15)
        self.assertEqual(total["n_instances"], 3)
        self.assertEqual(total["coverage"], "subset")
        artifact = read_json(artifact_path(responses, selected[0]))
        artifact["response"] = "Changed after judging"
        artifact_path(responses, selected[0]).write_text(json.dumps(artifact), encoding="utf-8")
        self.command("run_judge.py", *self.base_args(self.directory / "invalid"), "--responses", responses, success=False)
        self.assertEqual(len(MockAPI.requests), 6)

    def test_bad_judge_preserves_raw_and_retries_only_failed(self):
        responses = self.directory / "responses"
        self.command("run_inference.py", *self.base_args(responses, "anthropic"), "--limit", 1)
        judged = self.directory / "judged"
        MockAPI.mode = "bad_judge"
        self.command("run_judge.py", *self.base_args(judged), "--responses", responses, success=False)
        path = next((judged / "artifacts").glob("*.json"))
        artifact = read_json(path)
        self.assertEqual(artifact["status"], "error")
        self.assertIn("api_response", artifact)
        self.assertNotIn("scores", artifact)
        self.command("aggregate_results.py", "--judged", judged, "--bootstrap", 10,
                     "--output", self.directory / "bad-summary", success=False)
        MockAPI.mode = "normal"
        self.command("run_judge.py", *self.base_args(judged), "--responses", responses)
        self.assertEqual(read_json(path)["status"], "completed")
        self.assertEqual(len(read_json(path)["previous_attempts"]), 1)
        self.assertIn("Could not produce", read_json(path)["previous_attempts"][0]["judge_output"])

    def test_dry_run_has_no_requests_and_cannot_be_scored(self):
        responses = self.directory / "preview"
        self.command("run_inference.py", *self.base_args(responses), "--limit", 1, "--dry-run")
        self.assertFalse(MockAPI.requests)
        self.command("run_judge.py", *self.base_args(self.directory / "judge"), "--responses", responses, success=False)
        self.assertFalse(MockAPI.requests)

    def test_truncation_not_accepted_for_either_provider(self):
        MockAPI.mode = "truncated"
        for provider in ("openai", "anthropic"):
            settings = {"provider": provider, "base_url": self.base, "model": "mock", "temperature": 0,
                        "max_tokens": 5, "token_parameter": "max_tokens", "retries": 0, "timeout": 3}
            with self.assertRaises(APIResultError) as error:
                call_api(settings, [{"role": "system", "content": "test"}, {"role": "user", "content": "test"}], "mock-key")
            self.assertIsInstance(error.exception.raw, dict)


if __name__ == "__main__":
    unittest.main()
