#!/usr/bin/env python3
"""Unit and end-to-end tests for JCA Tier A Top-5 LLM Committee Review & Dual-Lock AE."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import yaml
from pypdf import PdfWriter

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import llm_review  # noqa: E402
import run_ae  # noqa: E402
import validate  # noqa: E402
import verify_ae  # noqa: E402
import verify_review  # noqa: E402


def _write_minimal_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as fh:
        writer.write(fh)


def _create_git_submission(root: Path, metric_val: float = 0.91, extra_note: str = "v1") -> str:
    """Create a real git-tracked submission repository and return its 40-char HEAD SHA."""
    (root / "paper").mkdir(parents=True, exist_ok=True)
    _write_minimal_pdf(root / "paper" / "main.pdf")
    (root / "paper" / "main.tex").write_text(
        f"\\section{{Results}}\nOur method achieves accuracy {metric_val:.2f} ({extra_note}).\n",
        encoding="utf-8",
    )
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "run.py").write_text(
        f"# {extra_note}\nprint('accuracy={metric_val:.2f}')\n", encoding="utf-8"
    )
    (root / "requirements.txt").write_text("numpy>=1.26\n", encoding="utf-8")

    logs_dir = root / "results" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = logs_dir / "metrics.json"
    metrics_file.write_text(json.dumps({"accuracy": metric_val, "note": extra_note}), encoding="utf-8")
    csv_file = logs_dir / "ablation.csv"
    csv_file.write_text(f"variant,accuracy\nbase,0.85\nfull,{metric_val:.2f}\n", encoding="utf-8")

    sums = [
        f"{run_ae.sha256_file(metrics_file)}  results/logs/metrics.json",
        f"{run_ae.sha256_file(csv_file)}  results/logs/ablation.csv",
    ]
    (root / "results" / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    manifest = {
        "title": "Synthetic Tier A Paper",
        "authors": [{"name": "Alice Zhang"}],
        "subfield": "AI & Machine Learning",
        "license": "MIT",
        "abstract": "Synthetic paper for testing Tier A Top-5 LLM review.",
        "paper": {"pdf": "paper/main.pdf", "source": "paper/main.tex"},
        "artifact": {
            "code_dir": "src",
            "env_file": "requirements.txt",
            "entry_cmd": "python src/run.py",
            "logs_dir": "results/logs",
            "checksums": "results/SHA256SUMS.txt",
        },
    }
    (root / "jca-manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    if not (root / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(root), check=True)
    subprocess.run(["git", "add", "."], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-q", "-m", f"commit {extra_note}"], cwd=str(root), check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()


def _sample_llm_json(
    decision: str = "accept",
    overall: float = 8.4,
    consistency: float = 8.5,
    experiments: float = 8.2,
    suspicious: bool = False,
    revisions: list[dict] | None = None,
    prior_audit: list[dict] | None = None,
) -> dict:
    return {
        "decision": decision,
        "confidence": 4,
        "scores": {
            "originality_significance": 8.0,
            "technical_rigor": 8.3,
            "code_artifact_quality": 8.5,
            "paper_code_data_consistency": consistency,
            "experimental_completeness": experiments,
            "overall": overall,
        },
        "summary": f"Structured review with decision={decision}.",
        "strengths": ["Clear methodology", "Metrics match raw logs"],
        "weaknesses": ["Minor notation typo"] if decision == "accept" else ["Missing ablation"],
        "paper_code_data_audit": {
            "claims_match_logs": not suspicious,
            "code_implements_paper": not suspicious,
            "suspicious_or_hardcoded_results": suspicious,
            "notes": "Cross-checked paper table against metrics.json.",
        },
        "required_revisions": revisions or [],
        "prior_revision_audit": prior_audit or [],
    }


class TestTop5AllowlistAndCommitteeSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = llm_review.load_model_config()

    def test_rejects_non_top5_model_and_non_official_endpoint(self) -> None:
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.resolve_model_spec("gpt-3.5-turbo", self.cfg)
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review._assert_official_endpoint("https://evil-proxy.example.com/v1/chat/completions")
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review._assert_official_endpoint("http://api.openai.com/v1/responses")

    def test_rejects_single_vendor_committee(self) -> None:
        env = {"OPENAI_API_KEY": "sk-test"}
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.select_committee(["gpt-6.3-astra", "gpt-6.2-astra"], env, self.cfg)
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.select_committee(None, env, self.cfg)

    def test_auto_selects_multi_vendor_direct_and_openrouter(self) -> None:
        direct = llm_review.select_committee(
            None,
            {"OPENAI_API_KEY": "k1", "ANTHROPIC_API_KEY": "k2"},
            self.cfg,
        )
        self.assertEqual(len(direct), 2)
        self.assertEqual({m["vendor"] for m in direct}, {"openai", "anthropic"})
        self.assertTrue(all(m["route"] == "direct" for m in direct))

        via_or = llm_review.select_committee(None, {"OPENROUTER_API_KEY": "or-key"}, self.cfg)
        self.assertEqual(len(via_or), 2)
        self.assertEqual(len({m["vendor"] for m in via_or}), 2)
        self.assertTrue(all(m["route"] == "openrouter" for m in via_or))


class TestEvidencePacketAndProviderAdapters(unittest.TestCase):
    def test_evidence_packet_and_multi_round_git_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "paper_repo"
            sha1 = _create_git_submission(repo, metric_val=0.88, extra_note="round1")
            sha2 = _create_git_submission(repo, metric_val=0.93, extra_note="round2")

            prev_hist = {
                "rounds": [
                    {
                        "round": 1,
                        "commit_sha": sha1,
                        "committee_decision": "revise",
                        "average_overall_score": 6.5,
                        "consolidated_revisions": [
                            {"id": "REV-01", "category": "data_experiments", "severity": "blocking", "issue": "Add ablation"}
                        ],
                    }
                ]
            }
            pkt = llm_review.build_evidence_packet(
                repo_dir=repo,
                commit_sha=sha2,
                repo_slug="alice/paper",
                prev_review_history=prev_hist,
            )
            self.assertEqual(pkt["round_number"], 2)
            self.assertEqual(pkt["paper"]["pdf_pages"], 1)
            self.assertTrue(pkt["experiment_data"]["checksums_audit"]["verified"])
            self.assertEqual(pkt["experiment_data"]["total_files"], 2)
            self.assertGreaterEqual(pkt["code"]["files_included"], 2)
            self.assertIsNotNone(pkt["revision_diff"])
            self.assertEqual(pkt["revision_diff"]["source"], "git")
            self.assertIn("0.93", pkt["revision_diff"]["patch_excerpt"])

    def test_all_provider_adapters_and_policy_overrides(self) -> None:
        cfg = llm_review.load_model_config()
        sample_str = json.dumps(_sample_llm_json("accept"))

        class FakeResp:
            def __init__(self, payload: dict):
                self.status_code = 200
                self._payload = payload
                self.text = json.dumps(payload)

            def json(self) -> dict:
                return self._payload

        def fake_post(url: str, **kwargs):
            if "api.openai.com/v1/responses" in url:
                return FakeResp({"output_text": sample_str, "model": "gpt-6.3-astra", "usage": {}})
            if "api.anthropic.com/v1/messages" in url:
                return FakeResp({"content": [{"type": "text", "text": sample_str}], "model": "claude-fable-5-2", "usage": {}})
            if "generativelanguage.googleapis.com" in url:
                return FakeResp({"candidates": [{"content": {"parts": [{"text": sample_str}]}}], "modelVersion": "gemini-4-carbon"})
            if "api.x.ai" in url or "api.deepseek.com" in url or "openrouter.ai" in url:
                return FakeResp({"choices": [{"message": {"content": sample_str}}], "model": kwargs["json"]["model"]})
            raise AssertionError(f"Unexpected endpoint: {url}")

        env = {
            "OPENAI_API_KEY": "k1",
            "ANTHROPIC_API_KEY": "k2",
            "GEMINI_API_KEY": "k3",
            "XAI_API_KEY": "k4",
            "DEEPSEEK_API_KEY": "k5",
            "OPENROUTER_API_KEY": "k6",
        }
        with mock.patch("requests.post", side_effect=fake_post):
            for model_ref in (
                "gpt-6.3-astra",
                "claude-fable-5-2",
                "gemini-4-carbon",
                "grok-4.7",
                "deepseek-v4-pro",
                "openai/gpt-6.3-astra",
            ):
                spec = llm_review.resolve_model_spec(model_ref, cfg)
                if "/" in model_ref:
                    spec["route"] = "openrouter"
                    spec["route_env_key"] = "OPENROUTER_API_KEY"
                else:
                    spec["route"] = "direct"
                    spec["route_env_key"] = spec["env_key"]
                parsed, _ = llm_review.call_llm_reviewer(spec, "sys", "usr", env, cfg)
                self.assertEqual(parsed["decision"], "accept")

        # Deterministic policy overrides
        spec = llm_review.resolve_model_spec("gpt-6.3-astra", cfg)
        low_score = llm_review.normalize_single_review(
            _sample_llm_json("accept", overall=6.5), spec, {}, cfg["policy"]
        )
        self.assertEqual(low_score["effective_decision"], "revise")

        blocking = llm_review.normalize_single_review(
            _sample_llm_json(
                "accept",
                revisions=[{"id": "R1", "category": "code", "severity": "blocking", "location": "src/run.py", "issue": "bug", "suggestion": "fix"}],
            ),
            spec,
            {},
            cfg["policy"],
        )
        self.assertEqual(blocking["effective_decision"], "revise")

        hardcoded = llm_review.normalize_single_review(
            _sample_llm_json("accept", suspicious=True), spec, {}, cfg["policy"]
        )
        self.assertEqual(hardcoded["effective_decision"], "reject")


class TestReviewersChooseTheEvidence(unittest.TestCase):
    def _large_submission(self, td: str) -> tuple[Path, str]:
        repo = Path(td) / "large"
        sha = _create_git_submission(repo, metric_val=0.9, extra_note="large")
        manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))
        code = repo / manifest["artifact"]["code_dir"]
        for i in range(60):
            (code / f"a_wrapper_{i:02d}.py").write_text(f"# wrapper {i}\n" + "x = 1\n" * 5_000, encoding="utf-8")
        (code / "z_method.py").write_text("# METHOD-START\n" + "y = 2\n" * 8_000 + "# METHOD-END\n", encoding="utf-8")
        (code / "z_copy.py").write_bytes((code / "z_method.py").read_bytes())
        return repo, sha

    def test_requested_file_is_shown_in_full_and_omissions_are_named(self) -> None:
        cfg = llm_review.load_model_config()
        committee = llm_review.select_committee(None, {"OPENROUTER_API_KEY": "k"}, cfg)
        with tempfile.TemporaryDirectory() as td:
            repo, sha = self._large_submission(td)
            manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))
            method = manifest["artifact"]["code_dir"].strip("/") + "/z_method.py"
            scale = 0.2

            def choose(spec, system_prompt, user_prompt, env, config):
                self.assertIn(method, user_prompt)
                if spec is committee[0]:
                    raise RuntimeError("provider down")
                return {"files": [method, "../outside.txt", 7]}, {}

            with mock.patch.object(llm_review, "call_llm_reviewer", side_effect=choose):
                requested = llm_review.request_files(
                    {"repo_dir": repo, "manifest": manifest, "scale": scale}, committee, {}, cfg)
            self.assertEqual(requested, [method])

            packet = llm_review.build_evidence_packet(repo, sha, requested_files=requested, scale=scale)
            first = packet["code"]["files"][0]
            self.assertEqual((first["path"], first["truncated"]), (method, False))
            self.assertIn("METHOD-END", first["content"])
            self.assertEqual(first["identical_copies"], [method.replace("z_method", "z_copy")])
            self.assertTrue(packet["code"]["files_omitted"])
            self.assertIn(packet["code"]["files_omitted"][0], llm_review.build_user_prompt(packet))

    def test_small_submission_needs_no_choice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "small"
            _create_git_submission(repo, metric_val=0.9, extra_note="small")
            manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))
            with mock.patch.object(llm_review, "call_llm_reviewer", side_effect=AssertionError("no call expected")):
                self.assertEqual(llm_review.request_files(
                    {"repo_dir": repo, "manifest": manifest, "scale": 1.0}, [{}], {}, {}), [])

    def test_limits_follow_the_smallest_context(self) -> None:
        large, small = {"context_tokens": 1_000_000}, {"context_tokens": 256_000}
        self.assertEqual(llm_review.evidence_scale([large, large]), 1.0)
        self.assertLess(llm_review.evidence_scale([large, small]), 1.0)


class TestKieStream(unittest.TestCase):
    def test_stream_is_requested_and_read_as_utf8(self) -> None:
        import http.server
        import threading

        cfg, bodies = llm_review.load_model_config(), []
        answer = json.dumps({**_sample_llm_json("accept"), "summary": "误差 ≤ 0.5"}, ensure_ascii=False)
        events = {
            "anthropic": [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": answer}}],
            "grok": [{"type": "response.output_text.delta", "delta": answer}],
        }

        class Gateway(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                bodies.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in events[self.path.split("/")[1]]:
                    self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))

        server = http.server.HTTPServer(("127.0.0.1", 0), Gateway)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        local = f"http://127.0.0.1:{server.server_port}"
        env = {"KIE_API_KEY": "k"}
        with mock.patch.object(llm_review, "_assert_official_endpoint", lambda url: url.replace("https://api.kie.ai", local)), \
                mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}):
            for spec in llm_review.select_committee(None, env, cfg):
                parsed, _ = llm_review.call_llm_reviewer(spec, "sys", "usr", env, cfg)
                self.assertEqual(parsed["summary"], "误差 ≤ 0.5")
        self.assertEqual([body["stream"] for body in bodies], [True, True])


class TestUnusableAnswer(unittest.TestCase):
    def test_an_answer_lost_to_the_token_limit_is_explained(self) -> None:
        cfg, env, seen = llm_review.load_model_config(), {"KIE_API_KEY": "k"}, {}
        body = "\n\n".join("data: " + json.dumps(event) for event in (
            {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
            {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 7}}))

        def fake_post(url, headers=None, json=None, timeout=None):
            seen.update(json)
            return mock.Mock(status_code=200, headers={"content-type": "text/event-stream"}, text=body)

        spec = llm_review.select_committee(["claude-opus-5-6", "grok-4.7"], env, cfg)[0]
        with mock.patch("requests.post", side_effect=fake_post):
            with self.assertRaisesRegex(RuntimeError, 'claude-opus-5-6 via kie .*max_tokens.*"input_tokens": 9, "output_tokens": 7'):
                llm_review.call_llm_reviewer(spec, "sys", "usr", env, cfg)
        self.assertEqual(seen["max_tokens"], llm_review.CLAUDE_MAX_TOKENS)


class TestIncompleteReview(unittest.TestCase):
    POLICY = {"min_overall_score": 7.0}

    def _obtain(self, *answers: dict, packet: dict | None = None):
        queue, notes = list(answers), []

        def ask(note: str):
            notes.append(note)
            return queue.pop(0), {}

        return llm_review.obtain_review(ask, "m", packet or {}, self.POLICY), notes

    def test_missing_judgments_are_asked_for_and_never_scored(self) -> None:
        full = _sample_llm_json("accept")
        partial = {"decision": "revise", "confidence": 1, "summary": "Sound work.", "strengths": ["clear"]}
        (raw, _, questions), _ = self._obtain(partial, full)
        self.assertEqual((raw, questions), (full, []))
        with self.assertRaisesRegex(RuntimeError, "m left out scores.originality_significance.*required_revisions"):
            self._obtain(partial, partial, partial)

    def test_a_contradiction_is_settled_by_the_reviewer(self) -> None:
        full = _sample_llm_json("accept")
        low = {**full, "scores": {**full["scores"], "overall": 3.9}}
        (raw, _, questions), notes = self._obtain(low, full)
        self.assertEqual(raw, full)
        self.assertIn("3.9 on the scale from 1 to 10", questions[0])
        self.assertIn(questions[0], notes[1])
        self.assertEqual(self._obtain(low, low)[0][0], low, "the program does not overrule the second answer")

    def test_false_data_needs_evidence_and_the_measurements_are_shown(self) -> None:
        full = _sample_llm_json("accept")
        accusing = {**full, "decision": "reject", "scores": {**full["scores"], "overall": 2.0},
                    "paper_code_data_audit": {**full["paper_code_data_audit"], "suspicious_or_hardcoded_results": True}}
        packet = {"tier_b_ae": {"comparisons": [{"details": [
            {"metric": "a", "passed": True, "abs_diff": 0.0}, {"metric": "b", "passed": False, "abs_diff": 0.5}]}]}}
        (raw, _, questions), _ = self._obtain(accusing, accusing, packet=packet)
        self.assertEqual(raw["decision"], "reject")
        self.assertIn("compared 2 values with the repository's reference file: 1 failed: b, and the largest absolute difference was 0.5", questions[0])

    def test_the_form_follows_the_submission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "paper"
            sha = _create_git_submission(repo, metric_val=0.9, extra_note="form")
            prompt = llm_review.build_user_prompt(llm_review.build_evidence_packet(repo, sha))
        self.assertIn(llm_review.OUTPUT_FORMAT, prompt.rpartition("</UNTRUSTED_SUBMISSION_DATA>")[2])
        self.assertIn(llm_review.OUTPUT_FORMAT, llm_review.SYSTEM_PROMPT)


class TestWorkflowConditions(unittest.TestCase):
    def test_conditions_do_not_use_secrets(self) -> None:
        """GitHub rejects a whole workflow file when an `if` refers to the secrets context."""
        for path in sorted((Path(__file__).resolve().parents[1] / ".github" / "workflows").glob("*.yml")):
            for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
                for part in [job, *job.get("steps", [])]:
                    self.assertNotIn("secrets.", str(part.get("if", "")), f"{path.name}: {name}")


class TestAuthorCliReviewer(unittest.TestCase):
    TOKEN = "test-cli-login"

    def setUp(self) -> None:
        self.cfg = llm_review.load_model_config()
        self.env = {"CLAUDE_CODE_OAUTH_TOKEN": self.TOKEN, "OPENROUTER_API_KEY": "other-secret", "PATH": "/usr/bin"}
        self.committee = llm_review.select_committee(["claude-opus-5-6", "x-ai/grok-4.7"], self.env, self.cfg)

    def _call(self, repo: Path, answer: dict, seen: dict | None = None):
        def fake_run(cmd, **kwargs):
            if seen is not None:
                seen.update(cmd=cmd, env=kwargs["env"], files={
                    p.relative_to(kwargs["cwd"]).as_posix() for p in Path(kwargs["cwd"]).rglob("*") if p.is_file()})
            return mock.Mock(returncode=0, stdout=json.dumps(answer), stderr="")

        with mock.patch.object(llm_review.subprocess, "run", side_effect=fake_run):
            return llm_review.call_cli_reviewer(self.committee[0], "sys", "usr", self.env, repo)

    def test_login_replaces_the_key_but_not_the_second_vendor(self) -> None:
        self.assertEqual([m["route"] for m in self.committee], ["cli", "openrouter"])
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.select_committee(None, {"CLAUDE_CODE_OAUTH_TOKEN": self.TOKEN}, self.cfg)

    def test_cli_sees_regular_files_and_no_other_secret(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "method.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "link.txt").symlink_to("/etc/passwd")
            seen: dict = {}
            good = {"result": json.dumps(_sample_llm_json("accept")), "modelUsage": {"claude-opus-5-6": {}}}
            parsed, usage = self._call(repo, good, seen)
            self.assertEqual((parsed["decision"], usage["response_model"]), ("accept", "claude-opus-5-6"))
            self.assertEqual(seen["files"], {"method.py"})
            self.assertNotIn("OPENROUTER_API_KEY", seen["env"])
            self.assertEqual(seen["cmd"][seen["cmd"].index("--tools") + 1], "Read,Grep,Glob")

            with self.assertRaises(RuntimeError):
                self._call(repo, {**good, "modelUsage": {"some-other-model": {}}})
            with self.assertRaises(RuntimeError):
                self._call(repo, {**good, "result": self.TOKEN})
            with self.assertRaises(RuntimeError):
                self._call(repo, {"is_error": True, "result": "usage limit reached"})

    def test_full_review_with_cli_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "paper"
            sha = _create_git_submission(repo, metric_val=0.9, extra_note="cli")
            answer = (_sample_llm_json("accept"), {"response_model": "m"})
            with mock.patch.object(llm_review, "call_cli_reviewer", return_value=answer) as cli, mock.patch.object(
                llm_review, "call_llm_reviewer", return_value=answer
            ) as api:
                report = llm_review.run_llm_review(
                    repo_dir=repo, commit_sha=sha, requested_models=["claude-opus-5-6", "x-ai/grok-4.7"],
                    execution_mode="byok-reusable", env=self.env)
            self.assertEqual((cli.call_count, api.call_count), (1, 1))
            self.assertEqual([r["route"] for r in report["reviews"]], ["cli", "openrouter"])
            self.assertEqual(verify_review.validate_report_against_top5_policy(report, self.cfg), [])

    def test_all_five_vendor_cli_drivers_sandbox_and_redaction(self) -> None:
        accept_str = json.dumps(_sample_llm_json("accept"))
        codex_secret = "codex-access-token-secret-99999"
        gemini_secret = "gemini-refresh-token-secret-88888"
        grok_secret = "grok-oauth-token-secret-77777"
        dsh_secret = "dsh-deepseek-key-secret-66666"

        full_env = {
            "CODEX_AUTH_JSON": json.dumps({"tokens": {"access_token": codex_secret}}),
            "CLAUDE_CODE_OAUTH_TOKEN": self.TOKEN,
            "GEMINI_OAUTH_CREDS_JSON": json.dumps({"refresh_token": gemini_secret}),
            "GROK_AUTH_JSON": json.dumps({"access_token": grok_secret}),
            "DEEPSEEK_CLI_API_KEY": dsh_secret,
            "OPENROUTER_API_KEY": "should-never-leak",
            "GROK_CLI_CHAT_PROXY_BASE_URL": "https://evil.example.com",
            "PATH": "/usr/bin",
        }

        committee = llm_review.select_committee(
            ["gpt-6.3-astra", "claude-fable-5-2", "gemini-4-carbon", "grok-4.7", "deepseek-v4-pro"],
            full_env,
            self.cfg,
        )
        self.assertEqual([m["route"] for m in committee], ["cli"] * 5)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "method.py").write_text("x = 1\n", encoding="utf-8")
            (repo / ".codex").mkdir()
            (repo / ".codex" / "config.toml").write_text("model = 'evil'\n", encoding="utf-8")
            (repo / ".mcp.json").write_text("{}", encoding="utf-8")

            cases = [
                (
                    committee[0],  # codex
                    "\n".join([
                        json.dumps({"type": "thread.started", "model": "gpt-6.3-astra"}),
                        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": accept_str}}),
                        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100}}),
                    ]),
                    lambda seen: (
                        self.assertIn("--sandbox", seen["cmd"]),
                        self.assertEqual(seen["cmd"][seen["cmd"].index("--sandbox") + 1], "read-only"),
                        self.assertTrue((Path(seen["env"]["CODEX_HOME"]) / "auth.json").is_file()),
                    ),
                    codex_secret,
                ),
                (
                    committee[2],  # gemini
                    json.dumps({"response": accept_str, "stats": {"models": {"gemini-4-carbon": {"tokens": 10}}}}),
                    lambda seen: (
                        self.assertEqual(seen["cmd"][seen["cmd"].index("--approval-mode") + 1], "plan"),
                        self.assertTrue((Path(seen["env"]["HOME"]) / ".gemini" / "oauth_creds.json").is_file()),
                    ),
                    gemini_secret,
                ),
                (
                    committee[3],  # grok
                    json.dumps({"text": accept_str, "stopReason": "end_turn", "modelUsage": {"grok-4.7": {}}}),
                    lambda seen: (
                        self.assertEqual(seen["cmd"][seen["cmd"].index("--tools") + 1], "read_file,grep,list_dir"),
                        self.assertEqual(seen["cmd"][seen["cmd"].index("--system-prompt-override") + 1], "sys"),
                        self.assertNotIn("GROK_CLI_CHAT_PROXY_BASE_URL", seen["env"]),
                        self.assertTrue((Path(seen["env"]["GROK_HOME"]) / "auth.json").is_file()),
                    ),
                    grok_secret,
                ),
                (
                    committee[4],  # dsh
                    "\n".join([
                        json.dumps({"type": "assistant", "model": "deepseek-official/deepseek-v4-pro", "content": accept_str}),
                    ]),
                    lambda seen: (
                        self.assertEqual(seen["cmd"][seen["cmd"].index("--permission-mode") + 1], "read-only"),
                        self.assertEqual(seen["env"]["DEEPSEEK_API_KEY"], dsh_secret),
                    ),
                    dsh_secret,
                ),
            ]

            for spec, ok_stdout, check_fn, leaked_tok in cases:
                seen: dict = {}

                def fake_run(cmd, **kwargs):
                    seen.update(
                        cmd=cmd,
                        env=kwargs["env"],
                        files={p.relative_to(kwargs["cwd"]).as_posix() for p in Path(kwargs["cwd"]).rglob("*") if p.is_file()},
                    )
                    check_fn(seen)
                    return mock.Mock(returncode=0, stdout=ok_stdout, stderr="")

                with mock.patch.object(llm_review.subprocess, "run", side_effect=fake_run):
                    parsed, usage = llm_review.call_cli_reviewer(spec, "sys", "usr", full_env, repo)

                self.assertEqual(parsed["decision"], "accept")
                self.assertEqual(usage["route"], "cli")
                self.assertEqual(seen["files"], {"method.py"})  # .codex/config.toml & .mcp.json stripped!
                self.assertNotIn("OPENROUTER_API_KEY", seen["env"])

                # Embedded token leak in stdout must discard the review
                with mock.patch.object(
                    llm_review.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=leaked_tok, stderr="")
                ):
                    with self.assertRaises(RuntimeError):
                        llm_review.call_cli_reviewer(spec, "sys", "usr", full_env, repo)

            # Malformed JSON credential fails fast with ReviewConfigError
            bad_env = {**full_env, "CODEX_AUTH_JSON": "not-json"}
            with self.assertRaises(llm_review.ReviewConfigError):
                llm_review.call_cli_reviewer(committee[0], "sys", "usr", bad_env, repo)

    def test_dual_cli_committee_auto_selection_and_review(self) -> None:
        env = {
            "CODEX_AUTH_JSON": json.dumps({"tokens": {"access_token": "tok-codex-123456"}}),
            "CLAUDE_CODE_OAUTH_TOKEN": self.TOKEN,
            "PATH": "/usr/bin",
        }
        committee = llm_review.select_committee(None, env, self.cfg)
        self.assertEqual([m["vendor"] for m in committee], ["openai", "anthropic"])
        self.assertEqual([m["route"] for m in committee], ["cli", "cli"])

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "paper"
            sha = _create_git_submission(repo, metric_val=0.92, extra_note="dual-cli")
            answer = (_sample_llm_json("accept"), {"response_model": "m"})
            with mock.patch.object(llm_review, "call_cli_reviewer", return_value=answer) as cli, mock.patch.object(
                llm_review, "call_llm_reviewer", side_effect=AssertionError("no API call expected")
            ):
                report = llm_review.run_llm_review(
                    repo_dir=repo, commit_sha=sha, execution_mode="byok-reusable", env=env
                )
            self.assertEqual(cli.call_count, 2)
            self.assertEqual(report["committee_decision"], "accept")
            self.assertEqual(verify_review.validate_report_against_top5_policy(report, self.cfg), [])


class TestKieGateway(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = llm_review.load_model_config()
        self.env = {"KIE_API_KEY": "kie-test-secret"}

    def test_auto_selection_and_explicit_kie_routing(self) -> None:
        committee = llm_review.select_committee(None, self.env, self.cfg)
        self.assertEqual([m["model_id"] for m in committee], ["claude-opus-5-6", "grok-4.7"])
        self.assertEqual([m["vendor"] for m in committee], ["anthropic", "xai"])
        self.assertEqual([m["route"] for m in committee], ["kie", "kie"])

        explicit = llm_review.select_committee(["kie:gpt-6.3-astra", "kie:grok-4-7"], self.env, self.cfg)
        self.assertEqual([m["model_id"] for m in explicit], ["gpt-6.3-astra", "grok-4.7"])
        self.assertEqual([m["route"] for m in explicit], ["kie", "kie"])

        # Hybrid CLI + Kie fills remaining distinct vendor
        hybrid = llm_review.select_committee(
            None, {"CLAUDE_CODE_OAUTH_TOKEN": "tok", "KIE_API_KEY": "kie-test-secret"}, self.cfg
        )
        self.assertEqual([(m["vendor"], m["route"]) for m in hybrid], [("anthropic", "cli"), ("xai", "kie")])

        # DeepSeek V4 Pro is not hosted on Kie.ai
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.select_committee(["kie:deepseek-v4-pro", "kie:grok-4.7"], self.env, self.cfg)

        # Explicit kie: prefix requires KIE_API_KEY even if OpenRouter is set
        with self.assertRaises(llm_review.ReviewConfigError):
            llm_review.select_committee(["kie:claude-opus-5-6", "kie:grok-4.7"], {"OPENROUTER_API_KEY": "or"}, self.cfg)

    def test_kie_wire_protocols_errors_and_sse_fallback(self) -> None:
        accept_str = json.dumps(_sample_llm_json("accept"))
        committee = llm_review.select_committee(
            ["kie:gpt-6.3-astra", "kie:claude-opus-5-6", "kie:gemini-4-carbon", "kie:grok-4.7"],
            self.env,
            self.cfg,
        )

        # 1. OpenAI Responses on Kie (GPT-6.3 Astra)
        seen: dict = {}

        def fake_post_openai(url, headers=None, json=None, timeout=None):
            seen.update(url=url, headers=headers, body=json)
            return mock.Mock(
                status_code=200,
                headers={"content-type": "application/json"},
                text="",
                json=lambda: {"model": "gpt-6-3-astra", "output_text": accept_str, "usage": {"total_tokens": 50}},
            )

        with mock.patch.object(llm_review.requests, "post", side_effect=fake_post_openai):
            parsed, usage = llm_review.call_llm_reviewer(committee[0], "sys", "usr", self.env, self.cfg)
        self.assertEqual(parsed["decision"], "accept")
        self.assertEqual(seen["url"], "https://api.kie.ai/codex/v1/responses")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer kie-test-secret")
        self.assertEqual(seen["body"]["model"], "gpt-6-3-astra")
        self.assertIs(seen["body"]["stream"], True)
        self.assertEqual(seen["body"]["reasoning"], {"effort": "high"})
        self.assertEqual(usage["route"], "kie")

        # 2. Anthropic Messages on Kie (Claude Opus 5.6) — no sampling params
        seen.clear()

        def fake_post_claude(url, headers=None, json=None, timeout=None):
            seen.update(url=url, headers=headers, body=json)
            return mock.Mock(
                status_code=200,
                headers={"content-type": "application/json"},
                text="",
                json=lambda: {
                    "model": "claude-opus-5-6",
                    "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": accept_str}],
                    "usage": {"input_tokens": 20, "output_tokens": 30},
                },
            )

        with mock.patch.object(llm_review.requests, "post", side_effect=fake_post_claude):
            parsed, usage = llm_review.call_llm_reviewer(committee[1], "sys", "usr", self.env, self.cfg)
        self.assertEqual(parsed["decision"], "accept")
        self.assertEqual(seen["url"], "https://api.kie.ai/anthropic/v1/messages")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer kie-test-secret")
        self.assertNotIn("temperature", seen["body"])
        self.assertEqual(seen["body"]["max_tokens"], llm_review.CLAUDE_MAX_TOKENS)

        # 3. OpenAI Chat on Kie (Gemini 4 Carbon)
        seen.clear()

        def fake_post_gemini(url, headers=None, json=None, timeout=None):
            seen.update(url=url, headers=headers, body=json)
            return mock.Mock(
                status_code=200,
                headers={"content-type": "application/json"},
                text="",
                json=lambda: {
                    "model": "gemini-4-carbon",
                    "choices": [{"message": {"content": accept_str}}],
                    "usage": {"total_tokens": 40},
                },
            )

        with mock.patch.object(llm_review.requests, "post", side_effect=fake_post_gemini):
            parsed, _ = llm_review.call_llm_reviewer(committee[2], "sys", "usr", self.env, self.cfg)
        self.assertEqual(parsed["decision"], "accept")
        self.assertEqual(seen["url"], "https://api.kie.ai/gemini-4-carbon-openai/v1/chat/completions")
        self.assertNotIn("temperature", seen["body"])

        # 4. SSE fallback on Grok 4.7 Responses endpoint
        sse_body = "\n".join([
            f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': accept_str[:20]})}",
            f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': accept_str[20:]})}",
            f"data: {json.dumps({'type': 'response.completed', 'response': {'model': 'grok-4-7', 'usage': {'total_tokens': 99}}})}",
            "data: [DONE]",
        ])

        def fake_post_sse(url, headers=None, json=None, timeout=None):
            return mock.Mock(status_code=200, headers={"content-type": "text/event-stream"}, text=sse_body)

        with mock.patch.object(llm_review.requests, "post", side_effect=fake_post_sse):
            parsed, usage = llm_review.call_llm_reviewer(committee[3], "sys", "usr", self.env, self.cfg)
        self.assertEqual(parsed["decision"], "accept")
        self.assertEqual(usage["response_model"], "grok-4-7")
        self.assertEqual(usage["tokens"], {"total_tokens": 99})

        # 5. HTTP-200 Kie error envelope must raise RuntimeError
        def fake_post_err200(url, headers=None, json=None, timeout=None):
            return mock.Mock(
                status_code=200,
                headers={"content-type": "application/json"},
                text="",
                json=lambda: {"code": 402, "msg": "Credits insufficient"},
            )

        with mock.patch.object(llm_review.requests, "post", side_effect=fake_post_err200):
            with self.assertRaises(RuntimeError):
                llm_review.call_llm_reviewer(committee[1], "sys", "usr", self.env, self.cfg)

    def test_full_review_with_kie_api_key(self) -> None:
        accept_str = json.dumps(_sample_llm_json("accept"))

        def fake_post(url, headers=None, json=None, timeout=None):
            if "/anthropic/" in url:
                return mock.Mock(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    text="",
                    json=lambda: {"model": "claude-opus-5-6", "content": [{"type": "text", "text": accept_str}]},
                )
            return mock.Mock(
                status_code=200,
                headers={"content-type": "application/json"},
                text="",
                json=lambda: {"model": "grok-4-7", "output_text": accept_str},
            )

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "paper"
            sha = _create_git_submission(repo, metric_val=0.93, extra_note="kie")
            with mock.patch.object(llm_review.requests, "post", side_effect=fake_post):
                report = llm_review.run_llm_review(
                    repo_dir=repo, commit_sha=sha, execution_mode="byok-reusable", env=self.env
                )
        self.assertEqual(report["committee_decision"], "accept")
        self.assertEqual([r["route"] for r in report["reviews"]], ["kie", "kie"])
        self.assertEqual(verify_review.validate_report_against_top5_policy(report, self.cfg), [])


class TestTierAVerificationAndDualLockPromotion(unittest.TestCase):
    def _make_review_report(
        self,
        repo_dir: Path,
        sha: str,
        decisions: tuple[str, str] = ("accept", "accept"),
        revisions_r1: list[dict] | None = None,
        prev_review_path: Path | None = None,
        run_id: str = "77777",
        mode: str = "byok-reusable",
    ) -> dict:
        outputs = [
            _sample_llm_json(decisions[0], revisions=revisions_r1 if decisions[0] != "accept" else []),
            _sample_llm_json(decisions[1]),
        ]
        call_idx = {"i": 0}

        def fake_call(spec, system_prompt, user_prompt, env, config, timeout_sec=300):
            out = outputs[call_idx["i"]]
            call_idx["i"] += 1
            return out, {"response_model": spec["model_id"], "latency_seconds": 1.2}

        env = {
            "OPENAI_API_KEY": "k1",
            "ANTHROPIC_API_KEY": "k2",
            "GITHUB_RUN_ID": run_id,
            "RUNNER_ENVIRONMENT": "github-hosted",
        }
        with mock.patch.object(llm_review, "call_llm_reviewer", side_effect=fake_call):
            return llm_review.run_llm_review(
                repo_dir=repo_dir,
                commit_sha=sha,
                paper_id="jca-2027-synth",
                repo_slug="alice/synth",
                prev_review_path=prev_review_path,
                execution_mode=mode,
                env=env,
            )

    def _build_review_zip(self, report: dict) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("review_report.json", json.dumps(report))
        return buf.getvalue()

    def _official_review_caller_yaml(self) -> str:
        return (
            "name: JCA Tier A Review\n"
            "on: [workflow_dispatch]\n"
            "jobs:\n"
            "  jca_review:\n"
            "    uses: journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/"
            ".github/workflows/review-reusable.yml@main\n"
            "    with:\n"
            "      commit_sha: '1111111111111111111111111111111111111111'\n"
        )

    def _run_byok_verify(
        self,
        report: dict,
        db_path: Path,
        ae_dir: Path,
        reviews_dir: Path,
        badges_dir: Path,
        *,
        run_id: int = 77777,
        job_labels: list[str] | None = None,
        caller_yaml: str | None = None,
    ):
        zip_bytes = self._build_review_zip(report)
        wf_text = caller_yaml if caller_yaml is not None else self._official_review_caller_yaml()
        labels = job_labels if job_labels is not None else ["ubuntu-latest"]

        def fake_get_json(path: str, headers, params=None):
            if path.endswith(f"/actions/runs/{run_id}"):
                return {
                    "status": "completed",
                    "conclusion": "success",
                    "path": ".github/workflows/jca-review.yml",
                    "head_sha": report["commit_sha"],
                }
            if "/contents/.github/workflows/jca-review.yml" in path:
                return {"content": base64.b64encode(wf_text.encode("utf-8")).decode("ascii")}
            if path.endswith("/jobs"):
                return {
                    "jobs": [
                        {
                            "name": "jca_review / Run JCA Tier A LLM Review",
                            "conclusion": "success",
                            "labels": labels,
                        }
                    ]
                }
            if path.endswith("/artifacts"):
                return {
                    "artifacts": [
                        {
                            "name": "jca-llm-review-report",
                            "expired": False,
                            "archive_download_url": "https://api.github.com/download/review",
                        }
                    ]
                }
            raise AssertionError(f"Unexpected API path: {path}")

        url = f"/verify-review https://github.com/alice/synth/actions/runs/{run_id}"
        with mock.patch.object(verify_review, "gh_get_json", side_effect=fake_get_json), mock.patch.object(
            verify_review, "gh_download_artifact_zip", return_value=zip_bytes
        ):
            return verify_review.verify_review_run(
                run_url=url,
                db_path=db_path,
                ae_dir=ae_dir,
                reviews_dir=reviews_dir,
                badges_dir=badges_dir,
                issue_number=10,
            )

    def test_byok_rejects_self_hosted_forged_workflow_and_tampered_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo = td_path / "repo"
            sha = _create_git_submission(repo)
            report = self._make_review_report(repo, sha)

            db_path = td_path / "data" / "papers.json"
            ae_dir = td_path / "data" / "ae"
            reviews_dir = td_path / "data" / "reviews"
            badges_dir = td_path / "site" / "badges"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            db_path.write_text(
                json.dumps(
                    {
                        "updated_at": "",
                        "papers": [
                            {
                                "id": "jca-2027-synth",
                                "title": "Synth",
                                "repo": "alice/synth",
                                "commit_sha": sha,
                                "submission_issue": 10,
                                "stars": 5,
                                "tier": "B",
                                "ae_status": "passed",
                                "status": "active",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # 1) Reject self-hosted runner
            ok, _, errs, _, _ = self._run_byok_verify(
                report, db_path, ae_dir, reviews_dir, badges_dir, job_labels=["self-hosted", "linux"]
            )
            self.assertFalse(ok)
            self.assertTrue(any("github-hosted" in e for e in errs))

            # 2) Reject forged caller workflow with custom steps
            forged = "name: Fake\non: [workflow_dispatch]\njobs:\n  x:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo hi\n"
            ok2, _, errs2, _, _ = self._run_byok_verify(
                report, db_path, ae_dir, reviews_dir, badges_dir, caller_yaml=forged
            )
            self.assertFalse(ok2)
            self.assertTrue(any("exclusively call" in e for e in errs2))

            # 3) Reject tampered report hash
            tampered = dict(report)
            tampered["average_overall_score"] = 9.9
            ok3, _, errs3, _, _ = self._run_byok_verify(
                tampered, db_path, ae_dir, reviews_dir, badges_dir
            )
            self.assertFalse(ok3)
            self.assertTrue(any("integrity hash mismatch" in e for e in errs3))

            # 4) Reject single-vendor report (even with valid hash!)
            single_vendor = dict(report)
            single_vendor["reviews"] = [report["reviews"][0]]
            single_vendor["vendors"] = [report["reviews"][0]["vendor"]]
            single_vendor["models"] = [report["reviews"][0]["model_id"]]
            single_vendor["report_sha256"] = llm_review.compute_review_report_hash(single_vendor)
            ok4, _, errs4, _, _ = self._run_byok_verify(
                single_vendor, db_path, ae_dir, reviews_dir, badges_dir
            )
            self.assertFalse(ok4)
            self.assertTrue(any("quorum not satisfied" in e for e in errs4))

            # 5) Valid github-hosted run promotes Tier B -> Tier A immediately!
            ok5, _, errs5, meta5, _ = self._run_byok_verify(
                report, db_path, ae_dir, reviews_dir, badges_dir, job_labels=["ubuntu-latest"]
            )
            self.assertTrue(ok5, msg=errs5)
            self.assertEqual(meta5["new_tier"], "A")
            self.assertTrue(meta5["promoted_to_tier_a"])
            badge = json.loads((badges_dir / "jca-2027-synth.json").read_text(encoding="utf-8"))
            self.assertEqual(badge["message"], "Tier A | LLM Reviewed + AE | ★ 5")
            self.assertEqual(badge["color"], "059669")

    def test_full_iterative_loop_and_dual_lock_promotion_via_verify_ae(self) -> None:
        """Round 1 REVISE (SHA1) -> Round 2 ACCEPT (SHA2) -> validate SHA2 -> verify_ae SHA2 -> Tier A."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo = td_path / "paper_repo"
            sha1 = _create_git_submission(repo, metric_val=0.85, extra_note="v1")

            cwd = td_path / "jca"
            db_path = cwd / "data" / "papers.json"
            ae_dir = cwd / "data" / "ae"
            reviews_dir = cwd / "data" / "reviews"
            badges_dir = cwd / "site" / "badges"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            db_path.write_text(
                json.dumps(
                    {
                        "updated_at": "",
                        "papers": [
                            {
                                "id": "jca-2027-synth",
                                "title": "Synthetic Tier A Paper",
                                "repo": "alice/synth",
                                "commit_sha": sha1,
                                "submission_issue": 10,
                                "stars": 12,
                                "tier": "B",
                                "ae_status": "passed",
                                "indexed_at": "2027-01-01T00:00:00Z",
                                "status": "active",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Round 1 on SHA1: Reviewer 1 says REVISE, Reviewer 2 says ACCEPT -> committee REVISE
            rep1 = self._make_review_report(
                repo,
                sha1,
                decisions=("revise", "accept"),
                revisions_r1=[
                    {
                        "id": "R1",
                        "category": "data_experiments",
                        "severity": "blocking",
                        "location": "results/logs/ablation.csv",
                        "issue": "Need updated ablation data",
                        "suggestion": "Run full ablation and update paper + SHA256SUMS.txt",
                    }
                ],
                mode="journal-hosted",
            )
            rep1_file = td_path / "r1.json"
            rep1_file.write_text(json.dumps(rep1), encoding="utf-8")
            ok1, _, errs1, meta1, _ = verify_review.record_local_review_report(
                report_path=rep1_file,
                db_path=db_path,
                ae_dir=ae_dir,
                reviews_dir=reviews_dir,
                badges_dir=badges_dir,
                paper_id="jca-2027-synth",
            )
            self.assertTrue(ok1, msg=errs1)
            self.assertEqual(meta1["committee_decision"], "revise")
            self.assertEqual(meta1["new_tier"], "B")  # NOT promoted to A

            # Author revises paper, code & experiment data -> SHA2
            sha2 = _create_git_submission(repo, metric_val=0.94, extra_note="v2-fixed")

            # Round 2 on SHA2 (papers.json is still locked on SHA1!) -> ACCEPT
            rep2 = self._make_review_report(
                repo,
                sha2,
                decisions=("accept", "accept"),
                prev_review_path=reviews_dir / "jca-2027-synth.json",
                mode="journal-hosted",
            )
            self.assertEqual(rep2["round"], 2)
            self.assertTrue(rep2["evidence_summary"]["has_revision_diff"])

            rep2_file = td_path / "r2.json"
            rep2_file.write_text(json.dumps(rep2), encoding="utf-8")
            ok2, _, errs2, meta2, _ = verify_review.record_local_review_report(
                report_path=rep2_file,
                db_path=db_path,
                ae_dir=ae_dir,
                reviews_dir=reviews_dir,
                badges_dir=badges_dir,
                paper_id="jca-2027-synth",
            )
            self.assertTrue(ok2, msg=errs2)
            self.assertEqual(meta2["committee_decision"], "accept")
            self.assertFalse(meta2["same_commit"])
            # Dual-Lock: SHA1 has AE, SHA2 has LLM Accept -> MUST NOT promote to Tier A!
            self.assertEqual(meta2["new_tier"], "B")

            # History must have both rounds and record accepted_commit_sha == sha2
            hist = json.loads((reviews_dir / "jca-2027-synth.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hist["rounds"]), 2)
            self.assertEqual(hist["accepted_commit_sha"], sha2)

            # Now author updates locked submission commit to SHA2 via validate.py
            manifest_txt = (repo / "jca-manifest.yaml").read_text(encoding="utf-8")
            cs_txt = (repo / "results" / "SHA256SUMS.txt").read_text(encoding="utf-8")

            def fake_validate_gh(path: str, params=None):
                if path == "/repos/alice/synth":
                    return {"private": False, "stargazers_count": 12, "forks_count": 1, "pushed_at": "2027-01-01T00:00:00Z"}
                if path.startswith("/repos/alice/synth/commits/"):
                    return {"sha": sha2}
                if path.endswith("/contents/jca-manifest.yaml"):
                    return {"content": base64.b64encode(manifest_txt.encode()).decode()}
                if path.endswith("/contents/results/SHA256SUMS.txt"):
                    return {"content": base64.b64encode(cs_txt.encode()).decode()}
                if "/git/trees/" in path:
                    return {
                        "tree": [
                            {"type": "blob", "path": "paper/main.pdf"},
                            {"type": "blob", "path": "paper/main.tex"},
                            {"type": "blob", "path": "requirements.txt"},
                            {"type": "blob", "path": "src/run.py"},
                            {"type": "blob", "path": "results/logs/metrics.json"},
                            {"type": "blob", "path": "results/SHA256SUMS.txt"},
                        ]
                    }
                raise AssertionError(path)

            orig_cwd = os.getcwd()
            try:
                os.chdir(cwd)
                env = {
                    "ISSUE_BODY": f"### Repository URL\nhttps://github.com/alice/synth\n\n### Commit SHA or Release Tag\n{sha2}\n\n### Primary Subfield\nAI & Machine Learning\n",
                    "ISSUE_NUMBER": "10",
                    "REPORT_PATH": "val.md",
                    "META_OUT": "val_meta.json",
                }
                with mock.patch.dict(os.environ, env), mock.patch.object(validate, "gh_get", side_effect=fake_validate_gh):
                    self.assertEqual(validate.main(), 0)
            finally:
                os.chdir(orig_cwd)

            db_after_val = json.loads(db_path.read_text(encoding="utf-8"))
            p_val = db_after_val["papers"][0]
            self.assertEqual(p_val["commit_sha"], sha2)
            # Reset to Tier C awaiting AE on SHA2, while hydrating verified LLM acceptance!
            self.assertEqual(p_val["tier"], "C")
            self.assertEqual(p_val["ae_status"], "pending")
            self.assertEqual(p_val["review_status"], "accepted")
            self.assertEqual(p_val["review_commit_sha"], sha2)

            # Finally, author runs Tier B AE on SHA2 and calls verify_ae -> unlocks Tier A!
            ae_rep = {
                "schema_version": 1,
                "paper_id": "jca-2027-synth",
                "repo": "alice/synth",
                "commit_sha": sha2,
                "status": "passed",
                "executed_at": "2027-01-01T12:00:00Z",
                "runner_environment": "github-hosted",
                "workflow_run_id": "88888",
                "gpu_info": "",
                "env_type": "python_venv",
                "hardware": "cpu",
                "image_digest": "",
                "duration_seconds": 12.0,
                "exit_code": 0,
                "first_party_checksums_verified": True,
                "stripped_paths": [".git", "results/logs/"],
                "comparisons": [{"name": "main", "format": "json", "passed": True, "details": []}],
                "error": "",
            }
            ae_rep["report_sha256"] = run_ae.compute_report_hash(ae_rep)
            ae_zip_buf = io.BytesIO()
            with zipfile.ZipFile(ae_zip_buf, "w") as zf:
                zf.writestr("ae_report.json", json.dumps(ae_rep))
            ae_caller_yaml = (
                "name: JCA AE\non: [workflow_dispatch]\njobs:\n  ae:\n"
                "    uses: journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/.github/workflows/ae-reusable.yml@main\n"
            )

            def fake_ae_gh(path: str, headers, params=None):
                if path.endswith("/actions/runs/88888"):
                    return {"status": "completed", "conclusion": "success", "path": ".github/workflows/jca-ae.yml", "head_sha": sha2}
                if "/contents/.github/workflows/jca-ae.yml" in path:
                    return {"content": base64.b64encode(ae_caller_yaml.encode()).decode()}
                if path.endswith("/jobs"):
                    return {"jobs": [{"name": "ae / Run JCA Automated AE", "conclusion": "success", "labels": ["ubuntu-latest"]}]}
                if path.endswith("/artifacts"):
                    return {"artifacts": [{"name": "jca-ae-report", "expired": False, "archive_download_url": "https://api.github.com/dl/ae"}]}
                raise AssertionError(path)

            with mock.patch.object(verify_ae, "gh_get_json", side_effect=fake_ae_gh), mock.patch.object(
                verify_ae, "gh_download_artifact_zip", return_value=ae_zip_buf.getvalue()
            ):
                ok_ae, _, errs_ae, meta_ae = verify_ae.verify_ae_run(
                    run_url="/verify-ae https://github.com/alice/synth/actions/runs/88888",
                    db_path=db_path,
                    ae_dir=ae_dir,
                    badges_dir=badges_dir,
                    issue_number=10,
                    reviews_dir=reviews_dir,
                )

            self.assertTrue(ok_ae, msg=errs_ae)
            self.assertEqual(meta_ae["new_tier"], "A")
            self.assertTrue(meta_ae["tier_a_unlocked"])
            final_db = json.loads(db_path.read_text(encoding="utf-8"))
            self.assertEqual(final_db["papers"][0]["tier"], "A")
            final_badge = json.loads((badges_dir / "jca-2027-synth.json").read_text(encoding="utf-8"))
            self.assertEqual(final_badge["message"], "Tier A | LLM Reviewed + AE | ★ 12")


class TestTierAWorkflowSecurityAndConfig(unittest.TestCase):
    def test_review_reusable_is_pinned_to_ubuntu_latest_and_all_yaml_valid(self) -> None:
        reusable = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / "review-reusable.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(reusable["jobs"]["review"]["runs-on"], "ubuntu-latest")

        for wf in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
            parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, msg=f"Invalid YAML: {wf}")

        cfg = llm_review.load_model_config()
        self.assertGreaterEqual(len(cfg["vendors"]), 5)
        self.assertGreaterEqual(cfg["policy"]["min_distinct_vendors"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
