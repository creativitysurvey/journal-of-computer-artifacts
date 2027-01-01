#!/usr/bin/env python3
"""Unit and end-to-end tests for JCA Tier B Automated AE & tier decoupling."""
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

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import run_ae  # noqa: E402
import sync_stars  # noqa: E402
import verify_ae  # noqa: E402


def _make_sample_submission(
    root: Path,
    run_script_body: str,
    ae_override: dict | None = None,
    tamper_log: bool = False,
) -> Path:
    """Create a minimal valid JCA submission repository on disk."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / "paper").mkdir(parents=True, exist_ok=True)
    (root / "paper" / "main.pdf").write_bytes(b"%PDF-1.4\n%mock\n")
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "run.py").write_text(run_script_body, encoding="utf-8")
    (root / "requirements.txt").write_text("\n", encoding="utf-8")
    (root / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")

    logs_dir = root / "results" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = logs_dir / "metrics.json"
    metrics_file.write_text(
        json.dumps({"summary": {"auprc": 65.47, "auroc": 78.20}, "runs": [{"score": 0.91}], "ok": True}),
        encoding="utf-8",
    )
    csv_file = logs_dir / "table.csv"
    csv_file.write_text("scene,auprc,latency\nvaakitti,65.47,17.37\nvaastu,54.12,18.10\n", encoding="utf-8")
    trace_file = logs_dir / "trace.txt"
    trace_file.write_text("seed=42\nstatus=done\n", encoding="utf-8")

    sums = [
        f"{run_ae.sha256_file(metrics_file)}  results/logs/metrics.json",
        f"{run_ae.sha256_file(csv_file)}  results/logs/table.csv",
        f"{run_ae.sha256_file(trace_file)}  results/logs/trace.txt",
    ]
    (root / "results" / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    if tamper_log:
        metrics_file.write_text(json.dumps({"summary": {"auprc": 99.99}}), encoding="utf-8")

    ae_block = ae_override or {
        "env": {"type": "python_venv", "requirements": "requirements.txt"},
        "hardware": "cpu",
        "timeout_minutes": 5,
        "run_cmd": "python src/run.py --out $JCA_OUT_DIR",
        "compare": [
            {
                "name": "main_json",
                "first_party": "results/logs/metrics.json",
                "second_party": "metrics.json",
                "format": "json",
                "metrics": [
                    {"key": "summary.auprc", "atol": 0.01, "rtol": 0.01},
                    {"key": "summary.auroc", "atol": 0.01, "rtol": 0.01},
                    {"key": "runs.0.score", "atol": 0.005, "rtol": 0.01},
                    {"key": "ok", "exact": True},
                ],
            },
            {
                "name": "table_csv",
                "first_party": "results/logs/table.csv",
                "second_party": "table.csv",
                "format": "csv",
                "key_column": "scene",
                "columns": [
                    {"name": "auprc", "atol": 0.02, "rtol": 0.01},
                    {"name": "latency", "atol": 0.05, "rtol": 0.05},
                ],
            },
            {
                "name": "exact_trace",
                "first_party": "results/logs/trace.txt",
                "second_party": "trace.txt",
                "format": "sha256",
            },
        ],
    }

    manifest = {
        "title": "Test Artifact Paper",
        "authors": [{"name": "Alice Zhang"}],
        "subfield": "AI & Machine Learning",
        "license": "MIT",
        "abstract": "Synthetic artifact for deterministic AE unit testing.",
        "paper": {"pdf": "paper/main.pdf"},
        "artifact": {
            "code_dir": "src",
            "env_file": "requirements.txt",
            "entry_cmd": "python src/run.py",
            "logs_dir": "results/logs",
            "checksums": "results/SHA256SUMS.txt",
        },
        "ae": ae_block,
    }
    (root / "jca-manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return root


class TestAEConfigValidation(unittest.TestCase):
    def test_supports_all_three_env_types(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), "pass\n")
            manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))

            # 1. python_venv
            cfg = run_ae.validate_ae_config(manifest, repo)
            self.assertEqual(cfg["env"]["type"], "python_venv")

            # 2. dockerfile
            manifest["ae"]["env"] = {"type": "dockerfile", "dockerfile": "Dockerfile"}
            cfg = run_ae.validate_ae_config(manifest, repo)
            self.assertEqual(cfg["env"]["type"], "dockerfile")

            # 3. digest-pinned docker_image
            digest = "a" * 64
            manifest["ae"]["env"] = {
                "type": "docker_image",
                "image": f"ghcr.io/owner/repo@sha256:{digest}",
            }
            cfg = run_ae.validate_ae_config(manifest, repo)
            self.assertEqual(cfg["env"]["type"], "docker_image")

    def test_rejects_mutable_docker_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), "pass\n")
            manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))
            manifest["ae"]["env"] = {"type": "docker_image", "image": "ghcr.io/owner/repo:latest"}
            with self.assertRaises(run_ae.AEConfigError):
                run_ae.validate_ae_config(manifest, repo)

    def test_rejects_excessive_tolerance_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), "pass\n")
            manifest = yaml.safe_load((repo / "jca-manifest.yaml").read_text(encoding="utf-8"))

            # Excess rtol (> 0.05)
            manifest["ae"]["compare"][0]["metrics"][0]["rtol"] = 0.25
            with self.assertRaises(run_ae.AEConfigError):
                run_ae.validate_ae_config(manifest, repo)

            # Excess atol (> 0.05)
            manifest["ae"]["compare"][0]["metrics"][0]["rtol"] = 0.01
            manifest["ae"]["compare"][0]["metrics"][0]["atol"] = 5.0
            with self.assertRaises(run_ae.AEConfigError):
                run_ae.validate_ae_config(manifest, repo)

            # Path traversal in second_party
            manifest["ae"]["compare"][0]["metrics"][0]["atol"] = 0.01
            manifest["ae"]["compare"][0]["second_party"] = "../escape.json"
            with self.assertRaises(run_ae.AEConfigError):
                run_ae.validate_ae_config(manifest, repo)

            # Excess CPU timeout
            manifest["ae"]["compare"][0]["second_party"] = "metrics.json"
            manifest["ae"]["timeout_minutes"] = 60
            with self.assertRaises(run_ae.AEConfigError):
                run_ae.validate_ae_config(manifest, repo)


class TestEndToEndDeterministicAE(unittest.TestCase):
    def test_legitimate_reproduction_passes_and_strips_secrets(self) -> None:
        script = """
import json, os, sys
from pathlib import Path

assert "GITHUB_TOKEN" not in os.environ, "Secret leaked into AE child process!"
assert not Path(".git").exists(), ".git must be stripped!"
assert not Path("results/logs").exists(), "First-party logs must be stripped!"

out = Path(os.environ["JCA_OUT_DIR"])
(out / "metrics.json").write_text(json.dumps({
    "summary": {"auprc": 65.472, "auroc": 78.198},
    "runs": [{"score": 0.911}],
    "ok": True,
}), encoding="utf-8")
(out / "table.csv").write_text(
    "scene,auprc,latency\\nvaastu,54.11,18.40\\nvaakitti,65.48,17.50\\n",
    encoding="utf-8",
)
(out / "trace.txt").write_text("seed=42\\nstatus=done\\n", encoding="utf-8")
"""
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), script)
            with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "ghp_should_not_leak", "GITHUB_RUN_ID": "999"}):
                report = run_ae.run_ae(
                    repo_dir=repo,
                    paper_id="jca-2026-test",
                    repo_slug="alice/test-paper",
                    commit_sha="1" * 40,
                    runner_environment="github-hosted",
                )
            self.assertEqual(report["status"], "passed", msg=report)
            self.assertTrue(report["first_party_checksums_verified"])
            self.assertIn(".git", report["stripped_paths"])
            self.assertIn("results/logs/", report["stripped_paths"])
            self.assertEqual(report["report_sha256"], run_ae.compute_report_hash(report))
            self.assertEqual(len(report["comparisons"]), 3)
            self.assertTrue(all(c["passed"] for c in report["comparisons"]))

    def test_cheating_script_trying_to_copy_first_party_logs_fails(self) -> None:
        cheat_script = """
import os, shutil
from pathlib import Path
out = Path(os.environ["JCA_OUT_DIR"])
shutil.copy("results/logs/metrics.json", out / "metrics.json")
"""
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), cheat_script)
            report = run_ae.run_ae(repo_dir=repo, commit_sha="2" * 40)
            self.assertEqual(report["status"], "failed")
            self.assertNotEqual(report["exit_code"], 0)

    def test_metric_drift_and_nan_fail_comparison(self) -> None:
        bad_script = """
import json, os
from pathlib import Path
out = Path(os.environ["JCA_OUT_DIR"])
(out / "metrics.json").write_text(json.dumps({
    "summary": {"auprc": 40.0, "auroc": float("nan")},
    "runs": [{"score": 0.91}],
    "ok": True,
}), encoding="utf-8")
(out / "table.csv").write_text(
    "scene,auprc,latency\\nvaakitti,65.47,17.37\\nvaastu,54.12,18.10\\n",
    encoding="utf-8",
)
(out / "trace.txt").write_text("seed=42\\nstatus=done\\n", encoding="utf-8")
"""
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), bad_script)
            report = run_ae.run_ae(repo_dir=repo, commit_sha="3" * 40)
            self.assertEqual(report["status"], "failed")
            self.assertIn("main_json", report["error"])

    def test_tampered_first_party_checksum_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _make_sample_submission(Path(td), "pass\n", tamper_log=True)
            report = run_ae.run_ae(repo_dir=repo, commit_sha="4" * 40)
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["first_party_checksums_verified"])
            self.assertIn("SHA-256 mismatch", report["error"])

    def test_docker_image_command_uses_hardened_sandbox_and_gpu_and_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo = td_path / "repo"
            out_dir = td_path / "out"
            datasets_dir = td_path / "datasets"
            (datasets_dir / "vaa-kitti").mkdir(parents=True)
            out_dir.mkdir()
            _make_sample_submission(repo, "pass\n")

            digest_img = f"ghcr.io/owner/frozenecho@sha256:{'b' * 64}"
            ae_cfg = {
                "env": {"type": "docker_image", "image": digest_img},
                "hardware": "gpu",
                "timeout_minutes": 10,
                "run_cmd": "python src/run.py --out $JCA_OUT_DIR",
                "datasets": ["vaa-kitti"],
                "compare": [],
            }
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with mock.patch("subprocess.run", side_effect=fake_run):
                meta = run_ae.execute_experiment(ae_cfg, repo, out_dir, datasets_dir)

            self.assertEqual(meta["exit_code"], 0)
            self.assertEqual(calls[0][:2], ["docker", "pull"])
            run_cmd = calls[1]
            self.assertIn("--network", run_cmd)
            self.assertEqual(run_cmd[run_cmd.index("--network") + 1], "none")
            self.assertIn("--cap-drop=ALL", run_cmd)
            self.assertIn("--security-opt=no-new-privileges", run_cmd)
            self.assertIn("--read-only", run_cmd)
            self.assertIn("--gpus", run_cmd)
            self.assertTrue(any(arg.endswith(":/datasets/vaa-kitti:ro") for arg in run_cmd))


class TestAEVerificationAndPromotion(unittest.TestCase):
    def _build_artifact_zip(self, report: dict) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("ae_report.json", json.dumps(report))
        return buf.getvalue()

    def _valid_report(self, sha: str, run_id: int = 12345, runner_env: str = "github-hosted") -> dict:
        rep = {
            "schema_version": 1,
            "paper_id": "jca-2026-frozenecho",
            "repo": "creativitysurvey/frozenecho",
            "commit_sha": sha,
            "status": "passed",
            "executed_at": "2027-01-01T00:00:00Z",
            "runner_environment": runner_env,
            "workflow_run_id": str(run_id),
            "gpu_info": "NVIDIA A800-SXM4-80GB, 81920 MiB",
            "env_type": "docker_image",
            "hardware": "gpu",
            "image_digest": f"ghcr.io/creativitysurvey/frozenecho@sha256:{'c' * 64}",
            "duration_seconds": 42.5,
            "exit_code": 0,
            "first_party_checksums_verified": True,
            "stripped_paths": [".git", "results/logs/"],
            "comparisons": [{"name": "main", "format": "json", "passed": True, "details": []}],
            "error": "",
        }
        rep["report_sha256"] = run_ae.compute_report_hash(rep)
        return rep

    def _official_caller_yaml(self) -> str:
        return (
            "name: JCA AE\n"
            "on: [workflow_dispatch]\n"
            "jobs:\n"
            "  jca_ae:\n"
            "    uses: journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/"
            ".github/workflows/ae-reusable.yml@main\n"
            "    with:\n"
            "      commit_sha: 'e928df1372f6f09a328ba090c6af99f25063799a'\n"
        )

    def _run_verify(
        self,
        *,
        initial_tier: str = "C",
        run_owner: str = "creativitysurvey",
        run_repo: str = "frozenecho",
        run_id: int = 12345,
        caller_yaml: str | None = None,
        job_labels: list[str] | None = None,
        report_override: dict | None = None,
    ):
        locked_sha = "e928df1372f6f09a328ba090c6af99f25063799a"
        report = report_override or self._valid_report(locked_sha, run_id=run_id)
        zip_bytes = self._build_artifact_zip(report)
        wf_text = caller_yaml if caller_yaml is not None else self._official_caller_yaml()
        labels = job_labels if job_labels is not None else ["ubuntu-latest"]

        def fake_get_json(path: str, headers, params=None):
            if path.endswith(f"/actions/runs/{run_id}"):
                return {
                    "status": "completed",
                    "conclusion": "success",
                    "path": ".github/workflows/jca-ae.yml",
                    "head_sha": locked_sha,
                }
            if "/contents/.github/workflows/jca-ae.yml" in path:
                return {"content": base64.b64encode(wf_text.encode("utf-8")).decode("ascii")}
            if path.endswith("/jobs"):
                return {
                    "jobs": [
                        {
                            "name": "jca_ae / Run JCA Automated AE",
                            "conclusion": "success",
                            "labels": labels,
                        }
                    ]
                }
            if path.endswith("/artifacts"):
                return {
                    "artifacts": [
                        {
                            "name": "jca-ae-report",
                            "expired": False,
                            "archive_download_url": "https://api.github.com/download/1",
                        }
                    ]
                }
            raise AssertionError(f"Unexpected API path: {path}")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "papers.json"
            ae_dir = td_path / "ae"
            badges_dir = td_path / "badges"
            db_path.write_text(
                json.dumps(
                    {
                        "updated_at": "",
                        "papers": [
                            {
                                "id": "jca-2026-frozenecho",
                                "title": "FrozenEcho",
                                "repo": "creativitysurvey/frozenecho",
                                "commit_sha": locked_sha,
                                "submission_issue": 1,
                                "stars": 42,
                                "tier": initial_tier,
                                "status": "active",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            url = f"/verify-ae https://github.com/{run_owner}/{run_repo}/actions/runs/{run_id}"
            with mock.patch.object(verify_ae, "gh_get_json", side_effect=fake_get_json), mock.patch.object(
                verify_ae, "gh_download_artifact_zip", return_value=zip_bytes
            ):
                ok, checks, errors, meta = verify_ae.verify_ae_run(
                    run_url=url,
                    db_path=db_path,
                    ae_dir=ae_dir,
                    badges_dir=badges_dir,
                    issue_number=1,
                )
            updated_db = json.loads(db_path.read_text(encoding="utf-8"))
            badge_file = badges_dir / "jca-2026-frozenecho.json"
            badge = json.loads(badge_file.read_text(encoding="utf-8")) if badge_file.exists() else None
            ae_file = ae_dir / "jca-2026-frozenecho.json"
            stored_ae = json.loads(ae_file.read_text(encoding="utf-8")) if ae_file.exists() else None
            return ok, checks, errors, meta, updated_db, badge, stored_ae

    def test_promotes_tier_c_to_b_on_github_hosted(self) -> None:
        ok, _, errors, meta, db, badge, stored = self._run_verify(job_labels=["ubuntu-latest"])
        self.assertTrue(ok, msg=errors)
        self.assertEqual(meta["new_tier"], "B")
        self.assertEqual(meta["runner_type"], "github-hosted")
        self.assertEqual(meta["reproducer_type"], "author")
        self.assertEqual(db["papers"][0]["tier"], "B")
        self.assertEqual(db["papers"][0]["ae_status"], "passed")
        self.assertEqual(badge["message"], "Tier B | AE Passed | ★ 42")
        self.assertEqual(badge["color"], "2563eb")
        self.assertEqual(stored["runner_type"], "github-hosted")

    def test_classifies_self_hosted_and_third_party_fork(self) -> None:
        ok, _, errors, meta, db, _, _ = self._run_verify(
            run_owner="independent-lab",
            run_repo="frozenecho-fork",
            job_labels=["self-hosted", "linux", "gpu"],
        )
        self.assertTrue(ok, msg=errors)
        self.assertEqual(meta["runner_type"], "self-hosted")
        self.assertEqual(meta["reproducer_type"], "third-party")
        self.assertEqual(db["papers"][0]["ae_runner_type"], "self-hosted")
        self.assertEqual(db["papers"][0]["ae_reproducer_type"], "third-party")

    def test_preserves_higher_tier_a(self) -> None:
        ok, _, errors, meta, db, badge, _ = self._run_verify(initial_tier="A")
        self.assertTrue(ok, msg=errors)
        self.assertEqual(meta["new_tier"], "A")
        self.assertEqual(db["papers"][0]["tier"], "A")
        self.assertEqual(badge["message"], "Tier A | LLM Reviewed + AE | ★ 42")

    def test_rejects_forged_caller_workflow_with_custom_steps(self) -> None:
        forged_yaml = (
            "name: Fake AE\n"
            "on: [workflow_dispatch]\n"
            "jobs:\n"
            "  fake:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - run: echo fake\n"
        )
        ok, _, errors, _, _, _, _ = self._run_verify(caller_yaml=forged_yaml)
        self.assertFalse(ok)
        self.assertTrue(any("exclusively call" in e for e in errors))

    def test_rejects_mixed_official_and_rogue_job_workflow(self) -> None:
        mixed_yaml = (
            self._official_caller_yaml()
            + "  rogue:\n"
            + "    runs-on: ubuntu-latest\n"
            + "    steps:\n"
            + "      - run: echo spoof\n"
        )
        ok, _, errors, _, _, _, _ = self._run_verify(caller_yaml=mixed_yaml)
        self.assertFalse(ok)
        self.assertTrue(any("rogue" in e for e in errors))

    def test_rejects_commit_sha_mismatch_and_tampered_hash(self) -> None:
        wrong_sha_rep = self._valid_report("0" * 40)
        ok, _, errors, _, _, _, _ = self._run_verify(report_override=wrong_sha_rep)
        self.assertFalse(ok)
        self.assertTrue(any("does not match locked paper SHA" in e for e in errors))

        tampered = self._valid_report("e928df1372f6f09a328ba090c6af99f25063799a")
        tampered["duration_seconds"] = 0.01  # breaks report_sha256
        ok2, _, errors2, _, _, _, _ = self._run_verify(report_override=tampered)
        self.assertFalse(ok2)
        self.assertTrue(any("integrity hash mismatch" in e for e in errors2))

    def test_rejects_replayed_workflow_run_id(self) -> None:
        replayed = self._valid_report("e928df1372f6f09a328ba090c6af99f25063799a", run_id=99999)
        ok, _, errors, _, _, _, _ = self._run_verify(run_id=12345, report_override=replayed)
        self.assertFalse(ok)
        self.assertTrue(any("workflow_run_id" in e for e in errors))

    def test_dockerfile_execution_builds_runs_offline_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo = td_path / "repo"
            out_dir = td_path / "out"
            out_dir.mkdir()
            _make_sample_submission(repo, "pass\n")

            ae_cfg = {
                "env": {"type": "dockerfile", "dockerfile": "Dockerfile", "context": "."},
                "hardware": "cpu",
                "timeout_minutes": 10,
                "run_cmd": "python src/run.py --out $JCA_OUT_DIR",
                "datasets": [],
                "compare": [],
            }
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with mock.patch("subprocess.run", side_effect=fake_run), mock.patch(
                "subprocess.check_output", return_value="sha256:deadbeef"
            ):
                meta = run_ae.execute_experiment(ae_cfg, repo, out_dir, None)

            self.assertEqual(meta["exit_code"], 0)
            self.assertEqual(meta["image_digest"], "sha256:deadbeef")
            self.assertEqual(calls[0][:2], ["docker", "build"])
            self.assertEqual(calls[1][:2], ["docker", "run"])
            self.assertIn("--network", calls[1])
            self.assertEqual(calls[2][:2], ["docker", "rmi"])


class TestTierDecouplingAndWorkflowSyntax(unittest.TestCase):
    def test_validate_starts_at_tier_c_and_resets_ae_on_new_commit(self) -> None:
        import validate  # noqa: E402

        manifest_yaml = yaml.safe_dump(
            {
                "title": "High Star Paper",
                "authors": [{"name": "Bob"}],
                "subfield": "Systems & Architecture",
                "license": "MIT",
                "abstract": "Abstract text.",
                "paper": {"pdf": "paper/main.pdf"},
                "artifact": {
                    "code_dir": "src",
                    "env_file": "requirements.txt",
                    "logs_dir": "results/logs",
                    "checksums": "results/SHA256SUMS.txt",
                },
            }
        )
        cs_text = f"{'a' * 64}  results/logs/out.json\n"

        def make_fake_gh(sha: str):
            def fake_gh_get(path: str, params=None):
                if path == "/repos/o/highstar":
                    return {"private": False, "stargazers_count": 1500, "forks_count": 200, "pushed_at": "2027-01-01T00:00:00Z"}
                if path.startswith("/repos/o/highstar/commits/"):
                    return {"sha": sha}
                if path.endswith("/contents/jca-manifest.yaml"):
                    return {"content": base64.b64encode(manifest_yaml.encode()).decode()}
                if path.endswith("/contents/results/SHA256SUMS.txt"):
                    return {"content": base64.b64encode(cs_text.encode()).decode()}
                if "/git/trees/" in path:
                    return {
                        "tree": [
                            {"type": "blob", "path": "paper/main.pdf"},
                            {"type": "blob", "path": "requirements.txt"},
                            {"type": "blob", "path": "src/run.py"},
                            {"type": "blob", "path": "results/logs/out.json"},
                            {"type": "blob", "path": "results/SHA256SUMS.txt"},
                        ]
                    }
                raise AssertionError(path)
            return fake_gh_get

        issue_body = "### Repository URL\nhttps://github.com/o/highstar\n\n### Commit SHA or Release Tag\nv1.0.0\n\n### Primary Subfield\nSystems & Architecture\n"
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            orig_cwd = os.getcwd()
            try:
                os.chdir(cwd)
                env = {"ISSUE_BODY": issue_body, "ISSUE_NUMBER": "7", "REPORT_PATH": "rep.md", "META_OUT": "meta.json"}
                # 1) Brand-new 1500-star paper MUST start at Tier C
                with mock.patch.dict(os.environ, env), mock.patch.object(validate, "gh_get", side_effect=make_fake_gh("1" * 40)):
                    self.assertEqual(validate.main(), 0)
                db = json.loads((cwd / "data" / "papers.json").read_text(encoding="utf-8"))
                self.assertEqual(db["papers"][0]["tier"], "C")
                self.assertEqual(db["papers"][0]["ae_status"], "pending")

                # Simulate promotion to Tier B on commit 1*40
                db["papers"][0]["tier"] = "B"
                db["papers"][0]["ae_status"] = "passed"
                db["papers"][0]["ae_report"] = "data/ae/test.json"
                (cwd / "data" / "papers.json").write_text(json.dumps(db), encoding="utf-8")

                # 2) Re-check on SAME commit preserves Tier B and ae_report
                with mock.patch.dict(os.environ, env), mock.patch.object(validate, "gh_get", side_effect=make_fake_gh("1" * 40)):
                    self.assertEqual(validate.main(), 0)
                db = json.loads((cwd / "data" / "papers.json").read_text(encoding="utf-8"))
                self.assertEqual(db["papers"][0]["tier"], "B")
                self.assertEqual(db["papers"][0]["ae_status"], "passed")
                self.assertEqual(db["papers"][0]["ae_report"], "data/ae/test.json")

                # 3) Update to NEW commit resets Tier B -> Tier C & ae_status -> pending
                with mock.patch.dict(os.environ, env), mock.patch.object(validate, "gh_get", side_effect=make_fake_gh("2" * 40)):
                    self.assertEqual(validate.main(), 0)
                db = json.loads((cwd / "data" / "papers.json").read_text(encoding="utf-8"))
                self.assertEqual(db["papers"][0]["tier"], "C")
                self.assertEqual(db["papers"][0]["ae_status"], "pending")
                self.assertNotIn("ae_report", db["papers"][0])
            finally:
                os.chdir(orig_cwd)

    def test_sync_stars_preserves_earned_review_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cwd = Path(td)
            (cwd / "data").mkdir()
            (cwd / "data" / "papers.json").write_text(
                json.dumps(
                    {
                        "updated_at": "",
                        "papers": [
                            {"id": "p1", "repo": "o/r1", "tier": "B", "ae_status": "passed", "stars": 0, "forks": 0, "status": "active"},
                            {"id": "p2", "repo": "o/r2", "tier": "C", "ae_status": "pending", "stars": 0, "forks": 0, "status": "active"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            fake_batch = {
                "p1": {"stargazerCount": 1, "forkCount": 0, "pushedAt": "2027-01-01T00:00:00Z", "isArchived": False},
                "p2": {"stargazerCount": 999, "forkCount": 50, "pushedAt": "2027-01-01T00:00:00Z", "isArchived": False},
            }
            orig_cwd = os.getcwd()
            try:
                os.chdir(cwd)
                with mock.patch.object(sync_stars, "TOKEN", "fake-tok"), mock.patch.object(
                    sync_stars, "fetch_batch", return_value=fake_batch
                ):
                    rc = sync_stars.main()
            finally:
                os.chdir(orig_cwd)

            self.assertEqual(rc, 0)
            db = json.loads((cwd / "data" / "papers.json").read_text(encoding="utf-8"))
            by_id = {p["id"]: p for p in db["papers"]}
            # Tier B stays B despite only 1 star; Tier C stays C despite 999 stars
            self.assertEqual(by_id["p1"]["tier"], "B")
            self.assertEqual(by_id["p1"]["stars"], 1)
            self.assertEqual(by_id["p2"]["tier"], "C")
            self.assertEqual(by_id["p2"]["stars"], 999)

            b1 = json.loads((cwd / "site" / "badges" / "p1.json").read_text(encoding="utf-8"))
            b2 = json.loads((cwd / "site" / "badges" / "p2.json").read_text(encoding="utf-8"))
            self.assertEqual(b1["message"], "Tier B | AE Passed | ★ 1")
            self.assertEqual(b2["message"], "Tier C | Code & Logs | ★ 999")

    def test_all_workflows_and_manifest_template_are_valid_yaml(self) -> None:
        yaml_files = list((REPO_ROOT / ".github" / "workflows").glob("*.yml")) + [
            REPO_ROOT / "templates" / "jca-manifest.yaml"
        ]
        self.assertGreaterEqual(len(yaml_files), 6)
        for yf in yaml_files:
            parsed = yaml.safe_load(yf.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, msg=f"Invalid YAML in {yf}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
