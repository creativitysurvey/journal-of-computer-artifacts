#!/usr/bin/env python3
"""Verify a completed JCA Reusable AE Workflow run and promote paper to Tier B.

Inspects GitHub Actions provenance for a given run URL, verifies that the
workflow invoked JCA's official `ae-reusable.yml`, validates the uploaded
`ae_report.json` artifact against the paper's locked commit SHA, records
`data/ae/<paper_id>.json`, and promotes `tier` from C -> B in `data/papers.json`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_ae import compute_report_hash  # noqa: E402

API = "https://api.github.com"
OFFICIAL_REUSABLE_PREFIX = (
    "journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/"
    ".github/workflows/ae-reusable.yml@"
)
OFFICIAL_AE_JOB_SUFFIX = "Run JCA Automated AE"
REPORT_ARTIFACT_NAME = "jca-ae-report"

RUN_URL_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([^/\s]+)/([^/\s]+)/actions/runs/(\d+)"
)

TIER_RANK = {"C": 0, "B": 1, "A": 2, "S": 3}
TIER_COLORS = {
    "S": "d97706",
    "A": "059669",
    "B": "2563eb",
    "C": "64748b",
}


def build_headers(token: str = "") -> dict[str, str]:
    tok = token or os.environ.get("GITHUB_TOKEN", "")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def parse_run_url(text: str) -> tuple[str, str, int]:
    """Extract (owner, repo, run_id) from a GitHub Actions run URL or comment body."""
    m = RUN_URL_RE.search(text or "")
    if not m:
        raise ValueError(
            "Could not find a valid GitHub Actions run URL "
            "(expected `https://github.com/<owner>/<repo>/actions/runs/<run_id>`)."
        )
    return m.group(1), m.group(2), int(m.group(3))


def format_badge(paper: dict[str, Any]) -> dict[str, Any]:
    tier = paper.get("tier", "C")
    stars = int(paper.get("stars", 0))
    ae_status = paper.get("ae_status", "")
    if tier == "S":
        detail = "Human Verified"
    elif tier == "A":
        detail = "LLM Reviewed + AE"
    elif tier == "B" or ae_status == "passed":
        detail = "AE Passed"
    else:
        detail = "Code & Logs"
    return {
        "schemaVersion": 1,
        "label": "JCA",
        "message": f"Tier {tier} | {detail} | ★ {stars}",
        "color": TIER_COLORS.get(tier, "64748b"),
    }


def promote_tier(current_tier: str, target_tier: str) -> str:
    cur = current_tier if current_tier in TIER_RANK else "C"
    tgt = target_tier if target_tier in TIER_RANK else "C"
    return tgt if TIER_RANK[tgt] > TIER_RANK[cur] else cur


def verify_caller_workflow_uses_official(workflow_yaml_text: str) -> list[str]:
    """Ensure the caller workflow exclusively invokes JCA's official reusable workflow."""
    data = yaml.safe_load(workflow_yaml_text)
    if not isinstance(data, dict):
        raise ValueError("Caller workflow YAML is not a mapping.")
    jobs = data.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError("Caller workflow defines no jobs.")
    matched: list[str] = []
    for job_id, job_def in jobs.items():
        if not isinstance(job_def, dict):
            raise ValueError(f"Job `{job_id}` in caller workflow is invalid.")
        uses = str(job_def.get("uses", "")).strip()
        if not uses.startswith(OFFICIAL_REUSABLE_PREFIX) or "steps" in job_def:
            raise ValueError(
                f"Caller workflow job `{job_id}` must exclusively call `{OFFICIAL_REUSABLE_PREFIX}...` "
                "(no custom steps or third-party jobs allowed in the AE workflow)."
            )
        matched.append(str(job_id))
    return matched


def classify_runner_type(job: dict[str, Any], report: dict[str, Any]) -> str:
    """Authoritatively determine whether the AE job ran on github-hosted or self-hosted hardware."""
    labels = [str(lb).lower() for lb in (job.get("labels") or [])]
    if any(lb == "self-hosted" for lb in labels):
        return "self-hosted"
    runner_env = str(report.get("runner_environment", "")).strip().lower()
    if runner_env == "self-hosted":
        return "self-hosted"
    if labels and all(lb != "self-hosted" for lb in labels):
        return "github-hosted"
    return runner_env or "unknown"


def extract_report_from_zip(zip_bytes: bytes) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        candidates = [name for name in zf.namelist() if name.endswith("ae_report.json")]
        if not candidates:
            raise ValueError("Artifact zip does not contain `ae_report.json`.")
        raw = zf.read(candidates[0]).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("`ae_report.json` must be a JSON object.")
        return data


def gh_get_json(path: str, headers: dict[str, str], params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(f"{API}{path}", headers=headers, params=params, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub API GET {path} returned {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def gh_download_artifact_zip(download_url: str, headers: dict[str, str]) -> bytes:
    resp = requests.get(download_url, headers=headers, timeout=60, allow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to download artifact ({resp.status_code}): {resp.text[:200]}")
    return resp.content


def _find_verified_accepted_review(
    reviews_dir: Path, paper_id: str, commit_sha: str
) -> dict[str, Any] | None:
    history_path = reviews_dir / f"{paper_id}.json"
    if not history_path.is_file():
        return None
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    for rnd in reversed(history.get("rounds") or []):
        if (
            str(rnd.get("commit_sha", "")).strip() == commit_sha
            and str(rnd.get("committee_decision", "")).strip().lower() == "accept"
            and rnd.get("verified") is True
        ):
            return rnd
    return None


def verify_ae_run(
    run_url: str,
    db_path: Path,
    ae_dir: Path,
    badges_dir: Path,
    paper_id: str = "",
    issue_number: int = 0,
    token: str = "",
    reviews_dir: Path | None = None,
) -> tuple[bool, list[str], list[str], dict[str, Any] | None]:
    """Verify an Actions AE run and update papers.json, data/ae/<id>.json, and badge."""
    checks: list[str] = []
    errors: list[str] = []
    headers = build_headers(token)
    eff_reviews_dir = reviews_dir if reviews_dir is not None else (ae_dir.parent / "reviews")

    try:
        run_owner, run_repo, run_id = parse_run_url(run_url)
        run_repo_full = f"{run_owner}/{run_repo}"
        checks.append(f"Parsed Actions run: `{run_repo_full}` run `#{run_id}`")
    except Exception as exc:
        return False, checks, [str(exc)], None

    if not db_path.is_file():
        return False, checks, [f"Paper database not found at `{db_path}`."], None

    db = json.loads(db_path.read_text(encoding="utf-8"))
    papers = db.get("papers") or []
    paper = None
    if paper_id:
        paper = next((p for p in papers if p.get("id") == paper_id), None)
    if paper is None and issue_number:
        paper = next((p for p in papers if int(p.get("submission_issue") or 0) == issue_number), None)
    if paper is None:
        paper = next((p for p in papers if str(p.get("repo", "")).lower() == run_repo_full.lower()), None)
    if paper is None:
        return False, checks, [
            "Could not match an indexed paper in `data/papers.json` for this issue or repository."
        ], None

    pid = paper["id"]
    locked_sha = paper["commit_sha"]
    checks.append(f"Matched indexed artifact `{pid}` (locked commit `{locked_sha[:12]}`)")

    # 1. Verify Actions run metadata
    try:
        run_info = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}", headers)
    except Exception as exc:
        return False, checks, [f"Failed to fetch GitHub Actions run metadata: {exc}"], None

    if run_info.get("status") != "completed" or run_info.get("conclusion") != "success":
        return False, checks, [
            f"Actions run is not a completed success (status=`{run_info.get('status')}`, conclusion=`{run_info.get('conclusion')}`)."
        ], None
    checks.append("GitHub Actions run completed with conclusion `success`")

    # 2. Verify caller workflow actually invokes JCA official reusable workflow
    wf_path = str(run_info.get("path", "")).strip()
    wf_head_sha = str(run_info.get("head_sha", "")).strip()
    if not wf_path or not wf_head_sha:
        return False, checks, ["Actions run metadata is missing workflow `path` or `head_sha`."], None
    try:
        wf_file = gh_get_json(
            f"/repos/{run_owner}/{run_repo}/contents/{wf_path}",
            headers,
            params={"ref": wf_head_sha},
        )
        wf_yaml = base64.b64decode(wf_file["content"]).decode("utf-8")
        verify_caller_workflow_uses_official(wf_yaml)
        checks.append(f"Verified caller workflow `{wf_path}` invokes JCA official `ae-reusable.yml`")
    except Exception as exc:
        return False, checks, [f"Workflow provenance check failed: {exc}"], None

    # 3. Verify the official AE job succeeded and extract authoritative runner labels
    try:
        jobs_resp = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}/jobs", headers)
        jobs = jobs_resp.get("jobs") or []
    except Exception as exc:
        return False, checks, [f"Failed to fetch workflow jobs: {exc}"], None

    ae_job = next(
        (
            j
            for j in jobs
            if OFFICIAL_AE_JOB_SUFFIX in str(j.get("name", ""))
            and j.get("conclusion") == "success"
        ),
        None,
    )
    if ae_job is None:
        return False, checks, [
            f"Could not find a successful `{OFFICIAL_AE_JOB_SUFFIX}` job in run `#{run_id}`."
        ], None
    checks.append(f"Verified official AE job `{ae_job['name']}` succeeded")

    # 4. Fetch & validate `jca-ae-report` artifact
    try:
        art_resp = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}/artifacts", headers)
        artifacts = art_resp.get("artifacts") or []
        report_art = next((a for a in artifacts if a.get("name") == REPORT_ARTIFACT_NAME and not a.get("expired")), None)
        if report_art is None:
            return False, checks, [f"Artifact `{REPORT_ARTIFACT_NAME}` not found or expired in run `#{run_id}`."], None
        zip_bytes = gh_download_artifact_zip(report_art["archive_download_url"], headers)
        report = extract_report_from_zip(zip_bytes)
    except Exception as exc:
        return False, checks, [f"Failed to load `{REPORT_ARTIFACT_NAME}` artifact: {exc}"], None

    # 5. Validate report integrity and locked commit match
    expected_hash = compute_report_hash(report)
    if report.get("report_sha256") != expected_hash:
        errors.append("`ae_report.json` SHA-256 integrity hash mismatch (report tampered or corrupted).")
    if report.get("status") != "passed":
        errors.append(f"AE report status is `{report.get('status')}`, expected `passed`.")
    if not report.get("first_party_checksums_verified"):
        errors.append("AE report indicates first-party checksums were not verified.")
    if str(report.get("commit_sha", "")).strip() != locked_sha:
        errors.append(
            f"AE commit SHA `{str(report.get('commit_sha', ''))[:12]}` does not match locked paper SHA `{locked_sha[:12]}`."
        )
    if str(report.get("workflow_run_id", "")).strip() and str(report["workflow_run_id"]).strip() != str(run_id):
        errors.append(
            f"AE report workflow_run_id `{report['workflow_run_id']}` does not match run `#{run_id}`."
        )
    comparisons = report.get("comparisons") or []
    if not comparisons or not all(c.get("passed") for c in comparisons):
        errors.append("AE report does not contain all-passing deterministic comparisons.")

    if errors:
        return False, checks, errors, None

    runner_type = classify_runner_type(ae_job, report)
    reproducer_type = "author" if run_repo_full.lower() == str(paper["repo"]).lower() else "third-party"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    canonical_run_url = f"https://github.com/{run_owner}/{run_repo}/actions/runs/{run_id}"

    checks.append(
        f"Verified `ae_report.json` integrity, locked commit `{locked_sha[:12]}`, and {len(comparisons)} comparison rule(s)"
    )
    checks.append(f"Recorded provenance: runner=`{runner_type}`, reproducer=`{reproducer_type}` (`{run_repo_full}`)")

    # Persist AE report under data/ae/<paper_id>.json
    ae_dir.mkdir(parents=True, exist_ok=True)
    stored_report = {
        **report,
        "paper_id": pid,
        "verified_at": now_iso,
        "verified_run_url": canonical_run_url,
        "verified_run_repo": run_repo_full,
        "verified_run_id": run_id,
        "runner_type": runner_type,
        "reproducer_type": reproducer_type,
    }
    ae_rel_path = f"data/ae/{pid}.json"
    (ae_dir / f"{pid}.json").write_text(
        json.dumps(stored_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Update papers.json (promote C -> B, or directly to A if verified LLM acceptance exists on same commit)
    old_tier = paper.get("tier", "C")
    accepted_review = _find_verified_accepted_review(eff_reviews_dir, pid, locked_sha)
    target_tier = "A" if accepted_review is not None else "B"
    new_tier = promote_tier(old_tier, target_tier)
    paper["tier"] = new_tier
    paper["ae_status"] = "passed"
    paper["ae_run_url"] = canonical_run_url
    paper["ae_runner_type"] = runner_type
    paper["ae_reproducer_type"] = reproducer_type
    paper["ae_env_type"] = report.get("env_type", "")
    paper["ae_hardware"] = report.get("hardware", "")
    paper["ae_verified_at"] = now_iso
    paper["ae_report"] = ae_rel_path
    if accepted_review is not None:
        paper["review_status"] = "accepted"
        paper["review_commit_sha"] = locked_sha
        paper["review_round"] = accepted_review.get("round", 1)
        paper["review_models"] = accepted_review.get("models", [])
        paper["review_vendors"] = accepted_review.get("vendors", [])
        paper["review_score"] = accepted_review.get("average_overall_score", 0.0)
        paper["review_mode"] = accepted_review.get("verification_mode", "")
        paper["review_verified_at"] = accepted_review.get("verified_at", "")
        paper["review_report"] = f"data/reviews/{pid}.json"
        if accepted_review.get("verified_run_url"):
            paper["review_run_url"] = accepted_review["verified_run_url"]
        checks.append(
            f"Matched verified Top-5 LLM Committee Acceptance on commit `{locked_sha[:12]}` "
            f"(Round {accepted_review.get('round', 1)}, score {accepted_review.get('average_overall_score', 0.0)}/10) -> Tier A unlocked"
        )
    paper["updated_at"] = now_iso
    db["updated_at"] = now_iso

    db_path.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Update badge JSON immediately
    badges_dir.mkdir(parents=True, exist_ok=True)
    (badges_dir / f"{pid}.json").write_text(
        json.dumps(format_badge(paper), ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta = {
        "id": pid,
        "title": paper.get("title", ""),
        "old_tier": old_tier,
        "new_tier": new_tier,
        "runner_type": runner_type,
        "reproducer_type": reproducer_type,
        "run_url": canonical_run_url,
        "ae_report": ae_rel_path,
        "tier_a_unlocked": accepted_review is not None and new_tier == "A",
    }
    return True, checks, [], meta


def write_verification_report(
    path: Path, ok: bool, checks: list[str], errors: list[str], meta: dict[str, Any] | None = None
) -> None:
    lines = [
        "### JCA Automated Artifact Evaluation (Tier B) Verification",
        "",
        f"**Status:** {'PASSED' if ok else 'FAILED'}",
        "",
    ]
    if checks:
        lines.append("**Verified Checks:**")
        lines.extend([f"- [x] {c}" for c in checks])
        lines.append("")
    if errors:
        lines.append("**Verification Errors:**")
        lines.extend([f"- [ ] {e}" for e in errors])
        lines.append("")
    elif meta:
        lines.append(
            f"Artifact `{meta['id']}` promoted from **Tier {meta['old_tier']}** to **Tier {meta['new_tier']}** "
            f"(runner: `{meta['runner_type']}`, reproducer: `{meta['reproducer_type']}`)."
        )
        if meta.get("tier_a_unlocked"):
            lines.append(
                "🏆 **Tier A Achieved!** Both deterministic Tier B AE and Top-5 LLM Committee Review are now verified on this exact locked commit."
            )
        lines.append(f"Verified Actions Run: {meta['run_url']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    run_input = os.environ.get("AE_RUN_URL") or os.environ.get("COMMENT_BODY", "")
    paper_id = os.environ.get("PAPER_ID", "").strip()
    issue_number = int(os.environ.get("ISSUE_NUMBER", "0") or "0")
    report_path = Path(os.environ.get("REPORT_PATH", "ae_verification_report.md"))
    meta_out = Path(os.environ.get("META_OUT", "ae_verify_meta.json"))

    ok, checks, errors, meta = verify_ae_run(
        run_url=run_input,
        db_path=Path("data/papers.json"),
        ae_dir=Path("data/ae"),
        badges_dir=Path("site/badges"),
        paper_id=paper_id,
        issue_number=issue_number,
    )
    write_verification_report(report_path, ok, checks, errors, meta)
    if ok and meta:
        meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
