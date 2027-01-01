#!/usr/bin/env python3
"""Verify JCA Tier A Top-5 LLM Committee Reviews & enforce Dual-Lock promotion.

Supports two verified ingestion modes:
1. BYOK Reusable Workflow (`verify_review_run`): audits GitHub Actions provenance
   for JCA's official `review-reusable.yml` (strictly requiring `github-hosted`
   runners so endpoints cannot be spoofed), downloads `jca-llm-review-report`,
   and validates Top-5 multi-vendor committee rules.
2. Journal-Hosted Workflow (`record_local_review_report`): validates a report
   produced directly inside JCA's official `llm-review.yml` workflow.

In both modes, full multi-round review history is persisted to
`data/reviews/<paper_id>.json`. Promotion to **Tier A** occurs ONLY when the
exact locked `commit_sha` has passed BOTH Tier B Automated AE AND Top-5 LLM
Committee Review (`committee_decision == "accept"`).
"""
from __future__ import annotations

import argparse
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

from llm_review import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    build_allowlist_index,
    compute_review_report_hash,
    evaluate_committee_decision,
    load_model_config,
    normalize_single_review,
    render_review_markdown,
)
from verify_ae import (  # noqa: E402
    API,
    build_headers,
    classify_runner_type,
    format_badge,
    gh_download_artifact_zip,
    gh_get_json,
    parse_run_url,
    promote_tier,
)

OFFICIAL_REVIEW_REUSABLE_PREFIX = (
    "journal-of-computer-artifacts/journal-of-computer-artifacts.github.io/"
    ".github/workflows/review-reusable.yml@"
)
OFFICIAL_REVIEW_JOB_SUFFIX = "Run JCA Tier A LLM Review"
REVIEW_ARTIFACT_NAME = "jca-llm-review-report"
SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def verify_caller_workflow_uses_official_review(workflow_yaml_text: str) -> list[str]:
    """Ensure the BYOK caller workflow exclusively invokes JCA's official review-reusable.yml."""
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
        if not uses.startswith(OFFICIAL_REVIEW_REUSABLE_PREFIX) or "steps" in job_def:
            raise ValueError(
                f"Caller workflow job `{job_id}` must exclusively call `{OFFICIAL_REVIEW_REUSABLE_PREFIX}...` "
                "(no custom steps or third-party jobs allowed in the review workflow)."
            )
        matched.append(str(job_id))
    return matched


def extract_review_report_from_zip(zip_bytes: bytes) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        candidates = [name for name in zf.namelist() if name.endswith("review_report.json")]
        if not candidates:
            raise ValueError("Artifact zip does not contain `review_report.json`.")
        raw = zf.read(candidates[0]).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("`review_report.json` must be a JSON object.")
        return data


def validate_report_against_top5_policy(
    report: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    """Independently validate report integrity, Top-5 allowlist, and committee quorum/decision."""
    errors: list[str] = []
    expected_hash = compute_review_report_hash(report)
    if report.get("report_sha256") != expected_hash:
        errors.append("`review_report.json` SHA-256 integrity hash mismatch (report tampered or corrupted).")

    commit_sha = str(report.get("commit_sha", "")).strip()
    if not SHA40_RE.match(commit_sha):
        errors.append(f"Invalid or missing 40-character commit SHA in review report: `{commit_sha}`.")

    reviews = report.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        errors.append("Review report contains no reviewer evaluations.")
        return errors

    allowlist = build_allowlist_index(config)
    policy = config["policy"]
    verified_vendors: set[str] = set()
    rechecked_reviews: list[dict[str, Any]] = []

    for idx, rev in enumerate(reviews):
        if not isinstance(rev, dict):
            errors.append(f"Review entry #{idx + 1} is not an object.")
            continue
        mid = str(rev.get("model_id", "")).strip()
        vendor = str(rev.get("vendor", "")).strip()
        if mid not in allowlist:
            errors.append(f"Reviewer #{idx + 1} model `{mid}` is NOT in JCA's approved Top-5 allowlist.")
            continue
        spec = allowlist[mid]
        if spec["vendor"] != vendor:
            errors.append(
                f"Reviewer #{idx + 1} vendor mismatch for `{mid}`: reported `{vendor}`, expected `{spec['vendor']}`."
            )
            continue
        verified_vendors.add(vendor)
        re_norm = normalize_single_review(
            raw={
                "decision": rev.get("raw_decision", rev.get("effective_decision")),
                "confidence": rev.get("confidence", 3),
                "scores": rev.get("scores", {}),
                "summary": rev.get("summary", ""),
                "strengths": rev.get("strengths", []),
                "weaknesses": rev.get("weaknesses", []),
                "paper_code_data_audit": rev.get("paper_code_data_audit", {}),
                "required_revisions": rev.get("required_revisions", []),
                "prior_revision_audit": rev.get("prior_revision_audit", []),
            },
            spec=spec,
            usage={"response_model": rev.get("response_model", mid), "latency_seconds": rev.get("latency_seconds", 0)},
            policy=policy,
        )
        rechecked_reviews.append(re_norm)

    min_reviewers = int(policy.get("min_reviewers", 2))
    min_vendors = int(policy.get("min_distinct_vendors", 2))
    if len(rechecked_reviews) < min_reviewers or len(verified_vendors) < min_vendors:
        errors.append(
            f"Top-5 committee quorum not satisfied: {len(rechecked_reviews)} valid reviewer(s) across "
            f"{len(verified_vendors)} distinct Top-5 vendor(s) (requires >= {min_reviewers} models "
            f"from >= {min_vendors} distinct vendors)."
        )

    if not errors:
        recomputed_decision, _, _, _ = evaluate_committee_decision(
            reviews=rechecked_reviews,
            checksums_verified=bool(report.get("first_party_checksums_verified")),
            policy=policy,
        )
        reported_decision = str(report.get("committee_decision", "")).strip().lower()
        if reported_decision != recomputed_decision:
            errors.append(
                f"Committee decision mismatch: report claims `{reported_decision}`, "
                f"but deterministic JCA policy evaluates `{recomputed_decision}`."
            )

    return errors


def find_verified_accepted_review(
    reviews_dir: Path, paper_id: str, commit_sha: str
) -> dict[str, Any] | None:
    """Return the verified accepted round for (paper_id, commit_sha), if one exists."""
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


def _ae_passed_for_commit(paper: dict[str, Any], ae_dir: Path, commit_sha: str) -> bool:
    """Authoritatively check whether Tier B AE passed on the exact given commit_sha."""
    if paper.get("ae_status") != "passed":
        return False
    ae_path = ae_dir / f"{paper['id']}.json"
    if ae_path.is_file():
        try:
            ae_rep = json.loads(ae_path.read_text(encoding="utf-8"))
            return (
                str(ae_rep.get("commit_sha", "")).strip() == commit_sha
                and str(ae_rep.get("status", "")).strip().lower() == "passed"
            )
        except Exception:
            return False
    return str(paper.get("commit_sha", "")).strip() == commit_sha


def _match_paper(
    papers: list[dict[str, Any]],
    paper_id: str = "",
    issue_number: int = 0,
    repo_slug: str = "",
) -> dict[str, Any] | None:
    if paper_id:
        found = next((p for p in papers if p.get("id") == paper_id), None)
        if found:
            return found
    if issue_number:
        found = next((p for p in papers if int(p.get("submission_issue") or 0) == issue_number), None)
        if found:
            return found
    if repo_slug:
        found = next((p for p in papers if str(p.get("repo", "")).lower() == repo_slug.lower()), None)
        if found:
            return found
    return None


def persist_and_apply_review(
    report: dict[str, Any],
    db_path: Path,
    ae_dir: Path,
    reviews_dir: Path,
    badges_dir: Path,
    paper: dict[str, Any],
    db: dict[str, Any],
    verification_mode: str,
    verified_run_url: str = "",
    verified_run_id: int = 0,
    runner_type: str = "github-hosted",
) -> dict[str, Any]:
    """Persist multi-round review history and apply Dual-Lock Tier A promotion."""
    pid = paper["id"]
    locked_sha = str(paper.get("commit_sha", "")).strip()
    reviewed_sha = str(report.get("commit_sha", "")).strip()
    decision = str(report.get("committee_decision", "revise")).strip().lower()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    reviews_dir.mkdir(parents=True, exist_ok=True)
    history_path = reviews_dir / f"{pid}.json"
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = {
            "schema_version": 1,
            "paper_id": pid,
            "repo": paper.get("repo", report.get("repo", "")),
            "updated_at": now_iso,
            "latest_round": 0,
            "latest_commit_sha": "",
            "latest_decision": "",
            "accepted_commit_sha": "",
            "accepted_round": 0,
            "accepted_at": "",
            "rounds": [],
        }

    rounds: list[dict[str, Any]] = history.get("rounds") or []
    existing_idx = next(
        (
            i
            for i, r in enumerate(rounds)
            if r.get("report_sha256") == report.get("report_sha256")
            and r.get("commit_sha") == reviewed_sha
        ),
        None,
    )
    round_num = rounds[existing_idx]["round"] if existing_idx is not None else (len(rounds) + 1)

    stored_round = {
        **report,
        "paper_id": pid,
        "round": round_num,
        "verified": True,
        "verified_at": now_iso,
        "verification_mode": verification_mode,
        "verified_run_url": verified_run_url,
        "verified_run_id": verified_run_id,
        "runner_type": runner_type,
    }
    if existing_idx is not None:
        rounds[existing_idx] = stored_round
    else:
        rounds.append(stored_round)

    history["rounds"] = rounds
    history["updated_at"] = now_iso
    history["latest_round"] = round_num
    history["latest_commit_sha"] = reviewed_sha
    history["latest_decision"] = decision
    if decision == "accept":
        history["accepted_commit_sha"] = reviewed_sha
        history["accepted_round"] = round_num
        history["accepted_at"] = now_iso

    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    review_rel_path = f"data/reviews/{pid}.json"

    old_tier = paper.get("tier", "C")
    new_tier = old_tier
    same_commit = reviewed_sha == locked_sha
    ae_matched = _ae_passed_for_commit(paper, ae_dir, locked_sha) if same_commit else False

    paper["review_report"] = review_rel_path
    paper["review_round"] = round_num
    paper["updated_at"] = now_iso

    status_map = {"accept": "accepted", "revise": "revise", "reject": "rejected"}
    if same_commit:
        paper["review_status"] = status_map.get(decision, "revise")
        paper["review_commit_sha"] = reviewed_sha
        paper["review_models"] = report.get("models", [])
        paper["review_vendors"] = report.get("vendors", [])
        paper["review_score"] = report.get("average_overall_score", 0.0)
        paper["review_mode"] = verification_mode
        paper["review_verified_at"] = now_iso
        if verified_run_url:
            paper["review_run_url"] = verified_run_url

        if decision == "accept" and ae_matched:
            new_tier = promote_tier(old_tier, "A")
            paper["tier"] = new_tier

    db["updated_at"] = now_iso
    db_path.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    badges_dir.mkdir(parents=True, exist_ok=True)
    (badges_dir / f"{pid}.json").write_text(
        json.dumps(format_badge(paper), ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "id": pid,
        "title": paper.get("title", ""),
        "round": round_num,
        "reviewed_commit_sha": reviewed_sha,
        "locked_commit_sha": locked_sha,
        "same_commit": same_commit,
        "ae_passed_on_locked_commit": ae_matched,
        "committee_decision": decision,
        "average_overall_score": report.get("average_overall_score", 0.0),
        "vendors": report.get("vendors", []),
        "models": report.get("models", []),
        "old_tier": old_tier,
        "new_tier": new_tier,
        "promoted_to_tier_a": new_tier == "A" and old_tier != "A",
        "verification_mode": verification_mode,
        "run_url": verified_run_url,
        "review_report": review_rel_path,
    }


def verify_review_run(
    run_url: str,
    db_path: Path,
    ae_dir: Path,
    reviews_dir: Path,
    badges_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    paper_id: str = "",
    issue_number: int = 0,
    token: str = "",
) -> tuple[bool, list[str], list[str], dict[str, Any] | None, dict[str, Any] | None]:
    """Verify a BYOK GitHub Actions run of `review-reusable.yml` and record results."""
    checks: list[str] = []
    errors: list[str] = []
    headers = build_headers(token)

    try:
        config = load_model_config(config_path)
    except Exception as exc:
        return False, checks, [str(exc)], None, None

    try:
        run_owner, run_repo, run_id = parse_run_url(run_url)
        run_repo_full = f"{run_owner}/{run_repo}"
        checks.append(f"Parsed Actions run: `{run_repo_full}` run `#{run_id}`")
    except Exception as exc:
        return False, checks, [str(exc)], None, None

    if not db_path.is_file():
        return False, checks, [f"Paper database not found at `{db_path}`."], None, None

    db = json.loads(db_path.read_text(encoding="utf-8"))
    paper = _match_paper(db.get("papers") or [], paper_id=paper_id, issue_number=issue_number, repo_slug=run_repo_full)
    if paper is None:
        return False, checks, [
            "Could not match an indexed paper in `data/papers.json` for this issue or repository."
        ], None, None

    pid = paper["id"]
    checks.append(f"Matched indexed artifact `{pid}` (locked commit `{paper['commit_sha'][:12]}`)")

    # 1. Verify Actions run succeeded
    try:
        run_info = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}", headers)
    except Exception as exc:
        return False, checks, [f"Failed to fetch GitHub Actions run metadata: {exc}"], None, None

    if run_info.get("status") != "completed" or run_info.get("conclusion") != "success":
        return False, checks, [
            f"Actions run is not a completed success (status=`{run_info.get('status')}`, conclusion=`{run_info.get('conclusion')}`)."
        ], None, None
    checks.append("GitHub Actions run completed with conclusion `success`")

    # 2. Verify caller workflow exclusively calls JCA official review-reusable.yml
    wf_path = str(run_info.get("path", "")).strip()
    wf_head_sha = str(run_info.get("head_sha", "")).strip()
    if not wf_path or not wf_head_sha:
        return False, checks, ["Actions run metadata is missing workflow `path` or `head_sha`."], None, None
    try:
        wf_file = gh_get_json(
            f"/repos/{run_owner}/{run_repo}/contents/{wf_path}",
            headers,
            params={"ref": wf_head_sha},
        )
        wf_yaml = base64.b64decode(wf_file["content"]).decode("utf-8")
        verify_caller_workflow_uses_official_review(wf_yaml)
        checks.append(f"Verified caller workflow `{wf_path}` exclusively invokes official `review-reusable.yml`")
    except Exception as exc:
        return False, checks, [f"Workflow provenance check failed: {exc}"], None, None

    # 3. Verify official review job succeeded AND ran strictly on github-hosted runner
    try:
        jobs_resp = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}/jobs", headers)
        jobs = jobs_resp.get("jobs") or []
    except Exception as exc:
        return False, checks, [f"Failed to fetch workflow jobs: {exc}"], None, None

    rev_job = next(
        (
            j
            for j in jobs
            if OFFICIAL_REVIEW_JOB_SUFFIX in str(j.get("name", ""))
            and j.get("conclusion") == "success"
        ),
        None,
    )
    if rev_job is None:
        return False, checks, [
            f"Could not find a successful `{OFFICIAL_REVIEW_JOB_SUFFIX}` job in run `#{run_id}`."
        ], None, None

    # 4. Download & parse `jca-llm-review-report` artifact
    try:
        art_resp = gh_get_json(f"/repos/{run_owner}/{run_repo}/actions/runs/{run_id}/artifacts", headers)
        artifacts = art_resp.get("artifacts") or []
        report_art = next((a for a in artifacts if a.get("name") == REVIEW_ARTIFACT_NAME and not a.get("expired")), None)
        if report_art is None:
            return False, checks, [f"Artifact `{REVIEW_ARTIFACT_NAME}` not found or expired in run `#{run_id}`."], None, None
        zip_bytes = gh_download_artifact_zip(report_art["archive_download_url"], headers)
        report = extract_review_report_from_zip(zip_bytes)
    except Exception as exc:
        return False, checks, [f"Failed to load `{REVIEW_ARTIFACT_NAME}` artifact: {exc}"], None, None

    runner_type = classify_runner_type(rev_job, report)
    if runner_type != "github-hosted":
        return False, checks, [
            f"BYOK Tier A LLM review MUST run on a `github-hosted` runner (got `{runner_type}`). "
            "Self-hosted runners are disallowed for LLM review to prevent API endpoint spoofing."
        ], None, None
    checks.append(f"Verified official review job `{rev_job['name']}` ran on `github-hosted` runner")

    # 5. Validate run ID binding, repo match, and Top-5 committee policy
    if str(report.get("workflow_run_id", "")).strip() and str(report["workflow_run_id"]).strip() != str(run_id):
        errors.append(
            f"Review report workflow_run_id `{report['workflow_run_id']}` does not match run `#{run_id}`."
        )
    if report.get("repo") and str(report["repo"]).lower() != str(paper["repo"]).lower():
        if run_repo_full.lower() != str(paper["repo"]).lower():
            errors.append(
                f"Review report repo `{report['repo']}` does not match indexed paper repo `{paper['repo']}`."
            )

    errors.extend(validate_report_against_top5_policy(report, config))
    if errors:
        return False, checks, errors, None, report

    canonical_run_url = f"https://github.com/{run_owner}/{run_repo}/actions/runs/{run_id}"
    checks.append(
        f"Verified `review_report.json` integrity, Top-5 committee ({', '.join(report['models'])} across "
        f"{len(report['vendors'])} distinct vendors), and deterministic policy"
    )

    meta = persist_and_apply_review(
        report=report,
        db_path=db_path,
        ae_dir=ae_dir,
        reviews_dir=reviews_dir,
        badges_dir=badges_dir,
        paper=paper,
        db=db,
        verification_mode="byok-reusable",
        verified_run_url=canonical_run_url,
        verified_run_id=run_id,
        runner_type=runner_type,
    )
    return True, checks, [], meta, report


def record_local_review_report(
    report_path: Path,
    db_path: Path,
    ae_dir: Path,
    reviews_dir: Path,
    badges_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    paper_id: str = "",
    issue_number: int = 0,
    run_url: str = "",
    run_id: int = 0,
) -> tuple[bool, list[str], list[str], dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and record a journal-hosted `review_report.json` generated inside JCA."""
    checks: list[str] = []
    try:
        config = load_model_config(config_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, checks, [f"Failed to load review report or config: {exc}"], None, None

    if not db_path.is_file():
        return False, checks, [f"Paper database not found at `{db_path}`."], None, report

    db = json.loads(db_path.read_text(encoding="utf-8"))
    paper = _match_paper(
        db.get("papers") or [],
        paper_id=paper_id or str(report.get("paper_id", "")),
        issue_number=issue_number,
        repo_slug=str(report.get("repo", "")),
    )
    if paper is None:
        return False, checks, [
            "Could not match an indexed paper in `data/papers.json`."
        ], None, report

    errors = validate_report_against_top5_policy(report, config)
    if errors:
        return False, checks, errors, None, report

    checks.append(f"Matched indexed artifact `{paper['id']}` (journal-hosted official run)")
    checks.append(
        f"Verified `review_report.json` integrity and Top-5 committee ({', '.join(report['models'])} across "
        f"{len(report['vendors'])} distinct vendors)"
    )

    meta = persist_and_apply_review(
        report=report,
        db_path=db_path,
        ae_dir=ae_dir,
        reviews_dir=reviews_dir,
        badges_dir=badges_dir,
        paper=paper,
        db=db,
        verification_mode="journal-hosted",
        verified_run_url=run_url,
        verified_run_id=run_id,
        runner_type="github-hosted",
    )
    return True, checks, [], meta, report


def write_review_verification_markdown(
    path: Path,
    ok: bool,
    checks: list[str],
    errors: list[str],
    meta: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> None:
    lines = [
        "### JCA Tier A LLM Review Verification",
        "",
        f"**Verification Status:** {'PASSED' if ok else 'FAILED'}",
        "",
    ]
    if checks:
        lines.append("**Provenance & Policy Checks:**")
        lines.extend(f"- [x] {c}" for c in checks)
        lines.append("")
    if errors:
        lines.append("**Verification Errors:**")
        lines.extend(f"- [ ] {e}" for e in errors)
        lines.append("")
    elif meta:
        decision = meta["committee_decision"].upper()
        lines.append(
            f"- **Artifact:** `{meta['id']}` | **Round:** `{meta['round']}` | "
            f"**Committee Verdict:** `{decision}` (`{meta['average_overall_score']}/10`)"
        )
        lines.append(
            f"- **Reviewed Commit:** `{meta['reviewed_commit_sha'][:12]}` | "
            f"**Indexed Locked Commit:** `{meta['locked_commit_sha'][:12]}`"
        )
        if meta["new_tier"] == "A":
            lines.append(
                f"🏆 **Tier A Achieved!** Both deterministic Tier B AE and Top-5 LLM Committee Review "
                f"passed on locked commit `{meta['locked_commit_sha'][:12]}` "
                f"(Tier `{meta['old_tier']}` → **Tier `{meta['new_tier']}`**)."
            )
        elif decision == "ACCEPT" and not meta["same_commit"]:
            lines.append(
                f"⏳ **Top-5 Committee Accepted Revised Commit `{meta['reviewed_commit_sha'][:12]}`!** "
                f"To unlock **Tier A**, please:\n"
                f"1. Update your submission's locked commit to `{meta['reviewed_commit_sha']}` (update Issue / submit tag & `/recheck`), and\n"
                f"2. Run JCA Tier B Automated AE on `{meta['reviewed_commit_sha']}` and comment `/verify-ae <run_url>`.\n"
                f"Once both match `{meta['reviewed_commit_sha'][:12]}`, JCA will automatically promote the paper to **Tier A**."
            )
        elif decision == "ACCEPT" and not meta["ae_passed_on_locked_commit"]:
            lines.append(
                f"⏳ **Top-5 Committee Accepted Locked Commit `{meta['locked_commit_sha'][:12]}`!** "
                f"Complete deterministic Tier B Automated AE on this exact commit and comment `/verify-ae <run_url>` "
                f"to automatically unlock **Tier A**."
            )
        else:
            lines.append(
                "🔁 **Action Required:** Address the revision checklist below in your paper draft, experiment code, "
                "and experiment data (updating `SHA256SUMS.txt`), push a new commit, and re-run Tier A review."
            )
        if meta.get("run_url"):
            lines.append(f"- **Verified Run:** {meta['run_url']}")
        lines.append("")

    if ok and report:
        lines.append("---")
        lines.append("")
        lines.append(render_review_markdown(report).strip())

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify & record JCA Tier A LLM Committee Review.")
    parser.add_argument("--local-report", type=Path, default=None, help="Verify a local journal-hosted review_report.json")
    parser.add_argument("--run-url", default="", help="GitHub Actions run URL (for BYOK mode or journal provenance)")
    parser.add_argument("--paper-id", default=os.environ.get("PAPER_ID", ""), help="JCA Artifact ID")
    parser.add_argument("--issue-number", type=int, default=int(os.environ.get("ISSUE_NUMBER", "0") or "0"))
    parser.add_argument("--report-out", type=Path, default=Path(os.environ.get("REPORT_PATH", "review_verification_report.md")))
    parser.add_argument("--meta-out", type=Path, default=Path(os.environ.get("META_OUT", "review_verify_meta.json")))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    db_path = Path("data/papers.json")
    ae_dir = Path("data/ae")
    reviews_dir = Path("data/reviews")
    badges_dir = Path("site/badges")

    if args.local_report:
        run_id = int(os.environ.get("GITHUB_RUN_ID", "0") or "0")
        run_url = args.run_url or (
            f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{run_id}"
            if run_id and os.environ.get("GITHUB_REPOSITORY")
            else ""
        )
        ok, checks, errors, meta, report = record_local_review_report(
            report_path=args.local_report,
            db_path=db_path,
            ae_dir=ae_dir,
            reviews_dir=reviews_dir,
            badges_dir=badges_dir,
            config_path=args.config,
            paper_id=args.paper_id.strip(),
            issue_number=args.issue_number,
            run_url=run_url,
            run_id=run_id,
        )
    else:
        run_input = args.run_url or os.environ.get("REVIEW_RUN_URL") or os.environ.get("COMMENT_BODY", "")
        ok, checks, errors, meta, report = verify_review_run(
            run_url=run_input,
            db_path=db_path,
            ae_dir=ae_dir,
            reviews_dir=reviews_dir,
            badges_dir=badges_dir,
            config_path=args.config,
            paper_id=args.paper_id.strip(),
            issue_number=args.issue_number,
        )

    write_review_verification_markdown(args.report_out, ok, checks, errors, meta, report)
    if ok and meta:
        args.meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
