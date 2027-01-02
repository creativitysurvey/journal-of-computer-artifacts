#!/usr/bin/env python3
import base64
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
import yaml

ALLOWED_SUBFIELDS = {
    "Systems & Architecture",
    "AI & Machine Learning",
    "Networking & Distributed Systems",
    "Robotics & Embodied AI",
    "Security & Privacy",
    "Software Engineering",
    "Quantum Computing",
    "Theory & Algorithms",
}

API = "https://api.github.com"
TOKEN = os.environ.get("GITHUB_TOKEN", "")
HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}),
}


def parse_issue_form(body: str) -> dict:
    sections = {}
    parts = re.split(r"(?m)^###\s+(.+?)\s*$", body or "")
    for i in range(1, len(parts), 2):
        key = parts[i].strip()
        val = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if val != "_No response_":
            sections[key] = val
    return sections


def parse_repo_slug(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    if parsed.netloc not in {"github.com", "www.github.com"}:
        raise ValueError("Repository URL must point to github.com")
    segs = [s for s in parsed.path.strip("/").split("/") if s]
    if len(segs) < 2:
        raise ValueError("Repository URL must be in the format https://github.com/owner/repo")
    return segs[0], segs[1].removesuffix(".git")


def gh_get(path: str, params: dict | None = None) -> dict:
    resp = requests.get(f"{API}{path}", headers=HEADERS, params=params, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub API {path} returned {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def norm_path(p: str) -> str:
    return p.strip().removeprefix("./").strip("/")


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:48] or "paper"


def write_report(path: Path, ok: bool, checks: list[str], errors: list[str], paper_id: str = "") -> None:
    lines = [
        "### JCA Artifact Validation Report",
        "",
        f"**Status:** {'PASSED' if ok else 'FAILED'}",
        "",
    ]
    if checks:
        lines.append("**Passed Checks:**")
        lines.extend([f"- [x] {c}" for c in checks])
        lines.append("")
    if errors:
        lines.append("**Issues to Fix:**")
        lines.extend([f"- [ ] {e}" for e in errors])
        lines.append("")
        lines.append("Fix the items above in your repository, update the commit SHA if needed, and comment `/recheck` here.")
    elif paper_id:
        lines.append(f"Assigned Artifact ID: `{paper_id}`. A pull request has been opened to index this paper.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    issue_body = os.environ.get("ISSUE_BODY", "")
    issue_number = int(os.environ.get("ISSUE_NUMBER", "0"))
    report_path = Path(os.environ.get("REPORT_PATH", "validation_report.md"))
    meta_out = Path(os.environ.get("META_OUT", "submission_meta.json"))
    db_path = Path("data/papers.json")

    errors: list[str] = []
    checks: list[str] = []

    fields = parse_issue_form(issue_body)
    repo_url = fields.get("Repository URL", "").strip()
    ref = fields.get("Commit SHA or Release Tag", "").strip()
    form_subfield = fields.get("Primary Subfield", "").strip()

    try:
        owner, repo = parse_repo_slug(repo_url)
        checks.append(f"Repository parsed: `{owner}/{repo}`")
    except Exception as exc:
        errors.append(str(exc))
        write_report(report_path, False, checks, errors)
        return 1

    try:
        repo_info = gh_get(f"/repos/{owner}/{repo}")
        if repo_info.get("private"):
            errors.append("Repository must be public.")
        commit_info = gh_get(f"/repos/{owner}/{repo}/commits/{ref}")
        commit_sha = commit_info["sha"]
        checks.append(f"Locked immutable commit: `{commit_sha[:12]}` (ref: `{ref}`)")
    except Exception as exc:
        errors.append(f"Failed to access repository or commit `{ref}`: {exc}")
        write_report(report_path, False, checks, errors)
        return 1

    try:
        m_file = gh_get(f"/repos/{owner}/{repo}/contents/jca-manifest.yaml", {"ref": commit_sha})
        manifest = yaml.safe_load(base64.b64decode(m_file["content"]).decode("utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("jca-manifest.yaml must be a YAML mapping")
        checks.append("Found and parsed `jca-manifest.yaml`")
    except Exception as exc:
        errors.append(f"Missing or invalid `jca-manifest.yaml` at commit `{commit_sha[:12]}`: {exc}")
        write_report(report_path, False, checks, errors)
        return 1

    title = str(manifest.get("title", "")).strip()
    authors = manifest.get("authors") or []
    subfield = str(manifest.get("subfield") or form_subfield).strip()
    abstract = str(manifest.get("abstract", "")).strip()
    license_name = str(manifest.get("license") or (repo_info.get("license") or {}).get("spdx_id") or "Unspecified")
    paper_cfg = manifest.get("paper") or {}
    art_cfg = manifest.get("artifact") or {}

    if not title:
        errors.append("Manifest missing `title`.")
    if not isinstance(authors, list) or not authors:
        errors.append("Manifest must list at least one author under `authors`.")
    if subfield not in ALLOWED_SUBFIELDS:
        errors.append(f"Invalid `subfield`: `{subfield}`. Allowed: {', '.join(sorted(ALLOWED_SUBFIELDS))}")
    if not abstract:
        errors.append("Manifest missing `abstract`.")

    pdf_path = norm_path(str(paper_cfg.get("pdf", "")))
    env_path = norm_path(str(art_cfg.get("env_file", "")))
    code_dir = norm_path(str(art_cfg.get("code_dir", "")))
    logs_dir = norm_path(str(art_cfg.get("logs_dir", "")))
    checksums_path = norm_path(str(art_cfg.get("checksums", "")))

    try:
        tree_resp = gh_get(f"/repos/{owner}/{repo}/git/trees/{commit_sha}", {"recursive": "1"})
        blobs = {item["path"] for item in tree_resp.get("tree", []) if item.get("type") == "blob"}
    except Exception as exc:
        errors.append(f"Failed to inspect repository file tree: {exc}")
        write_report(report_path, False, checks, errors)
        return 1

    if not pdf_path or not pdf_path.lower().endswith(".pdf") or pdf_path not in blobs:
        errors.append(f"Paper PDF not found at `{pdf_path or '<unset>'}`.")
    else:
        checks.append(f"Paper PDF verified: `{pdf_path}`")

    if not env_path or env_path not in blobs:
        errors.append(f"Environment specification file not found at `{env_path or '<unset>'}`.")
    else:
        checks.append(f"Environment file verified: `{env_path}`")

    code_files = [b for b in blobs if (b.startswith(f"{code_dir}/") if code_dir else True)]
    if not code_dir or not code_files:
        errors.append(f"Code directory `{code_dir or '<unset>'}` is missing or empty.")
    else:
        checks.append(f"Code directory verified: `{code_dir}/` ({len(code_files)} files)")

    log_files = [b for b in blobs if b.startswith(f"{logs_dir}/")] if logs_dir else []
    if not logs_dir or not log_files:
        errors.append(f"Experiment logs directory `{logs_dir or '<unset>'}` is missing or empty.")
    else:
        checks.append(f"Experiment logs verified: `{logs_dir}/` ({len(log_files)} files)")

    if not checksums_path or checksums_path not in blobs:
        errors.append(f"Checksum file not found at `{checksums_path or '<unset>'}`.")
    else:
        try:
            cs_file = gh_get(f"/repos/{owner}/{repo}/contents/{checksums_path}", {"ref": commit_sha})
            cs_text = base64.b64decode(cs_file["content"]).decode("utf-8", errors="ignore")
            valid_lines = [
                ln for ln in cs_text.splitlines()
                if re.match(r"^[0-9a-fA-F]{64}\s+\*?\S+", ln.strip())
            ]
            if not valid_lines:
                errors.append(f"`{checksums_path}` contains no valid SHA-256 checksum lines.")
            else:
                checks.append(f"SHA-256 checksums verified: `{checksums_path}` ({len(valid_lines)} entries)")
        except Exception as exc:
            errors.append(f"Failed to read `{checksums_path}`: {exc}")

    if errors:
        write_report(report_path, False, checks, errors)
        return 1

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = json.loads(db_path.read_text(encoding="utf-8")) if db_path.exists() else {"updated_at": "", "papers": []}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    year = datetime.now(timezone.utc).year
    repo_full = f"{owner}/{repo}"

    existing = next((p for p in db["papers"] if p["repo"].lower() == repo_full.lower()), None)
    paper_id = existing["id"] if existing else f"jca-{year}-{slugify(repo)}"

    stars = int(repo_info.get("stargazers_count", 0))
    forks = int(repo_info.get("forks_count", 0))
    same_commit = bool(existing and existing.get("commit_sha") == commit_sha)
    tier = existing.get("tier", "C") if same_commit else "C"
    entry = {
        "id": paper_id,
        "title": title,
        "authors": [a["name"] if isinstance(a, dict) else str(a) for a in authors],
        "subfield": subfield,
        "abstract": abstract,
        "license": license_name,
        "repo": repo_full,
        "repo_url": f"https://github.com/{repo_full}",
        "commit_sha": commit_sha,
        "ref": ref,
        "paper_pdf": pdf_path,
        "code_dir": code_dir,
        "env_file": env_path,
        "logs_dir": logs_dir,
        "checksums": checksums_path,
        "entry_cmd": str(art_cfg.get("entry_cmd", "")).strip(),
        "submission_issue": issue_number,
        "indexed_at": existing["indexed_at"] if existing else now_iso,
        "updated_at": now_iso,
        "stars": stars,
        "forks": forks,
        "stars_30d_delta": existing.get("stars_30d_delta", 0) if existing else 0,
        "pushed_at": repo_info.get("pushed_at", ""),
        "tier": tier,
        "ae_status": existing.get("ae_status", "pending") if same_commit else "pending",
        "status": "active",
    }
    if same_commit and existing:
        for k in (
            "ae_run_url", "ae_runner_type", "ae_reproducer_type", "ae_env_type",
            "ae_hardware", "ae_verified_at", "ae_report",
            "review_status", "review_commit_sha", "review_round", "review_models",
            "review_vendors", "review_score", "review_mode", "review_verified_at",
            "review_run_url", "review_report",
        ):
            if k in existing:
                entry[k] = existing[k]
    else:
        review_file = Path("data/reviews") / f"{paper_id}.json"
        if review_file.is_file():
            try:
                rev_hist = json.loads(review_file.read_text(encoding="utf-8"))
                rounds = rev_hist.get("rounds") or []
                if rounds:
                    entry["review_report"] = f"data/reviews/{paper_id}.json"
                    entry["review_round"] = len(rounds)
                matched_rev = next(
                    (
                        r for r in reversed(rounds)
                        if str(r.get("commit_sha", "")).strip() == commit_sha and r.get("verified") is True
                    ),
                    None,
                )
                if matched_rev:
                    dec = str(matched_rev.get("committee_decision", "revise")).strip().lower()
                    status_map = {"accept": "accepted", "revise": "revise", "reject": "rejected"}
                    entry["review_status"] = status_map.get(dec, "revise")
                    entry["review_commit_sha"] = commit_sha
                    entry["review_models"] = matched_rev.get("models", [])
                    entry["review_vendors"] = matched_rev.get("vendors", [])
                    entry["review_score"] = matched_rev.get("average_overall_score", 0.0)
                    entry["review_mode"] = matched_rev.get("verification_mode", "")
                    entry["review_verified_at"] = matched_rev.get("verified_at", "")
                    if matched_rev.get("verified_run_url"):
                        entry["review_run_url"] = matched_rev["verified_run_url"]
            except Exception:
                pass

    if existing:
        db["papers"] = [entry if p["id"] == paper_id else p for p in db["papers"]]
    else:
        db["papers"].append(entry)

    db["updated_at"] = now_iso
    db_path.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tier_colors = {"S": "d97706", "A": "059669", "B": "2563eb", "C": "64748b"}
    badges_dir = Path("site/badges")
    badges_dir.mkdir(parents=True, exist_ok=True)
    detail = (
        "Human Verified" if entry["tier"] == "S"
        else "LLM Reviewed + AE" if entry["tier"] == "A"
        else "AE Passed" if entry["tier"] == "B" or entry.get("ae_status") == "passed"
        else "Code & Logs"
    )
    badge = {
        "schemaVersion": 1,
        "label": "JCA",
        "message": f"Tier {entry['tier']} | {detail} | ★ {stars}",
        "color": tier_colors.get(entry["tier"], "64748b"),
    }
    (badges_dir / f"{paper_id}.json").write_text(
        json.dumps(badge, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    meta_out.write_text(json.dumps({"id": paper_id, "title": title, "repo": repo_full}, ensure_ascii=False), encoding="utf-8")

    write_report(report_path, True, checks, [], paper_id=paper_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
