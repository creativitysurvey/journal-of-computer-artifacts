#!/usr/bin/env python3
"""Submit the current paper repository to Journal of Computer Artifacts (JCA)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import requests
import yaml

JCA_REPO = "journal-of-computer-artifacts/journal-of-computer-artifacts.github.io"


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        return run(["gh", "auth", "token"])
    except Exception:
        sys.exit(
            "Error: Set GITHUB_TOKEN (with Issues write scope) or authenticate via `gh auth login`."
        )


def get_github_url() -> str:
    remote = run(["git", "remote", "get-url", "origin"])
    m = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", remote)
    if not m:
        raise RuntimeError(f"Cannot parse GitHub repository URL from remote: {remote}")
    return f"https://github.com/{m.group(1)}"


def main() -> None:
    manifest_path = Path("jca-manifest.yaml")
    if not manifest_path.exists():
        sys.exit("Error: jca-manifest.yaml not found in the current directory.")

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    title = str(manifest.get("title", "")).strip()
    subfield = str(manifest.get("subfield", "")).strip()
    if not title or not subfield:
        sys.exit("Error: jca-manifest.yaml must specify both `title` and `subfield`.")

    repo_url = get_github_url()
    ref = sys.argv[1] if len(sys.argv) > 1 else run(["git", "rev-parse", "HEAD"])
    token = get_token()

    body = (
        f"### Repository URL\n{repo_url}\n\n"
        f"### Commit SHA or Release Tag\n{ref}\n\n"
        f"### Primary Subfield\n{subfield}\n"
    )

    resp = requests.post(
        f"https://api.github.com/repos/{JCA_REPO}/issues",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "title": f"[Submission] {title}",
            "body": body,
        },
        timeout=30,
    )
    if resp.status_code != 201:
        sys.exit(f"Submission failed ({resp.status_code}): {resp.text}")

    issue = resp.json()
    print(f"Submitted successfully: {issue['html_url']}")


if __name__ == "__main__":
    main()
