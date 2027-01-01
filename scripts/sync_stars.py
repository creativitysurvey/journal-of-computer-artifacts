#!/usr/bin/env python3
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

GRAPHQL_API = "https://api.github.com/graphql"
TOKEN = os.environ.get("GITHUB_TOKEN", "")
BATCH_SIZE = 50

TIER_COLORS = {
    "S": "d97706",
    "A": "059669",
    "B": "2563eb",
    "C": "64748b",
}


def fetch_batch(repos: list[tuple[str, str, str]]) -> dict[str, dict | None]:
    fields = []
    for idx, (_, owner, name) in enumerate(repos):
        fields.append(
            f'r{idx}: repository(owner: "{owner}", name: "{name}") '
            "{ stargazerCount forkCount pushedAt isArchived }"
        )
    query = "query { " + " ".join(fields) + " }"
    resp = requests.post(
        GRAPHQL_API,
        headers={"Authorization": f"Bearer {TOKEN}"},
        json={"query": query},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or {}
    return {pid: data.get(f"r{idx}") for idx, (pid, _, _) in enumerate(repos)}


def format_badge(p: dict) -> dict:
    tier = p.get("tier", "C")
    stars = int(p.get("stars", 0))
    ae_status = p.get("ae_status", "")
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


def load_30d_baseline(history_dir: Path, today: datetime) -> dict[str, int]:
    if not history_dir.exists():
        return {}
    target_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")
    files = sorted(history_dir.glob("*.json"))
    if not files:
        return {}
    older = [f for f in files if f.stem <= target_date]
    chosen = older[-1] if older else files[0]
    return json.loads(chosen.read_text(encoding="utf-8"))


def main() -> int:
    db_path = Path("data/papers.json")
    history_dir = Path("data/history")
    badges_dir = Path("site/badges")
    history_dir.mkdir(parents=True, exist_ok=True)
    badges_dir.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        db_path.write_text(json.dumps({"updated_at": "", "papers": []}, indent=2) + "\n", encoding="utf-8")
        return 0

    db = json.loads(db_path.read_text(encoding="utf-8"))
    papers = db.get("papers", [])
    if not papers:
        return 0

    if not TOKEN:
        print("Error: GITHUB_TOKEN is required for GraphQL sync.", file=sys.stderr)
        return 1

    now = datetime.now(timezone.utc)
    baseline_30d = load_30d_baseline(history_dir, now)

    repo_tuples = []
    for p in papers:
        owner, name = p["repo"].split("/", 1)
        repo_tuples.append((p["id"], owner, name))

    fetched: dict[str, dict | None] = {}
    for i in range(0, len(repo_tuples), BATCH_SIZE):
        fetched.update(fetch_batch(repo_tuples[i : i + BATCH_SIZE]))

    snapshot: dict[str, int] = {}
    for p in papers:
        info = fetched.get(p["id"])
        if info is None:
            p["status"] = "unavailable"
            continue
        p["status"] = "active"
        stars = int(info["stargazerCount"])
        p["stars"] = stars
        p["forks"] = int(info["forkCount"])
        p["pushed_at"] = info.get("pushedAt") or ""
        p["archived"] = bool(info.get("isArchived"))
        prev = baseline_30d.get(p["id"], stars)
        p["stars_30d_delta"] = max(0, stars - prev)
        p.setdefault("tier", "C")
        snapshot[p["id"]] = stars

    today_file = history_dir / f"{now.strftime('%Y-%m-%d')}.json"
    today_file.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    for p in papers:
        badge = format_badge(p)
        (badges_dir / f"{p['id']}.json").write_text(
            json.dumps(badge, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    db["updated_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    db_path.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Synced {len(papers)} papers successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
