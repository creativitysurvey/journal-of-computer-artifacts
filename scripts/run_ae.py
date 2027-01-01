#!/usr/bin/env python3
"""Deterministic, zero-LLM Artifact Evaluation (AE) runner for JCA Tier B.

Executes a submission's declared reproducible environment (dockerfile,
digest-pinned docker_image, or isolated python_venv) after stripping `.git`
and first-party experiment logs from the execution workspace, then compares
second-party outputs in $JCA_OUT_DIR against verified first-party baselines.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ALLOWED_ENV_TYPES = {"dockerfile", "docker_image", "python_venv"}
ALLOWED_HARDWARE = {"cpu", "gpu"}
ALLOWED_COMPARE_FORMATS = {"sha256", "json", "csv"}

MAX_TIMEOUT_MINUTES = {"cpu": 30, "gpu": 180}
MAX_ATOL = 0.05
MAX_RTOL = 0.05

DIGEST_IMAGE_RE = re.compile(r"^.+@sha256:[0-9a-fA-F]{64}$")
SAFE_DATASET_RE = re.compile(r"^[A-Za-z0-9._-]+$")
CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")

SAFE_ENV_PASSTHROUGH = {
    "LANG",
    "LC_ALL",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "TZ",
}


class AEConfigError(ValueError):
    """Raised when the `ae` manifest block violates JCA AE policy."""


def norm_rel_path(raw: str) -> str:
    """Normalize a repo-relative path and reject absolute paths or traversal."""
    if not isinstance(raw, str) or not raw.strip():
        raise AEConfigError("Path must be a non-empty string.")
    p = raw.strip().replace("\\", "/")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise AEConfigError(f"Absolute path is not allowed: `{raw}`")
    parts = [seg for seg in p.split("/") if seg and seg != "."]
    if not parts or any(seg == ".." for seg in parts):
        raise AEConfigError(f"Path traversal is not allowed: `{raw}`")
    return "/".join(parts)


def resolve_inside(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside base_dir, rejecting symlink escapes."""
    norm = norm_rel_path(rel_path)
    base_resolved = base_dir.resolve()
    target = (base_resolved / norm).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise AEConfigError(f"Path escapes base directory: `{rel_path}`") from exc
    return target


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_report_hash(report: dict[str, Any]) -> str:
    payload = {k: v for k, v in report.items() if k != "report_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_tolerance(item: dict[str, Any], label: str) -> tuple[float, float]:
    atol = float(item.get("atol", 0.0))
    rtol = float(item.get("rtol", 0.0))
    if not (math.isfinite(atol) and math.isfinite(rtol)):
        raise AEConfigError(f"Tolerance for `{label}` must be finite.")
    if atol < 0.0 or rtol < 0.0:
        raise AEConfigError(f"Tolerance for `{label}` must be non-negative.")
    if atol > MAX_ATOL:
        raise AEConfigError(f"`atol` for `{label}` ({atol}) exceeds JCA maximum ({MAX_ATOL}).")
    if rtol > MAX_RTOL:
        raise AEConfigError(f"`rtol` for `{label}` ({rtol}) exceeds JCA maximum ({MAX_RTOL}).")
    return atol, rtol


def validate_ae_config(manifest: dict[str, Any], repo_dir: Path) -> dict[str, Any]:
    """Validate and normalize the `ae` section of `jca-manifest.yaml`."""
    ae = manifest.get("ae")
    if not isinstance(ae, dict):
        raise AEConfigError("`jca-manifest.yaml` is missing an `ae` configuration mapping.")

    env_cfg = ae.get("env")
    if not isinstance(env_cfg, dict):
        raise AEConfigError("`ae.env` must be a mapping.")

    env_type = str(env_cfg.get("type", "")).strip()
    if env_type not in ALLOWED_ENV_TYPES:
        raise AEConfigError(
            f"Unsupported `ae.env.type`: `{env_type}`. Allowed: {', '.join(sorted(ALLOWED_ENV_TYPES))}."
        )

    norm_env: dict[str, Any] = {"type": env_type}
    if env_type == "dockerfile":
        df_rel = norm_rel_path(str(env_cfg.get("dockerfile", "Dockerfile")))
        df_path = resolve_inside(repo_dir, df_rel)
        if not df_path.is_file():
            raise AEConfigError(f"Dockerfile not found: `{df_rel}`")
        ctx_raw = str(env_cfg.get("context", ".")).strip()
        if ctx_raw in {".", "./"}:
            ctx_rel = "."
        else:
            ctx_rel = norm_rel_path(ctx_raw)
            if not resolve_inside(repo_dir, ctx_rel).is_dir():
                raise AEConfigError(f"Docker build context directory not found: `{ctx_rel}`")
        norm_env["dockerfile"] = df_rel
        norm_env["context"] = ctx_rel
    elif env_type == "docker_image":
        image = str(env_cfg.get("image", "")).strip()
        if not DIGEST_IMAGE_RE.match(image):
            raise AEConfigError(
                "`ae.env.image` must be pinned by immutable digest (`<name>@sha256:<64-hex>`)."
            )
        norm_env["image"] = image
    elif env_type == "python_venv":
        req_raw = env_cfg.get("requirements")
        if req_raw is None:
            req_raw = (manifest.get("artifact") or {}).get("env_file")
        if req_raw:
            req_rel = norm_rel_path(str(req_raw))
            if not resolve_inside(repo_dir, req_rel).is_file():
                raise AEConfigError(f"Requirements file not found: `{req_rel}`")
            norm_env["requirements"] = req_rel
        else:
            norm_env["requirements"] = ""
        norm_env["system_site_packages"] = bool(env_cfg.get("system_site_packages", False))

    hardware = str(ae.get("hardware", "cpu")).strip().lower()
    if hardware not in ALLOWED_HARDWARE:
        raise AEConfigError(f"Invalid `ae.hardware`: `{hardware}`. Allowed: cpu, gpu.")

    raw_timeout = ae.get("timeout_minutes", 30)
    try:
        timeout_minutes = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise AEConfigError("`ae.timeout_minutes` must be a positive number.") from exc
    max_t = MAX_TIMEOUT_MINUTES[hardware]
    if not math.isfinite(timeout_minutes) or timeout_minutes <= 0 or timeout_minutes > max_t:
        raise AEConfigError(
            f"`ae.timeout_minutes` ({timeout_minutes}) must be in (0, {max_t}] for `{hardware}`."
        )

    run_cmd = str(ae.get("run_cmd", "")).strip()
    if not run_cmd:
        raise AEConfigError("`ae.run_cmd` must be a non-empty command string.")

    raw_datasets = ae.get("datasets") or []
    if not isinstance(raw_datasets, list):
        raise AEConfigError("`ae.datasets` must be a list of dataset names.")
    datasets: list[str] = []
    for ds in raw_datasets:
        ds_s = str(ds).strip()
        if not SAFE_DATASET_RE.match(ds_s) or ds_s in {".", ".."}:
            raise AEConfigError(f"Invalid dataset name in `ae.datasets`: `{ds}`")
        datasets.append(ds_s)

    raw_compare = ae.get("compare")
    if not isinstance(raw_compare, list) or not raw_compare:
        raise AEConfigError("`ae.compare` must be a non-empty list of comparison rules.")

    compare_rules: list[dict[str, Any]] = []
    for idx, rule in enumerate(raw_compare):
        if not isinstance(rule, dict):
            raise AEConfigError(f"`ae.compare[{idx}]` must be a mapping.")
        name = str(rule.get("name") or f"rule_{idx}").strip()
        fmt = str(rule.get("format", "")).strip().lower()
        if fmt not in ALLOWED_COMPARE_FORMATS:
            raise AEConfigError(
                f"Unsupported format `{fmt}` in `ae.compare[{idx}]`. Allowed: sha256, json, csv."
            )
        fp_rel = norm_rel_path(str(rule.get("first_party", "")))
        fp_path = resolve_inside(repo_dir, fp_rel)
        if not fp_path.is_file():
            raise AEConfigError(f"First-party baseline file not found: `{fp_rel}`")
        sp_rel = norm_rel_path(str(rule.get("second_party", "")))

        norm_rule: dict[str, Any] = {
            "name": name,
            "format": fmt,
            "first_party": fp_rel,
            "second_party": sp_rel,
        }
        if fmt == "json":
            metrics = rule.get("metrics")
            if not isinstance(metrics, list) or not metrics:
                raise AEConfigError(f"JSON rule `{name}` must specify non-empty `metrics`.")
            norm_metrics = []
            for m_idx, m in enumerate(metrics):
                if not isinstance(m, dict) or not str(m.get("key", "")).strip():
                    raise AEConfigError(f"JSON rule `{name}` metric[{m_idx}] missing `key`.")
                key = str(m["key"]).strip()
                exact = bool(m.get("exact", False))
                atol, rtol = (0.0, 0.0) if exact else _parse_tolerance(m, f"{name}.{key}")
                norm_metrics.append({"key": key, "exact": exact, "atol": atol, "rtol": rtol})
            norm_rule["metrics"] = norm_metrics
        elif fmt == "csv":
            cols = rule.get("columns")
            if not isinstance(cols, list) or not cols:
                raise AEConfigError(f"CSV rule `{name}` must specify non-empty `columns`.")
            norm_cols = []
            for c_idx, c in enumerate(cols):
                if not isinstance(c, dict) or not str(c.get("name", "")).strip():
                    raise AEConfigError(f"CSV rule `{name}` column[{c_idx}] missing `name`.")
                cname = str(c["name"]).strip()
                atol, rtol = _parse_tolerance(c, f"{name}.{cname}")
                norm_cols.append({"name": cname, "atol": atol, "rtol": rtol})
            norm_rule["key_column"] = str(rule.get("key_column", "")).strip()
            norm_rule["columns"] = norm_cols
        compare_rules.append(norm_rule)

    return {
        "env": norm_env,
        "hardware": hardware,
        "timeout_minutes": timeout_minutes,
        "run_cmd": run_cmd,
        "datasets": datasets,
        "compare": compare_rules,
    }


def verify_first_party_checksums(
    repo_dir: Path, checksums_rel: str, required_first_party: list[str]
) -> dict[str, str]:
    """Verify SHA256SUMS.txt against files on disk and ensure baselines are covered."""
    cs_path = resolve_inside(repo_dir, checksums_rel)
    if not cs_path.is_file():
        raise AEConfigError(f"Checksum file not found: `{checksums_rel}`")

    verified: dict[str, str] = {}
    for line_no, raw_line in enumerate(cs_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = CHECKSUM_LINE_RE.match(line)
        if not m:
            continue
        expected_hash = m.group(1).lower()
        file_rel = norm_rel_path(m.group(2).strip())
        target = resolve_inside(repo_dir, file_rel)
        if not target.is_file():
            raise AEConfigError(
                f"Checksum entry on line {line_no} references missing file: `{file_rel}`"
            )
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise AEConfigError(
                f"First-party SHA-256 mismatch for `{file_rel}`: "
                f"expected {expected_hash[:12]}, got {actual_hash[:12]}"
            )
        verified[file_rel] = actual_hash

    if not verified:
        raise AEConfigError(f"`{checksums_rel}` contains no valid SHA-256 entries.")

    for fp in required_first_party:
        if fp not in verified:
            raise AEConfigError(
                f"First-party comparison file `{fp}` is not covered by `{checksums_rel}`."
            )
    return verified


def stage_clean_workspace(
    repo_dir: Path,
    staged_dir: Path,
    logs_dir_rel: str | None,
    checksums_rel: str | None,
    first_party_files: list[str],
) -> list[str]:
    """Copy repo without `.git` and strip all first-party logs/baselines (anti-cheat)."""
    shutil.copytree(
        repo_dir,
        staged_dir,
        symlinks=False,
        ignore=shutil.ignore_patterns(".git"),
    )

    stripped: list[str] = [".git"]
    to_remove: list[str] = []
    if logs_dir_rel:
        to_remove.append(norm_rel_path(logs_dir_rel))
    if checksums_rel:
        to_remove.append(norm_rel_path(checksums_rel))
    to_remove.extend(norm_rel_path(fp) for fp in first_party_files)

    seen: set[str] = set()
    for rel in to_remove:
        if rel in seen:
            continue
        seen.add(rel)
        target = resolve_inside(staged_dir, rel)
        if target.is_dir():
            shutil.rmtree(target)
            stripped.append(f"{rel}/")
        elif target.exists():
            target.unlink()
            stripped.append(rel)
    return stripped


def extract_json_path(data: Any, dotted_key: str) -> Any:
    """Resolve dotted path (supporting dict keys and integer list indices)."""
    cur = data
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                raise KeyError(f"List index {idx} out of range in `{dotted_key}`")
        else:
            raise KeyError(f"Key `{part}` not found while resolving `{dotted_key}`")
    return cur


def _compare_numeric(v1: Any, v2: Any, atol: float, rtol: float) -> tuple[bool, float | None, float | None, str]:
    try:
        f1 = float(v1)
        f2 = float(v2)
    except (TypeError, ValueError):
        return False, None, None, f"non-numeric value (first={v1!r}, second={v2!r})"
    if not (math.isfinite(f1) and math.isfinite(f2)):
        return False, None, None, f"non-finite value (first={f1}, second={f2})"
    abs_diff = abs(f2 - f1)
    rel_diff = abs_diff / abs(f1) if f1 != 0.0 else (0.0 if abs_diff == 0.0 else float("inf"))
    bound = max(atol, rtol * abs(f1))
    ok = abs_diff <= bound
    reason = "" if ok else f"|{f2} - {f1}| = {abs_diff:.6g} > bound {bound:.6g}"
    return ok, abs_diff, (None if math.isinf(rel_diff) else rel_diff), reason


def compare_rule(rule: dict[str, Any], repo_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Deterministically compare one first-party file against one second-party file."""
    fp_path = resolve_inside(repo_dir, rule["first_party"])
    sp_path = resolve_inside(out_dir, rule["second_party"])

    result: dict[str, Any] = {
        "name": rule["name"],
        "format": rule["format"],
        "first_party": rule["first_party"],
        "second_party": rule["second_party"],
        "passed": False,
        "details": [],
        "error": "",
    }

    if not sp_path.is_file():
        result["error"] = f"Second-party output not found: `{rule['second_party']}`"
        return result

    fp_hash = sha256_file(fp_path)
    sp_hash = sha256_file(sp_path)
    result["first_party_sha256"] = fp_hash
    result["second_party_sha256"] = sp_hash

    fmt = rule["format"]
    if fmt == "sha256":
        ok = fp_hash == sp_hash
        result["passed"] = ok
        result["details"].append(
            {
                "metric": "sha256",
                "first_party": fp_hash,
                "second_party": sp_hash,
                "passed": ok,
                "reason": "" if ok else "SHA-256 mismatch",
            }
        )
        return result

    if fmt == "json":
        try:
            d1 = json.loads(fp_path.read_text(encoding="utf-8"))
            d2 = json.loads(sp_path.read_text(encoding="utf-8"))
        except Exception as exc:
            result["error"] = f"Failed to parse JSON: {exc}"
            return result

        all_ok = True
        for m in rule["metrics"]:
            key = m["key"]
            try:
                v1 = extract_json_path(d1, key)
            except KeyError as exc:
                all_ok = False
                result["details"].append({"metric": key, "passed": False, "reason": f"first_party: {exc}"})
                continue
            try:
                v2 = extract_json_path(d2, key)
            except KeyError as exc:
                all_ok = False
                result["details"].append({"metric": key, "first_party": v1, "passed": False, "reason": f"second_party: {exc}"})
                continue

            if m["exact"]:
                ok = v1 == v2
                result["details"].append(
                    {
                        "metric": key,
                        "first_party": v1,
                        "second_party": v2,
                        "exact": True,
                        "passed": ok,
                        "reason": "" if ok else "exact value mismatch",
                    }
                )
            else:
                ok, abs_diff, rel_diff, reason = _compare_numeric(v1, v2, m["atol"], m["rtol"])
                result["details"].append(
                    {
                        "metric": key,
                        "first_party": v1,
                        "second_party": v2,
                        "abs_diff": abs_diff,
                        "rel_diff": rel_diff,
                        "atol": m["atol"],
                        "rtol": m["rtol"],
                        "passed": ok,
                        "reason": reason,
                    }
                )
            if not ok:
                all_ok = False
        result["passed"] = all_ok
        return result

    if fmt == "csv":
        try:
            with fp_path.open("r", encoding="utf-8", newline="") as f1:
                rows1 = list(csv.DictReader(f1))
            with sp_path.open("r", encoding="utf-8", newline="") as f2:
                rows2 = list(csv.DictReader(f2))
        except Exception as exc:
            result["error"] = f"Failed to parse CSV: {exc}"
            return result

        if not rows1:
            result["error"] = "First-party CSV has no data rows."
            return result

        key_col = rule.get("key_column", "")
        pairs: list[tuple[str, dict[str, str], dict[str, str]]] = []
        if key_col:
            map2 = {r.get(key_col, ""): r for r in rows2}
            for r1 in rows1:
                k = r1.get(key_col, "")
                if k not in map2:
                    result["error"] = f"Row key `{key_col}={k}` missing from second-party CSV."
                    return result
                pairs.append((k, r1, map2[k]))
        else:
            if len(rows1) != len(rows2):
                result["error"] = f"CSV row count mismatch: first={len(rows1)}, second={len(rows2)}."
                return result
            for i, (r1, r2) in enumerate(zip(rows1, rows2)):
                pairs.append((f"row[{i}]", r1, r2))

        all_ok = True
        for row_label, r1, r2 in pairs:
            for col in rule["columns"]:
                cname = col["name"]
                if cname not in r1 or cname not in r2:
                    all_ok = False
                    result["details"].append(
                        {
                            "metric": f"{row_label}.{cname}",
                            "passed": False,
                            "reason": f"Column `{cname}` missing in CSV.",
                        }
                    )
                    continue
                ok, abs_diff, rel_diff, reason = _compare_numeric(
                    r1[cname], r2[cname], col["atol"], col["rtol"]
                )
                result["details"].append(
                    {
                        "metric": f"{row_label}.{cname}",
                        "first_party": r1[cname],
                        "second_party": r2[cname],
                        "abs_diff": abs_diff,
                        "rel_diff": rel_diff,
                        "atol": col["atol"],
                        "rtol": col["rtol"],
                        "passed": ok,
                        "reason": reason,
                    }
                )
                if not ok:
                    all_ok = False
        result["passed"] = all_ok
        return result

    result["error"] = f"Unsupported format: `{fmt}`"
    return result


def detect_gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        return "; ".join(ln.strip() for ln in out.splitlines() if ln.strip())
    except Exception:
        return ""


def _build_dataset_mounts(datasets: list[str], datasets_dir: Path | None) -> list[str]:
    if not datasets:
        return []
    if datasets_dir is None:
        raise AEConfigError(
            f"Manifest declares datasets {datasets}, but no `--datasets-dir` / `JCA_DATASETS_DIR` was configured."
        )
    mounts: list[str] = []
    for ds in datasets:
        host_path = resolve_inside(datasets_dir, ds)
        if not host_path.exists():
            raise AEConfigError(f"Requested dataset `{ds}` not found under `{datasets_dir}`.")
        mounts.extend(["-v", f"{host_path}:/datasets/{ds}:ro"])
    return mounts


def execute_experiment(
    ae_cfg: dict[str, Any],
    staged_dir: Path,
    out_dir: Path,
    datasets_dir: Path | None,
) -> dict[str, Any]:
    """Run the submission experiment in an isolated environment."""
    env_cfg = ae_cfg["env"]
    env_type = env_cfg["type"]
    timeout_sec = int(ae_cfg["timeout_minutes"] * 60)
    run_cmd = ae_cfg["run_cmd"]
    hardware = ae_cfg["hardware"]

    t0 = time.monotonic()
    exec_meta: dict[str, Any] = {
        "env_type": env_type,
        "exit_code": -1,
        "timed_out": False,
        "image_digest": "",
        "stdout_tail": "",
        "stderr_tail": "",
    }

    if env_type in {"dockerfile", "docker_image"}:
        if env_type == "dockerfile":
            tag = f"jca-ae-{os.getpid()}-{int(time.time())}"
            df_path = resolve_inside(staged_dir, env_cfg["dockerfile"])
            ctx_path = staged_dir if env_cfg["context"] == "." else resolve_inside(staged_dir, env_cfg["context"])
            build_proc = subprocess.run(
                ["docker", "build", "-f", str(df_path), "-t", tag, str(ctx_path)],
                capture_output=True,
                text=True,
                timeout=max(600, timeout_sec),
            )
            if build_proc.returncode != 0:
                exec_meta["exit_code"] = build_proc.returncode
                exec_meta["stderr_tail"] = (build_proc.stderr or build_proc.stdout)[-2000:]
                exec_meta["duration_seconds"] = round(time.monotonic() - t0, 2)
                return exec_meta
            image_ref = tag
            try:
                exec_meta["image_digest"] = subprocess.check_output(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                    text=True,
                    timeout=15,
                ).strip()
            except Exception:
                exec_meta["image_digest"] = ""
        else:
            image_ref = env_cfg["image"]
            pull_proc = subprocess.run(
                ["docker", "pull", image_ref],
                capture_output=True,
                text=True,
                timeout=max(600, timeout_sec),
            )
            if pull_proc.returncode != 0:
                exec_meta["exit_code"] = pull_proc.returncode
                exec_meta["stderr_tail"] = (pull_proc.stderr or pull_proc.stdout)[-2000:]
                exec_meta["duration_seconds"] = round(time.monotonic() - t0, 2)
                return exec_meta
            exec_meta["image_digest"] = image_ref

        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=2g",
            "-v",
            f"{staged_dir.resolve()}:/workspace:ro",
            "-v",
            f"{out_dir.resolve()}:/jca_out:rw",
            "-w",
            "/workspace",
            "-e",
            "JCA_OUT_DIR=/jca_out",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
        ]
        if hardware == "gpu":
            docker_cmd.extend(["--gpus", "all"])
        docker_cmd.extend(_build_dataset_mounts(ae_cfg["datasets"], datasets_dir))
        docker_cmd.extend([image_ref, "sh", "-c", run_cmd])

        try:
            proc = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=timeout_sec)
            exec_meta["exit_code"] = proc.returncode
            exec_meta["stdout_tail"] = (proc.stdout or "")[-2000:]
            exec_meta["stderr_tail"] = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired as exc:
            exec_meta["timed_out"] = True
            exec_meta["exit_code"] = 124
            exec_meta["stderr_tail"] = f"Execution timed out after {timeout_sec}s."
            if exc.stderr:
                tail = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else str(exc.stderr)
                exec_meta["stderr_tail"] += "\n" + tail[-1500:]
        finally:
            if env_type == "dockerfile":
                subprocess.run(["docker", "rmi", "-f", image_ref], capture_output=True)

        exec_meta["duration_seconds"] = round(time.monotonic() - t0, 2)
        return exec_meta

    # python_venv execution (supports container-hosted cloud GPUs where Docker-in-Docker is unavailable)
    with tempfile.TemporaryDirectory(prefix="jca_venv_") as venv_root:
        venv_dir = Path(venv_root) / "venv"
        venv_cmd = [sys.executable, "-m", "venv"]
        if env_cfg.get("system_site_packages"):
            venv_cmd.append("--system-site-packages")
        venv_cmd.append(str(venv_dir))
        subprocess.run(venv_cmd, check=True, capture_output=True, text=True)

        bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        pip_bin = bin_dir / "pip"

        req_rel = env_cfg.get("requirements", "")
        if req_rel:
            req_path = resolve_inside(staged_dir, req_rel)
            if req_path.is_file() and req_path.read_text(encoding="utf-8").strip():
                install_proc = subprocess.run(
                    [str(pip_bin), "install", "--quiet", "-r", str(req_path)],
                    capture_output=True,
                    text=True,
                    timeout=max(600, timeout_sec),
                )
                if install_proc.returncode != 0:
                    exec_meta["exit_code"] = install_proc.returncode
                    exec_meta["stderr_tail"] = (install_proc.stderr or install_proc.stdout)[-2000:]
                    exec_meta["duration_seconds"] = round(time.monotonic() - t0, 2)
                    return exec_meta

        clean_env: dict[str, str] = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "VIRTUAL_ENV": str(venv_dir),
            "HOME": str(Path(venv_root) / "home"),
            "TMPDIR": str(Path(venv_root) / "tmp"),
            "JCA_OUT_DIR": str(out_dir.resolve()),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        Path(clean_env["HOME"]).mkdir(parents=True, exist_ok=True)
        Path(clean_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        for key in SAFE_ENV_PASSTHROUGH:
            if key in os.environ:
                clean_env[key] = os.environ[key]
        if ae_cfg["datasets"] and datasets_dir is not None:
            for ds in ae_cfg["datasets"]:
                if not resolve_inside(datasets_dir, ds).exists():
                    raise AEConfigError(f"Requested dataset `{ds}` not found under `{datasets_dir}`.")
            clean_env["JCA_DATASETS_DIR"] = str(datasets_dir.resolve())

        try:
            proc = subprocess.run(
                run_cmd,
                shell=True,
                cwd=str(staged_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            exec_meta["exit_code"] = proc.returncode
            exec_meta["stdout_tail"] = (proc.stdout or "")[-2000:]
            exec_meta["stderr_tail"] = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            exec_meta["timed_out"] = True
            exec_meta["exit_code"] = 124
            exec_meta["stderr_tail"] = f"Execution timed out after {timeout_sec}s."

    exec_meta["duration_seconds"] = round(time.monotonic() - t0, 2)
    return exec_meta


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "### JCA Automated Artifact Evaluation (Tier B) Report",
        "",
        f"**Status:** `{report['status'].upper()}`",
        f"- **Repository:** `{report.get('repo', '')}` @ `{report.get('commit_sha', '')[:12]}`",
        f"- **Environment:** `{report.get('env_type', '')}` | **Hardware:** `{report.get('hardware', '')}` | **Runner:** `{report.get('runner_environment', 'unknown')}`",
    ]
    if report.get("gpu_info"):
        lines.append(f"- **GPU:** `{report['gpu_info']}`")
    lines.append(
        f"- **Duration:** `{report.get('duration_seconds', 0)}s` | **Exit Code:** `{report.get('exit_code')}` | **First-Party Checksums Verified:** `{report.get('first_party_checksums_verified')}`"
    )
    if report.get("error"):
        lines.extend(["", f"**Error:** {report['error']}"])
    if report.get("comparisons"):
        lines.extend(["", "| Rule | Metric | First-Party | Second-Party | Diff | Status |", "| :--- | :--- | :--- | :--- | :--- | :--- |"])
        for comp in report["comparisons"]:
            if comp.get("error"):
                lines.append(f"| `{comp['name']}` | — | — | — | {comp['error']} | ❌ FAILED |")
                continue
            for d in comp.get("details", []):
                diff_str = "exact" if d.get("exact") or comp["format"] == "sha256" else (
                    f"abs={d['abs_diff']:.4g}" if d.get("abs_diff") is not None else d.get("reason", "err")
                )
                status_icon = "✅ PASS" if d.get("passed") else f"❌ FAIL ({d.get('reason', '')})"
                fp_val = str(d.get("first_party", ""))[:16]
                sp_val = str(d.get("second_party", ""))[:16]
                lines.append(f"| `{comp['name']}` | `{d.get('metric', '')}` | `{fp_val}` | `{sp_val}` | {diff_str} | {status_icon} |")
    lines.append("")
    lines.append(f"Report SHA-256: `{report.get('report_sha256', '')}`")
    return "\n".join(lines) + "\n"


def run_ae(
    repo_dir: Path,
    paper_id: str = "",
    repo_slug: str = "",
    commit_sha: str = "",
    datasets_dir: Path | None = None,
    runner_environment: str = "",
) -> dict[str, Any]:
    """Execute full deterministic AE pipeline and return the structured report."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not commit_sha:
        try:
            commit_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True
            ).strip()
        except Exception:
            commit_sha = ""

    report: dict[str, Any] = {
        "schema_version": 1,
        "paper_id": paper_id,
        "repo": repo_slug or os.environ.get("GITHUB_REPOSITORY", ""),
        "commit_sha": commit_sha,
        "status": "failed",
        "executed_at": now_iso,
        "runner_environment": runner_environment or os.environ.get("RUNNER_ENVIRONMENT", "unknown"),
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "gpu_info": detect_gpu_info(),
        "env_type": "",
        "hardware": "",
        "image_digest": "",
        "duration_seconds": 0.0,
        "exit_code": -1,
        "first_party_checksums_verified": False,
        "stripped_paths": [],
        "comparisons": [],
        "error": "",
    }

    manifest_path = repo_dir / "jca-manifest.yaml"
    if not manifest_path.is_file():
        report["error"] = "Missing `jca-manifest.yaml` at repository root."
        report["report_sha256"] = compute_report_hash(report)
        return report

    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise AEConfigError("`jca-manifest.yaml` must be a YAML mapping.")
        ae_cfg = validate_ae_config(manifest, repo_dir)
        report["env_type"] = ae_cfg["env"]["type"]
        report["hardware"] = ae_cfg["hardware"]

        art_cfg = manifest.get("artifact") or {}
        checksums_rel = str(art_cfg.get("checksums", "")).strip()
        logs_dir_rel = str(art_cfg.get("logs_dir", "")).strip()
        first_party_files = [r["first_party"] for r in ae_cfg["compare"]]

        verify_first_party_checksums(repo_dir, checksums_rel, first_party_files)
        report["first_party_checksums_verified"] = True

        with tempfile.TemporaryDirectory(prefix="jca_ae_run_") as tmp_root:
            staged_dir = Path(tmp_root) / "workspace"
            out_dir = Path(tmp_root) / "jca_out"
            out_dir.mkdir(parents=True, exist_ok=True)

            stripped = stage_clean_workspace(
                repo_dir=repo_dir,
                staged_dir=staged_dir,
                logs_dir_rel=logs_dir_rel or None,
                checksums_rel=checksums_rel or None,
                first_party_files=first_party_files,
            )
            report["stripped_paths"] = stripped

            exec_meta = execute_experiment(
                ae_cfg=ae_cfg,
                staged_dir=staged_dir,
                out_dir=out_dir,
                datasets_dir=datasets_dir,
            )
            report["exit_code"] = exec_meta["exit_code"]
            report["duration_seconds"] = exec_meta["duration_seconds"]
            report["image_digest"] = exec_meta.get("image_digest", "")
            if exec_meta.get("timed_out"):
                report["error"] = exec_meta.get("stderr_tail", "Execution timed out.")
            elif exec_meta["exit_code"] != 0:
                report["error"] = (
                    f"Experiment exited with code {exec_meta['exit_code']}: "
                    f"{exec_meta.get('stderr_tail', '')[:500]}"
                )
            else:
                comparisons = [compare_rule(rule, repo_dir, out_dir) for rule in ae_cfg["compare"]]
                report["comparisons"] = comparisons
                if comparisons and all(c["passed"] for c in comparisons):
                    report["status"] = "passed"
                else:
                    failed_names = [c["name"] for c in comparisons if not c["passed"]]
                    report["error"] = f"Comparison failed for: {', '.join(failed_names)}"
    except AEConfigError as exc:
        report["error"] = str(exc)
    except Exception as exc:
        report["error"] = f"Unexpected AE runner error: {exc}"

    report["report_sha256"] = compute_report_hash(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic JCA Artifact Evaluation (Tier B).")
    parser.add_argument("--repo-dir", default=".", help="Path to repository checkout.")
    parser.add_argument("--report-out", default="ae_report.json", help="Output path for JSON AE report.")
    parser.add_argument("--summary-out", default="ae_summary.md", help="Output path for Markdown summary.")
    parser.add_argument("--paper-id", default=os.environ.get("JCA_PAPER_ID", ""), help="Optional JCA paper ID.")
    parser.add_argument("--repo-slug", default=os.environ.get("GITHUB_REPOSITORY", ""), help="owner/repo slug.")
    parser.add_argument("--commit-sha", default="", help="Expected locked 40-char commit SHA.")
    parser.add_argument(
        "--datasets-dir",
        default=os.environ.get("JCA_DATASETS_DIR", ""),
        help="Optional host directory containing read-only datasets.",
    )
    parser.add_argument(
        "--runner-env",
        default=os.environ.get("RUNNER_ENVIRONMENT", ""),
        help="Runner environment (github-hosted or self-hosted).",
    )
    args = parser.parse_args(argv)

    datasets_dir = Path(args.datasets_dir) if args.datasets_dir else None
    report = run_ae(
        repo_dir=Path(args.repo_dir),
        paper_id=args.paper_id,
        repo_slug=args.repo_slug,
        commit_sha=args.commit_sha,
        datasets_dir=datasets_dir,
        runner_environment=args.runner_env,
    )

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(render_markdown_summary(report), encoding="utf-8")

    print(render_markdown_summary(report))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
