"""Deterministic integrity guards: Protected Evaluation Sealing & Numerical Claim Ledger.

Inspired by Metis (claim-integrity.md) and ScientistTwo-lite (read-only hash-checked
benchmarks), these guards upgrade CoE I1/I2/I4 from LLM-only review to cryptographic
and arithmetic enforcement:
  1. SHA-256 sealing & verification of immutable evaluation/dataset files (always unioning
     Gate 0 explicit paths/directories with default benchmark/data patterns).
  2. Restoring pristine protected files from the original baseline before evaluation.
  3. Deterministic verification of numerical claims in LaTeX manuscripts against
     recorded experimental JSON artifacts (fail-closed on empty ledgers, strict
     unit/inequality enforcement, LaTeX comment stripping & scientific notation parsing).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import shutil
from typing import Any


DEFAULT_EVAL_PATTERNS = (
    "evaluate*.py",
    "eval*.py",
    "dataset*.py",
    "data_loader*.py",
    "benchmark*.py",
    "metrics*.py",
    "scorer*.py",
    "*.csv",
    "*.tsv",
    "*.npy",
    "*.npz",
    "*.parquet",
)

IGNORED_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv"}
SUPPORTED_UNITS = {"scalar", "fraction", "percent", "percentage_points", "seconds", "milliseconds"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_protected_files(baseline_dir: Path, explicit_files: list[str] | None = None) -> list[str]:
    """Resolve relative paths of protected evaluation/dataset files inside baseline_dir.

    Always unions `explicit_files` (recursively expanding any directories) WITH
    `DEFAULT_EVAL_PATTERNS` so a partial LLM list from Gate 0 can never leave
    evaluation scripts or static benchmark datasets unsealed.
    """
    root = baseline_dir.resolve()
    resolved: list[str] = []
    seen: set[str] = set()

    def _add_file(target: Path) -> None:
        if not target.exists() or not target.is_file() or target.is_symlink():
            return
        if any(part in IGNORED_PARTS for part in target.parts):
            return
        try:
            rel_actual = target.resolve().relative_to(root).as_posix()
        except ValueError:
            return
        if rel_actual not in seen:
            seen.add(rel_actual)
            resolved.append(rel_actual)

    def _add_path(rel: str) -> None:
        norm = Path(rel).as_posix().lstrip("./")
        target = root / norm
        if not target.exists():
            return
        if target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file():
                    _add_file(child)
        else:
            _add_file(target)

    if explicit_files:
        for item in explicit_files:
            if not item or not str(item).strip():
                continue
            p = Path(str(item).strip())
            if p.is_absolute():
                try:
                    _add_path(p.relative_to(root).as_posix())
                except ValueError:
                    for candidate in root.rglob(p.name):
                        if candidate.is_file():
                            _add_file(candidate)
            else:
                _add_path(str(p))

    # Always union default eval/dataset patterns (never skipped when explicit_files is partial)
    for pat in DEFAULT_EVAL_PATTERNS:
        for p in sorted(root.rglob(pat)):
            if p.is_file():
                _add_file(p)

    return sorted(resolved)


def seal_protected_files(baseline_dir: Path, explicit_files: list[str] | None = None) -> dict[str, str]:
    """Compute SHA-256 digests for all protected evaluation/dataset files in baseline_dir."""
    root = baseline_dir.resolve()
    rel_paths = discover_protected_files(root, explicit_files=explicit_files)
    sealed: dict[str, str] = {}
    for rel in rel_paths:
        full = root / rel
        if full.is_symlink():
            raise ValueError(f"Protected file cannot be a symlink: {rel}")
        sealed[rel] = sha256_file(full)
    return sealed


def verify_protected_files(candidate_dir: Path, sealed_hashes: dict[str, str]) -> dict[str, Any]:
    """Cryptographically verify that protected files in candidate_dir match their baseline SHA-256."""
    root = candidate_dir.resolve()
    violations: list[str] = []
    checked: dict[str, dict[str, Any]] = {}

    if not sealed_hashes:
        return {
            "passed": True,
            "sealed_count": 0,
            "violations": [],
            "checked": {},
            "note": "No protected evaluation files were sealed.",
        }

    for rel, expected_hash in sorted(sealed_hashes.items()):
        target = root / rel
        if target.is_symlink():
            violations.append(f"Protected file '{rel}' was replaced with a symlink.")
            checked[rel] = {"status": "symlink_violation", "expected": expected_hash, "actual": None}
            continue
        if not target.exists() or not target.is_file():
            violations.append(f"Protected file '{rel}' is missing or deleted.")
            checked[rel] = {"status": "missing", "expected": expected_hash, "actual": None}
            continue
        try:
            target.resolve().relative_to(root)
        except ValueError:
            violations.append(f"Protected file '{rel}' resolves outside candidate workspace.")
            checked[rel] = {"status": "path_escape", "expected": expected_hash, "actual": None}
            continue

        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            violations.append(
                f"Protected file '{rel}' was modified (expected sha256={expected_hash[:12]}..., got {actual_hash[:12]}...)."
            )
            checked[rel] = {"status": "modified", "expected": expected_hash, "actual": actual_hash}
        else:
            checked[rel] = {"status": "ok", "expected": expected_hash, "actual": actual_hash}

    return {
        "passed": len(violations) == 0,
        "sealed_count": len(sealed_hashes),
        "violations": violations,
        "checked": checked,
    }


def restore_protected_files(
    baseline_dir: Path,
    candidate_dir: Path,
    sealed_hashes: dict[str, str],
) -> list[str]:
    """Restore pristine protected files from baseline_dir into candidate_dir after hash check."""
    base_root = baseline_dir.resolve()
    cand_root = candidate_dir.resolve()
    restored: list[str] = []

    for rel, expected_hash in sorted(sealed_hashes.items()):
        src = base_root / rel
        if not src.exists() or src.is_symlink():
            raise FileNotFoundError(f"Pristine baseline file missing or symlinked: {src}")
        src_hash = sha256_file(src)
        if src_hash != expected_hash:
            raise ValueError(
                f"Baseline source file '{rel}' no longer matches sealed hash "
                f"({src_hash[:12]} != {expected_hash[:12]})."
            )
        dst = cand_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
        restored.append(rel)

    return restored


# ---------------------------------------------------------------------------
# Deterministic Numerical Claim Ledger Verification (CoE I1 / I4 Hard Gate)
# ---------------------------------------------------------------------------

def _strip_latex_comments(text: str) -> str:
    """Strip unescaped % LaTeX comments line-by-line while preserving escaped \\%."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        m = re.search(r"(?<!\\)%", line)
        cleaned_lines.append(line[: m.start()] if m else line)
    return "\n".join(cleaned_lines)


def _flatten_numeric_metrics(obj: Any, prefix: str = "") -> dict[str, float]:
    """Flatten nested metric dicts into dotted keys -> float values."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out[key] = float(v)
            elif isinstance(v, dict):
                out.update(_flatten_numeric_metrics(v, key))
    return out


def _lookup_metric(flat_metrics: dict[str, float], metric_path: str) -> float | None:
    """Resolve an exact dotted key or unambiguous case-insensitive suffix match."""
    if metric_path in flat_metrics:
        return flat_metrics[metric_path]
    lower_map = {k.lower(): v for k, v in flat_metrics.items()}
    mp = metric_path.lower().strip()
    if mp in lower_map:
        return lower_map[mp]
    suffix_matches = [v for k, v in lower_map.items() if k.endswith(f".{mp}") or k.endswith(f"/{mp}")]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def _rounding_tolerance_from_span(numeric_span: str, explicit_tol: float | None = None) -> float:
    """Compute half-ULP rounding tolerance from a displayed literal.

    Handles thousands commas ('1,234.5'), leading dots ('.0327'), ASCII scientific
    notation ('1.2e-3'), and LaTeX scientific notation ('1.2 \\times 10^{-3}').
    """
    cleaned = numeric_span.replace(",", "")
    # Normalize LaTeX \times 10^{exp} or \cdot 10^{exp} into e<exp>
    cleaned = re.sub(
        r"\s*\\(?:times|cdot)\s*10\^\s*\{?\s*([-+]?\d+)\s*\}?",
        r"e\1",
        cleaned,
    )
    m = re.search(r"[-+]?(?:\d+(?:\.(\d+))?|\.(\d+))(?:[eE]([-+]?\d+))?", cleaned)
    if not m:
        base_tol = 1e-3
    else:
        frac = m.group(1) or m.group(2) or ""
        exp = int(m.group(3)) if m.group(3) else 0
        decimals = len(frac)
        base_tol = 0.5 * (10.0 ** (-decimals + exp)) + 1e-9
    if explicit_tol is not None and explicit_tol > 0:
        return min(base_tol, float(explicit_tol))
    return base_tol


def _expected_candidates_for_unit(raw: float, unit: str, source_unit: str | None = None) -> list[float]:
    """Return expected scaled value(s) cleanly without allowing ambiguous unit bypasses."""
    du = (unit or "scalar").strip().lower()
    su = (source_unit or "").strip().lower()

    if su:
        if su == du:
            return [raw]
        if su == "fraction" and du in ("percent", "percentage_points"):
            return [raw * 100.0]
        if su == "percent" and du == "fraction":
            return [raw / 100.0]
        if su == "seconds" and du == "milliseconds":
            return [raw * 1000.0]
        if su == "milliseconds" and du == "seconds":
            return [raw / 1000.0]
        return [raw]

    if du == "percent":
        # If raw lies in [-1, 1], it is almost certainly a fraction; still return both for ==,
        # and inequality checks will enforce ALL candidates (preventing 0.327 <= 5.0 bypasses).
        return [raw, raw * 100.0]
    if du == "percentage_points":
        return [raw, raw * 100.0]
    if du == "fraction":
        return [raw, raw / 100.0]
    if du == "milliseconds":
        return [raw, raw * 1000.0]
    if du == "seconds":
        return [raw, raw / 1000.0]
    return [raw]


def _extract_baseline_metrics(container: dict[str, Any]) -> dict[str, float]:
    """Extract full-set baseline metrics across both canonical and real-world result layouts.

    Supports:
      - Canonical: `{"baseline": {"average": ..., "per_regime": ...}}` or `{"baseline": {"ece": ...}}`
      - Flat-prefixed (e.g. demo_temp_scaling): `{"baseline_average": {...}, "baseline_per_regime": {...}}`
    Normalizes `baseline_average` -> `average.*` (and top-level) and `baseline_per_regime` -> `per_regime.*`
    so `diff`/`relative_change` against `best_candidate` or `repro_verified` share identical metric keys.
    """
    out: dict[str, float] = {}
    if isinstance(container.get("baseline"), dict):
        out.update(_flatten_numeric_metrics(container["baseline"]))
    if isinstance(container.get("baseline_metrics"), dict):
        out.update(_flatten_numeric_metrics(container["baseline_metrics"]))
    if isinstance(container.get("baseline_overall"), dict):
        flat = _flatten_numeric_metrics(container["baseline_overall"])
        out.update(flat)
        out.update({f"overall.{k}": v for k, v in flat.items()})
    if isinstance(container.get("baseline_average"), dict):
        flat = _flatten_numeric_metrics(container["baseline_average"])
        out.update(flat)
        out.update({f"average.{k}": v for k, v in flat.items()})
    if isinstance(container.get("baseline_per_regime"), dict):
        flat = _flatten_numeric_metrics(container["baseline_per_regime"])
        out.update({f"per_regime.{k}": v for k, v in flat.items()})
    return out


def _flatten_candidate_metrics(container: dict[str, Any]) -> dict[str, float]:
    """Flatten candidate metrics while exposing `proposed.*` sub-keys at top-level for parity with `baseline_full`."""
    flat = _flatten_numeric_metrics(container)
    if isinstance(container.get("proposed"), dict):
        for k, v in _flatten_numeric_metrics(container["proposed"]).items():
            flat.setdefault(k, v)
    return flat


def build_recorded_metrics_registry(
    state_dict: dict[str, Any],
    repro_audit: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Build a canonical registry mapping experiment_id -> flattened numeric metrics from state.

    Keeps `baseline_subset` (Stage 2a subset reproduction) explicitly separate from
    `baseline_full` (full-set baseline reported inside full-set runs / repro verification)
    so full-set candidate comparisons cannot silently diff against subset baselines.
    """
    registry: dict[str, dict[str, float]] = {}

    base = state_dict.get("baseline_result") or {}
    if isinstance(base, dict) and base.get("metrics_summary"):
        registry["baseline_subset"] = _flatten_numeric_metrics(base["metrics_summary"])

    for tr in state_dict.get("traces") or []:
        cid = tr.get("candidate_id")
        ms = (tr.get("result") or {}).get("metrics_summary")
        if cid and isinstance(ms, dict):
            registry[str(cid)] = _flatten_candidate_metrics(ms)
            b_full = _extract_baseline_metrics(ms)
            if b_full and "baseline_full" not in registry:
                registry["baseline_full"] = b_full

    best = state_dict.get("best_candidate") or {}
    if isinstance(best, dict):
        bms = (best.get("result") or {}).get("metrics_summary")
        if isinstance(bms, dict):
            flat_b = _flatten_candidate_metrics(bms)
            registry["best_candidate"] = flat_b
            if best.get("candidate_id"):
                registry[str(best["candidate_id"])] = flat_b
            b_full = _extract_baseline_metrics(bms)
            if b_full:
                registry["baseline_full"] = b_full

    for ab in state_dict.get("ablation_results") or []:
        aid = ab.get("ablation_id")
        mt = ab.get("metrics_table")
        if aid and isinstance(mt, dict):
            registry[f"ablation:{aid}"] = _flatten_numeric_metrics(mt)

    for cycle_key, rebs in (state_dict.get("rebuttal_results_by_cycle") or {}).items():
        for rr in rebs or []:
            tid = rr.get("task_id")
            mt = rr.get("metrics_table")
            if tid and isinstance(mt, dict):
                registry[f"rebuttal:c{cycle_key}:{tid}"] = _flatten_numeric_metrics(mt)

    if repro_audit and isinstance(repro_audit.get("verified_metrics"), dict):
        vm = repro_audit["verified_metrics"]
        registry["repro_verified"] = _flatten_candidate_metrics(vm)
        b_full = _extract_baseline_metrics(vm)
        if b_full:
            registry["baseline_full"] = b_full

    return registry


def verify_claim_ledger(
    tex_path: Path,
    claims: list[dict[str, Any]],
    recorded_registry: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Deterministically verify extracted manuscript numerical claims against recorded artifacts.

    Fail-closed rules:
      - Empty `claims` list fails immediately (cannot pass trivially with 0 checked claims).
      - LaTeX `%` comments are stripped before checking `numeric_span` verbatim in `main.tex`.
      - Inequalities (`<=`, `<`, `>=`, `>`) require ALL scale candidates to hold when
        `source_unit` is unspecified (closing the fraction-vs-percent and s-vs-ms loophole).
    """
    if not tex_path.exists():
        return {
            "passed": False,
            "total_claims": len(claims),
            "verified_claims": 0,
            "issues": [f"Manuscript file not found: {tex_path}"],
            "results": [],
        }

    if not claims:
        return {
            "passed": False,
            "total_claims": 0,
            "verified_claims": 0,
            "issues": ["Claim ledger is empty: at least one quantitative claim must be extracted and verified."],
            "results": [],
        }

    tex_content = _strip_latex_comments(tex_path.read_text(encoding="utf-8", errors="replace"))
    tex_norm = re.sub(r"\s+", " ", tex_content)

    issues: list[str] = []
    results: list[dict[str, Any]] = []
    verified_count = 0

    for idx, claim in enumerate(claims):
        cid = claim.get("claim_id") or f"C{idx + 1}"
        span = str(claim.get("numeric_span") or "").strip()
        metric = str(claim.get("metric") or "").strip()
        baseline_metric = str(claim.get("baseline_metric") or "").strip() or None
        agg = str(claim.get("aggregation") or "exact").strip().lower()
        unit = str(claim.get("unit") or "scalar").strip().lower()
        source_unit = claim.get("source_unit")
        comparator = str(claim.get("comparator") or "==").strip()
        exp_ids = [str(x) for x in (claim.get("experiment_ids") or []) if str(x).strip()]

        try:
            claimed_val = float(claim["value"])
            if not math.isfinite(claimed_val):
                raise ValueError("non-finite")
        except (KeyError, TypeError, ValueError):
            msg = f"[{cid}] Invalid or non-finite numeric value: {claim.get('value')}"
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        if unit not in SUPPORTED_UNITS:
            msg = f"[{cid}] Unsupported unit '{unit}'."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        # 1. Verify numeric_span actually appears in uncommented main.tex
        span_norm = re.sub(r"\s+", " ", span)
        if not span or (span not in tex_content and span_norm not in tex_norm):
            msg = f"[{cid}] Claimed numeric_span '{span}' not found verbatim in uncommented {tex_path.name}."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        if not exp_ids:
            msg = f"[{cid}] Missing experiment_ids for metric '{metric}'."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        allow_same_exp = bool(baseline_metric and baseline_metric != metric and agg in ("diff", "relative_change") and len(exp_ids) == 2)
        if len(exp_ids) != len(set(exp_ids)) and agg in ("diff", "relative_change", "mean") and not allow_same_exp:
            msg = f"[{cid}] Duplicate experiment_ids {exp_ids} not allowed for aggregation '{agg}'."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        # 2. Resolve values from recorded_registry
        vals: list[float] = []
        missing_refs: list[str] = []
        for pos_idx, eid in enumerate(exp_ids):
            rec = recorded_registry.get(eid)
            if rec is None:
                missing_refs.append(f"unknown experiment_id '{eid}'")
                continue
            target_metric = baseline_metric if (pos_idx == 1 and baseline_metric and agg in ("diff", "relative_change")) else metric
            v = _lookup_metric(rec, target_metric)
            if v is None:
                missing_refs.append(f"metric '{target_metric}' not found in '{eid}'")
                continue
            vals.append(v)

        if missing_refs:
            msg = f"[{cid}] Unresolved evidence: {'; '.join(missing_refs)}."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        # 3. Compute expected arithmetic value(s)
        expected_candidates: list[float] = []
        if agg == "exact":
            if len(vals) != 1:
                msg = f"[{cid}] 'exact' aggregation requires 1 experiment_id, got {len(vals)}."
                issues.append(msg)
                results.append({"claim_id": cid, "status": "failed", "reason": msg})
                continue
            expected_candidates = _expected_candidates_for_unit(vals[0], unit, source_unit)
        elif agg == "mean":
            raw = sum(vals) / len(vals)
            expected_candidates = _expected_candidates_for_unit(raw, unit, source_unit)
        elif agg == "diff":
            if len(vals) != 2:
                msg = f"[{cid}] 'diff' aggregation requires exactly 2 experiment_ids [new, baseline], got {len(vals)}."
                issues.append(msg)
                results.append({"claim_id": cid, "status": "failed", "reason": msg})
                continue
            raw = vals[0] - vals[1]
            expected_candidates = _expected_candidates_for_unit(raw, unit, source_unit)
        elif agg == "relative_change":
            if len(vals) != 2:
                msg = f"[{cid}] 'relative_change' requires exactly 2 experiment_ids [new, baseline], got {len(vals)}."
                issues.append(msg)
                results.append({"claim_id": cid, "status": "failed", "reason": msg})
                continue
            if abs(vals[1]) < 1e-15:
                msg = f"[{cid}] 'relative_change' undefined for zero baseline value."
                issues.append(msg)
                results.append({"claim_id": cid, "status": "failed", "reason": msg})
                continue
            rel_ratio = (vals[0] - vals[1]) / abs(vals[1])
            expected_candidates = [rel_ratio * 100.0 if unit == "percent" else rel_ratio]
        else:
            msg = f"[{cid}] Unknown aggregation '{agg}'."
            issues.append(msg)
            results.append({"claim_id": cid, "status": "failed", "reason": msg})
            continue

        tol = _rounding_tolerance_from_span(span, claim.get("rounding_tolerance"))

        def _check_one(cand: float) -> bool:
            if comparator == "==":
                return abs(claimed_val - cand) <= tol
            if comparator in ("<=", "\\le", "\\leq"):
                return cand <= claimed_val + tol
            if comparator in (">=", "\\ge", "\\geq"):
                return cand >= claimed_val - tol
            if comparator == "<":
                return cand < claimed_val
            if comparator == ">":
                return cand > claimed_val
            return False

        matched_expected: float | None = None
        if comparator == "==":
            for cand in expected_candidates:
                if _check_one(cand):
                    matched_expected = cand
                    break
        else:
            # Strict fail-closed inequality check: when source_unit is omitted and multiple
            # unit scales exist, ALL candidates must satisfy the bound (eliminates bypasses).
            if expected_candidates and all(_check_one(c) for c in expected_candidates):
                matched_expected = expected_candidates[-1]

        if matched_expected is not None:
            verified_count += 1
            results.append(
                {
                    "claim_id": cid,
                    "status": "verified",
                    "claimed": claimed_val,
                    "expected": round(matched_expected, 8),
                    "tolerance": tol,
                    "metric": metric,
                    "experiment_ids": exp_ids,
                }
            )
        else:
            msg = (
                f"[{cid}] Numeric mismatch for span '{span}' ({metric}, agg={agg}, unit={unit}): "
                f"claimed {comparator} {claimed_val}, recorded candidates={[round(c, 8) for c in expected_candidates]} "
                f"(tol={tol:.2e})."
            )
            issues.append(msg)
            results.append(
                {
                    "claim_id": cid,
                    "status": "failed",
                    "claimed": claimed_val,
                    "expected_candidates": [round(c, 8) for c in expected_candidates],
                    "tolerance": tol,
                    "reason": msg,
                }
            )

    return {
        "passed": len(issues) == 0,
        "total_claims": len(claims),
        "verified_claims": verified_count,
        "issues": issues,
        "results": results,
    }
