"""Optional plugin adapter for the official Google Research PaperOrchestra writer.

Reference:
  PaperOrchestra (arXiv:2604.05018): https://github.com/google-research/paper-orchestra

Our lightweight native AGY + Tectonic LaTeX writer remains the zero-dependency default
(`writer_backend="native"`). When `writer_backend="paper_orchestra"` is selected, this
adapter:
  1. Verifies the local official PaperOrchestra checkout (fail-closed — never silently
     fabricates output if the upstream repository or runtime is missing).
  2. Exports a complete, sanitized `raw_materials/` bundle from ScientistTwo's checkpoint
     state (selected idea, verified limitations, full experimental log including failed
     attempts, ablation/rebuttal results, metrics ledger, and `code_final/`).
  3. Invokes PaperOrchestra in an isolated subprocess and syncs generated `main.tex`,
     `references.bib`, figures, and `main.pdf` back into the active draft directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from scientist_two.state import PipelineState, TaskLayout
from scientist_two.tools.integrity import build_recorded_metrics_registry
from scientist_two.tools.workspace import IGNORE_PATTERNS


SECRET_EXCLUDE_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    ".ssh",
    ".aws",
    ".config",
    ".codex",
)


def resolve_paper_orchestra_dir(configured_dir: str | None = None) -> Path | None:
    raw = configured_dir or os.environ.get("PAPER_ORCHESTRA_DIR")
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def check_paper_orchestra_env(configured_dir: str | None = None, python_bin: str | None = None) -> dict[str, Any]:
    """Inspect whether an official PaperOrchestra checkout and runtime are available."""
    checkout = resolve_paper_orchestra_dir(configured_dir)
    py = python_bin or sys.executable
    if checkout is None:
        return {
            "available": False,
            "checkout_dir": None,
            "python_bin": py,
            "reason": "PaperOrchestra directory not configured (set paper_orchestra_dir or PAPER_ORCHESTRA_DIR).",
            "setup_hint": (
                "git clone https://github.com/google-research/paper-orchestra.git /path/to/paper-orchestra "
                "&& export PAPER_ORCHESTRA_DIR=/path/to/paper-orchestra"
            ),
        }

    expected_files = [
        checkout / "methods" / "paper_writer_with_plotting.py",
        checkout / "methods" / "paper_writer.py",
        checkout / "templates" / "iclr2025",
    ]
    missing: list[str] = []
    if not checkout.exists():
        missing.append(f"checkout directory missing: {checkout}")
    else:
        for p in expected_files:
            if not p.exists():
                missing.append(str(p.relative_to(checkout)))

    return {
        "available": len(missing) == 0,
        "checkout_dir": str(checkout),
        "python_bin": py,
        "missing": missing,
        "reason": "Ready" if not missing else f"Incomplete PaperOrchestra checkout: {', '.join(missing)}",
        "setup_hint": (
            ""
            if not missing
            else "Clone https://github.com/google-research/paper-orchestra and install its requirements."
        ),
    }


def export_paper_orchestra_bundle(
    layout: TaskLayout,
    state: PipelineState,
    bundle_dir: Path,
    human_guidance: str = "",
) -> dict[str, str]:
    """Export ScientistTwo checkpoint artifacts into PaperOrchestra's `raw_materials/` format."""
    raw_dir = bundle_dir / "raw_materials"
    raw_dir.mkdir(parents=True, exist_ok=True)

    best = state.best_candidate or {}
    best_idea = best.get("idea") or {}
    problem_text = layout.problem_file.read_text(encoding="utf-8", errors="replace") if layout.problem_file.exists() else ""

    # 1. idea_sparse.md
    idea_lines = [
        f"# Research Problem & Selected Method: {best_idea.get('method_name', state.task_name)}",
        "",
        "## Original Research Problem",
        problem_text.strip(),
        "",
        "## Verified Baseline Limitations",
    ]
    for lim in state.limitations:
        idea_lines.append(f"- **{lim.get('id', '')} {lim.get('title', '')}**: {lim.get('methodological_flaw', '')}")
        idea_lines.append(f"  - Opportunity: {lim.get('opportunity_for_improvement', '')}")

    idea_lines.extend([
        "",
        "## Selected Method Specification",
        f"- **Method Name**: {best_idea.get('method_name', '')}",
        f"- **Title**: {best_idea.get('title', '')}",
        f"- **Overview**: {best_idea.get('overview', '')}",
        "### Components",
    ])
    for comp in best_idea.get("components") or []:
        idea_lines.append(
            f"- **{comp.get('name', '')}** (addresses {comp.get('addresses_limitation_ids', [])}): "
            f"{comp.get('mechanism', '')} | Expected effect: {comp.get('expected_effect', '')}"
        )

    if state.meta_review_history:
        idea_lines.extend(["", "## Prior Meta-Review Feedback"])
        for mr in state.meta_review_history:
            idea_lines.append(f"- Cycle {mr.get('cycle')}: decision={mr.get('decision')}, critique={mr.get('meta_critique', '')}")

    if human_guidance.strip():
        idea_lines.extend(["", human_guidance.strip()])

    idea_path = raw_dir / "idea_sparse.md"
    idea_path.write_text("\n".join(idea_lines) + "\n", encoding="utf-8")

    # 2. experimental_log.md (includes baseline, ALL traces including failures, ablations, rebuttals)
    log_lines = [
        f"# Complete Experimental Log — {state.task_name}",
        "",
        "## Reproduced Baseline",
        "```json",
        json.dumps(state.baseline_result or {}, indent=2, ensure_ascii=False),
        "```",
        "",
        f"## All Candidate Evaluations ({len(state.traces)} total; failed attempts retained as evidence)",
    ]
    for tr in state.traces:
        tr_idea = tr.get("idea") or {}
        log_lines.append(
            f"### `{tr.get('candidate_id')}` — {tr_idea.get('method_name', '')} "
            f"(source={tr.get('source')}, stage={tr.get('stage_reached')}, verdict={tr.get('decision')})"
        )
        log_lines.append(f"- Feedback: {tr.get('feedback', '')}")
        log_lines.append("```json")
        log_lines.append(json.dumps((tr.get("result") or {}).get("metrics_summary") or {}, indent=2, ensure_ascii=False))
        log_lines.append("```")

    log_lines.extend(["", f"## Selected Candidate (`{best.get('candidate_id')}`)", "```json"])
    log_lines.append(json.dumps(best.get("result") or {}, indent=2, ensure_ascii=False))
    log_lines.append("```")

    log_lines.extend(["", f"## Ablation Studies ({len(state.ablation_results)})"])
    for ab in state.ablation_results:
        log_lines.append(f"### `{ab.get('ablation_id')}` (success={ab.get('success')})")
        log_lines.append(ab.get("findings_summary", ""))
        log_lines.append("```json")
        log_lines.append(json.dumps(ab.get("metrics_table") or {}, indent=2, ensure_ascii=False))
        log_lines.append("```")
    if state.ablation_critique:
        log_lines.extend(["### Ablation Attribution Verdict", "```json", json.dumps(state.ablation_critique, indent=2, ensure_ascii=False), "```"])

    if state.rebuttal_results_by_cycle:
        log_lines.extend(["", "## Rebuttal Supplementary Experiments", "```json"])
        log_lines.append(json.dumps(state.rebuttal_results_by_cycle, indent=2, ensure_ascii=False))
        log_lines.append("```")

    exp_log_path = raw_dir / "experimental_log.md"
    exp_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # 3. Canonical JSON snapshots & numerical metrics ledger
    state_snap_path = raw_dir / "state_snapshot.json"
    state_snap_path.write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    metrics_ledger = build_recorded_metrics_registry(state.to_dict())
    ledger_path = raw_dir / "metrics_ledger.json"
    ledger_path.write_text(json.dumps(metrics_ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Sanitized code_final copy (excludes secrets & cache files)
    code_dst = raw_dir / "code"
    if code_dst.exists():
        shutil.rmtree(code_dst)
    src_code = layout.code_final_dir if layout.code_final_dir.exists() else layout.original_code_dir
    if src_code.exists():
        shutil.copytree(
            src_code,
            code_dst,
            ignore=shutil.ignore_patterns(*IGNORE_PATTERNS, *SECRET_EXCLUDE_PATTERNS),
        )

    return {
        "bundle_dir": str(bundle_dir),
        "raw_materials_dir": str(raw_dir),
        "idea_sparse": str(idea_path),
        "experimental_log": str(exp_log_path),
        "metrics_ledger": str(ledger_path),
        "code_dir": str(code_dst),
    }


def run_paper_orchestra_writer(
    layout: TaskLayout,
    state: PipelineState,
    draft_dir: Path,
    configured_dir: str | None = None,
    python_bin: str | None = None,
    use_plotting: bool = True,
    publication_cutoff: str | None = None,
    human_guidance: str = "",
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Export raw materials and run official PaperOrchestra in an isolated subprocess (fail-closed).

    Matches upstream `google-research/paper-orchestra@ca1b3fa`:
      - Calls `write_single_paper(...)` from `methods.paper_writer_with_plotting` (when
        `use_plotting=True`) or `methods.paper_writer` (when `use_plotting=False`).
      - Exits non-zero if `write_single_paper` returns False/falsy (upstream catches exceptions).
      - Syncs upstream outputs (`content_refinement_workdir/final_refined_paper.tex`,
        `references.bib`, `figures/`, and `final_paper.pdf`) into `draft_dir`.
    """
    env_status = check_paper_orchestra_env(configured_dir=configured_dir, python_bin=python_bin)
    if not env_status["available"]:
        raise RuntimeError(
            f"PaperOrchestra plugin unavailable: {env_status['reason']}. "
            f"Setup: {env_status['setup_hint']}. "
            "Or switch config `writer_backend='native'` to use the built-in AGY + Tectonic drafter."
        )

    checkout = Path(env_status["checkout_dir"])
    py = env_status["python_bin"]
    work_dir = draft_dir / "paper_orchestra_job"
    bundle = export_paper_orchestra_bundle(layout, state, work_dir, human_guidance=human_guidance)

    module_name = "methods.paper_writer_with_plotting" if use_plotting else "methods.paper_writer"
    cutoff_ym = publication_cutoff[:7] if (publication_cutoff and len(publication_cutoff) >= 7) else None

    runner_script = work_dir / "run_upstream.py"
    runner_script.write_text(
        f"""import inspect
import sys

sys.path.insert(0, {str(checkout)!r})
from {module_name} import write_single_paper  # type: ignore

kwargs = dict(
    base_dir={str(work_dir)!r},
    latex_template_dir={str(checkout / 'templates' / 'iclr2025')!r},
    idea_filename="idea_sparse.md",
    experimental_log_filename="experimental_log.md",
)
sig = inspect.signature(write_single_paper)
cutoff = {cutoff_ym!r}
if cutoff and "research_cutoff" in sig.parameters:
    kwargs["research_cutoff"] = cutoff

ok = write_single_paper(**kwargs)
if not ok:
    sys.stderr.write("PaperOrchestra write_single_paper returned falsy status.\\n")
    sys.exit(1)
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [py, str(runner_script)],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"PaperOrchestra subprocess failed (exit={proc.returncode}).\n"
            f"STDERR:\n{proc.stderr[-2000:]}\nSTDOUT:\n{proc.stdout[-1000:]}"
        )

    # Verify real upstream artifacts exist (never trust a pre-scaffolded template!)
    refine_dir = work_dir / "content_refinement_workdir"
    upstream_tex = refine_dir / "final_refined_paper.tex"
    upstream_pdf = work_dir / "final_paper.pdf"
    if not upstream_tex.exists():
        raise RuntimeError(f"PaperOrchestra finished without producing {upstream_tex}.")

    draft_dir.mkdir(parents=True, exist_ok=True)
    tex_path = draft_dir / "main.tex"
    bib_path = draft_dir / "references.bib"
    pdf_path = draft_dir / "main.pdf"
    shutil.copy2(upstream_tex, tex_path)

    for cand_bib in (refine_dir / "references.bib", work_dir / "references.bib"):
        if cand_bib.exists():
            shutil.copy2(cand_bib, bib_path)
            break

    if upstream_pdf.exists():
        shutil.copy2(upstream_pdf, pdf_path)

    for fig_root in (refine_dir / "figures", work_dir / "figures"):
        if fig_root.exists() and fig_root.is_dir():
            dst_figs = draft_dir / "figures"
            if dst_figs.exists():
                shutil.rmtree(dst_figs)
            shutil.copytree(fig_root, dst_figs)
            break

    figs = sorted(
        str(p)
        for p in draft_dir.rglob("*")
        if p.suffix.lower() in {".pdf", ".png", ".jpg"}
        and p != pdf_path
        and work_dir not in p.parents
    )
    return {
        "tex_path": str(tex_path),
        "bib_path": str(bib_path) if bib_path.exists() else "",
        "pdf_path": str(pdf_path) if pdf_path.exists() else "",
        "pdf_compiled": pdf_path.exists(),
        "figure_paths": figs,
        "sections_written": ["PaperOrchestra Full Manuscript"],
        "summary_of_changes": f"Generated via official PaperOrchestra ({module_name}) at {checkout}",
        "bundle": bundle,
    }
