"""Command-line helper tools for ScientistTwo agents and users.

Invoked both by users directly (`python3 -m scientist_two.cli ...`) and by AGY agents
inside `workflows/scientist_two.py` for academic search, BibTeX verification, LaTeX PDF
compilation, baseline diffing, and task state inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from scientist_two.config import get_profile_config, load_remote_hosts
from scientist_two.gates import record_human_decision
from scientist_two.state import StateStore, TaskLayout
from scientist_two.tools.academic_search import search_papers, verify_bibtex_file
from scientist_two.tools.integrity import (
    build_recorded_metrics_registry,
    seal_protected_files,
    verify_claim_ledger,
    verify_protected_files,
)
from scientist_two.tools.latex_builder import compile_latex, detect_latex_engine, extract_cited_keys, scaffold_draft, scaffold_iclr_draft
from scientist_two.tools.paper_orchestra import check_paper_orchestra_env, export_paper_orchestra_bundle
from scientist_two.tools.sandbox import detect_sandbox_support, run_sandboxed
from scientist_two.tools.workspace import LocalWorkspaceBackend, SSHWorkspaceBackend


def cmd_search_papers(args: argparse.Namespace) -> int:
    papers = search_papers(args.query, max_results=args.max_results, cutoff_date=args.cutoff, domain=args.domain)
    print(json.dumps([p.to_dict() for p in papers], indent=2, ensure_ascii=False))
    return 0


def cmd_verify_refs(args: argparse.Namespace) -> int:
    bib_path = Path(args.bib_path).resolve()
    result = verify_bibtex_file(bib_path, domain=args.domain)
    if args.tex_path:
        tex_path = Path(args.tex_path).resolve()
        cited = set(extract_cited_keys(tex_path))
        present = {r["bib_key"] for r in result["results"]}
        result["missing_in_bib"] = sorted(cited - present)
        result["unused_in_tex"] = sorted(present - cited)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_compile_pdf(args: argparse.Namespace) -> int:
    tex_path = Path(args.tex_path).resolve()
    if args.scaffold:
        scaffold_draft(tex_path.parent, domain=args.domain)
    result = compile_latex(tex_path, engine=args.engine)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.compiled else 1


def cmd_diff_code(args: argparse.Namespace) -> int:
    backend = LocalWorkspaceBackend()
    diff = backend.diff_against_baseline(Path(args.baseline_dir).resolve(), Path(args.candidate_dir).resolve())
    print(diff)
    return 0


def _read_state_readonly(layout: TaskLayout) -> dict[str, Any] | None:
    if not layout.state_file.exists():
        return None
    return json.loads(layout.state_file.read_text(encoding="utf-8"))


def cmd_status(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    layout = TaskLayout(task_dir)
    raw = _read_state_readonly(layout)
    if raw is None:
        print(json.dumps({"status": "not_started", "task_dir": str(task_dir)}, indent=2))
        return 0
    from scientist_two.state import PipelineState
    state = PipelineState.from_dict(raw)
    summary = {
        "task_name": state.task_name,
        "domain": state.domain,
        "profile": state.profile,
        "status": state.status,
        "current_stage": state.current_stage,
        "pending_gate": state.pending_gate,
        "approved_gates": state.approved_gates,
        "protected_eval_sealed_count": len(state.protected_eval_hashes),
        "limitations_count": len(state.limitations),
        "limitations_accepted": state.limitations_accepted,
        "seed_ideas_count": len(state.seed_ideas),
        "traces_total": len(state.traces),
        "traces_good": state.count_good(),
        "evolution_round_completed": state.evolution_round_completed,
        "best_candidate_id": (state.best_candidate or {}).get("candidate_id"),
        "meta_cycle": state.meta_cycle,
        "meta_accepted": state.meta_accepted,
        "coe_audits": {
            k: {
                sk: sv
                for sk, sv in v.items()
                if sk
                in (
                    "reproduction",
                    "spec_violation",
                    "method_code_alignment",
                    "hallucinated_keys",
                    "missing_in_bib",
                    "entailment_issues",
                    "passed",
                    "verified_claims",
                    "total_claims",
                )
            }
            for k, v in state.coe_audits.items()
            if isinstance(v, dict)
        },
        "final_outputs": state.final_outputs,
        "updated_at": state.updated_at,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_gate_show(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    layout = TaskLayout(task_dir)
    raw = _read_state_readonly(layout)
    if raw is None:
        print(json.dumps({"pending_gate": None, "status": "not_started"}, indent=2))
        return 0
    from scientist_two.state import PipelineState
    state = PipelineState.from_dict(raw)
    gate_id = args.gate or state.pending_gate
    brief_path = layout.gates_dir / f"{gate_id}.md" if gate_id else None
    brief_text = brief_path.read_text(encoding="utf-8") if (brief_path and brief_path.exists()) else ""
    out = {
        "task_name": state.task_name,
        "status": state.status,
        "pending_gate": state.pending_gate,
        "approved_gates": state.approved_gates,
        "brief_path": str(brief_path) if brief_path else "",
        "brief_content": brief_text,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_gate_approve(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    layout = TaskLayout(task_dir)
    raw = _read_state_readonly(layout)
    if raw is None:
        raise FileNotFoundError(f"No checkpoint state found at {layout.state_file}")
    gate_id = args.gate or raw.get("pending_gate")
    if not gate_id:
        raise ValueError("No pending gate found; pass --gate explicitly.")

    select_seeds = [s.strip() for s in args.select_seeds.split(",") if s.strip()] if args.select_seeds else None
    injected_idea = json.loads(Path(args.inject_idea_json).read_text(encoding="utf-8")) if args.inject_idea_json else None
    res = record_human_decision(
        task_dir=task_dir,
        gate_id=gate_id,
        action=args.action,
        notes=args.notes or "",
        constraints=args.constraint or [],
        select_seed_ids=select_seeds,
        injected_idea=injected_idea,
        override_candidate_id=args.override_candidate,
        request_extra_evolution=bool(args.extra_evolution),
        override_meta_decision=args.override_meta,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_verify_seal(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    candidate_dir = Path(args.candidate_dir).resolve()
    layout = TaskLayout(task_dir)
    raw = _read_state_readonly(layout)
    sealed: dict[str, str] = (raw or {}).get("protected_eval_hashes") or {}
    if not sealed:
        sealed = seal_protected_files(layout.original_code_dir)
    report = verify_protected_files(candidate_dir, sealed)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


def cmd_verify_claims(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    tex_path = Path(args.tex_path).resolve()
    claims_data = json.loads(Path(args.claims_json).resolve().read_text(encoding="utf-8"))
    claims = claims_data.get("claims", claims_data) if isinstance(claims_data, dict) else claims_data
    layout = TaskLayout(task_dir)
    store = StateStore(layout)
    state = store.load_or_create(task_dir.name, profile="paper", resume=True)
    repro_path = layout.eval_result_dir / "repro_check.json"
    repro = json.loads(repro_path.read_text(encoding="utf-8")) if repro_path.exists() else None
    registry = build_recorded_metrics_registry(state.to_dict(), repro_audit=repro)
    report = verify_claim_ledger(tex_path, claims, registry)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


def cmd_run_sandboxed(args: argparse.Namespace) -> int:
    res = run_sandboxed(
        command=args.cmd,
        cwd=Path(args.cwd).resolve(),
        timeout_sec=args.timeout,
        allow_network=bool(args.allow_network),
        sandbox_mode=args.mode,
    )
    out = {
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "stdout": res.stdout,
        "stderr": res.stderr,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return res.returncode


def cmd_run_remote(args: argparse.Namespace) -> int:
    local_dir = Path(args.local_dir).resolve()
    ssh = SSHWorkspaceBackend(host_name=args.host, timeout_sec=args.timeout)
    remote_path = ssh.sync_to_remote(local_dir, args.remote_subdir)
    res = ssh.run_remote(args.cmd, remote_path, timeout_sec=args.timeout)
    if not args.no_sync_back:
        ssh.sync_from_remote(remote_path, local_dir)
    out = {
        "host": args.host,
        "remote_path": remote_path,
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "stdout": res.stdout,
        "stderr": res.stderr,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return res.returncode


def cmd_export_paper_orchestra(args: argparse.Namespace) -> int:
    task_dir = Path(args.task_dir).resolve()
    out_dir = Path(args.out).resolve()
    layout = TaskLayout(task_dir)
    store = StateStore(layout)
    state = store.load_or_create(task_dir.name, profile="paper", resume=True)
    bundle = export_paper_orchestra_bundle(layout, state, out_dir)
    print(json.dumps(bundle, indent=2, ensure_ascii=False))
    return 0


def cmd_env_check(args: argparse.Namespace) -> int:
    info = {
        "python": sys.version,
        "latex_engine": detect_latex_engine("auto"),
        "sandbox_support": detect_sandbox_support(),
        "paper_orchestra": check_paper_orchestra_env(),
        "remote_hosts": load_remote_hosts(),
        "profiles": {
            p: get_profile_config(p).to_dict() for p in ("paper", "fast", "smoke")
        },
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scientist-two", description="ScientistTwo local workflow utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search-papers", help="Search free academic APIs (PubMed, OpenAlex, arXiv, Crossref, S2)")
    p_search.add_argument("query", type=str)
    p_search.add_argument("--max-results", type=int, default=5)
    p_search.add_argument("--cutoff", type=str, default=None, help="Exclude papers published on/after YYYY-MM or YYYY-MM-DD")
    p_search.add_argument("--domain", type=str, default="cs", choices=["cs", "medical"], help="Research domain source priority")
    p_search.set_defaults(func=cmd_search_papers)

    p_refs = sub.add_parser("verify-refs", help="Verify BibTeX references against academic APIs")
    p_refs.add_argument("bib_path", type=str)
    p_refs.add_argument("--tex-path", type=str, default=None)
    p_refs.add_argument("--domain", type=str, default="cs", choices=["cs", "medical"])
    p_refs.set_defaults(func=cmd_verify_refs)

    p_pdf = sub.add_parser("compile-pdf", help="Compile domain-formatted LaTeX manuscript to PDF (ICLR 2025 or Medical IMRaD)")
    p_pdf.add_argument("tex_path", type=str)
    p_pdf.add_argument("--engine", type=str, default="auto")
    p_pdf.add_argument("--domain", type=str, default="cs", choices=["cs", "medical"])
    p_pdf.add_argument("--scaffold", action="store_true")
    p_pdf.set_defaults(func=cmd_compile_pdf)

    p_diff = sub.add_parser("diff-code", help="Compute unified source diff between baseline and candidate code")
    p_diff.add_argument("baseline_dir", type=str)
    p_diff.add_argument("candidate_dir", type=str)
    p_diff.set_defaults(func=cmd_diff_code)

    p_status = sub.add_parser("status", help="Inspect checkpointed pipeline state for a task")
    p_status.add_argument("task_dir", type=str)
    p_status.set_defaults(func=cmd_status)

    p_gshow = sub.add_parser("gate-show", help="Show pending HITL human review gate and its Markdown brief")
    p_gshow.add_argument("task_dir", type=str)
    p_gshow.add_argument("--gate", type=str, default=None)
    p_gshow.set_defaults(func=cmd_gate_show)

    p_gapp = sub.add_parser("gate-approve", help="Record human researcher approval/steering at a HITL gate")
    p_gapp.add_argument("task_dir", type=str)
    p_gapp.add_argument("--gate", type=str, default=None, help="Gate ID (defaults to current pending_gate)")
    p_gapp.add_argument("--action", type=str, default="approve", choices=["approve", "steer", "override", "skip_refine", "force_refine"])
    p_gapp.add_argument("--notes", type=str, default="")
    p_gapp.add_argument("--constraint", action="append", default=[])
    p_gapp.add_argument("--select-seeds", type=str, default=None, help="Comma-separated seed idea_ids to keep/order (Gate 1)")
    p_gapp.add_argument("--inject-idea-json", type=str, default=None, help="Path to JSON file containing a human-authored seed idea (Gate 1)")
    p_gapp.add_argument("--override-candidate", type=str, default=None, help="Switch best candidate to another Good candidate_id (Gate 2)")
    p_gapp.add_argument("--extra-evolution", action="store_true", help="Schedule +1 guided evolution round (Gate 2)")
    p_gapp.add_argument("--override-meta", type=str, default=None, choices=["Accept", "Refine"], help="Override Meta-Review decision (Gate 4)")
    p_gapp.set_defaults(func=cmd_gate_approve)

    p_seal = sub.add_parser("verify-seal", help="Cryptographically verify protected evaluation files against baseline SHA-256")
    p_seal.add_argument("candidate_dir", type=str)
    p_seal.add_argument("--task-dir", type=str, required=True)
    p_seal.set_defaults(func=cmd_verify_seal)

    p_claims = sub.add_parser("verify-claims", help="Deterministically verify manuscript numerical claims against recorded artifacts")
    p_claims.add_argument("tex_path", type=str)
    p_claims.add_argument("claims_json", type=str)
    p_claims.add_argument("--task-dir", type=str, required=True)
    p_claims.set_defaults(func=cmd_verify_claims)

    p_sb = sub.add_parser("run-sandboxed", help="Execute a command inside optional macOS Seatbelt sandbox")
    p_sb.add_argument("--cwd", type=str, required=True)
    p_sb.add_argument("--cmd", type=str, required=True)
    p_sb.add_argument("--mode", type=str, default="auto", choices=["none", "macos_sandbox", "auto"])
    p_sb.add_argument("--timeout", type=int, default=600)
    p_sb.add_argument("--allow-network", action="store_true")
    p_sb.set_defaults(func=cmd_run_sandboxed)

    p_rem = sub.add_parser("run-remote", help="Sync a workspace to a registered SSH compute host, execute a command, and sync outputs back")
    p_rem.add_argument("--host", type=str, required=True, help="Registered host key from config/remote_hosts.json")
    p_rem.add_argument("--local-dir", type=str, required=True)
    p_rem.add_argument("--remote-subdir", type=str, required=True)
    p_rem.add_argument("--cmd", type=str, required=True)
    p_rem.add_argument("--timeout", type=int, default=1800)
    p_rem.add_argument("--no-sync-back", action="store_true")
    p_rem.set_defaults(func=cmd_run_remote)

    p_po = sub.add_parser("export-paper-orchestra", help="Export ScientistTwo checkpoint artifacts to PaperOrchestra raw_materials/")
    p_po.add_argument("task_dir", type=str)
    p_po.add_argument("--out", type=str, required=True)
    p_po.set_defaults(func=cmd_export_paper_orchestra)

    p_env = sub.add_parser("env-check", help="Inspect local environment, LaTeX engine, sandbox, PaperOrchestra, profiles, and remote hosts")
    p_env.set_defaults(func=cmd_env_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
