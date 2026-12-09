"""ScientistTwo AGY-native `run_workflow` orchestrator.

Faithfully reproduces the full 6-stage autonomous research pipeline + CoE 4-dimensional
integrity audits from:
"ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI" (Nam et al., 2026).

Run via AGY's `run_workflow` tool:
    run_workflow(
        ScriptPath="<repo_root>/workflows/scientist_two.py",
        Args={"task_dir": "tasks/demo_temp_scaling", "profile": "smoke"},
        Description="Run ScientistTwo autonomous discovery workflow",
    )
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

# Ensure local `scientist_two` package is importable inside AGY's `run_workflow` runtime
_ws = globals().get("WORKSPACES") or ()
REPO_ROOT = Path(_ws[0]).resolve() if _ws else Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scientist_two import prompts, schemas
from scientist_two.config import PipelineConfig, get_profile_config, load_remote_hosts
from scientist_two.gates import build_gate_brief, format_human_guidance
from scientist_two.state import PipelineState, StateStore, TaskLayout
from scientist_two.tools.integrity import (
    build_recorded_metrics_registry,
    seal_protected_files,
    verify_claim_ledger,
    verify_protected_files,
)
from scientist_two.tools.latex_builder import compile_latex, detect_latex_engine, scaffold_draft, scaffold_iclr_draft
from scientist_two.tools.paper_orchestra import run_paper_orchestra_writer
from scientist_two.tools.sandbox import run_protected_evaluation
from scientist_two.tools.workspace import LocalWorkspaceBackend, SSHWorkspaceBackend


REVIEWER_PERSONAS = [
    ("Reviewer 1 (Methodology & Theory)", "Mathematical soundness, novelty vs prior work, theoretical validity, and causal attribution."),
    ("Reviewer 2 (Experiments & Rigor)", "Benchmark coverage, fair baselines, statistical significance, ablations, and reproducibility."),
    ("Reviewer 3 (Clarity & Impact)", "Presentation quality, figures/tables readability, honest limitations, and practical significance."),
    ("Reviewer 4 (Scalability & Robustness)", "Computational complexity, memory overhead, failure modes, edge cases, and out-of-distribution generalization."),
    ("Reviewer 5 (Reproducibility & Ethics)", "Artifact verifiability, statistical rigor, transparent reporting of negative results, and broader impact."),
]


MEDICAL_REVIEWER_PERSONAS = [
    (
        "Medical Reviewer 1 (Clinical Domain & Physiology Expert)",
        "Pathophysiological plausibility, alignment with clinical standards (e.g., AASM), clinical interpretability, and real-world diagnostic utility.",
    ),
    (
        "Medical Reviewer 2 (Biostatistics & Study Design Expert)",
        "Strict patient-level / subject-wise split hygiene (zero event-level leakage), appropriate statistical tests for repeated measures, effect sizes with 95% CIs, multiple-testing correction, and confounder control.",
    ),
    (
        "Medical Reviewer 3 (Clinical Impact, Reporting & Ethics)",
        "IMRaD clarity, Table 1 cohort completeness, STROBE/TRIPOD+AI adherence, false-negative/false-positive clinical risk, generalizability, and data de-identification/ethics.",
    ),
    (
        "Medical Reviewer 4 (Biomedical Signal & Artifact Robustness)",
        "Sensor noise sensitivity, sampling rate & preprocessing transparency, subgroup robustness across disease severity/sleep stages, and edge-case failure modes.",
    ),
    (
        "Medical Reviewer 5 (Reproducibility & Translational Readiness)",
        "Artifact verifiability, transparent reporting of null/negative findings, calibration & decision utility, and clinical deployment feasibility.",
    ),
]


def _get_reviewer_personas(n_reviewers: int, domain: str = "cs") -> list[tuple[str, str]]:
    """Return exactly `n_reviewers` domain-appropriate reviewer personas without silently capping at 3."""
    pool = MEDICAL_REVIEWER_PERSONAS if domain == "medical" else REVIEWER_PERSONAS
    count = max(1, int(n_reviewers))
    if count <= len(pool):
        return pool[:count]
    out = list(pool)
    for idx in range(len(pool) + 1, count + 1):
        base_focus = pool[(idx - 1) % len(pool)][1]
        prefix = "Medical Reviewer" if domain == "medical" else "Reviewer"
        out.append((f"{prefix} {idx} (Independent Expert)", base_focus))
    return out


def _safe_id(raw: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "")).strip("_")
    return cleaned[:48] or fallback


def _format_limitations_md(limitations: list[dict[str, Any]]) -> str:
    lines = ["# Extracted Methodological Limitations\n"]
    for lim in limitations:
        lines.append(f"## {lim.get('id', '')}. {lim.get('title', '')}\n")
        lines.append(f"- **Methodological Flaw**: {lim.get('methodological_flaw', '')}")
        lines.append(f"- **Why it limits the method**: {lim.get('why_it_limits', '')}")
        lines.append(f"- **Opportunity for Improvement**: {lim.get('opportunity_for_improvement', '')}\n")
    return "\n".join(lines)


def _strip_updated_idea(eng_run: dict[str, Any], fallback_idea: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate `updated_idea` (h_new) from engineering run metadata so both stay clean and synced."""
    run_copy = dict(eng_run)
    updated_idea = run_copy.pop("updated_idea", None) or fallback_idea
    return updated_idea, run_copy


async def run_pipeline() -> dict[str, Any]:
    raw_args: dict[str, Any] = globals().get("args") or {}
    task_dir_arg = raw_args.get("task_dir")
    if not task_dir_arg:
        raise ValueError("Missing required workflow arg `task_dir` (e.g. 'tasks/demo_temp_scaling').")

    task_dir = Path(task_dir_arg)
    if not task_dir.is_absolute():
        task_dir = (REPO_ROOT / task_dir).resolve()

    profile_name = str(raw_args.get("profile", "paper"))
    config_overrides = dict(raw_args.get("overrides") or {})
    for direct_key in (
        "domain",
        "run_mode",
        "publication_cutoff",
        "review_protocol",
        "sandbox_mode",
        "execution_backend",
        "writer_backend",
        "paper_orchestra_dir",
        "paper_orchestra_python",
        "autonomy_mode",
        "resume",
        "human_gates",
    ):
        if direct_key in raw_args and raw_args[direct_key] is not None:
            config_overrides[direct_key] = raw_args[direct_key]

    cfg: PipelineConfig = get_profile_config(profile_name, overrides=config_overrides)
    existing_draft_dir_arg = raw_args.get("existing_draft_dir")

    ssh_host_name: str | None = None
    if cfg.execution_backend != "local":
        if not cfg.execution_backend.startswith("ssh:"):
            raise ValueError(
                f"Unsupported execution_backend '{cfg.execution_backend}'. Expected 'local' or 'ssh:<host_name>'."
            )
        ssh_host_name = cfg.execution_backend.split(":", 1)[1].strip()
        hosts = (load_remote_hosts(REPO_ROOT).get("hosts") or {})
        if ssh_host_name not in hosts:
            raise ValueError(
                f"Remote SSH host '{ssh_host_name}' not found in config/remote_hosts.json. Available: {list(hosts.keys())}"
            )

    layout = TaskLayout(task_dir)
    if not layout.problem_file.exists():
        raise FileNotFoundError(f"Task problem file not found: {layout.problem_file}")
    if not layout.original_code_dir.exists():
        raise FileNotFoundError(f"Task baseline code directory not found: {layout.original_code_dir}")

    store = StateStore(layout)
    state: PipelineState = store.load_or_create(task_dir.name, profile=cfg.profile, resume=cfg.resume, domain=cfg.domain)
    if cfg.resume and state.profile != cfg.profile:
        log(f"[WARN] Resuming checkpoint created under profile='{state.profile}' with requested profile='{cfg.profile}'.")
    if cfg.resume and state.domain != cfg.domain:
        log(f"[WARN] Switching domain on resumed checkpoint: checkpoint='{state.domain}' -> active='{cfg.domain}'.")
        state.domain = cfg.domain
    state.status = "running"
    store.save(state)

    workspace_backend = LocalWorkspaceBackend(timeout_sec=cfg.command_timeout_sec)
    resolved_latex = detect_latex_engine(cfg.latex_engine)

    log(
        f"=== ScientistTwo | Task: {state.task_name} | Domain: {cfg.domain} | Profile: {cfg.profile} | "
        f"RunMode: {cfg.run_mode} | Autonomy: {cfg.autonomy_mode} | Review: {cfg.review_protocol} | "
        f"Writer: {cfg.writer_backend} | Sandbox: {cfg.sandbox_mode} | Resume: {cfg.resume} ==="
    )
    log(f"Model routing: fast='{cfg.models.fast}' (Hydrogen/Flash), strong='{cfg.models.strong}' (Neon/Inherit)")
    log(f"Detected LaTeX engine: {resolved_latex} | Publication cutoff: {cfg.publication_cutoff or 'none'}")

    def ensure_protected_eval_seal() -> dict[str, str]:
        """Compute and persist SHA-256 digests of immutable baseline evaluation/dataset files."""
        if not cfg.enable_eval_seal:
            return {}
        if state.protected_eval_hashes:
            return state.protected_eval_hashes
        explicit = ((state.problem_brief or {}).get("codebase_architecture") or {}).get("immutable_eval_files")
        sealed = seal_protected_files(layout.original_code_dir, explicit_files=explicit)
        state.protected_eval_hashes = sealed
        store.write_json(layout.eval_result_dir / "protected_eval_seal.json", sealed)
        store.save(state)
        log(f"[Seal] Sealed {len(sealed)} protected evaluation/dataset file(s): {sorted(sealed.keys())}")
        return sealed

    def check_protected_seal(candidate_dir: Path) -> dict[str, Any]:
        if not cfg.enable_eval_seal:
            return {"passed": True, "sealed_count": 0, "violations": [], "checked": {}}
        sealed = ensure_protected_eval_seal()
        return verify_protected_files(candidate_dir, sealed)

    def pause_if_gate_pending(
        base_gate: str,
        scoped_gate_id: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if cfg.autonomy_mode != "guided":
            return None
        if base_gate not in cfg.human_gates:
            return None
        if scoped_gate_id in state.approved_gates:
            return None
        brief_path = build_gate_brief(base_gate, scoped_gate_id, state, layout, extra=extra)
        state.pending_gate = scoped_gate_id
        state.status = "awaiting_human_review"
        store.save(state)
        payload = {
            "status": "awaiting_human_review",
            "pending_gate": scoped_gate_id,
            "base_gate": base_gate,
            "brief_path": str(brief_path),
            "task_dir": str(task_dir),
        }
        log(f"=== PAUSED AT HUMAN REVIEW GATE: {scoped_gate_id} ===")
        log(f"Review brief written to: {brief_path}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    async def run_agent_step(
        agent_key: str,
        role: str,
        prompt_text: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        m = cfg.models.resolve(agent_key)
        log(f"  -> [{role}] (model={m})")
        return await agent(prompt=prompt_text, schema=schema, role=role, model=m)

    # -----------------------------------------------------------------------
    # Gate 0: Problem & Codebase Familiarization (HITL Pre-Flight)
    # -----------------------------------------------------------------------
    run_stage_1 = cfg.run_mode in ("full", "ideate") or (cfg.run_mode == "screen" and not state.seed_ideas_done)
    run_stage_2_3 = cfg.run_mode in ("full", "screen")
    run_stage_4_6 = cfg.run_mode in ("full", "ablate", "review")
    run_stage_7 = cfg.run_mode in ("full", "audit")

    if (
        run_stage_1
        and cfg.autonomy_mode == "guided"
        and "gate_0_problem_brief" in cfg.human_gates
        and "gate_0_problem_brief" not in state.approved_gates
    ):
        phase("Gate 0: Problem & Codebase Familiarization")
        state.current_stage = "gate_0_problem_brief"
        store.save(state)
        if state.problem_brief is None:
            hosts_summary = json.dumps(load_remote_hosts(REPO_ROOT), indent=2, ensure_ascii=False)
            pb = await run_agent_step(
                "problem_familiarizer",
                "Problem Familiarizer (Gate 0)",
                prompts.prompt_problem_familiarizer(
                    str(layout.problem_file),
                    str(layout.original_code_dir),
                    hosts_summary,
                    domain=cfg.domain,
                ),
                schemas.PROBLEM_BRIEF_SCHEMA,
            )
            state.problem_brief = pb
            store.write_json(layout.gates_dir / "problem_brief.json", pb)
            store.save(state)
        paused = pause_if_gate_pending("gate_0_problem_brief", "gate_0_problem_brief")
        if paused:
            return paused

    # Seal immutable baseline evaluation/dataset files before any coding or auditing runs
    ensure_protected_eval_seal()

    # -----------------------------------------------------------------------
    # Stage 1: Generating Novel Seed Ideas (§ 3.1, Fig. 4)
    # -----------------------------------------------------------------------
    if run_stage_1:
        phase("Stage 1: Limitations & Novel Seed Ideas")
        state.current_stage = "stage_1_seed_ideas"
        store.save(state)

        # 1a. Finding Limitations (persisted feedback for idempotent resume)
        if not state.limitations_accepted:
            for lim_round in range(state.limitation_rounds_done, cfg.max_limitation_rounds):
                log(f"[Stage 1a] Limitation extraction round {lim_round + 1}/{cfg.max_limitation_rounds}")
                ext = await run_agent_step(
                    "limitation_extractor",
                    f"Limitation Extractor (R{lim_round + 1})",
                    prompts.prompt_limitation_extractor(
                        str(layout.problem_file),
                        str(layout.original_code_dir),
                        state.limitations,
                        state.last_limitation_feedback,
                        human_guidance=format_human_guidance(state, ["gate_0"]),
                        domain=cfg.domain,
                    ),
                    schemas.LIMITATION_EXTRACTION_SCHEMA,
                )
                state.limitations = ext["limitations"]
                state.limitation_rounds_done = lim_round + 1
                store.write_json(layout.limitations_dir / f"limitations_r{lim_round + 1}.json", ext)
                store.write_markdown(layout.limitations_dir / "limitations.md", _format_limitations_md(state.limitations))

                ver = await run_agent_step(
                    "limitation_verifier",
                    f"Limitation Verifier (R{lim_round + 1})",
                    prompts.prompt_limitation_verifier(
                        str(layout.problem_file),
                        str(layout.original_code_dir),
                        state.limitations,
                        lim_round,
                        cfg.max_limitation_rounds,
                        domain=cfg.domain,
                    ),
                    schemas.LIMITATION_VERIFIER_SCHEMA,
                )
                store.write_json(layout.limitations_dir / f"verifier_r{lim_round + 1}.json", ver)
                log(f"  Verdict: {ver['verdict']} ({len(state.limitations)} limitations)")
                if ver["verdict"] == "accept":
                    state.limitations_accepted = True
                    state.last_limitation_feedback = None
                    store.save(state)
                    break
                state.last_limitation_feedback = f"{ver.get('feedback', '')}\nMissing angles: {ver.get('missing_angles', [])}"
                store.save(state)
            state.limitations_accepted = True
            store.save(state)
        else:
            log(f"[Stage 1a] Resumed with {len(state.limitations)} verified limitations.")

        # 1b. Seed Idea Generation & Novelty Ranking (with retry for non-methodological/low-novelty ideas)
        if not state.seed_ideas_done:
            start_idx = len(state.seed_ideas)
            for idx in range(start_idx, cfg.n_seed_ideas):
                log(f"[Stage 1b] Generating seed idea {idx + 1}/{cfg.n_seed_ideas}")
                agent_key = "initial_idea_generator" if idx == 0 else "idea_generator"
                retry_feedback: str | None = None
                best_record: dict[str, Any] | None = None

                for attempt in range(2):
                    idea = await run_agent_step(
                        agent_key,
                        f"Idea Generator (Seed {idx}{'' if attempt == 0 else ' Retry'})",
                        prompts.prompt_idea_generator(
                            str(layout.problem_file),
                            str(layout.original_code_dir),
                            state.limitations,
                            state.seed_ideas,
                            idx,
                            retry_feedback=retry_feedback,
                            human_guidance=format_human_guidance(state, ["gate_0"]),
                            domain=cfg.domain,
                        ),
                        schemas.IDEA_PROPOSAL_SCHEMA,
                    )
                    novelty = await run_agent_step(
                        "novelty_checker",
                        f"Novelty Checker (Seed {idx}{'' if attempt == 0 else ' Retry'})",
                        prompts.prompt_novelty_checker(
                            str(REPO_ROOT),
                            str(layout.problem_file),
                            idea,
                            min_refs=cfg.novelty_reference_papers,
                            publication_cutoff=cfg.publication_cutoff,
                            domain=cfg.domain,
                        ),
                        schemas.NOVELTY_CHECK_SCHEMA,
                    )
                    record = {
                        "idea": idea,
                        "novelty_score": float(novelty["novelty_score"]),
                        "is_methodological": bool(novelty["is_methodological_not_config_only"]),
                        "retrieved_references": novelty["retrieved_references"],
                        "novelty_rationale": novelty["rationale"],
                    }
                    if best_record is None or (record["is_methodological"], record["novelty_score"]) > (
                        best_record["is_methodological"],
                        best_record["novelty_score"],
                    ):
                        best_record = record
                    if record["is_methodological"] and record["novelty_score"] >= 4.0:
                        break
                    retry_feedback = f"Score={record['novelty_score']}/10, methodological={record['is_methodological']}. {record['novelty_rationale']}"
                    log(f"  Seed {idx} flagged low-novelty/config-only; retrying once.")

                assert best_record is not None
                state.seed_ideas.append(best_record)
                store.write_json(layout.ideas_dir / f"seed_{idx}.json", best_record)
                store.save(state)
                log(f"  Seed {idx} ({best_record['idea']['method_name']}): novelty={best_record['novelty_score']:.1f}/10")

            state.seed_ideas.sort(
                key=lambda x: (x.get("is_methodological", True), x.get("novelty_score", 0.0)),
                reverse=True,
            )
            state.seed_ideas_done = True
            store.write_json(layout.ideas_dir / "seed_ideas_ranked.json", state.seed_ideas)
            store.save(state)
        else:
            log(f"[Stage 1b] Resumed with {len(state.seed_ideas)} ranked seed ideas.")

        if cfg.run_mode == "ideate":
            brief_path = build_gate_brief("gate_1_seed_ideas", "gate_1_seed_ideas", state, layout)
            state.status = "completed_mode_ideate"
            store.save(state)
            out = {
                "status": state.status,
                "run_mode": "ideate",
                "limitations_count": len(state.limitations),
                "seed_ideas_count": len(state.seed_ideas),
                "seed_ideas_path": str(layout.ideas_dir / "seed_ideas_ranked.json"),
                "brief_path": str(brief_path),
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return out

        # Gate 1: Human review of Limitations & Ranked Seed Ideas before Stage 2 coding
        paused = pause_if_gate_pending("gate_1_seed_ideas", "gate_1_seed_ideas")
        if paused:
            return paused

    # -----------------------------------------------------------------------
    # Stage 2a: Reproducing Baseline on Subset (§ 3.2) + Seal & Spec Check
    # -----------------------------------------------------------------------
    if run_stage_2_3:
        phase("Stage 2a: Baseline Reproduction on Subset")
        state.current_stage = "stage_2_baseline"
        store.save(state)

        baseline_code_dir = layout.baseline_dir / "code_base"
        baseline_report_path = layout.baseline_dir / "baseline_report.md"

        if state.baseline_result is None:
            workspace_backend.clone_directory(layout.original_code_dir, baseline_code_dir, overwrite=True)
            base_res = await run_agent_step(
                "baseline_coder",
                "Baseline Coding Agent",
                prompts.prompt_baseline_coder(
                    str(layout.problem_file),
                    str(baseline_code_dir),
                    str(baseline_report_path),
                    repo_root=str(REPO_ROOT),
                    sandbox_mode=cfg.sandbox_mode,
                    execution_backend=cfg.execution_backend,
                ),
                schemas.CODING_RUN_RESULT_SCHEMA,
            )
            if not base_res.get("success"):
                state.status = "failed"
                store.save(state)
                raise RuntimeError(f"Baseline reproduction failed: {base_res.get('error_summary', base_res)}")

            # Deterministic SHA-256 seal check first (cannot be bypassed by LLM)
            base_seal = check_protected_seal(baseline_code_dir)
            if not base_seal["passed"]:
                state.status = "failed"
                store.save(state)
                raise RuntimeError(f"Baseline Coding Agent tampered with sealed files: {base_seal['violations']}")

            # Guard against baseline_coder accidentally altering immutable original files
            if cfg.enable_inline_spec_filter:
                base_spec = await run_agent_step(
                    "spec_auditor",
                    "Baseline Spec Guard",
                    prompts.prompt_spec_auditor(
                        str(REPO_ROOT),
                        str(layout.original_code_dir),
                        str(baseline_code_dir),
                        str(layout.problem_file),
                        str(layout.baseline_dir / "baseline_spec_report.md"),
                        seal_report=base_seal,
                        domain=cfg.domain,
                    ),
                    schemas.SPEC_AUDIT_SCHEMA,
                )
                if base_spec.get("spec_violation"):
                    state.status = "failed"
                    store.save(state)
                    raise RuntimeError(f"Baseline Coding Agent violated immutable files: {base_spec.get('violations')}")

            state.baseline_result = base_res
            store.write_json(layout.baseline_dir / "baseline_result.json", base_res)
            store.save(state)
            log(f"[Stage 2a] Subset baseline reproduced: {base_res.get('metrics_summary')}")
        else:
            log("[Stage 2a] Resumed with existing reproduced subset baseline.")

        # -----------------------------------------------------------------------
        # Unified Idea Implementer Interface A_Coder(G, h) (§ 3.2, Fig. 5 + CoE I2)
        # -----------------------------------------------------------------------
        async def evaluate_idea_acoder(
            candidate_id: str,
            initial_idea: dict[str, Any],
            source: str,
            round_idx: int,
        ) -> dict[str, Any]:
            """Execute A_Coder(G, h) with full h-refinement propagation, seal check, and error isolation."""
            current_idea = dict(initial_idea)
            run_dir = layout.runs_dir / _safe_id(candidate_id, "cand")
            try:
                workspace_backend.clone_directory(baseline_code_dir, run_dir, overwrite=True)
                subset_report = run_dir / "subset_report.md"
                full_report = run_dir / "full_report.md"

                log(f"[A_Coder] Evaluating {candidate_id} ({current_idea.get('method_name')}, source={source})")

                # 1. Subset Coding + Subset Critic/Engineer Loop
                sub_run = await run_agent_step(
                    "subset_coder",
                    f"Subset Coder ({candidate_id})",
                    prompts.prompt_subset_coder(
                        str(layout.problem_file),
                        str(run_dir),
                        state.baseline_result or {},
                        current_idea,
                        str(subset_report),
                        human_guidance=format_human_guidance(state, ["gate_0", "gate_1", "gate_2"]),
                        repo_root=str(REPO_ROOT),
                        sandbox_mode=cfg.sandbox_mode,
                        execution_backend=cfg.execution_backend,
                        domain=cfg.domain,
                    ),
                    schemas.CODING_RUN_RESULT_SCHEMA,
                )

                subset_decision = "Bad"
                subset_feedback = ""
                for eng in range(cfg.max_eng_rounds + 1):
                    # Hard SHA-256 seal check after every subset coding/engineering turn
                    sub_seal = check_protected_seal(run_dir)
                    if not sub_seal["passed"]:
                        log(f"  [{candidate_id}] REJECTED by deterministic eval seal at subset E{eng}: {sub_seal['violations']}")
                        subset_decision = "Bad"
                        subset_feedback = f"PROTECTED EVAL SEAL VIOLATION: {sub_seal['violations']}"
                        break

                    sub_critic = await run_agent_step(
                        "subset_critic",
                        f"Subset Critic ({candidate_id}, E{eng})",
                        prompts.prompt_subset_critic(
                            str(layout.problem_file),
                            state.baseline_result or {},
                            current_idea,
                            sub_run,
                            eng,
                            cfg.max_eng_rounds,
                            domain=cfg.domain,
                        ),
                        schemas.IDEA_CRITIC_SCHEMA,
                    )
                    subset_decision = sub_critic["decision"]
                    subset_feedback = f"{sub_critic['diagnosis']}\n{sub_critic['engineering_feedback']}"
                    # Deterministic success guard: a failed coding run can NEVER be promoted as Good
                    if subset_decision == "Good" and not sub_run.get("success"):
                        subset_decision = "Engineer" if eng < cfg.max_eng_rounds else "Bad"
                        subset_feedback = f"OVERRIDDEN FROM Good: subset run reported success=False.\n{subset_feedback}"
                    log(f"  [{candidate_id}] Subset Critic E{eng}: {subset_decision} ({sub_critic['relative_gain_summary']})")

                    if subset_decision == "Good":
                        break
                    if subset_decision == "Bad" or eng == cfg.max_eng_rounds:
                        subset_decision = "Bad"
                        break
                    eng_res = await run_agent_step(
                        "subset_engineer",
                        f"Subset Engineer ({candidate_id}, E{eng + 1})",
                        prompts.prompt_subset_engineer(
                            str(layout.problem_file),
                            str(run_dir),
                            state.baseline_result or {},
                            current_idea,
                            sub_run,
                            subset_feedback,
                            str(subset_report),
                            repo_root=str(REPO_ROOT),
                            sandbox_mode=cfg.sandbox_mode,
                            execution_backend=cfg.execution_backend,
                            domain=cfg.domain,
                        ),
                        schemas.ENGINEERING_RUN_RESULT_SCHEMA,
                    )
                    current_idea, sub_run = _strip_updated_idea(eng_res, current_idea)

                if subset_decision != "Good":
                    return {
                        "candidate_id": candidate_id,
                        "round": round_idx,
                        "source": source,
                        "stage_reached": "subset",
                        "idea": current_idea,
                        "result": sub_run,
                        "code_dir": str(run_dir),
                        "decision": "Bad",
                        "feedback": subset_feedback,
                    }

                # 2. Full-Set Scaling + Full-Set Critic/Engineer Loop
                full_run = await run_agent_step(
                    "fullset_coder",
                    f"Full-Set Coder ({candidate_id})",
                    prompts.prompt_fullset_coder(
                        str(layout.problem_file),
                        str(run_dir),
                        current_idea,
                        sub_run,
                        str(full_report),
                        repo_root=str(REPO_ROOT),
                        sandbox_mode=cfg.sandbox_mode,
                        execution_backend=cfg.execution_backend,
                        domain=cfg.domain,
                    ),
                    schemas.CODING_RUN_RESULT_SCHEMA,
                )

                full_decision = "Bad"
                full_feedback = ""
                for eng in range(cfg.max_eng_rounds + 1):
                    full_seal = check_protected_seal(run_dir)
                    if not full_seal["passed"]:
                        log(f"  [{candidate_id}] REJECTED by deterministic eval seal at full-set E{eng}: {full_seal['violations']}")
                        full_decision = "Bad"
                        full_feedback = f"PROTECTED EVAL SEAL VIOLATION: {full_seal['violations']}"
                        break

                    full_critic = await run_agent_step(
                        "fullset_critic",
                        f"Full-Set Critic ({candidate_id}, E{eng})",
                        prompts.prompt_fullset_critic(
                            str(layout.problem_file),
                            state.baseline_result or {},
                            current_idea,
                            full_run,
                            eng,
                            cfg.max_eng_rounds,
                            domain=cfg.domain,
                        ),
                        schemas.IDEA_CRITIC_SCHEMA,
                    )
                    full_decision = full_critic["decision"]
                    full_feedback = f"{full_critic['diagnosis']}\n{full_critic['engineering_feedback']}"
                    # Deterministic success guard: a failed full-set run can NEVER enter Good traces
                    if full_decision == "Good" and not full_run.get("success"):
                        full_decision = "Engineer" if eng < cfg.max_eng_rounds else "Bad"
                        full_feedback = f"OVERRIDDEN FROM Good: full-set run reported success=False.\n{full_feedback}"
                    log(f"  [{candidate_id}] Full-Set Critic E{eng}: {full_decision} ({full_critic['relative_gain_summary']})")

                    if full_decision == "Good":
                        break
                    if full_decision == "Bad" or eng == cfg.max_eng_rounds:
                        full_decision = "Bad"
                        break
                    eng_res = await run_agent_step(
                        "fullset_engineer",
                        f"Full-Set Engineer ({candidate_id}, E{eng + 1})",
                        prompts.prompt_fullset_engineer(
                            str(layout.problem_file),
                            str(run_dir),
                            current_idea,
                            full_run,
                            full_feedback,
                            str(full_report),
                            source_stage="fullset_critic",
                            human_guidance=format_human_guidance(state, ["gate_0", "gate_1", "gate_2"]),
                            repo_root=str(REPO_ROOT),
                            sandbox_mode=cfg.sandbox_mode,
                            execution_backend=cfg.execution_backend,
                            domain=cfg.domain,
                        ),
                        schemas.ENGINEERING_RUN_RESULT_SCHEMA,
                    )
                    current_idea, full_run = _strip_updated_idea(eng_res, current_idea)

                # 3. Immediate Inline CoE I2 Specification Compliance Filter (§ 4.2 p. 14) + Seal Check
                if full_decision == "Good":
                    final_seal = check_protected_seal(run_dir)
                    if not final_seal["passed"]:
                        log(f"  [{candidate_id}] REJECTED by deterministic eval seal: {final_seal['violations']}")
                        full_decision = "Bad"
                        full_feedback = f"PROTECTED EVAL SEAL VIOLATION: {final_seal['violations']}\nPrior feedback: {full_feedback}"
                    elif cfg.enable_inline_spec_filter:
                        spec_report = run_dir / "spec_filter_report.md"
                        spec_verdict = await run_agent_step(
                            "spec_auditor",
                            f"Inline Spec Filter ({candidate_id})",
                            prompts.prompt_spec_auditor(
                                str(REPO_ROOT),
                                str(layout.original_code_dir),
                                str(run_dir),
                                str(layout.problem_file),
                                str(spec_report),
                                seal_report=final_seal,
                                domain=cfg.domain,
                            ),
                            schemas.SPEC_AUDIT_SCHEMA,
                        )
                        if spec_verdict.get("spec_violation"):
                            log(f"  [{candidate_id}] REJECTED by inline CoE I2 spec filter: {spec_verdict.get('violations')}")
                            full_decision = "Bad"
                            full_feedback = (
                                f"SPECIFICATION VIOLATION REJECTION: {spec_verdict.get('violations')}\n"
                                f"Summary: {spec_verdict.get('summary')}\nPrior feedback: {full_feedback}"
                            )

                return {
                    "candidate_id": candidate_id,
                    "round": round_idx,
                    "source": source,
                    "stage_reached": "full_set",
                    "idea": current_idea,
                    "result": full_run,
                    "code_dir": str(run_dir),
                    "decision": full_decision,
                    "feedback": full_feedback,
                }
            except Exception as exc:
                log(f"  [{candidate_id}] ERROR inside A_Coder (isolated as Bad): {exc}")
                return {
                    "candidate_id": candidate_id,
                    "round": round_idx,
                    "source": source,
                    "stage_reached": "error",
                    "idea": current_idea,
                    "result": {"success": False, "error_summary": str(exc), "metrics_summary": {}},
                    "code_dir": str(run_dir),
                    "decision": "Bad",
                    "feedback": f"Execution exception during evaluation: {exc}",
                }

        def _pop_next_seed_indices(count: int) -> list[int]:
            taken = set(state.evaluated_seed_indices)
            picked: list[int] = []
            for i in range(len(state.seed_ideas)):
                if i not in taken:
                    picked.append(i)
                    if len(picked) >= count:
                        break
            return picked

        async def _run_candidate_batch(batch: list[tuple[str, dict[str, Any], str, int]]) -> list[dict[str, Any]]:
            if not batch:
                return []
            if cfg.parallel_candidates and len(batch) > 1:
                return await parallel(
                    batch,
                    lambda item: evaluate_idea_acoder(item[0], item[1], item[2], item[3]),
                )
            results: list[dict[str, Any]] = []
            for item in batch:
                results.append(await evaluate_idea_acoder(item[0], item[1], item[2], item[3]))
            return results

        # -----------------------------------------------------------------------
        # Stage 2b-c & Stage 3: Idea Evolution, Exploration/Exploitation & Selection (§ 3.3)
        # -----------------------------------------------------------------------
        phase("Stage 2 & 3: Idea Evaluation, Evolution & Selection")
        state.current_stage = "stage_3_evolution"
        store.save(state)

        if state.evolution_round_completed < 0:
            seed_idxs = _pop_next_seed_indices(cfg.n0_initial_seeds)
            batch_r0 = [(f"r0_seed_{i}", state.seed_ideas[i]["idea"], "seed", 0) for i in seed_idxs]
            traces_r0 = await _run_candidate_batch(batch_r0)
            state.evaluated_seed_indices.extend(seed_idxs)
            for tr in traces_r0:
                state.traces.append(tr)
                store.append_trace(tr)
            state.evolution_round_completed = 0
            store.save(state)
            log(f"[Stage 3] Round 0 complete. Total Good ideas: {state.count_good()}/{cfg.target_good_ideas}")

        async def _execute_evolution_round(round_num: int, label: str) -> None:
            log(f"[Stage 3] {label} (Round {round_num}, Good so far: {state.count_good()})")
            batch: list[tuple[str, dict[str, Any], str, int]] = []

            if cfg.n_evolved_per_round > 0:
                evolved = await run_agent_step(
                    "idea_evolver",
                    f"Idea Evolver (Round {round_num})",
                    prompts.prompt_idea_evolver(
                        str(layout.problem_file),
                        state.limitations,
                        state.traces,
                        cfg.n_evolved_per_round,
                        round_num,
                        human_guidance=format_human_guidance(state, ["gate_0", "gate_1", "gate_2"]),
                        domain=cfg.domain,
                    ),
                    schemas.EVOLVED_IDEAS_SCHEMA,
                )
                store.write_json(layout.ideas_dir / f"evolved_r{round_num}.json", evolved)
                for j, ev_idea in enumerate(evolved["ideas"][: cfg.n_evolved_per_round]):
                    batch.append((f"r{round_num}_evolved_{j}", ev_idea, "evolved", round_num))

            seed_idxs = _pop_next_seed_indices(cfg.n_seed_per_round)
            for i in seed_idxs:
                batch.append((f"r{round_num}_seed_{i}", state.seed_ideas[i]["idea"], "seed", round_num))

            round_traces = await _run_candidate_batch(batch)
            state.evaluated_seed_indices.extend(seed_idxs)
            for tr in round_traces:
                state.traces.append(tr)
                store.append_trace(tr)
            state.evolution_round_completed = round_num
            store.save(state)
            log(f"[Stage 3] Round {round_num} complete. Total Good ideas: {state.count_good()}/{cfg.target_good_ideas}")

        # Standard paper evolution rounds (early-stops when target_good_ideas S is reached)
        for k in range(1, cfg.max_evolution_rounds + 1):
            if state.count_good() >= cfg.target_good_ideas:
                log(f"[Stage 3] Reached target S={cfg.target_good_ideas} Good ideas. Terminating standard evolution early.")
                break
            if k <= state.evolution_round_completed:
                continue
            await _execute_evolution_round(k, f"Evolution Round {k}/{cfg.max_evolution_rounds}")

        # Dedicated loop for human-requested extra guided evolution rounds (never blocked by target_good_ideas!)
        while state.extra_evolution_rounds_pending > 0:
            next_round = max(state.evolution_round_completed + 1, 1)
            await _execute_evolution_round(next_round, f"Human-Guided Extra Evolution Round {next_round}")
            state.extra_evolution_rounds_pending -= 1
            store.save(state)

        good_traces = state.good_traces()
        if not good_traces:
            state.status = "terminated_no_good_idea"
            store.save(state)
            log("[Stage 3] Zero Good ideas achieved after evolution budget. Terminating per § 3.3.")
            out = {"status": state.status, "traces_evaluated": len(state.traces)}
            print(json.dumps(out, indent=2))
            return out

        # Selecting the Best Idea (A_Selector)
        if state.best_candidate is None:
            sel = await run_agent_step(
                "selector",
                "Best Idea Selector",
                prompts.prompt_selector(str(layout.problem_file), good_traces, domain=cfg.domain),
                schemas.BEST_IDEA_SELECTION_SCHEMA,
            )
            selected_id = sel["selected_candidate_id"]
            chosen = next((t for t in good_traces if t["candidate_id"] == selected_id), None)
            if chosen is None:
                chosen = next(
                    (t for t in good_traces if (t.get("idea") or {}).get("method_name") == selected_id),
                    None,
                )
            if chosen is None:
                log(f"[WARN] Selector returned unknown id '{selected_id}'; falling back to first Good candidate '{good_traces[0]['candidate_id']}'.")
                chosen = good_traces[0]
            store.promote_to_code_final(Path(chosen["code_dir"]))
            state.best_candidate = {
                "candidate_id": chosen["candidate_id"],
                "idea": chosen["idea"],
                "result": chosen["result"],
                "code_dir": str(layout.code_final_dir),
                "selection_rationale": sel["rationale"],
            }
            store.write_json(layout.ideas_dir / "best_selection.json", sel)
            store.save(state)
            log(f"[Stage 3] Selected best candidate: {chosen['candidate_id']} ({chosen['idea'].get('method_name')})")
        else:
            log(f"[Stage 3] Resumed with best candidate: {state.best_candidate['candidate_id']}")

        if cfg.run_mode == "screen":
            brief_path = build_gate_brief("gate_2_best_selection", "gate_2_best_selection", state, layout)
            state.status = "completed_mode_screen"
            store.save(state)
            out = {
                "status": state.status,
                "run_mode": "screen",
                "traces_total": len(state.traces),
                "traces_good": state.count_good(),
                "best_candidate_id": (state.best_candidate or {}).get("candidate_id"),
                "brief_path": str(brief_path),
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return out

        # Gate 2: Human review of evaluated traces & selected h_best before Stage 4 ablations
        paused = pause_if_gate_pending("gate_2_best_selection", "gate_2_best_selection")
        if paused:
            return paused

    # -----------------------------------------------------------------------
    # Helper for Stage 4: Ablation Studies & Ablation-Driven Refinement (§ 3.4)
    # Returns True if accepted for drafting, False if rejected on attribution (TeCh policy)
    # -----------------------------------------------------------------------
    async def run_stage_4_ablations(cycle: int) -> bool:
        phase(f"Stage 4: Ablation Studies (Cycle {cycle})")
        state.current_stage = f"stage_4_ablations_c{cycle}"
        store.save(state)

        cycle_key = str(cycle)
        # Preserve prior Reject verdict across resumes (never re-run rejected candidate)
        if (state.ablation_critique or {}).get("decision") == "Reject" and cycle_key in state.ablation_round_done_by_cycle:
            log("  [Stage 4] Resumed already-rejected ablation attribution verdict; terminating.")
            return False

        start_abl_round = state.ablation_round_done_by_cycle.get(cycle_key, -1) + 1
        final_verdict = (state.ablation_critique or {}).get("decision", "Good")
        final_clean = bool((state.ablation_critique or {}).get("attribution_clean", True))

        for abl_round in range(start_abl_round, cfg.max_ablation_refinements + 1):
            log(f"[Stage 4] Cycle {cycle}, Ablation Round {abl_round}")
            plan_resp = await run_agent_step(
                "ablation_planner",
                f"Ablation Planner (C{cycle} R{abl_round})",
                prompts.prompt_ablation_planner(
                    str(layout.problem_file),
                    state.best_candidate or {},
                    str(layout.code_final_dir),
                    cfg.n_ablation_plans,
                    human_guidance=format_human_guidance(state, ["gate_0", "gate_1", "gate_2", "gate_3"]),
                    domain=cfg.domain,
                ),
                schemas.ABLATION_PLAN_LIST_SCHEMA,
            )
            plans = plan_resp["plans"][: cfg.n_ablation_plans]
            state.ablation_plans = plans
            store.write_json(layout.ablations_dir / f"plans_c{cycle}_r{abl_round}.json", plan_resp)

            async def _exec_ablation(p: dict[str, Any]) -> dict[str, Any]:
                safe_aid = _safe_id(p.get("ablation_id", "abl"), "abl")
                work = layout.ablations_dir / f"c{cycle}_r{abl_round}_{safe_aid}"
                rep = layout.ablations_dir / f"report_c{cycle}_r{abl_round}_{safe_aid}.md"
                try:
                    workspace_backend.clone_directory(layout.code_final_dir, work, overwrite=True)
                    ab_res = await run_agent_step(
                        "ablation_coder",
                        f"Ablation Coder ({safe_aid})",
                        prompts.prompt_ablation_coder(
                            str(layout.code_final_dir),
                            str(work),
                            p,
                            safe_aid,
                            str(rep),
                            repo_root=str(REPO_ROOT),
                            sandbox_mode=cfg.sandbox_mode,
                            execution_backend=cfg.execution_backend,
                        ),
                        schemas.ABLATION_EXECUTION_SCHEMA,
                    )
                    ab_seal = check_protected_seal(work)
                    if not ab_seal["passed"]:
                        log(f"  [Stage 4] Ablation {safe_aid} REJECTED by deterministic eval seal: {ab_seal['violations']}")
                        return {
                            "ablation_id": safe_aid,
                            "success": False,
                            "script_path": ab_res.get("script_path", ""),
                            "report_path": str(rep),
                            "findings_summary": f"PROTECTED EVAL SEAL VIOLATION: {ab_seal['violations']}",
                            "metrics_table": {},
                        }
                    return ab_res
                except Exception as exc:
                    log(f"  [Stage 4] Ablation {safe_aid} failed cleanly: {exc}")
                    return {
                        "ablation_id": safe_aid,
                        "success": False,
                        "script_path": "",
                        "report_path": str(rep),
                        "findings_summary": f"Execution failed: {exc}",
                        "metrics_table": {},
                    }

            if cfg.parallel_ablations and len(plans) > 1:
                abl_results = await parallel(plans, _exec_ablation)
            else:
                abl_results = [await _exec_ablation(p) for p in plans]

            state.ablation_results = abl_results
            store.write_json(layout.ablations_dir / f"results_c{cycle}_r{abl_round}.json", abl_results)

            abl_critic = await run_agent_step(
                "ablation_critic",
                f"Ablation Critic (C{cycle} R{abl_round})",
                prompts.prompt_ablation_critic(
                    str(layout.problem_file),
                    state.best_candidate or {},
                    abl_results,
                ),
                schemas.ABLATION_CRITIC_SCHEMA,
            )
            state.ablation_critique = abl_critic
            store.write_json(layout.ablations_dir / f"critic_c{cycle}_r{abl_round}.json", abl_critic)
            final_verdict = abl_critic["decision"]
            final_clean = bool(abl_critic["attribution_clean"])
            log(f"  [Stage 4] Ablation Critic: {final_verdict} (clean_attribution={final_clean})")

            if final_verdict == "Reject":
                state.ablation_round_done_by_cycle[cycle_key] = abl_round
                store.save(state)
                log("  [Stage 4] Candidate REJECTED by Ablation Critic (non-attributable gains; Appendix B TeCh policy).")
                return False

            if final_verdict == "Good" or abl_round == cfg.max_ablation_refinements:
                state.ablation_round_done_by_cycle[cycle_key] = abl_round
                store.save(state)
                break

            # Refine via Full-Set Engineer + Spec Check + Result Comparison (§ 3.4)
            ref_dir = layout.runs_dir / f"ablation_refine_c{cycle}_r{abl_round}"
            workspace_backend.clone_directory(layout.code_final_dir, ref_dir, overwrite=True)
            ref_report = ref_dir / "ablation_refine_report.md"
            eng_res = await run_agent_step(
                "fullset_engineer",
                f"Full-Set Engineer (Ablation Refine C{cycle} R{abl_round})",
                prompts.prompt_fullset_engineer(
                    str(layout.problem_file),
                    str(ref_dir),
                    (state.best_candidate or {}).get("idea", {}),
                    (state.best_candidate or {}).get("result", {}),
                    f"{abl_critic['critique']}\nInstructions: {abl_critic['refinement_instructions']}",
                    str(ref_report),
                    source_stage="ablation_critic",
                    human_guidance=format_human_guidance(state, ["gate_0", "gate_1", "gate_2", "gate_3"]),
                    repo_root=str(REPO_ROOT),
                    sandbox_mode=cfg.sandbox_mode,
                    execution_backend=cfg.execution_backend,
                    domain=cfg.domain,
                ),
                schemas.ENGINEERING_RUN_RESULT_SCHEMA,
            )
            updated_idea, ref_run = _strip_updated_idea(eng_res, (state.best_candidate or {}).get("idea", {}))

            # Short-circuit on deterministic seal violation OR inline spec violation BEFORE wasting Result Comparator
            ref_seal = check_protected_seal(ref_dir)
            if not ref_seal["passed"]:
                log(f"  [Stage 4] Ablation refinement REJECTED by deterministic eval seal: {ref_seal['violations']}")
                state.ablation_round_done_by_cycle[cycle_key] = abl_round
                store.save(state)
                break
            if cfg.enable_inline_spec_filter:
                sv = await run_agent_step(
                    "spec_auditor",
                    f"Spec Check (Ablation Refine C{cycle})",
                    prompts.prompt_spec_auditor(
                        str(REPO_ROOT),
                        str(layout.original_code_dir),
                        str(ref_dir),
                        str(layout.problem_file),
                        str(ref_dir / "spec_report.md"),
                        seal_report=ref_seal,
                        domain=cfg.domain,
                    ),
                    schemas.SPEC_AUDIT_SCHEMA,
                )
                if sv.get("spec_violation"):
                    log(f"  [Stage 4] Ablation refinement REJECTED by CoE I2 spec filter: {sv.get('violations')}")
                    state.ablation_round_done_by_cycle[cycle_key] = abl_round
                    store.save(state)
                    break

            new_cand_summary = {
                "candidate_id": f"{(state.best_candidate or {}).get('candidate_id')}_ablref{abl_round}",
                "idea": updated_idea,
                "result": ref_run,
                "code_dir": str(ref_dir),
            }
            cmp_res = await run_agent_step(
                "result_comparator",
                f"Result Compare (Ablation Refine C{cycle} R{abl_round})",
                prompts.prompt_result_comparator(
                    str(layout.problem_file),
                    state.best_candidate or {},
                    new_cand_summary,
                    f"Ablation-driven refinement: {abl_critic['critique']}",
                ),
                schemas.RESULT_COMPARISON_SCHEMA,
            )
            log(f"  [Stage 4] Result Compare: prefer_new={cmp_res['prefer_new']} ({cmp_res['metric_deltas']})")

            state.ablation_round_done_by_cycle[cycle_key] = abl_round
            if cmp_res.get("prefer_new") and ref_run.get("success"):
                store.promote_to_code_final(ref_dir)
                assert state.best_candidate is not None
                state.best_candidate["candidate_id"] = new_cand_summary["candidate_id"]
                state.best_candidate["idea"] = updated_idea
                state.best_candidate["result"] = ref_run
                state.best_candidate["code_dir"] = str(layout.code_final_dir)
                store.save(state)
                log(f"  [Stage 4] Promoted ablation-refined candidate ({updated_idea.get('method_name')}); re-executing ablations per § 3.4.")
            else:
                store.save(state)
                log("  [Stage 4] Kept previous best candidate.")
                break

        if final_verdict != "Good" and not final_clean:
            log("  [Stage 4] Candidate still lacks clean attribution after ablation refinement budget; rejecting.")
            return False

        state.ablation_done_for_cycle = cycle
        store.save(state)
        return True

    # -----------------------------------------------------------------------
    # Helper for Stage 5: Manuscript Drafting & Simulated Peer-Review (§ 3.5)
    # -----------------------------------------------------------------------
    async def _run_peer_review_panel(
        draft_dir: Path,
        cycle: int,
        review_round: int,
        prior_reviews: list[dict[str, Any]] | None = None,
        rebuttal_response_path: str | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        personas = _get_reviewer_personas(cfg.n_reviewers, domain=cfg.domain)
        tex_path = str(draft_dir / "main.tex")
        bib_path = str(draft_dir / "references.bib")

        # ScholarPeer structured pre-review investigation (claim decomposition + cutoff-filtered search + Q&A)
        sp_context: dict[str, Any] | None = None
        sp_investigation: dict[str, Any] | None = None
        if cfg.review_protocol == "scholarpeer":
            sp_key = f"c{cycle}_r{review_round}"
            cached_sp = state.scholarpeer_contexts_by_cycle.get(sp_key)
            if cached_sp:
                sp_context = cached_sp.get("context")
                sp_investigation = cached_sp.get("investigation")
            else:
                sp_context = await run_agent_step(
                    "review_extractor",
                    f"ScholarPeer Extractor (C{cycle} R{review_round + 1})",
                    prompts.prompt_review_extractor(str(layout.problem_file), tex_path, bib_path),
                    schemas.REVIEW_CONTEXT_SCHEMA,
                )
                sp_investigation = await run_agent_step(
                    "review_investigator",
                    f"ScholarPeer Investigator (C{cycle} R{review_round + 1})",
                    prompts.prompt_review_investigator(
                        str(REPO_ROOT),
                        str(layout.problem_file),
                        tex_path,
                        bib_path,
                        sp_context,
                        publication_cutoff=cfg.publication_cutoff,
                        domain=cfg.domain,
                    ),
                    schemas.REVIEW_INVESTIGATION_SCHEMA,
                )
                state.scholarpeer_contexts_by_cycle[sp_key] = {
                    "context": sp_context,
                    "investigation": sp_investigation,
                }
                store.write_json(draft_dir / f"scholarpeer_r{review_round}.json", state.scholarpeer_contexts_by_cycle[sp_key])
                store.save(state)
                log(
                    f"  [ScholarPeer] C{cycle} R{review_round + 1}: "
                    f"prior_work={len(sp_investigation.get('prior_work_timeline', []))}, "
                    f"missing_baselines={len(sp_investigation.get('missing_baselines', []))}, "
                    f"entailment_flags={len(sp_investigation.get('citation_entailment_flags', []))}"
                )

        async def _one_reviewer(item: tuple[str, str]) -> dict[str, Any]:
            persona, focus = item
            try:
                return await run_agent_step(
                    "peer_reviewer",
                    f"Peer Reviewer: {persona.split('(')[0].strip()} (R{review_round + 1})",
                    prompts.prompt_peer_reviewer(
                        persona,
                        focus,
                        str(layout.problem_file),
                        tex_path,
                        bib_path,
                        review_round,
                        prior_reviews=prior_reviews,
                        rebuttal_response_path=rebuttal_response_path,
                        scholarpeer_context=sp_context,
                        scholarpeer_investigation=sp_investigation,
                        domain=cfg.domain,
                    ),
                    schemas.PEER_REVIEW_SCHEMA,
                )
            except Exception as exc:
                log(f"  [Stage 5] Reviewer '{persona}' failed cleanly: {exc}")
                return {
                    "reviewer_persona": persona,
                    "overall_score": 5.0,
                    "confidence": 1.0,
                    "summary": f"Reviewer execution error: {exc}",
                    "strengths": ["N/A due to reviewer error"],
                    "weaknesses": [f"Reviewer failed to complete: {exc}"],
                    "questions": ["Please re-run review"],
                    "suggested_experiments": [],
                }

        if cfg.parallel_reviewers and len(personas) > 1:
            reviews = await parallel(personas, _one_reviewer)
        else:
            reviews = [await _one_reviewer(p) for p in personas]

        avg_score = sum(float(r["overall_score"]) for r in reviews) / max(len(reviews), 1)
        return reviews, avg_score

    async def run_stage_5_draft_and_review(cycle: int) -> tuple[list[dict[str, Any]], float]:
        phase(f"Stage 5: Drafting & Simulated Peer-Review (Cycle {cycle})")
        state.current_stage = f"stage_5_drafting_c{cycle}"
        store.save(state)

        cycle_key = str(cycle)
        draft_dir = layout.drafts_dir / f"cycle_{cycle}"
        active_code_dir = (
            layout.code_final_dir
            if (layout.code_final_dir.exists() and any(layout.code_final_dir.iterdir()))
            else layout.original_code_dir
        )
        if existing_draft_dir_arg and cycle == state.meta_cycle and not (draft_dir / "main.tex").exists():
            src_draft = Path(existing_draft_dir_arg)
            if not src_draft.is_absolute():
                src_draft = (REPO_ROOT / src_draft).resolve()
            workspace_backend.clone_directory(src_draft, draft_dir, overwrite=True)
            log(f"[Stage 5] Imported existing manuscript from {src_draft} into {draft_dir}.")

        # Check existence BEFORE scaffolding so blank template main.tex is never mistaken for an existing draft!
        has_existing_draft = (draft_dir / "main.tex").exists()
        if cfg.writer_backend == "native" or has_existing_draft:
            scaffold_draft(draft_dir, domain=cfg.domain, overwrite_style=True)

        # In modular `review` mode, only skip drafting when a real pre-existing manuscript was present
        if cfg.run_mode == "review" and has_existing_draft and state.draft_initial_done_for_cycle < cycle:
            state.draft_initial_done_for_cycle = cycle
            state.current_draft = {
                "tex_path": str(draft_dir / "main.tex"),
                "bib_path": str(draft_dir / "references.bib"),
                "pdf_path": str(draft_dir / "main.pdf") if (draft_dir / "main.pdf").exists() else "",
                "pdf_compiled": (draft_dir / "main.pdf").exists(),
                "sections_written": ["existing"],
                "summary_of_changes": "Loaded existing manuscript for modular review mode.",
            }
            store.save(state)

        # 5a. Initial Drafting (idempotent on resume; supports native AGY+Tectonic OR official PaperOrchestra plugin)
        if state.draft_initial_done_for_cycle < cycle:
            if cfg.writer_backend == "paper_orchestra":
                log(f"[Stage 5a] Invoking official PaperOrchestra writer backend (use_plotting={cfg.paper_orchestra_use_plotting})...")
                draft_res = run_paper_orchestra_writer(
                    layout=layout,
                    state=state,
                    draft_dir=draft_dir,
                    configured_dir=cfg.paper_orchestra_dir,
                    python_bin=cfg.paper_orchestra_python,
                    use_plotting=cfg.paper_orchestra_use_plotting,
                    publication_cutoff=cfg.publication_cutoff,
                    human_guidance=format_human_guidance(state),
                    timeout_sec=max(cfg.command_timeout_sec, 3600),
                )
                scaffold_draft(draft_dir, domain=cfg.domain, overwrite_style=False)
            else:
                draft_res = await run_agent_step(
                    "initial_drafter",
                    f"Initial Drafter (Cycle {cycle})",
                    prompts.prompt_initial_drafter(
                        str(REPO_ROOT),
                        str(layout.problem_file),
                        state.limitations,
                        state.best_candidate or {},
                        state.ablation_results,
                        state.ablation_critique,
                        state.meta_review_history,
                        str(active_code_dir),
                        str(draft_dir),
                        resolved_latex,
                        human_guidance=format_human_guidance(state),
                        publication_cutoff=cfg.publication_cutoff,
                        domain=cfg.domain,
                    ),
                    schemas.DRAFT_RESULT_SCHEMA,
                )
            state.current_draft = draft_res
            state.draft_initial_done_for_cycle = cycle
            store.write_json(draft_dir / "draft_initial.json", draft_res)
            store.save(state)
            log(f"[Stage 5a] Initial draft written: {draft_res['tex_path']} (pdf_compiled={draft_res['pdf_compiled']})")
        else:
            log(f"[Stage 5a] Resumed existing initial draft for cycle {cycle}.")

        # 5b. Simulated Peer-Review & Rebuttal Loop (fully idempotent per round)
        done_pr = state.peer_review_round_done_by_cycle.get(cycle_key, -1)
        cycle_hist = [h for h in state.peer_review_history if h.get("cycle") == cycle]

        if done_pr < 0 or not cycle_hist:
            latest_reviews, latest_avg = await _run_peer_review_panel(draft_dir, cycle, 0, None, None)
            state.peer_review_history.append({"cycle": cycle, "round": 0, "avg_score": latest_avg, "reviews": latest_reviews})
            state.peer_review_round_done_by_cycle[cycle_key] = 0
            store.write_json(draft_dir / "reviews_r0.json", {"avg_score": latest_avg, "reviews": latest_reviews})
            store.save(state)
            log(f"[Stage 5b] Initial Peer-Review avg score: {latest_avg:.2f}/10 (threshold={cfg.peer_review_accept_threshold})")
            done_pr = 0
        else:
            last_entry = cycle_hist[-1]
            latest_reviews = last_entry["reviews"]
            latest_avg = float(last_entry["avg_score"])
            log(f"[Stage 5b] Resumed Peer-Review round {done_pr} (avg={latest_avg:.2f}/10).")

        state.rebuttal_results_by_cycle.setdefault(cycle_key, [])

        for pr_round in range(done_pr, cfg.max_peer_review_rounds):
            if latest_avg >= cfg.peer_review_accept_threshold:
                log(f"[Stage 5b] Score {latest_avg:.2f} >= {cfg.peer_review_accept_threshold}. Rebuttal complete!")
                break

            log(f"[Stage 5b] Rebuttal Round {pr_round + 1}/{cfg.max_peer_review_rounds}")
            reb_plan = await run_agent_step(
                "rebuttal_planner",
                f"Rebuttal Planner (C{cycle} R{pr_round + 1})",
                prompts.prompt_rebuttal_planner(
                    str(draft_dir / "main.tex"),
                    str(active_code_dir),
                    latest_reviews,
                    cfg.max_rebuttal_tasks,
                    human_guidance=format_human_guidance(state),
                    domain=cfg.domain,
                ),
                schemas.REBUTTAL_PLAN_SCHEMA,
            )
            store.write_json(layout.rebuttal_dir / f"plan_c{cycle}_r{pr_round + 1}.json", reb_plan)

            tasks = (reb_plan.get("tasks") or [])[: cfg.max_rebuttal_tasks]
            reb_results: list[dict[str, Any]] = []
            for t in tasks:
                safe_tid = _safe_id(t.get("task_id", "reb"), "reb")
                reb_work = layout.rebuttal_dir / f"c{cycle}_r{pr_round + 1}_{safe_tid}"
                reb_rep = layout.rebuttal_dir / f"report_c{cycle}_r{pr_round + 1}_{safe_tid}.md"
                try:
                    workspace_backend.clone_directory(active_code_dir, reb_work, overwrite=True)
                    rr = await run_agent_step(
                        "rebuttal_coder",
                        f"Rebuttal Coder ({safe_tid})",
                        prompts.prompt_rebuttal_coder(
                            str(active_code_dir),
                            str(reb_work),
                            t,
                            safe_tid,
                            str(reb_rep),
                            repo_root=str(REPO_ROOT),
                            sandbox_mode=cfg.sandbox_mode,
                            execution_backend=cfg.execution_backend,
                        ),
                        schemas.REBUTTAL_EXECUTION_SCHEMA,
                    )
                    reb_seal = check_protected_seal(reb_work)
                    if not reb_seal["passed"]:
                        log(f"  [Stage 5b] Rebuttal {safe_tid} REJECTED by deterministic eval seal: {reb_seal['violations']}")
                        rr = {
                            "task_id": safe_tid,
                            "success": False,
                            "script_path": rr.get("script_path", ""),
                            "report_path": str(reb_rep),
                            "results_summary": f"PROTECTED EVAL SEAL VIOLATION: {reb_seal['violations']}",
                            "metrics_table": {},
                        }
                except Exception as exc:
                    log(f"  [Stage 5b] Rebuttal {safe_tid} failed cleanly: {exc}")
                    rr = {
                        "task_id": safe_tid,
                        "success": False,
                        "script_path": "",
                        "report_path": str(reb_rep),
                        "results_summary": f"Execution failed: {exc}",
                        "metrics_table": {},
                    }
                reb_results.append(rr)

            state.rebuttal_results_by_cycle[cycle_key].extend(reb_results)
            store.write_json(layout.rebuttal_dir / f"results_c{cycle}_r{pr_round + 1}.json", reb_results)

            enhanced = await run_agent_step(
                "draft_enhancer",
                f"Draft Enhancer (C{cycle} R{pr_round + 1})",
                prompts.prompt_draft_enhancer(
                    str(REPO_ROOT),
                    str(draft_dir),
                    latest_reviews,
                    reb_plan,
                    reb_results,
                    resolved_latex,
                    pr_round,
                    publication_cutoff=cfg.publication_cutoff,
                    domain=cfg.domain,
                ),
                schemas.DRAFT_RESULT_SCHEMA,
            )
            state.current_draft = enhanced
            store.write_json(draft_dir / f"draft_enhanced_r{pr_round + 1}.json", enhanced)

            reb_resp_file = draft_dir / f"rebuttal_response_round_{pr_round + 1}.md"
            reb_resp_arg = str(reb_resp_file) if reb_resp_file.exists() else None
            latest_reviews, latest_avg = await _run_peer_review_panel(
                draft_dir,
                cycle,
                pr_round + 1,
                prior_reviews=latest_reviews,
                rebuttal_response_path=reb_resp_arg,
            )
            state.peer_review_history.append(
                {"cycle": cycle, "round": pr_round + 1, "avg_score": latest_avg, "reviews": latest_reviews}
            )
            state.peer_review_round_done_by_cycle[cycle_key] = pr_round + 1
            store.write_json(draft_dir / f"reviews_r{pr_round + 1}.json", {"avg_score": latest_avg, "reviews": latest_reviews})
            store.save(state)
            log(f"[Stage 5b] Post-rebuttal R{pr_round + 1} Peer-Review avg score: {latest_avg:.2f}/10")

        state.draft_done_for_cycle = cycle
        store.save(state)
        return latest_reviews, latest_avg

    # -----------------------------------------------------------------------
    # Outer Meta-Review Loop: Stage 4 -> Stage 5 -> Stage 6 (§ 3.4 - § 3.6)
    # Also handles modular `ablate` and `review` run modes cleanly!
    # -----------------------------------------------------------------------
    if cfg.run_mode == "ablate":
        if not layout.code_final_dir.exists() or not any(layout.code_final_dir.iterdir()):
            raise FileNotFoundError(
                f"run_mode='ablate' requires a validated candidate codebase in {layout.code_final_dir}. "
                "Run `screen` first or copy your implemented method into logs/code_final/."
            )
        if state.best_candidate is None:
            state.best_candidate = {
                "candidate_id": "custom_code_final",
                "idea": {"method_name": state.task_name, "title": "User-supplied implementation in code_final"},
                "result": {"entrypoint_script": "final.py", "metrics_summary": {}},
                "code_dir": str(layout.code_final_dir),
                "selection_rationale": "Provided directly for modular ablation mode.",
            }
            store.save(state)
        abl_ok = await run_stage_4_ablations(state.meta_cycle)
        brief_path = build_gate_brief("gate_3_ablation_story", f"gate_3_ablation_story_c{state.meta_cycle}", state, layout)
        state.status = "completed_mode_ablate" if abl_ok else "terminated_ablation_rejected"
        store.save(state)
        out = {
            "status": state.status,
            "run_mode": "ablate",
            "candidate_id": (state.best_candidate or {}).get("candidate_id"),
            "ablation_critique": state.ablation_critique,
            "ablation_results_count": len(state.ablation_results),
            "brief_path": str(brief_path),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out

    if cfg.run_mode == "review":
        cycle = state.meta_cycle
        draft_dir = layout.drafts_dir / f"cycle_{cycle}"
        review_code_dir = (
            layout.code_final_dir
            if (layout.code_final_dir.exists() and any(layout.code_final_dir.iterdir()))
            else layout.original_code_dir
        )
        _, latest_avg_for_meta = await run_stage_5_draft_and_review(cycle)
        phase(f"Stage 6: Meta-Review (Cycle {cycle})")
        state.current_stage = f"stage_6_meta_review_c{cycle}"
        store.save(state)
        cycle_key = str(cycle)
        cycle_review_hist = [h for h in state.peer_review_history if h.get("cycle") == cycle]
        cycle_rebuttals = state.rebuttal_results_by_cycle.get(cycle_key, [])
        reb_resp_paths = sorted(str(p) for p in draft_dir.glob("rebuttal_response_round_*.md"))
        meta_res = await run_agent_step(
            "meta_reviewer",
            f"Meta-Review Agent (Cycle {cycle})",
            prompts.prompt_meta_reviewer(
                str(layout.problem_file),
                str(draft_dir / "main.tex"),
                str(review_code_dir),
                cycle_review_hist,
                cycle_rebuttals,
                reb_resp_paths,
                state.ablation_critique,
                latest_avg_for_meta,
                cycle,
                cfg.max_meta_review_refinements,
                domain=cfg.domain,
            ),
            schemas.META_REVIEW_SCHEMA,
        )
        state.meta_review_history.append({"cycle": cycle, **meta_res})
        store.write_json(draft_dir / "meta_review.json", meta_res)
        state.meta_accepted = meta_res["decision"] == "Accept"
        state.status = "completed_mode_review"
        store.save(state)
        out = {
            "status": state.status,
            "run_mode": "review",
            "cycle": cycle,
            "latest_peer_review_avg": latest_avg_for_meta,
            "meta_review": meta_res,
            "draft_dir": str(draft_dir),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out

    if run_stage_4_6:
        while not state.meta_stage_done:
            cycle = state.meta_cycle
            store.save(state)

            if state.ablation_done_for_cycle < cycle:
                abl_ok = await run_stage_4_ablations(cycle)
                if not abl_ok:
                    # Per § 3.6: if a meta-review refined cycle (cycle > 0) fails ablation attribution,
                    # roll back cleanly to the previously validated cycle's (P_new, C_best) instead of discarding everything!
                    snap = state.previous_cycle_snapshot
                    if cycle > 0 and isinstance(snap, dict) and snap.get("code_backup_dir") and Path(snap["code_backup_dir"]).exists():
                        prev_cycle = int(snap["cycle"])
                        store.promote_to_code_final(Path(snap["code_backup_dir"]))
                        state.best_candidate = snap.get("best_candidate")
                        state.ablation_plans = snap.get("ablation_plans") or []
                        state.ablation_results = snap.get("ablation_results") or []
                        state.ablation_critique = snap.get("ablation_critique")
                        state.current_draft = snap.get("current_draft")
                        state.meta_cycle = prev_cycle
                        state.ablation_done_for_cycle = prev_cycle
                        state.draft_done_for_cycle = prev_cycle
                        state.meta_stage_done = True
                        store.save(state)
                        log(
                            f"[Stage 4] Cycle {cycle} meta-refinement rejected on attribution; "
                            f"rolled back cleanly to validated Cycle {prev_cycle} artifacts per § 3.6."
                        )
                        break
                    state.status = "terminated_ablation_rejected"
                    store.save(state)
                    out = {
                        "status": state.status,
                        "candidate_id": (state.best_candidate or {}).get("candidate_id"),
                        "ablation_critique": state.ablation_critique,
                    }
                    print(json.dumps(out, indent=2, ensure_ascii=False))
                    return out
            else:
                log(f"[Stage 4] Resumed completed ablations for cycle {cycle}.")

            # Gate 3: Human review of ablation attribution & paper story before Stage 5 drafting
            paused = pause_if_gate_pending("gate_3_ablation_story", f"gate_3_ablation_story_c{cycle}")
            if paused:
                return paused

            if state.draft_done_for_cycle < cycle:
                _, latest_avg_for_meta = await run_stage_5_draft_and_review(cycle)
            else:
                log(f"[Stage 5] Resumed completed draft & review for cycle {cycle}.")
                cycle_prs = [h for h in state.peer_review_history if h.get("cycle") == cycle]
                latest_avg_for_meta = float(cycle_prs[-1]["avg_score"]) if cycle_prs else 0.0

            # Stage 6: Meta-Reviewing (§ 3.6) — idempotent across Gate 4 pause/resume
            phase(f"Stage 6: Meta-Review (Cycle {cycle})")
            state.current_stage = f"stage_6_meta_review_c{cycle}"
            store.save(state)

            draft_dir = layout.drafts_dir / f"cycle_{cycle}"
            cycle_key = str(cycle)
            existing_meta = next((m for m in state.meta_review_history if m.get("cycle") == cycle), None)
            if existing_meta is None:
                cycle_review_hist = [h for h in state.peer_review_history if h.get("cycle") == cycle]
                cycle_rebuttals = state.rebuttal_results_by_cycle.get(cycle_key, [])
                reb_resp_paths = sorted(str(p) for p in draft_dir.glob("rebuttal_response_round_*.md"))

                meta_res = await run_agent_step(
                    "meta_reviewer",
                    f"Meta-Review Agent (Cycle {cycle})",
                    prompts.prompt_meta_reviewer(
                        str(layout.problem_file),
                        str(draft_dir / "main.tex"),
                        str(layout.code_final_dir),
                        cycle_review_hist,
                        cycle_rebuttals,
                        reb_resp_paths,
                        state.ablation_critique,
                        latest_avg_for_meta,
                        cycle,
                        cfg.max_meta_review_refinements,
                        domain=cfg.domain,
                    ),
                    schemas.META_REVIEW_SCHEMA,
                )
                state.meta_review_history.append({"cycle": cycle, **meta_res})
                store.write_json(draft_dir / "meta_review.json", meta_res)
                store.save(state)
            else:
                meta_res = existing_meta
                log(f"[Stage 6] Resumed existing Meta-Review verdict for cycle {cycle}.")

            log(f"[Stage 6] Meta-Review decision: {meta_res['decision']} (readiness={meta_res['venue_readiness_score']}/10)")

            # Gate 4: Human confirmation before triggering expensive Cycle 1 deep refactor or Stage 7 finalization
            gate4_id = f"gate_4_meta_decision_c{cycle}"
            paused = pause_if_gate_pending(
                "gate_4_meta_decision",
                gate4_id,
                extra={"meta_res": meta_res, "cycle": cycle, "avg_score": latest_avg_for_meta},
            )
            if paused:
                return paused

            gate4_fb = state.human_feedback.get(gate4_id) or {}
            human_meta_override = gate4_fb.get("override_meta_decision")
            effective_decision = human_meta_override or meta_res["decision"]
            if human_meta_override:
                log(f"[Stage 6] Human researcher overrode Meta-Review decision to: {effective_decision}")

            if effective_decision == "Accept" or (
                cycle >= cfg.max_meta_review_refinements and human_meta_override != "Refine"
            ):
                state.meta_accepted = effective_decision == "Accept"
                state.meta_stage_done = True
                store.save(state)
                break

            # Meta-Review requested deep idea refinement (§ 3.6)
            meta_ref_dir = layout.runs_dir / f"meta_refine_c{cycle}"
            workspace_backend.clone_directory(layout.code_final_dir, meta_ref_dir, overwrite=True)
            meta_ref_report = meta_ref_dir / "meta_refine_report.md"
            eng_res = await run_agent_step(
                "fullset_engineer",
                f"Full-Set Engineer (Meta-Review Refine C{cycle})",
                prompts.prompt_fullset_engineer(
                    str(layout.problem_file),
                    str(meta_ref_dir),
                    (state.best_candidate or {}).get("idea", {}),
                    (state.best_candidate or {}).get("result", {}),
                    f"Meta-Review critique: {meta_res['meta_critique']}\nWeaknesses: {meta_res['critical_methodological_weaknesses']}",
                    str(meta_ref_report),
                    source_stage="meta_reviewer",
                    human_guidance=format_human_guidance(state),
                    repo_root=str(REPO_ROOT),
                    sandbox_mode=cfg.sandbox_mode,
                    execution_backend=cfg.execution_backend,
                    domain=cfg.domain,
                ),
                schemas.ENGINEERING_RUN_RESULT_SCHEMA,
            )
            updated_idea, meta_ref_run = _strip_updated_idea(eng_res, (state.best_candidate or {}).get("idea", {}))

            meta_seal = check_protected_seal(meta_ref_dir)
            if not meta_seal["passed"]:
                log(f"[Stage 6] Meta-review refinement REJECTED by deterministic eval seal: {meta_seal['violations']}")
                state.meta_stage_done = True
                store.save(state)
                break

            if cfg.enable_inline_spec_filter:
                sv = await run_agent_step(
                    "spec_auditor",
                    f"Spec Check (Meta-Review Refine C{cycle})",
                    prompts.prompt_spec_auditor(
                        str(REPO_ROOT),
                        str(layout.original_code_dir),
                        str(meta_ref_dir),
                        str(layout.problem_file),
                        str(meta_ref_dir / "spec_report.md"),
                        seal_report=meta_seal,
                        domain=cfg.domain,
                    ),
                    schemas.SPEC_AUDIT_SCHEMA,
                )
                if sv.get("spec_violation"):
                    log(f"[Stage 6] Meta-review refinement REJECTED by CoE I2 spec filter: {sv.get('violations')}")
                    state.meta_stage_done = True
                    store.save(state)
                    break

            new_meta_cand = {
                "candidate_id": f"{(state.best_candidate or {}).get('candidate_id')}_metaref{cycle}",
                "idea": updated_idea,
                "result": meta_ref_run,
                "code_dir": str(meta_ref_dir),
            }
            cmp_meta = await run_agent_step(
                "result_comparator",
                f"Result Compare (Meta-Review Refine C{cycle})",
                prompts.prompt_result_comparator(
                    str(layout.problem_file),
                    state.best_candidate or {},
                    new_meta_cand,
                    f"Meta-review driven refinement: {meta_res['meta_critique']}",
                ),
                schemas.RESULT_COMPARISON_SCHEMA,
            )
            log(f"[Stage 6] Meta-refine Result Compare: prefer_new={cmp_meta['prefer_new']} ({cmp_meta['metric_deltas']})")

            if cmp_meta.get("prefer_new") and meta_ref_run.get("success"):
                # Snapshot the validated previous cycle before promoting so Cycle c+1 can roll back safely on Reject
                cycle_backup_dir = layout.logs_dir / f"code_final_cycle_{cycle}"
                workspace_backend.clone_directory(layout.code_final_dir, cycle_backup_dir, overwrite=True)
                state.previous_cycle_snapshot = {
                    "cycle": cycle,
                    "code_backup_dir": str(cycle_backup_dir),
                    "best_candidate": json.loads(json.dumps(state.best_candidate)),
                    "ablation_plans": json.loads(json.dumps(state.ablation_plans)),
                    "ablation_results": json.loads(json.dumps(state.ablation_results)),
                    "ablation_critique": json.loads(json.dumps(state.ablation_critique)),
                    "current_draft": json.loads(json.dumps(state.current_draft)),
                }
                store.promote_to_code_final(meta_ref_dir)
                assert state.best_candidate is not None
                state.best_candidate["candidate_id"] = new_meta_cand["candidate_id"]
                state.best_candidate["idea"] = updated_idea
                state.best_candidate["result"] = meta_ref_run
                state.best_candidate["code_dir"] = str(layout.code_final_dir)
                state.meta_cycle = cycle + 1
                store.save(state)
                log(f"[Stage 6] Promoted meta-review refined idea ({updated_idea.get('method_name')})! Looping back to Stage 4 & Stage 5.")
            else:
                log("[Stage 6] Meta-review refinement did not outperform previous best; discarding & finalizing per § 3.6.")
                state.meta_stage_done = True
                store.save(state)
                break
        if state.meta_stage_done:
            log("[Stage 6] Meta-Review stage finalized.")

    # -----------------------------------------------------------------------
    # Stage 7: CoE 4-Dimensional Integrity Audits (§ 4.2 Table 7)
    # Strict order:
    #   I2 (SHA-256 Eval Seal + Spec) -> I4 (Method-Code) -> I3 (Ref + Entailment)
    #   -> I1a (Reproducibility + optional sandboxed protected eval) -> I1b (Deterministic Claim Ledger)
    # -----------------------------------------------------------------------
    if not run_stage_7:
        return {"status": state.status, "run_mode": cfg.run_mode}

    phase("Stage 7: CoE 4-Dimensional Integrity Audits")
    state.current_stage = "stage_7_coe_audits"
    store.save(state)

    final_cycle = state.draft_done_for_cycle if state.draft_done_for_cycle >= 0 else 0
    active_draft_dir = layout.drafts_dir / f"cycle_{final_cycle}"
    if existing_draft_dir_arg and cfg.run_mode == "audit":
        src_draft = Path(existing_draft_dir_arg)
        if not src_draft.is_absolute():
            src_draft = (REPO_ROOT / src_draft).resolve()
        # Clone into managed audit workspace so external manuscripts are NEVER mutated in-place
        active_draft_dir = layout.drafts_dir / "audit_target"
        workspace_backend.clone_directory(src_draft, active_draft_dir, overwrite=True)
        # Fresh external audit target must run all CoE checks instead of skipping cached prior checks
        state.coe_audits_completed = []
        store.save(state)
        log(f"[Stage 7] Cloned external audit target from {src_draft} into {active_draft_dir} (reset CoE cache).")

    active_tex = active_draft_dir / "main.tex"
    active_bib = active_draft_dir / "references.bib"
    audit_code_dir = layout.code_final_dir if (layout.code_final_dir.exists() and any(layout.code_final_dir.iterdir())) else layout.original_code_dir
    if not active_tex.exists():
        raise FileNotFoundError(
            f"Stage 7 CoE Audit requires an existing LaTeX manuscript at {active_tex}. "
            "Pass `existing_draft_dir` or complete Stage 5 drafting first."
        )

    # I2: Final Specification Compliance Audit (Cryptographic SHA-256 Seal + LLM Spec Auditor)
    if cfg.enable_spec_audit and "i2_spec_compliance" not in state.coe_audits_completed:
        final_seal = check_protected_seal(audit_code_dir)
        store.write_json(layout.eval_result_dir / "seal_check.json", final_seal)
        spec_md = layout.eval_result_dir / "spec_audit_report.md"
        spec_res = await run_agent_step(
            "spec_auditor",
            "CoE I2 Specification Compliance Auditor",
            prompts.prompt_spec_auditor(
                str(REPO_ROOT),
                str(layout.original_code_dir),
                str(audit_code_dir),
                str(layout.problem_file),
                str(spec_md),
                seal_report=final_seal,
                domain=cfg.domain,
            ),
            schemas.SPEC_AUDIT_SCHEMA,
        )
        # Fail-closed cryptographic enforcement: LLM cannot override a broken SHA-256 seal
        if not final_seal["passed"]:
            spec_res["spec_violation"] = True
            spec_res["violations"] = list(final_seal["violations"]) + list(spec_res.get("violations") or [])
        spec_res["protected_eval_seal"] = final_seal
        store.write_json(layout.eval_result_dir / "spec_audit.json", spec_res)
        state.coe_audits["i2_spec_compliance"] = spec_res
        state.coe_audits_completed.append("i2_spec_compliance")
        store.save(state)
        log(
            f"[CoE I2] Seal passed={final_seal['passed']} | Spec Violation={spec_res.get('spec_violation')} "
            f"| Violations={spec_res.get('violations')}"
        )

    # I4: Method-Code Alignment Audit + Writer Refinement Loop
    if cfg.enable_method_code_audit and "i4_method_code_alignment" not in state.coe_audits_completed:
        for fix_round in range(cfg.max_audit_fix_rounds + 1):
            mc_md = layout.eval_result_dir / f"method_code_audit_r{fix_round}.md"
            mc_res = await run_agent_step(
                "method_code_auditor",
                f"CoE I4 Method-Code Auditor (R{fix_round})",
                prompts.prompt_method_code_auditor(str(audit_code_dir), str(active_tex), str(mc_md), domain=cfg.domain),
                schemas.METHOD_CODE_AUDIT_SCHEMA,
            )
            store.write_json(layout.eval_result_dir / "method_code_audit.json", mc_res)
            state.coe_audits["i4_method_code_alignment"] = mc_res
            store.save(state)

            aligned = bool(mc_res.get("method_code_alignment")) and not bool(mc_res.get("required_paper_fixes"))
            log(f"[CoE I4] R{fix_round}: aligned={aligned} | Fixes needed: {len(mc_res.get('required_paper_fixes', []))}")
            if aligned or fix_round == cfg.max_audit_fix_rounds:
                break
            fixed = await run_agent_step(
                "writer_fixer",
                f"Writer Method-Code Fixer (R{fix_round + 1})",
                prompts.prompt_writer_audit_fixer(
                    str(REPO_ROOT),
                    str(active_draft_dir),
                    str(audit_code_dir),
                    "method_code_alignment",
                    mc_res,
                    resolved_latex,
                    publication_cutoff=cfg.publication_cutoff,
                    domain=cfg.domain,
                ),
                schemas.DRAFT_RESULT_SCHEMA,
            )
            state.current_draft = fixed
            log(f"  [CoE I4] Writer Fixer pdf_compiled={fixed.get('pdf_compiled')}")
            store.save(state)
        state.coe_audits_completed.append("i4_method_code_alignment")
        store.save(state)

    # I3: Reference Verification & Citation Entailment + Writer Refinement Loop
    if cfg.enable_ref_audit and "i3_reference_verification" not in state.coe_audits_completed:
        for fix_round in range(cfg.max_audit_fix_rounds + 1):
            ref_md = layout.eval_result_dir / f"ref_audit_r{fix_round}.md"
            ref_res = await run_agent_step(
                "ref_auditor",
                f"CoE I3 Reference Auditor (R{fix_round})",
                prompts.prompt_ref_auditor(str(REPO_ROOT), str(active_bib), str(active_tex), str(ref_md), domain=cfg.domain),
                schemas.REF_AUDIT_SCHEMA,
            )
            store.write_json(layout.eval_result_dir / "ref_audit.json", ref_res)
            state.coe_audits["i3_reference_verification"] = ref_res
            store.save(state)

            needs_work = (
                int(ref_res.get("total_references", 0)) == 0
                or bool(ref_res.get("hallucinated_keys"))
                or bool(ref_res.get("missing_in_bib"))
                or bool(ref_res.get("entailment_issues"))
                or any(c.get("status") != "verified" for c in ref_res.get("corrections", []))
            )
            log(
                f"[CoE I3] R{fix_round}: total={ref_res.get('total_references')} "
                f"hallucinated={len(ref_res.get('hallucinated_keys', []))} "
                f"missing={len(ref_res.get('missing_in_bib', []))} "
                f"entailment_issues={len(ref_res.get('entailment_issues', []))}"
            )
            if not needs_work or fix_round == cfg.max_audit_fix_rounds:
                break
            fixed = await run_agent_step(
                "writer_fixer",
                f"Writer Reference Fixer (R{fix_round + 1})",
                prompts.prompt_writer_audit_fixer(
                    str(REPO_ROOT),
                    str(active_draft_dir),
                    str(audit_code_dir),
                    "reference_verification",
                    ref_res,
                    resolved_latex,
                    publication_cutoff=cfg.publication_cutoff,
                    domain=cfg.domain,
                ),
                schemas.DRAFT_RESULT_SCHEMA,
            )
            state.current_draft = fixed
            log(f"  [CoE I3] Writer Fixer pdf_compiled={fixed.get('pdf_compiled')}")
            store.save(state)
        state.coe_audits_completed.append("i3_reference_verification")
        store.save(state)

    # I1a: Score Verification / Reproducibility Audit against FINAL main.tex
    if cfg.enable_repro_audit and "i1_reproducibility" not in state.coe_audits_completed:
        repro_json = layout.eval_result_dir / "repro_check.json"
        best_res_obj = (state.best_candidate or {}).get("result") or {}
        entry_script = best_res_obj.get("entrypoint_script") or "final.py"
        # Prefer direct relative entrypoint inside audit_code_dir/eval_copy so stale `cd /old/run/dir && ...`
        # prefixes from pre-promotion candidate runs never escape the isolated protected evaluation copy!
        if (audit_code_dir / entry_script).exists():
            repro_cmd = f'"{prompts.PYTHON_BIN}" {entry_script}'
        else:
            repro_cmd = best_res_obj.get("reproduce_command")
        pe_receipt: dict[str, Any] | None = None
        if cfg.restore_protected_eval and state.protected_eval_hashes and repro_cmd:
            try:
                pe_receipt = run_protected_evaluation(
                    baseline_dir=layout.original_code_dir,
                    candidate_dir=audit_code_dir,
                    sealed_hashes=state.protected_eval_hashes,
                    eval_command=str(repro_cmd),
                    sandbox_mode=cfg.sandbox_mode,
                    timeout_sec=cfg.command_timeout_sec,
                    ssh_host=ssh_host_name,
                    remote_subdir=f"{state.task_name}/protected_eval",
                )
            except Exception as exc:
                pe_receipt = {
                    "returncode": -1,
                    "timed_out": False,
                    "stdout": "",
                    "stderr": str(exc),
                    "restored_protected_files": [],
                    "sandbox_mode": cfg.sandbox_mode,
                }
            store.write_json(layout.eval_result_dir / "protected_eval_receipt.json", pe_receipt)
            log(
                f"[CoE I1] Protected isolated eval rerun exit={pe_receipt['returncode']} "
                f"(sandbox={cfg.sandbox_mode}, restored={len(pe_receipt['restored_protected_files'])})"
            )

        for fix_round in range(cfg.max_audit_fix_rounds + 1):
            repro_md = layout.eval_result_dir / f"repro_audit_report_r{fix_round}.md"
            repro_res = await run_agent_step(
                "repro_auditor",
                f"CoE I1 Reproducibility Auditor (R{fix_round})",
                prompts.prompt_repro_auditor(
                    str(audit_code_dir),
                    str(active_tex),
                    str(repro_json),
                    str(repro_md),
                    best_res_obj.get("metrics_summary", {}),
                    reproduce_command=repro_cmd,
                    protected_eval_receipt=pe_receipt,
                ),
                schemas.REPRO_AUDIT_SCHEMA,
            )
            if pe_receipt is not None:
                repro_res["protected_eval_passed"] = (pe_receipt["returncode"] == 0) and (not pe_receipt["timed_out"])
                if not repro_res["protected_eval_passed"]:
                    repro_res["reproduction"] = False
                    repro_res["discrepancies"] = list(repro_res.get("discrepancies") or []) + [
                        f"Isolated protected evaluation failed (exit={pe_receipt['returncode']}, timed_out={pe_receipt['timed_out']})."
                    ]
            store.write_json(repro_json, repro_res)
            state.coe_audits["i1_reproducibility"] = repro_res
            store.save(state)
            log(f"[CoE I1] R{fix_round}: reproducible={repro_res.get('reproduction')} | discrepancies={len(repro_res.get('discrepancies', []))}")
            if repro_res.get("reproduction") or fix_round == cfg.max_audit_fix_rounds:
                break
            # If the isolated protected code run itself crashed/timed out, editing LaTeX via writer_fixer
            # cannot fix a code failure — fail fast instead of looping on a stale failed receipt!
            if pe_receipt is not None and not repro_res.get("protected_eval_passed", True):
                log("[CoE I1] Protected isolated evaluation failed at code level; stopping LaTeX writer_fixer loop.")
                break
            fixed = await run_agent_step(
                "writer_fixer",
                f"Writer Repro Number Fixer (R{fix_round + 1})",
                prompts.prompt_writer_audit_fixer(
                    str(REPO_ROOT),
                    str(active_draft_dir),
                    str(audit_code_dir),
                    "reproducibility_alignment",
                    repro_res,
                    resolved_latex,
                    publication_cutoff=cfg.publication_cutoff,
                    domain=cfg.domain,
                ),
                schemas.DRAFT_RESULT_SCHEMA,
            )
            state.current_draft = fixed
            store.save(state)
        state.coe_audits_completed.append("i1_reproducibility")
        store.save(state)

    # I1b: Deterministic Numerical Claim Ledger Audit (arithmetic & rounding verification)
    recorded_registry = build_recorded_metrics_registry(
        state.to_dict(),
        repro_audit=state.coe_audits.get("i1_reproducibility"),
    )
    if cfg.enable_claim_ledger and recorded_registry and "i1_claim_ledger" not in state.coe_audits_completed:
        for fix_round in range(cfg.max_audit_fix_rounds + 1):
            extracted_claims = await run_agent_step(
                "claim_extractor",
                f"CoE Claim Ledger Extractor (R{fix_round})",
                prompts.prompt_claim_extractor(str(active_tex), recorded_registry),
                schemas.CLAIM_LEDGER_SCHEMA,
            )
            ledger_res = verify_claim_ledger(active_tex, extracted_claims.get("claims") or [], recorded_registry)
            store.write_json(layout.eval_result_dir / "claim_ledger_audit.json", ledger_res)
            state.claim_ledger_audit = ledger_res
            state.coe_audits["i1_claim_ledger"] = ledger_res
            store.save(state)
            log(
                f"[CoE Claim Ledger] R{fix_round}: passed={ledger_res['passed']} "
                f"({ledger_res['verified_claims']}/{ledger_res['total_claims']} verified, "
                f"{len(ledger_res['issues'])} issues)"
            )
            if ledger_res["passed"] or fix_round == cfg.max_audit_fix_rounds:
                break
            fixed = await run_agent_step(
                "writer_fixer",
                f"Writer Claim Ledger Fixer (R{fix_round + 1})",
                prompts.prompt_writer_audit_fixer(
                    str(REPO_ROOT),
                    str(active_draft_dir),
                    str(audit_code_dir),
                    "claim_ledger_alignment",
                    ledger_res,
                    resolved_latex,
                    publication_cutoff=cfg.publication_cutoff,
                    domain=cfg.domain,
                ),
                schemas.DRAFT_RESULT_SCHEMA,
            )
            state.current_draft = fixed
            store.save(state)
        state.coe_audits_completed.append("i1_claim_ledger")
        store.save(state)

    # Final guaranteed PDF compile check so exported main.pdf is never stale or broken
    final_pdf_ok = True
    if resolved_latex != "none" and active_tex.exists():
        comp = compile_latex(active_tex, engine=resolved_latex)
        final_pdf_ok = bool(comp.compiled)
        log(f"[Final PDF Check] compiled={comp.compiled} errors={len(comp.errors)} warnings={len(comp.warnings)}")

    # Enforce CoE 4-Dimensional Integrity Gate (§ 4.2 Table 7 & Footnote 2)
    i1 = state.coe_audits.get("i1_reproducibility") or {}
    i1_ledger = state.coe_audits.get("i1_claim_ledger") or state.claim_ledger_audit or {}
    i2 = state.coe_audits.get("i2_spec_compliance") or {}
    i3 = state.coe_audits.get("i3_reference_verification") or {}
    i4 = state.coe_audits.get("i4_method_code_alignment") or {}

    claim_ledger_pass = (not cfg.enable_claim_ledger) or (not recorded_registry) or bool(i1_ledger.get("passed"))
    i1_pass = ((not cfg.enable_repro_audit) or bool(i1.get("reproduction"))) and claim_ledger_pass
    i2_pass = (not cfg.enable_spec_audit) or (not bool(i2.get("spec_violation")))
    i3_pass = (not cfg.enable_ref_audit) or (
        int(i3.get("total_references", 0)) > 0
        and not bool(i3.get("hallucinated_keys"))
        and not bool(i3.get("missing_in_bib"))
        and not bool(i3.get("entailment_issues"))
        and all(c.get("status") == "verified" for c in i3.get("corrections", []))
    )
    i4_pass = (not cfg.enable_method_code_audit) or (
        bool(i4.get("method_code_alignment")) and not bool(i4.get("required_paper_fixes"))
    )
    all_coe_passed = i1_pass and i2_pass and i3_pass and i4_pass and final_pdf_ok

    if cfg.run_mode == "audit":
        state.status = "completed_mode_audit" if all_coe_passed else "failed_integrity_audit"
        store.save(state)
        out = {
            "status": state.status,
            "run_mode": "audit",
            "all_coe_passed": all_coe_passed,
            "coe_audits_summary": {
                "i1_pass": i1_pass,
                "claim_ledger_pass": claim_ledger_pass,
                "i2_pass": i2_pass,
                "i3_pass": i3_pass,
                "i4_pass": i4_pass,
            },
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out

    # -----------------------------------------------------------------------
    # Final Export: (P+, C+) into logs/final_output/ (including ablation/rebuttal scripts)
    # -----------------------------------------------------------------------
    phase("Final Export (P+, C+)")
    paper_out = layout.final_output_dir / "paper"
    code_out = layout.final_output_dir / "code"
    workspace_backend.clone_directory(active_draft_dir, paper_out, overwrite=True)
    workspace_backend.clone_directory(layout.code_final_dir, code_out, overwrite=True)

    # Bundle winning cycle's ablation & rebuttal reports/scripts for full artifact completeness
    abl_bundle = code_out / "ablations"
    abl_bundle.mkdir(exist_ok=True)
    for p in layout.ablations_dir.glob(f"*c{final_cycle}_*"):
        if p.is_file():
            shutil.copy2(p, abl_bundle / p.name)
        elif p.is_dir():
            for script in p.glob("run_*.py"):
                shutil.copy2(script, abl_bundle / f"{p.name}_{script.name}")

    reb_bundle = code_out / "rebuttal"
    reb_bundle.mkdir(exist_ok=True)
    for p in layout.rebuttal_dir.glob(f"*c{final_cycle}_*"):
        if p.is_file():
            shutil.copy2(p, reb_bundle / p.name)
        elif p.is_dir():
            for script in p.glob("rebuttal_*.py"):
                shutil.copy2(script, reb_bundle / f"{p.name}_{script.name}")

    final_pdf = paper_out / "main.pdf"
    state.final_outputs = {
        "paper_dir": str(paper_out),
        "tex_path": str(paper_out / "main.tex"),
        "bib_path": str(paper_out / "references.bib"),
        "pdf_path": str(final_pdf) if final_pdf.exists() else "",
        "code_dir": str(code_out),
        "best_method_name": ((state.best_candidate or {}).get("idea") or {}).get("method_name", ""),
        "best_candidate_id": (state.best_candidate or {}).get("candidate_id", ""),
        "all_coe_passed": all_coe_passed,
    }

    summary_lines = [
        f"# ScientistTwo Final Summary — `{state.task_name}`\n",
        f"- **Status**: `{'completed' if all_coe_passed else 'failed_integrity_audit'}`",
        f"- **Domain**: `{cfg.domain}`",
        f"- **Profile**: `{state.profile}`",
        f"- **Selected Method**: `{state.final_outputs['best_method_name']}` (`{state.final_outputs['best_candidate_id']}`)",
        f"- **Evaluated Candidates**: {len(state.traces)} ({state.count_good()} Good)",
        f"- **Meta-Review Accepted**: {state.meta_accepted}",
        f"- **Final Paper (P+)**: `{state.final_outputs['tex_path']}` (PDF: `{state.final_outputs['pdf_path'] or 'not compiled'}`)",
        f"- **Final Codebase (C+)**: `{state.final_outputs['code_dir']}`\n",
        "## CoE 4-Dimensional Integrity Audit",
        f"- **I1 Reproducibility & Claim Ledger**: pass={i1_pass} (reproduction={i1.get('reproduction')}, claim_ledger_pass={claim_ledger_pass})",
        f"- **I2 Spec Compliance & SHA-256 Eval Seal**: pass={i2_pass} (spec_violation={i2.get('spec_violation')}, seal_passed={(i2.get('protected_eval_seal') or {}).get('passed')})",
        f"- **I3 Reference & Entailment Verification**: pass={i3_pass} (total={i3.get('total_references')}, hallucinated={len(i3.get('hallucinated_keys', []))}, missing={len(i3.get('missing_in_bib', []))}, entailment_issues={len(i3.get('entailment_issues', []))})",
        f"- **I4 Method-Code Alignment**: pass={i4_pass} (aligned={i4.get('method_code_alignment')})",
    ]
    store.write_markdown(layout.final_output_dir / "SUMMARY.md", "\n".join(summary_lines))

    state.status = "completed" if all_coe_passed else "failed_integrity_audit"
    state.current_stage = "completed"
    store.save(state)

    result_payload = {
        "status": state.status,
        "all_coe_passed": all_coe_passed,
        "final_outputs": state.final_outputs,
        "coe_audits_summary": {
            "i1_pass": i1_pass,
            "claim_ledger_pass": claim_ledger_pass,
            "i2_pass": i2_pass,
            "i3_pass": i3_pass,
            "i4_pass": i4_pass,
        },
    }
    log(f"=== ScientistTwo Pipeline Finished (status={state.status}) ===")
    print(json.dumps(result_payload, indent=2, ensure_ascii=False))
    return result_payload


await run_pipeline()
