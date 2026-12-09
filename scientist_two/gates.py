"""Human-in-the-Loop (HITL) Discussion Gates for ScientistTwo.

Implements 5 structured human-AI collaboration checkpoints:
  - Gate 0 (`gate_0_problem_brief`): Pre-flight problem & codebase familiarization before Stage 1
  - Gate 1 (`gate_1_seed_ideas`): Limitations & ranked seed ideas review before Stage 2 coding
  - Gate 2 (`gate_2_best_selection`): Full-set evaluation traces & `h_best` selection before Stage 4 ablations
  - Gate 3 (`gate_3_ablation_story`): Component ablation attribution & paper narrative before Stage 5 drafting
  - Gate 4 (`gate_4_meta_decision`): Draft + Peer-Review + Meta-Review verdict before Cycle 1 refactor or CoE finalization

At each gate, `workflows/scientist_two.py` writes a concise Markdown brief to `logs/gates/<gate_id>.md`,
checkpoints `state.pending_gate`, and exits cleanly so the coordinator can discuss options with the
human researcher, record steering via `record_human_decision(...)` (or `scientist_two.cli gate-approve`),
and resume idempotently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scientist_two.state import PipelineState, StateStore, TaskLayout, utc_now_iso


def _compact_json(obj: Any, max_len: int = 240) -> str:
    txt = json.dumps(obj, ensure_ascii=False)
    return txt if len(txt) <= max_len else txt[: max_len - 3] + "..."


def build_gate_brief(
    base_gate: str,
    scoped_gate_id: str,
    state: PipelineState,
    layout: TaskLayout,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Generate a human-readable Markdown review brief for a pending HITL gate."""
    extra = extra or {}
    lines: list[str] = [
        f"# Human Review Gate: `{scoped_gate_id}`",
        f"- **Task**: `{state.task_name}` | **Domain**: `{state.domain}` | **Profile**: `{state.profile}` | **Generated**: {utc_now_iso()}",
        "",
    ]

    if base_gate == "gate_0_problem_brief":
        pb = state.problem_brief or {}
        arch = pb.get("codebase_architecture") or {}
        comp = pb.get("estimated_compute_profile") or {}
        lines.extend([
            "## 1. Problem & Baseline Summary",
            pb.get("problem_summary", "(not available)"),
            "",
            f"- **Baseline Method**: {pb.get('baseline_method_summary', '')}",
            f"- **Datasets & Metrics**: {pb.get('datasets_and_metrics', '')}",
            f"- **Baseline Entrypoint**: `{arch.get('baseline_entrypoint', '')}`",
            f"- **Immutable Eval/Dataset Files**: `{arch.get('immutable_eval_files', [])}`",
            f"- **Key Codebase Files**: `{arch.get('key_files', [])}`",
            "",
            "## 2. Compute Recommendation",
            f"- **Recommended Backend**: `{comp.get('recommended_backend', 'local')}`",
            f"- **Estimated Runtime / Run**: {comp.get('estimated_runtime_per_run', 'unknown')}",
            f"- **Rationale**: {comp.get('rationale', '')}",
            "",
            "## 3. Initial Risks & Clarifying Questions for Human Researcher",
        ])
        for r in pb.get("initial_risks_or_ambiguities") or []:
            lines.append(f"- [Risk] {r}")
        for idx, q in enumerate(pb.get("clarifying_questions_for_human") or [], 1):
            lines.append(f"{idx}. {q}")
        lines.extend([
            "",
            "## 4. Available Actions",
            "- **Approve**: Proceed into Stage 1 (Limitation Extraction & Seed Idea Generation).",
            "- **Steer**: Add research direction preferences, hard constraints (e.g., simplicity / max components / forbidden shortcuts), or compute guidance.",
        ])

    elif base_gate == "gate_1_seed_ideas":
        lines.append(f"## 1. Extracted Methodological Limitations ({len(state.limitations)})")
        for lim in state.limitations:
            lines.append(f"- **{lim.get('id')} — {lim.get('title')}**: {lim.get('methodological_flaw')}")
            lines.append(f"  - *Opportunity*: {lim.get('opportunity_for_improvement')}")
        lines.extend(["", f"## 2. Ranked Seed Ideas ({len(state.seed_ideas)}, sorted by novelty)"])
        for idx, item in enumerate(state.seed_ideas):
            idea = item.get("idea") or {}
            lines.append(
                f"### {idx + 1}. `{idea.get('idea_id')}` — **{idea.get('method_name')}** "
                f"(Novelty: {item.get('novelty_score', 0):.1f}/10, Methodological: {item.get('is_methodological', True)})"
            )
            lines.append(f"- **Title**: {idea.get('title')}")
            lines.append(f"- **Overview**: {idea.get('overview')}")
            comps = [c.get("name", "") for c in idea.get("components") or []]
            lines.append(f"- **Components**: {', '.join(comps)}")
            lines.append(f"- **Novelty Rationale**: {item.get('novelty_rationale', '')}")
            lines.append("")
        lines.extend([
            "## 3. Available Actions",
            "- **Approve**: Proceed to Stage 2 & 3 (Baseline reproduction, Subset->Full-Set coding, Idea Evolution).",
            "- **Steer / Filter**: Keep/reorder specific seed IDs (`--select-seeds`), inject a human-proposed idea (`--inject-idea-json`), or add design constraints (`--notes` / `--constraint`).",
        ])

    elif base_gate == "gate_2_best_selection":
        best = state.best_candidate or {}
        best_idea = best.get("idea") or {}
        lines.append(f"## 1. Evaluated Candidates Summary ({len(state.traces)} total, {state.count_good()} Good)")
        lines.append("| Candidate ID | Source | Method | Stage | Verdict | Key Metrics |")
        lines.append("| :--- | :--- | :--- | :--- | :---: | :--- |")
        for tr in state.traces:
            idea = tr.get("idea") or {}
            metrics = (tr.get("result") or {}).get("metrics_summary") or {}
            lines.append(
                f"| `{tr.get('candidate_id')}` | {tr.get('source')} | {idea.get('method_name')} | "
                f"{tr.get('stage_reached')} | **{tr.get('decision')}** | `{_compact_json(metrics, 140)}` |"
            )
        lines.extend([
            "",
            "## 2. Selector's Chosen Best Method (`h_best`)",
            f"- **Candidate ID**: `{best.get('candidate_id')}`",
            f"- **Method Name**: **{best_idea.get('method_name')}** — {best_idea.get('title')}",
            f"- **Selection Rationale**: {best.get('selection_rationale', '')}",
            f"- **Codebase Path**: `{best.get('code_dir', '')}`",
            f"- **Report Path**: `{(best.get('result') or {}).get('report_path', '')}`",
            "",
            "## 3. Available Actions",
            "- **Approve**: Proceed to Stage 4 (Component-Level Ablation Studies) on `h_best`.",
            "- **Override Candidate**: Switch `h_best` to another `Good` candidate (`--override-candidate <id>`).",
            "- **Request Extra Evolution Round**: Run +1 targeted Idea Evolution round with your steering notes (`--extra-evolution --notes '...'`).",
        ])

    elif base_gate == "gate_3_ablation_story":
        best = state.best_candidate or {}
        best_idea = best.get("idea") or {}
        crit = state.ablation_critique or {}
        lines.extend([
            f"## 1. Post-Ablation Method & Attribution Check (`{best.get('candidate_id')}`)",
            f"- **Method**: **{best_idea.get('method_name')}** — {best_idea.get('title')}",
            f"- **Ablation Critic Decision**: `{crit.get('decision')}` (`attribution_clean={crit.get('attribution_clean')}`)",
            f"- **Redundant / Harmful Components**: `{crit.get('redundant_or_harmful_components', [])}`",
            f"- **Critique**: {crit.get('critique', '')}",
            "",
            f"## 2. Executed Ablation Studies ({len(state.ablation_results)})",
        ])
        for ab in state.ablation_results:
            lines.append(f"- **`{ab.get('ablation_id')}`** (success={ab.get('success')}): {ab.get('findings_summary', '')}")
            lines.append(f"  - Report: `{ab.get('report_path', '')}`")
        draft_style = "Medical IMRaD Journal Manuscript" if state.domain == "medical" else "ICLR 2025 Manuscript"
        lines.extend([
            "",
            "## 3. Available Actions",
            f"- **Approve**: Proceed to Stage 5 ({draft_style} Drafting, Figures, Simulated Peer Review & Rebuttal).",
            "- **Steer Story**: Provide framing instructions, key claims to emphasize/soften, preferred figures/tables, or required extra baselines/subgroups (`--notes` / `--constraint`).",
        ])

    elif base_gate == "gate_4_meta_decision":
        meta_res = extra.get("meta_res") or (state.meta_review_history[-1] if state.meta_review_history else {})
        cycle = extra.get("cycle", state.meta_cycle)
        avg_score = extra.get("avg_score", 0.0)
        draft_dir = layout.drafts_dir / f"cycle_{cycle}"
        lines.extend([
            f"## 1. Manuscript & Peer-Review Summary (Cycle {cycle})",
            f"- **Draft LaTeX**: `{draft_dir / 'main.tex'}`",
            f"- **Compiled PDF**: `{draft_dir / 'main.pdf'}`",
            f"- **Latest Peer-Review Average Score**: **{avg_score:.2f} / 10**",
            "",
            "## 2. Meta-Review Agent Assessment",
            f"- **Recommended Decision**: **`{meta_res.get('decision', 'Accept')}`** (Readiness: {meta_res.get('venue_readiness_score', 0)}/10)",
            f"- **Summary**: {meta_res.get('meta_summary', '')}",
            f"- **Critical Weaknesses**: {meta_res.get('critical_methodological_weaknesses', [])}",
            f"- **Strategic Critique**: {meta_res.get('meta_critique', '')}",
            "",
            "## 3. Available Actions",
            "- **Approve**: Follow the Meta-Review Agent's recommended decision.",
            "- **Override to Accept (`--override-meta Accept`)**: Skip Cycle 1 deep refactor and proceed directly to Stage 7 (CoE I1–I4 Integrity Audits & Final Export).",
            "- **Override to Refine (`--override-meta Refine --notes '...'`)**: Trigger deep method refinement with your strategic guidance, then re-run ablations & re-drafting.",
        ])

    brief_path = layout.gates_dir / f"{scoped_gate_id}.md"
    brief_path.parent.mkdir(parents=True, exist_ok=True)
    brief_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return brief_path


def format_human_guidance(state: PipelineState, gate_prefixes: list[str] | None = None) -> str:
    """Compile approved human researcher notes & constraints into a prompt injection block."""
    if not state.human_feedback:
        return ""
    blocks: list[str] = []
    for gate_id, fb in state.human_feedback.items():
        if gate_prefixes and not any(gate_id.startswith(p) for p in gate_prefixes):
            continue
        notes = (fb.get("notes") or "").strip()
        constraints = [c.strip() for c in (fb.get("constraints") or []) if str(c).strip()]
        if not notes and not constraints:
            continue
        part = [f"### Guidance from `{gate_id}` (action={fb.get('action', 'approve')})"]
        if notes:
            part.append(f"- Researcher notes: {notes}")
        for c in constraints:
            part.append(f"- Hard constraint: {c}")
        blocks.append("\n".join(part))
    if not blocks:
        return ""
    return (
        "\n## Human Researcher Guidance (HIGHEST PRIORITY — MUST FOLLOW)\n"
        + "\n\n".join(blocks)
        + "\n"
    )


def record_human_decision(
    task_dir: Path,
    gate_id: str,
    action: str = "approve",
    notes: str = "",
    constraints: list[str] | None = None,
    select_seed_ids: list[str] | None = None,
    injected_idea: dict[str, Any] | None = None,
    override_candidate_id: str | None = None,
    request_extra_evolution: bool = False,
    override_meta_decision: str | None = None,
) -> dict[str, Any]:
    """Persist human researcher's decision at a paused HITL gate and apply immediate state updates."""
    layout = TaskLayout(task_dir)
    store = StateStore(layout)
    if not layout.state_file.exists():
        raise FileNotFoundError(f"No checkpoint state found at {layout.state_file}")
    state = store.load_or_create(task_dir.name, profile="paper", resume=True)

    decision_record: dict[str, Any] = {
        "gate_id": gate_id,
        "action": action,
        "notes": notes,
        "constraints": list(constraints or []),
        "recorded_at": utc_now_iso(),
    }

    applied_mutations: list[str] = []

    # Gate 1 mutations: filter/reorder seeds and/or inject a human-authored seed idea
    if gate_id.startswith("gate_1_seed_ideas"):
        if (select_seed_ids or injected_idea) and state.evaluated_seed_indices:
            raise ValueError(
                "Cannot filter or reorder seed_ideas after Stage 2/3 evaluation has already started "
                f"(evaluated_seed_indices={state.evaluated_seed_indices})."
            )
        if select_seed_ids:
            by_id = {(x.get("idea") or {}).get("idea_id"): x for x in state.seed_ideas}
            filtered = [by_id[sid] for sid in select_seed_ids if sid in by_id]
            if not filtered:
                raise ValueError(f"None of select_seed_ids={select_seed_ids} matched existing seeds {list(by_id.keys())}")
            state.seed_ideas = filtered
            decision_record["select_seed_ids"] = select_seed_ids
            applied_mutations.append(f"filtered_seeds_to={select_seed_ids}")
        if injected_idea:
            # Prepend human-authored idea at top priority (novelty_score=10.0)
            human_entry = {
                "idea": injected_idea,
                "novelty_score": 10.0,
                "is_methodological": True,
                "retrieved_references": [],
                "novelty_rationale": "Human researcher-injected priority hypothesis at Gate 1.",
            }
            state.seed_ideas.insert(0, human_entry)
            decision_record["injected_idea_id"] = injected_idea.get("idea_id")
            applied_mutations.append(f"injected_human_idea={injected_idea.get('idea_id')}")

    # Gate 2 mutations: override best candidate OR request an extra guided evolution round
    if gate_id.startswith("gate_2_best_selection"):
        if override_candidate_id:
            good = state.good_traces()
            chosen = next((t for t in good if t.get("candidate_id") == override_candidate_id), None)
            if chosen is None:
                raise ValueError(
                    f"override_candidate_id='{override_candidate_id}' not found in Good candidates: "
                    f"{[t.get('candidate_id') for t in good]}"
                )
            store.promote_to_code_final(Path(chosen["code_dir"]))
            state.best_candidate = {
                "candidate_id": chosen["candidate_id"],
                "idea": chosen["idea"],
                "result": chosen["result"],
                "code_dir": str(layout.code_final_dir),
                "selection_rationale": f"Human researcher override at {gate_id}: {notes or 'selected manually'}",
            }
            decision_record["override_candidate_id"] = override_candidate_id
            applied_mutations.append(f"overrode_best_candidate={override_candidate_id}")
        if request_extra_evolution:
            state.extra_evolution_rounds += 1
            state.extra_evolution_rounds_pending += 1
            # Clear best_candidate so Stage 3 re-selects after the extra evolution round;
            # do NOT mark gate_2 as permanently approved so human reviews the new result too!
            state.best_candidate = None
            decision_record["request_extra_evolution"] = True
            applied_mutations.append(f"scheduled_extra_evolution_round_total={state.extra_evolution_rounds}")

    # Gate 4 mutations: override Meta-Review Accept vs Refine
    if gate_id.startswith("gate_4_meta_decision") and override_meta_decision:
        if override_meta_decision not in ("Accept", "Refine"):
            raise ValueError("override_meta_decision must be 'Accept' or 'Refine'.")
        decision_record["override_meta_decision"] = override_meta_decision
        applied_mutations.append(f"override_meta_decision={override_meta_decision}")

    state.human_feedback[gate_id] = decision_record
    if not (gate_id.startswith("gate_2_best_selection") and request_extra_evolution):
        if gate_id not in state.approved_gates:
            state.approved_gates.append(gate_id)
    if state.pending_gate == gate_id:
        state.pending_gate = None
    state.status = "running"
    store.save(state)

    return {
        "task_name": state.task_name,
        "gate_id": gate_id,
        "action": action,
        "applied_mutations": applied_mutations,
        "approved_gates": state.approved_gates,
        "pending_gate": state.pending_gate,
    }
