"""Persistent state, checkpoint/resume manager, and Appendix C directory layout.

Directory layout per task mirrors ScientistTwo Appendix C (pp. 47-50):
  tasks/<task_name>/
    problem.md                        # Input problem / reference paper summary
    code/                             # Original unmodified SOTA baseline codebase
    logs/
      state.json                      # Full resumable pipeline state
      traces.jsonl                    # Append-only execution traces R_k
      limitations/                    # Stage 1a limitation artifacts
      ideas/                          # Stage 1b seed ideas + Stage 3 evolved ideas
      baseline/                       # Stage 2a reproduced subset baseline (C_base, E_base)
      runs/                           # Stage 2b-2c isolated candidate experiment workspaces
      code_final/                     # Selected & refined final codebase (final.py)
      ablations/                      # Stage 4 ablation scripts & reports
      drafts/                         # Stage 5 ICLR 2025 LaTeX drafts & compiled PDFs
      rebuttal/                       # Stage 5 rebuttal experiment scripts & reports
      eval_result/                    # CoE Integrity Audit outputs (repro_check.json, etc.)
      final_output/                   # Exported P+ (paper.pdf, main.tex) & C+ (code/)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TaskLayout:
    """Resolved paths for a ScientistTwo task workspace."""

    task_dir: Path

    @property
    def problem_file(self) -> Path:
        return self.task_dir / "problem.md"

    @property
    def original_code_dir(self) -> Path:
        return self.task_dir / "code"

    @property
    def logs_dir(self) -> Path:
        return self.task_dir / "logs"

    @property
    def state_file(self) -> Path:
        return self.logs_dir / "state.json"

    @property
    def traces_file(self) -> Path:
        return self.logs_dir / "traces.jsonl"

    @property
    def limitations_dir(self) -> Path:
        return self.logs_dir / "limitations"

    @property
    def ideas_dir(self) -> Path:
        return self.logs_dir / "ideas"

    @property
    def baseline_dir(self) -> Path:
        return self.logs_dir / "baseline"

    @property
    def runs_dir(self) -> Path:
        return self.logs_dir / "runs"

    @property
    def code_final_dir(self) -> Path:
        return self.logs_dir / "code_final"

    @property
    def ablations_dir(self) -> Path:
        return self.logs_dir / "ablations"

    @property
    def drafts_dir(self) -> Path:
        return self.logs_dir / "drafts"

    @property
    def rebuttal_dir(self) -> Path:
        return self.logs_dir / "rebuttal"

    @property
    def eval_result_dir(self) -> Path:
        return self.logs_dir / "eval_result"

    @property
    def gates_dir(self) -> Path:
        return self.logs_dir / "gates"

    @property
    def final_output_dir(self) -> Path:
        return self.logs_dir / "final_output"

    def ensure_dirs(self) -> None:
        # Note: code_final is intentionally NOT pre-created empty to keep promote_to_code_final clean
        for d in [
            self.logs_dir,
            self.limitations_dir,
            self.ideas_dir,
            self.baseline_dir,
            self.runs_dir,
            self.ablations_dir,
            self.drafts_dir,
            self.rebuttal_dir,
            self.eval_result_dir,
            self.gates_dir,
            self.final_output_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class PipelineState:
    """Resumable checkpoint state across all 6 stages and CoE audits."""

    task_name: str
    profile: str
    domain: str = "cs"
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    status: str = "initialized"  # initialized | running | awaiting_human_review | completed | terminated_* | failed_*
    current_stage: str = "init"

    # Human-in-the-Loop (HITL) Gate Tracking
    problem_brief: dict[str, Any] | None = None
    pending_gate: str | None = None
    approved_gates: list[str] = field(default_factory=list)
    human_feedback: dict[str, dict[str, Any]] = field(default_factory=dict)
    extra_evolution_rounds: int = 0
    extra_evolution_rounds_pending: int = 0

    # Protected Evaluation Seal (SHA-256 of immutable baseline eval/dataset files)
    protected_eval_hashes: dict[str, str] = field(default_factory=dict)

    # Stage 1
    limitations: list[dict[str, Any]] = field(default_factory=list)
    limitation_rounds_done: int = 0
    last_limitation_feedback: str | None = None
    limitations_accepted: bool = False
    seed_ideas: list[dict[str, Any]] = field(default_factory=list)  # sorted descending by novelty_score
    seed_ideas_done: bool = False

    # Stage 2a
    baseline_result: dict[str, Any] | None = None

    # Stage 2 & 3: Evaluation traces & evolution
    evaluated_seed_indices: list[int] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    evolution_round_completed: int = -1  # -1 = none, 0 = round 0 done, k = round k done
    best_candidate: dict[str, Any] | None = None  # {candidate_id, idea, result, code_dir, selection_rationale}

    # Stage 4: Ablation Studies
    meta_cycle: int = 0
    ablation_done_for_cycle: int = -1
    ablation_round_done_by_cycle: dict[str, int] = field(default_factory=dict)
    ablation_plans: list[dict[str, Any]] = field(default_factory=list)
    ablation_results: list[dict[str, Any]] = field(default_factory=list)
    ablation_critique: dict[str, Any] | None = None

    # Stage 5: Drafting & Peer Review
    draft_initial_done_for_cycle: int = -1
    peer_review_round_done_by_cycle: dict[str, int] = field(default_factory=dict)
    draft_done_for_cycle: int = -1
    current_draft: dict[str, Any] | None = None
    scholarpeer_contexts_by_cycle: dict[str, dict[str, Any]] = field(default_factory=dict)
    peer_review_history: list[dict[str, Any]] = field(default_factory=list)
    rebuttal_results_by_cycle: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # Stage 6: Meta-Review
    meta_review_history: list[dict[str, Any]] = field(default_factory=list)
    meta_accepted: bool = False
    meta_stage_done: bool = False
    previous_cycle_snapshot: dict[str, Any] | None = None

    # CoE 4-Dimensional Integrity Audits & Deterministic Claim Ledger
    coe_audits: dict[str, Any] = field(default_factory=dict)
    coe_audits_completed: list[str] = field(default_factory=list)
    claim_ledger_audit: dict[str, Any] | None = None

    # Final Export
    final_outputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "profile": self.profile,
            "domain": self.domain,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "current_stage": self.current_stage,
            "problem_brief": self.problem_brief,
            "pending_gate": self.pending_gate,
            "approved_gates": self.approved_gates,
            "human_feedback": self.human_feedback,
            "extra_evolution_rounds": self.extra_evolution_rounds,
            "extra_evolution_rounds_pending": self.extra_evolution_rounds_pending,
            "protected_eval_hashes": self.protected_eval_hashes,
            "limitations": self.limitations,
            "limitation_rounds_done": self.limitation_rounds_done,
            "last_limitation_feedback": self.last_limitation_feedback,
            "limitations_accepted": self.limitations_accepted,
            "seed_ideas": self.seed_ideas,
            "seed_ideas_done": self.seed_ideas_done,
            "baseline_result": self.baseline_result,
            "evaluated_seed_indices": self.evaluated_seed_indices,
            "traces": self.traces,
            "evolution_round_completed": self.evolution_round_completed,
            "best_candidate": self.best_candidate,
            "meta_cycle": self.meta_cycle,
            "ablation_done_for_cycle": self.ablation_done_for_cycle,
            "ablation_round_done_by_cycle": self.ablation_round_done_by_cycle,
            "ablation_plans": self.ablation_plans,
            "ablation_results": self.ablation_results,
            "ablation_critique": self.ablation_critique,
            "draft_initial_done_for_cycle": self.draft_initial_done_for_cycle,
            "peer_review_round_done_by_cycle": self.peer_review_round_done_by_cycle,
            "draft_done_for_cycle": self.draft_done_for_cycle,
            "current_draft": self.current_draft,
            "scholarpeer_contexts_by_cycle": self.scholarpeer_contexts_by_cycle,
            "peer_review_history": self.peer_review_history,
            "rebuttal_results_by_cycle": self.rebuttal_results_by_cycle,
            "meta_review_history": self.meta_review_history,
            "meta_accepted": self.meta_accepted,
            "meta_stage_done": self.meta_stage_done,
            "previous_cycle_snapshot": self.previous_cycle_snapshot,
            "coe_audits": self.coe_audits,
            "coe_audits_completed": self.coe_audits_completed,
            "claim_ledger_audit": self.claim_ledger_audit,
            "final_outputs": self.final_outputs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def good_traces(self) -> list[dict[str, Any]]:
        return [t for t in self.traces if t.get("decision") == "Good"]

    def count_good(self) -> int:
        return len(self.good_traces())


class StateStore:
    """Atomic JSON checkpointing and trace logging for a task."""

    def __init__(self, layout: TaskLayout) -> None:
        self.layout = layout
        self.layout.ensure_dirs()

    def load_or_create(
        self,
        task_name: str,
        profile: str,
        resume: bool = True,
        domain: str = "cs",
    ) -> PipelineState:
        if resume and self.layout.state_file.exists():
            data = json.loads(self.layout.state_file.read_text(encoding="utf-8"))
            return PipelineState.from_dict(data)
        state = PipelineState(task_name=task_name, profile=profile, domain=domain)
        self.save(state)
        return state

    def save(self, state: PipelineState) -> None:
        state.updated_at = utc_now_iso()
        payload = json.dumps(state.to_dict(), indent=2, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(self.layout.state_file.parent),
            prefix=".state_",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_f.write(payload)
            tmp_path = Path(tmp_f.name)
        tmp_path.replace(self.layout.state_file)

    def append_trace(self, trace: dict[str, Any]) -> None:
        with self.layout.traces_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")

    def write_json(self, path: Path, payload: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def write_markdown(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def promote_to_code_final(self, source_dir: Path) -> Path:
        """Atomically stage and swap a validated candidate workspace into logs/code_final."""
        dst = self.layout.code_final_dir
        token = uuid.uuid4().hex[:8]
        staging = self.layout.logs_dir / f".code_final_staging_{token}"
        shutil.copytree(source_dir, staging, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"))
        if dst.exists():
            if any(dst.iterdir()):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                backup = self.layout.logs_dir / f"code_final_prev_{ts}_{token}"
                shutil.move(str(dst), str(backup))
            else:
                shutil.rmtree(dst)
        staging.rename(dst)
        return dst
