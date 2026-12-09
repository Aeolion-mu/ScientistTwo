"""Configuration profiles, model tier routing, and execution backend settings.

Hyperparameter defaults in the `paper` profile follow Appendix A.2 of:
"ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI" (Nam et al., 2026).

Note on ModelRouting: Appendix A.2 used Gemini Flash for all non-coding agents and Claude Opus
for coding/ablation/rebuttal/draft-enhancer agents. Here we intentionally route complex synthesis
roles (limitation extraction, idea generation/evolution, initial drafting, meta-review, and code
audits) to the strong tier (`inherit` = Neon) while keeping verification, critics, planners, and
comparators on the fast tier (`flash` = Hydrogen). All role tiers are configurable via `models`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelRouting:
    """Dual-tier model routing for AGY run_workflow `agent(..., model=...)`.

    Maps simple / verification / planning / critic tasks to the fast tier (`flash`, i.e., Hydrogen),
    and complex coding / synthesis / drafting / auditing tasks to the strong tier (`inherit` / `pro`, i.e., Neon).
    """

    fast: str = "flash"
    strong: str = "inherit"

    # Gate 0: Problem Familiarization (HITL)
    problem_familiarizer: str = "strong"

    # Stage 1: Seed Ideation
    limitation_extractor: str = "strong"
    limitation_verifier: str = "fast"
    initial_idea_generator: str = "strong"
    idea_generator: str = "strong"
    novelty_checker: str = "fast"

    # Stage 2: Idea Evaluation (A_Coder)
    baseline_coder: str = "strong"
    subset_coder: str = "strong"
    subset_critic: str = "fast"
    subset_engineer: str = "strong"
    fullset_coder: str = "strong"
    fullset_critic: str = "fast"
    fullset_engineer: str = "strong"

    # Stage 3: Idea Evolution & Selection
    idea_evolver: str = "strong"
    selector: str = "fast"

    # Stage 4: Ablation Studies & Refinement
    ablation_planner: str = "fast"
    ablation_coder: str = "strong"
    ablation_critic: str = "fast"
    result_comparator: str = "fast"

    # Stage 5: Manuscript Drafting & Peer Review (ScholarPeer structured protocol)
    initial_drafter: str = "strong"
    review_extractor: str = "fast"
    review_investigator: str = "fast"
    peer_reviewer: str = "fast"
    rebuttal_planner: str = "fast"
    rebuttal_coder: str = "strong"
    draft_enhancer: str = "strong"

    # Stage 6: Meta-Review
    meta_reviewer: str = "strong"

    # CoE Integrity Audits & Refinement Agents
    claim_extractor: str = "fast"
    repro_auditor: str = "strong"
    spec_auditor: str = "strong"
    ref_auditor: str = "fast"
    method_code_auditor: str = "strong"
    writer_fixer: str = "strong"

    def resolve(self, agent_key: str) -> str:
        tier = getattr(self, agent_key, "strong")
        if tier == "fast":
            return self.fast
        if tier == "strong":
            return self.strong
        return tier


VALID_DOMAINS = ("cs", "medical")
VALID_RUN_MODES = ("full", "ideate", "screen", "ablate", "review", "audit")
VALID_REVIEW_PROTOCOLS = ("scholarpeer", "standard")
VALID_SANDBOX_MODES = ("none", "macos_sandbox", "auto")
VALID_WRITER_BACKENDS = ("native", "paper_orchestra")


@dataclass
class PipelineConfig:
    """Full pipeline configuration for ScientistTwo."""

    profile: str = "paper"

    # Research domain mode (freely switchable per run/task):
    #   "cs": Original ScientistTwo computer-science / ML conference mode (ICLR 2025 template, CS venues)
    #   "medical": Clinical / biomedical / physiological research mode (IMRaD template, PubMed search,
    #              patient-level leakage guards, biostatistics + clinical peer-review panel, STROBE/TRIPOD)
    domain: str = "cs"

    # Modular execution mode (inspired by scientisttwo-skill):
    #   "full": End-to-end Gate 0 -> Stage 1..7 -> Final Export
    #   "ideate": Gate 0 + Stage 1 (limitations + novelty-ranked seeds) only
    #   "screen": Stage 2 & 3 (baseline + subset->full-set + evolution + best selection)
    #   "ablate": Stage 4 (component ablation & attribution critic) on existing code_final/
    #   "review": Stage 5 & 6 (draft/review existing draft + ScholarPeer + rebuttal + meta-review)
    #   "audit": Stage 7 (CoE I2 seal/spec -> I4 method-code -> I3 ref/entailment -> I1 claim ledger/repro)
    run_mode: str = "full"

    # Stage 1: Limitations & Seed Ideas (Appendix A.2)
    max_limitation_rounds: int = 16
    n_seed_ideas: int = 8
    novelty_reference_papers: int = 2
    publication_cutoff: str | None = None  # Optional ISO date (YYYY-MM or YYYY-MM-DD) preventing temporal leakage

    # Stage 2: Subset-to-Full-Set Evaluation (Appendix A.2)
    max_eng_rounds: int = 2
    enable_inline_spec_filter: bool = True
    enable_eval_seal: bool = True
    restore_protected_eval: bool = True

    # Stage 3: Evolution & Exploration/Exploitation (Section 3.3 & Appendix A.2)
    n0_initial_seeds: int = 2
    n_evolved_per_round: int = 1
    n_seed_per_round: int = 1
    max_evolution_rounds: int = 4
    target_good_ideas: int = 4
    parallel_candidates: bool = True

    # Stage 4: Ablation Studies (Section 3.4 & Appendix A.2, B)
    n_ablation_plans: int = 5
    max_ablation_refinements: int = 1
    parallel_ablations: bool = True

    # Stage 5: Drafting & Simulated Peer Review (Section 3.5 & Appendix A.2)
    writer_backend: str = "native"  # "native" (AGY + Tectonic) or "paper_orchestra" (official upstream plugin)
    paper_orchestra_dir: str | None = None
    paper_orchestra_python: str | None = None
    paper_orchestra_use_plotting: bool = True
    review_protocol: str = "scholarpeer"  # "scholarpeer" (structured decomposition + cutoff search + Q&A) or "standard"
    n_reviewers: int = 3
    max_peer_review_rounds: int = 2
    peer_review_accept_threshold: float = 8.0
    max_rebuttal_tasks: int = 3
    parallel_reviewers: bool = True

    # Stage 6: Meta-Review (Section 3.6 & Appendix A.2)
    max_meta_review_refinements: int = 1

    # CoE 4-Dimensional Integrity Audit (Section 4.2, Table 7)
    enable_repro_audit: bool = True
    enable_spec_audit: bool = True
    enable_ref_audit: bool = True
    enable_method_code_audit: bool = True
    enable_claim_ledger: bool = True
    max_audit_fix_rounds: int = 2

    # Execution & Tooling
    execution_backend: str = "local"  # "local" or "ssh:<host_name>"
    sandbox_mode: str = "none"  # "none", "macos_sandbox", or "auto"
    latex_engine: str = "auto"  # "auto" (tectonic -> pdflatex), "tectonic", "pdflatex", "none"
    command_timeout_sec: int = 600
    resume: bool = True

    # Human-in-the-Loop (HITL) Interactive Discussion Gates
    # "guided": pause at enabled human_gates for human-AI discussion before resuming
    # "autonomous": original ScientistTwo paper mode (zero mid-pipeline pauses)
    autonomy_mode: str = "guided"
    human_gates: list[str] = field(
        default_factory=lambda: [
            "gate_0_problem_brief",
            "gate_1_seed_ideas",
            "gate_2_best_selection",
            "gate_3_ablation_story",
            "gate_4_meta_decision",
        ]
    )

    models: ModelRouting = field(default_factory=ModelRouting)

    def __post_init__(self) -> None:
        if self.domain not in VALID_DOMAINS:
            raise ValueError(f"Invalid domain '{self.domain}'. Expected one of: {VALID_DOMAINS}")
        if self.run_mode not in VALID_RUN_MODES:
            raise ValueError(f"Invalid run_mode '{self.run_mode}'. Expected one of: {VALID_RUN_MODES}")
        if self.review_protocol not in VALID_REVIEW_PROTOCOLS:
            raise ValueError(f"Invalid review_protocol '{self.review_protocol}'. Expected one of: {VALID_REVIEW_PROTOCOLS}")
        if self.sandbox_mode not in VALID_SANDBOX_MODES:
            raise ValueError(f"Invalid sandbox_mode '{self.sandbox_mode}'. Expected one of: {VALID_SANDBOX_MODES}")
        if self.writer_backend not in VALID_WRITER_BACKENDS:
            raise ValueError(f"Invalid writer_backend '{self.writer_backend}'. Expected one of: {VALID_WRITER_BACKENDS}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        data = dict(data)
        models_data = data.pop("models", None)
        models = ModelRouting(**models_data) if isinstance(models_data, dict) else ModelRouting()
        return cls(**data, models=models)


def get_profile_config(profile: str = "paper", overrides: dict[str, Any] | None = None) -> PipelineConfig:
    """Return a named configuration profile with optional field overrides.

    Profiles:
      - `paper`: Exact Appendix A.2 configuration from ScientistTwo.
      - `fast`: Balanced medium budget for real local experiments.
      - `smoke`: Minimal end-to-end verification exercising all 6 stages + 4 CoE audits quickly.
    """
    if profile == "paper":
        cfg = PipelineConfig(profile="paper")
    elif profile == "fast":
        cfg = PipelineConfig(
            profile="fast",
            max_limitation_rounds=4,
            n_seed_ideas=4,
            novelty_reference_papers=2,
            max_eng_rounds=2,
            n0_initial_seeds=1,
            n_evolved_per_round=1,
            n_seed_per_round=1,
            max_evolution_rounds=2,
            target_good_ideas=2,
            n_ablation_plans=3,
            max_ablation_refinements=1,
            n_reviewers=3,
            max_peer_review_rounds=2,
            peer_review_accept_threshold=8.0,
            max_rebuttal_tasks=2,
            max_meta_review_refinements=1,
        )
    elif profile == "smoke":
        cfg = PipelineConfig(
            profile="smoke",
            max_limitation_rounds=2,
            n_seed_ideas=2,
            novelty_reference_papers=2,
            max_eng_rounds=1,
            n0_initial_seeds=1,
            n_evolved_per_round=1,
            n_seed_per_round=1,
            max_evolution_rounds=1,
            target_good_ideas=2,
            parallel_candidates=False,
            n_ablation_plans=2,
            max_ablation_refinements=1,
            parallel_ablations=False,
            review_protocol="standard",
            n_reviewers=2,
            max_peer_review_rounds=1,
            peer_review_accept_threshold=8.0,
            max_rebuttal_tasks=1,
            parallel_reviewers=True,
            max_meta_review_refinements=1,
            max_audit_fix_rounds=1,
        )
    else:
        raise ValueError(f"Unknown profile '{profile}'. Expected one of: paper, fast, smoke.")

    if overrides:
        base = cfg.to_dict()
        for k, v in overrides.items():
            if k == "models" and isinstance(v, dict):
                base["models"].update(v)
            elif k in base:
                base[k] = v
            else:
                raise ValueError(f"Unknown config override key: {k}")
        cfg = PipelineConfig.from_dict(base)
    return cfg


def load_remote_hosts(repo_root: Path | None = None) -> dict[str, Any]:
    """Load remote compute host definitions from config/remote_hosts.json (fallback to example template)."""
    root = repo_root or Path(__file__).resolve().parent.parent
    hosts_path = root / "config" / "remote_hosts.json"
    if hosts_path.exists():
        return json.loads(hosts_path.read_text(encoding="utf-8"))
    example_path = root / "config" / "remote_hosts.example.json"
    if example_path.exists():
        return json.loads(example_path.read_text(encoding="utf-8"))
    return {"default_backend": "local", "hosts": {}}
