---
name: scientist-two
description: >-
  Run the full ScientistTwo autonomous scientific discovery workflow (6 stages + CoE 4-dimensional
  integrity audits + Human-in-the-Loop Gate 0-4 discussion checkpoints) on a target research
  problem + baseline codebase using AGY `run_workflow`.
---

# ScientistTwo Collaborative Research Workflow (HITL + Autonomous)

Use this skill whenever the user wants to run ScientistTwo to discover a novel methodological
improvement over a baseline paper/codebase and produce a publication-ready ICLR 2025 LaTeX/PDF
paper (`P+`) plus verified reproducible codebase (`C+`).

## Task Folder Convention

Prepare a task directory under `tasks/<task_name>/` containing:
- `problem.md` — Reference SOTA paper description, problem statement, datasets, and metrics.
- `code/` — Unmodified original SOTA baseline codebase.

## Default Mode: Human-in-the-Loop (`autonomy_mode: "guided"`)

By default, ScientistTwo pauses cleanly at **5 structured human discussion gates** so you and
the user stay aligned before investing heavy compute:

1. **Gate 0 (`gate_0_problem_brief`)** — Before Stage 1: familiarizes with `problem.md` + `code/`, flags immutable eval files & compute backend recommendation (`local` vs `ssh:<host_name>`), and poses clarifying questions.
2. **Gate 1 (`gate_1_seed_ideas`)** — After Stage 1: reviews extracted limitations & novelty-ranked seed ideas; user can filter/reorder seeds, inject their own hypothesis, or set hard design constraints.
3. **Gate 2 (`gate_2_best_selection`)** — After Stage 3: reviews all evaluated `Good`/`Bad` traces and `h_best`; user can approve, switch to another `Good` candidate, or schedule an extra guided evolution round.
4. **Gate 3 (`gate_3_ablation_story_c{cycle}`)** — After Stage 4: confirms component attribution & locks the paper's narrative/figures/baselines before drafting.
5. **Gate 4 (`gate_4_meta_decision_c{cycle}`)** — After Stage 6: reviews compiled PDF, peer-review trajectory, and Meta-Review `Accept`/`Refine` verdict; user decides whether to trigger Cycle 1 deep refactor or proceed straight to Stage 7 CoE I1–I4 audits.

### Coordinator Protocol for Guided Runs
1. Launch `run_workflow`:
   - `ScriptPath`: `<repo_root>/workflows/scientist_two.py`
   - `Args`: `{"task_dir": "tasks/<task_name>", "profile": "paper", "autonomy_mode": "guided", "resume": true}`
2. Whenever the workflow returns `{"status": "awaiting_human_review", "pending_gate": "...", "brief_path": "..."}`:
   - Read `brief_path` (or run `.venv/bin/python -m scientist_two.cli gate-show tasks/<task_name>`).
   - Present a crisp summary + concrete options/questions to the user and discuss interactively.
3. Once the user confirms or provides steering:
   - Record the decision via CLI:
     ```bash
     .venv/bin/python -m scientist_two.cli gate-approve tasks/<task_name> \
       --action steer --notes "<user guidance>" --constraint "<hard constraint>"
     ```
     (Optional flags: `--select-seeds`, `--inject-idea-json`, `--override-candidate`, `--extra-evolution`, `--override-meta Accept|Refine`.)
   - Immediately resume `run_workflow` with `"resume": true`!

## Domain Switching (`domain`: `"cs"` vs `"medical"`)

Switch freely between Computer Science / ML and Clinical / Biomedical research modes with a single parameter in `Args`:
- **`"domain": "cs"` (default)** — Original ScientistTwo CS/ML conference mode: official ICLR 2025 LaTeX template (`templates/iclr2025/`), OpenAlex/arXiv/Crossref/S2 search, CS methodology/experiments/clarity peer-review personas, ICLR 1–10 scale.
- **`"domain": "medical"`** — Clinical & Biomedical research mode: Medical IMRaD journal LaTeX template (`templates/medical_imrad/`, Structured Abstract + STROBE/TRIPOD+AI alignment + Vancouver numbered citations), **NCBI PubMed E-utilities** prioritized search (`--domain medical`), strict **patient-level / subject-wise leakage checks** (`no_patient_level_leakage`), biostatistics + clinical/physiology peer-review panel, subgroup/sensitivity ablations, and Associate Editor Meta-Review.

Example `Args` for a medical task:
```json
{"task_dir": "tasks/<medical_task>", "domain": "medical", "profile": "fast", "autonomy_mode": "guided", "resume": true}
```

## Modular Run Modes (`run_mode`) — Save Tokens Before Full Runs

Instead of running the entire end-to-end pipeline immediately, pass `"run_mode"` in `Args`:
- `"ideate"` — Run Gate 0 + Stage 1 (limitations + novelty-ranked seed ideas) only. Best low-cost starting point!
- `"screen"` — Run Stage 2 & 3 (baseline + subset->full-set + evolution + best selection) on ranked seeds.
- `"ablate"` — Run Stage 4 component ablation & attribution critic on existing `logs/code_final/`.
- `"review"` — Run Stage 5 & 6 (ScholarPeer structured review + rebuttal + Meta-Review) on an existing draft (`existing_draft_dir` or `logs/drafts/cycle_0/`).
- `"audit"` — Run Stage 7 CoE audits (I2 SHA-256 Eval Seal + Spec -> I4 Method-Code -> I3 Ref/Entailment -> I1 Repro + Claim Ledger) on an existing draft & codebase.
- `"full"` (default) — Complete Gate 0 -> Stage 1..7 -> Final Export.

## Advanced Integrity & Plugin Options (`Args` / `overrides`)
- `"domain"`: `"cs"` (default, ICLR 2025 CS/ML mode) or `"medical"` (IMRaD medical journal + PubMed + biostatistics/clinical review + patient-level leakage guard).
- `"review_protocol"`: `"scholarpeer"` (default in `paper`/`fast`: structured claim decomposition + cutoff-filtered prior work timeline + novelty/technical Q&A + entailment check) or `"standard"`.
- `"publication_cutoff"`: Optional ISO date (`"YYYY-MM"` or `"YYYY-MM-DD"`) excluding post-cutoff papers to prevent temporal leakage.
- `"sandbox_mode"`: `"none"` (default), `"macos_sandbox"` (native macOS Seatbelt restricting writes & blocking network while preserving Apple MPS GPU), or `"auto"`.
- `"writer_backend"`: `"native"` (default AGY + Tectonic) or `"paper_orchestra"` (optional official `google-research/paper-orchestra` plugin; set `paper_orchestra_dir` or `PAPER_ORCHESTRA_DIR`).

## Fully Autonomous Mode (Original Paper Setting)
Pass `"autonomy_mode": "autonomous"` in `Args` to run Stages 1–7 end-to-end without pausing.

### Available Profiles
- `"paper"` — Exact Appendix A.2 budgets.
- `"fast"` — Reduced local experiment budget for medium-size tasks.
- `"smoke"` — Minimal end-to-end verification across all stages + CoE audits.

### Checking Progress & Outputs
- Inspect status anytime: `.venv/bin/python -m scientist_two.cli status tasks/<task_name>`
- Inspect current gate brief: `.venv/bin/python -m scientist_two.cli gate-show tasks/<task_name>`
- Verify SHA-256 protected eval seal: `.venv/bin/python -m scientist_two.cli verify-seal <candidate_dir> --task-dir tasks/<task_name>`
- Verify numerical claim ledger: `.venv/bin/python -m scientist_two.cli verify-claims <tex_path> <claims.json> --task-dir tasks/<task_name>`
- Export PaperOrchestra raw materials bundle: `.venv/bin/python -m scientist_two.cli export-paper-orchestra tasks/<task_name> --out <dir>`
- Final outputs (`P+`, `C+`, `SUMMARY.md`): `tasks/<task_name>/logs/final_output/`
