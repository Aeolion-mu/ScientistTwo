# ScientistTwo — Local AGY-Native Reproduction

Full local reproduction of **"ScientistTwo: Pioneering the Human Knowledge Frontier with Autonomous AI"** (Nam et al., 2026), built natively on **Antigravity (AGY)** `run_workflow` multi-agent orchestration.

## Architecture Overview

Every stage follows ScientistTwo's `Candidate -> Critic -> Refine` state machine (Listing 1, Table 1), with dual-tier model routing (`flash` / Hydrogen for lightweight planning, critics & verification; `inherit` / Neon for coding, engineering, ideation, drafting & auditing), plus configurable **Human-in-the-Loop (HITL) Discussion Gates** (`autonomy_mode="guided"` by default; set `"autonomous"` for strict zero-intervention paper mode):

- **Gate 0 (Problem & Codebase Familiarization)**: Inspects `problem.md` + `code/`, flags immutable eval files, recommends compute backend (`local` vs `ssh:<host_name>`), and surfaces clarifying questions before Stage 1.
- **Gate 1 (After Stage 1)**: Review limitations & ranked seed ideas; filter/reorder seeds, inject human hypotheses, or add constraints before coding.
- **Gate 2 (After Stage 3)**: Review all evaluated traces & `h_best`; approve, switch to another `Good` candidate, or schedule an extra guided evolution round.
- **Gate 3 (After Stage 4)**: Confirm ablation attribution & paper narrative before drafting.
- **Gate 4 (After Stage 6)**: Review PDF + peer reviews + Meta-Review verdict; decide whether to trigger Cycle 1 deep refactor or finalize via Stage 7 CoE audits.

1. **Stage 1 — Generating Novel Seed Ideas (§ 3.1)**: `Limitation Extractor` $\leftrightarrow$ `Limitation Verifier` (up to 16 rounds), followed by `Initial Idea Generator` / `Idea Generator` + `Novelty Checker` (free OpenAlex/arXiv/Crossref/Semantic Scholar APIs + AGY `search_web`), ranked descending by novelty score.
2. **Stage 2 — Evaluating Ideas: Subset to Full-Set (§ 3.2)**: `Baseline Coding Agent` reproduces `C_base` on subset; unified `A_Coder` runs `Subset Coder` $\leftrightarrow$ `Subset Critic` / `Subset Engineer` (max 2 rounds) $\rightarrow$ `Full-Set Coder` $\leftrightarrow$ `Full-Set Critic` / `Full-Set Engineer` (max 2 rounds) + immediate inline **CoE I2 Specification Compliance Filter**.
3. **Stage 3 — Idea Evolution & Selection (§ 3.3)**: Round 0 top-$N_0$ seeds; rounds $k=1..K$ combine `Idea Evolver` (exploitation from all prior Good/Bad traces) with next unevaluated seeds (exploration), terminating at $S$ Good ideas or round $K$; `Selector Agent` promotes `(h_best, E_best, C_best)` to `logs/code_final/`.
4. **Stage 4 — Ablation Studies & Refinement (§ 3.4)**: `Ablation Planner` + `Ablation Coder` isolate component gains; `Ablation Critic` verifies attribution and prunes inert/harmful parts; `Full-Set Engineer` + `Result Comparison Agent` update & re-ablate strictly superior refinements.
5. **Stage 5 — Manuscript Drafting & Simulated Peer-Review (§ 3.5)**: `Initial Drafter` (PaperOrchestra-style ICLR 2025 LaTeX + real matplotlib figures + `tectonic` PDF) $\rightarrow$ parallel multi-reviewer `Peer-Reviewer` panel (ScholarPeer-style 1–10 ICLR scale) $\leftrightarrow$ `Rebuttal Planner` + `Rebuttal Coder` + `Draft Enhancer` (early stop at $\ge 8.0$).
6. **Stage 6 — Meta-Review & Review-Driven Refinement (§ 3.6)**: `Meta-Review Agent` decides `Accept` or `Refine`; if `Refine`, `Full-Set Engineer` + `Result Comparison Agent` refine the core idea and loop back through Stage 4 & Stage 5 if strictly better.
7. **Stage 7 — CoE 4-Dimensional Integrity Audits (§ 4.2, Table 7)**:
   - **I1 Score Verification**: Independent fresh execution of `final.py` (`repro_check.json`).
   - **I2 Specification Compliance**: Diff audit against immutable `code/` (`spec_audit.json`).
   - **I3 Reference Verification**: Academic APIs + `search_web` citation audit + Writer Fixer loop.
   - **I4 Method-Code Alignment**: Section-by-section code-vs-LaTeX audit + Writer Fixer loop.

## Dual-Domain Support (`domain`: `"cs"` vs `"medical"`)

Switch seamlessly between Computer Science and Medical/Clinical research via a single parameter (`domain="cs"` default, or `domain="medical"`):

| Capability | `domain="cs"` (Default) | `domain="medical"` |
| :--- | :--- | :--- |
| **Manuscript Template** | Official ICLR 2025 (`templates/iclr2025/`) | Medical IMRaD Journal (`templates/medical_imrad/`, Structured Abstract, Vancouver/numbered `unsrtnat`, STROBE/TRIPOD+AI) |
| **Literature Search** | OpenAlex, arXiv, Crossref, Semantic Scholar + `search_web` | **PubMed (NCBI E-utilities)**, OpenAlex, Crossref, arXiv + `search_web` |
| **Peer-Review & Meta-Review** | CS/ML Personas + ICLR Area Chair (1–10 scale) | Clinical/Physiology, Biostatistics, Ethics/Reporting Personas + Associate Editor (1–10 scale) |
| **Stage 4 & Integrity Guards** | Component Ablations + CoE I1–I4 + SHA-256 Seal | Feature Attribution + Clinical Subgroup/Sensitivity Analyses + **Patient-Level Leakage Audit (`no_patient_level_leakage`)** |

## Quick Start

### 1. Install Python dependencies
```bash
uv sync --extra dev
```

### 2. Verify local environment & tests
```bash
uv run pytest
uv run python -m scientist_two.cli env-check
```

### 3. Run ScientistTwo via AGY `run_workflow`
Ask AGY (with workspace skill `.agents/skills/scientist-two/SKILL.md`):
- CS Smoke test: `workflows/scientist_two.py` with `{"task_dir": "tasks/demo_temp_scaling", "domain": "cs", "profile": "smoke"}`
- CS Full paper profile: `{"task_dir": "tasks/<your_task>", "domain": "cs", "profile": "paper"}`
- Medical / Clinical mode: `workflows/scientist_two.py` with `{"task_dir": "tasks/<your_med_task>", "domain": "medical", "profile": "fast", "autonomy_mode": "guided"}`
- CLI helpers also accept `--domain medical` (e.g., `search-papers`, `verify-refs`, `compile-pdf`).

### 4. Inspect task status & outputs
```bash
uv run python -m scientist_two.cli status tasks/demo_temp_scaling
```
Final artifacts `(P+, C+)` are exported to `tasks/<task_name>/logs/final_output/`.

## Remote Compute Registry
Optional high-CPU/RAM compute hosts can be configured in local `config/remote_hosts.json` (gitignored; copy from `config/remote_hosts.example.json`) and invoked via `execution_backend="ssh:<host_name>"` or `python -m scientist_two.cli run-remote` (`scientist_two.tools.workspace.SSHWorkspaceBackend`).

> **Note on Sandbox Enforcement**: `sandbox_mode="macos_sandbox"` is enforced structurally at the OS level inside Stage 7 `run_protected_evaluation` (restoring pristine SHA-256-sealed files into an isolated temp copy) and exposed to coding/ablation/rebuttal agents via `scientist_two.cli run-sandboxed`.
