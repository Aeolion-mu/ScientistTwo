"""Prompt builders for all specialized agents in ScientistTwo.

Each prompt mirrors the corresponding agent's role, input/output contracts, and scientific
rigor requirements described in Sections 3.1-3.6, Section 4.2, Appendix B, and Appendix C.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENV_PY = _REPO_ROOT / ".venv" / "bin" / "python"
PYTHON_BIN = str(_VENV_PY) if _VENV_PY.exists() else "python3"


def _j(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _cli(repo_root: str, subcmd: str) -> str:
    return f'cd "{repo_root}" && "{PYTHON_BIN}" -m scientist_two.cli {subcmd}'


def _guidance_block(human_guidance: str) -> str:
    return f"\n{human_guidance.strip()}\n" if human_guidance and human_guidance.strip() else ""


def _domain_flag(domain: str) -> str:
    return " --domain medical" if domain == "medical" else ""


def _medical_block(domain: str, text: str) -> str:
    if domain != "medical" or not text.strip():
        return ""
    return f"\n{text.strip()}\n"


def _sandbox_instruction(repo_root: str, workdir: str, sandbox_mode: str) -> str:
    if not sandbox_mode or sandbox_mode == "none":
        return ""
    return (
        f"\n**Sandbox Execution Policy (`sandbox_mode={sandbox_mode}`)**: Execute benchmark/experiment scripts "
        f"inside the OS sandbox via:\n"
        f"`{_cli(repo_root, f'run-sandboxed --cwd \"{workdir}\" --mode {sandbox_mode} --cmd \"{PYTHON_BIN} <script.py>\"')}`\n"
    )


def _remote_execution_instruction(
    repo_root: str,
    workdir: str,
    execution_backend: str,
    remote_subdir: str,
) -> str:
    if not execution_backend or execution_backend == "local":
        return ""
    host_name = execution_backend.split(":", 1)[1] if execution_backend.startswith("ssh:") else execution_backend
    return (
        f"\n**Remote SSH Compute Backend (`execution_backend={execution_backend}`)**: Execute heavy benchmark scripts "
        f"on remote host `{host_name}` (automatically syncing workspace & outputs) via:\n"
        f"`{_cli(repo_root, f'run-remote --host \"{host_name}\" --local-dir \"{workdir}\" --remote-subdir \"{remote_subdir}\" --cmd \"python3 <script.py>\"')}`\n"
    )


def _exec_policy_block(
    repo_root: str,
    workdir: str,
    sandbox_mode: str = "none",
    execution_backend: str = "local",
    remote_subdir: str = "run",
) -> str:
    rr = repo_root or str(_REPO_ROOT)
    if execution_backend and execution_backend != "local":
        return _remote_execution_instruction(rr, workdir, execution_backend, remote_subdir)
    return _sandbox_instruction(rr, workdir, sandbox_mode)


# ---------------------------------------------------------------------------
# Gate 0: Problem & Codebase Familiarization (HITL)
# ---------------------------------------------------------------------------

def prompt_problem_familiarizer(
    problem_path: str,
    code_dir: str,
    remote_hosts_summary: str,
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        """**Medical / Clinical Domain Checklist (`domain="medical"`)**:
- Identify the patient/subject identifier column (`patient_id`, `subject_id`, etc.) and verify whether train/val/test splitting is strictly **subject-wise / patient-level** (flag event-level or window-level random splitting as a CRITICAL data-leakage risk).
- Note key clinical endpoints, physiological signal channels (e.g., SpO2, PSG airflow/effort), potential confounders (age, sex, BMI, sleep stage, body position, comorbidities), and cohort/event imbalance.
- Confirm whether data are de-identified and flag any ethics/IRB or clinical-reporting (STROBE / TRIPOD+AI) requirements.""",
    )
    return f"""You are the **Problem Familiarization Agent** (Gate 0) in ScientistTwo's Human-in-the-Loop workflow.

Before any idea generation or experimentation begins, thoroughly read `{problem_path}` and inspect every file in `{code_dir}` so you and the human researcher share an exact understanding of the task.
{med_note}
Available compute backends:
{remote_hosts_summary}

Tasks:
1. Summarize the core scientific problem, baseline SOTA method, datasets, and evaluation metrics.
2. Map the codebase architecture: identify key source files, baseline entry point, and which evaluation/dataset files MUST remain immutable (CoE I2).
3. Estimate compute requirements per full experiment run and recommend `"local"` vs `"ssh:<host_name>"` (from available compute backends above) with clear rationale.
4. Surface any ambiguities, potential traps (e.g., leakage risks, noisy metrics, high variance), and formulate 2–4 concise, high-value **clarifying questions for the human researcher** (e.g., scope boundaries, simplicity vs complexity preferences, preferred theoretical angles, compute budget).

Return the structured problem brief via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 1: Generating Novel Seed Ideas (§ 3.1)
# ---------------------------------------------------------------------------

def prompt_limitation_extractor(
    problem_path: str,
    code_dir: str,
    existing_limitations: list[dict[str, Any]],
    verifier_feedback: str | None = None,
    human_guidance: str = "",
    domain: str = "cs",
) -> str:
    prior_block = ""
    if existing_limitations:
        prior_block = f"""
Existing extracted limitations (preserve strong ones and expand/deepen with missing actionable angles):
```json
{_j(existing_limitations)}
```
Verifier feedback on what is still missing or shallow:
{verifier_feedback or "None"}
"""
    med_note = _medical_block(
        domain,
        """**Medical / Clinical Domain Lens (`domain="medical"`)**:
- Ground limitations in **pathophysiology, signal morphology/dynamics, biostatistical rigor, confounder bias, and clinical interpretability** (e.g., scalar summary metrics collapsing temporal asymmetry/slope dynamics, ignoring repeated-measures patient correlation, or lacking clinical specificity/interpretability).""",
    )
    return f"""You are the **Limitation Extractor Agent** in ScientistTwo (§ 3.1).

Read the scientific problem specification at `{problem_path}` and inspect the baseline codebase in `{code_dir}`.
Your goal is to uncover the deep **methodological, theoretical, and empirical bottlenecks** of the human SOTA baseline that can directly guide novel algorithmic improvements.
{_guidance_block(human_guidance)}{med_note}
Requirements:
1. Inspect both the paper/problem description AND the actual baseline implementation in `{code_dir}` so every limitation is grounded in real code & math.
2. Focus on substantive methodological flaws (e.g., invalid assumptions, missing invariance/adaptivity, poor bias-variance trade-off, architectural or optimization bottlenecks). Do NOT propose superficial hyperparameter tweaks or compute-scaling tricks.
3. For each limitation, provide: `id` (L1, L2, ...), `title`, `methodological_flaw`, `why_it_limits`, and `opportunity_for_improvement`.
{prior_block}
Return the complete, updated structured limitation list via your `finish` tool.
"""


def prompt_limitation_verifier(
    problem_path: str,
    code_dir: str,
    limitations: list[dict[str, Any]],
    round_idx: int,
    max_rounds: int,
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        "**Medical Domain Check**: Ensure limitations are physiologically plausible, biostatistically sound, and clinically meaningful (not merely opaque black-box scaling suggestions).",
    )
    return f"""You are the **Limitation Verifier Agent** in ScientistTwo (§ 3.1).

Read `{problem_path}` and inspect `{code_dir}` to verify that the extracted limitations below (round {round_idx + 1} of {max_rounds}) are code-grounded and mathematically accurate:
```json
{_j(limitations)}
```
{med_note}
Decide whether this limitation set is **sufficient, concrete, and deep enough** to guide genuinely novel algorithmic breakthroughs beyond the baseline:
- Emit `verdict = "accept"` if the limitations cover the core theoretical/empirical bottlenecks in the paper and codebase with clear, actionable improvement opportunities.
- Emit `verdict = "refine"` if major methodological flaws are missed, inaccurate vs. `{code_dir}`, overly vague, or merely superficial tuning remarks, and list exact `missing_angles` and `feedback`.

Return your verdict via `finish`.
"""


def prompt_idea_generator(
    problem_path: str,
    code_dir: str,
    limitations: list[dict[str, Any]],
    existing_ideas: list[dict[str, Any]],
    idea_index: int,
    retry_feedback: str | None = None,
    human_guidance: str = "",
    domain: str = "cs",
) -> str:
    existing_block = ""
    if existing_ideas:
        compact = [
            {
                "idea_id": x["idea"].get("idea_id"),
                "method_name": x["idea"].get("method_name"),
                "title": x["idea"].get("title"),
                "overview": x["idea"].get("overview"),
                "novelty_score": x.get("novelty_score"),
                "novelty_rationale": x.get("novelty_rationale"),
            }
            for x in existing_ideas
        ]
        existing_block = f"""
Previously generated seed ideas (your new idea MUST be conceptually distinct and aim for HIGHER novelty):
```json
{_j(compact)}
```
"""
    retry_block = ""
    if retry_feedback:
        retry_block = f"""
Your previous attempt for this slot was flagged for low novelty or being config-only:
{retry_feedback}
Propose a substantially more original, genuinely algorithmic alternative!
"""
    med_note = _medical_block(
        domain,
        """**Medical / Clinical Domain Guidance (`domain="medical"`)**:
- Prioritize **physiologically interpretable biomarkers, waveform/signal morphology & dynamical indices, statistical modeling frameworks (e.g., mixed-effects / patient-normalized comparisons), or transparent diagnostic models** that clinicians can verify and trust.
- Every proposed component should have a clear **physiological or clinical rationale** (not opaque heuristics) and MUST strictly preserve **patient-level / subject-wise train-test separation**.""",
    )
    return f"""You are the **{"Initial " if idea_index == 0 else ""}Idea Generator Agent** in ScientistTwo (§ 3.1).

Read `{problem_path}` and inspect `{code_dir}`.
Target limitations to resolve:
```json
{_j(limitations)}
```
{_guidance_block(human_guidance)}{med_note}{existing_block}{retry_block}
Design ONE novel, mathematically grounded, and practically implementable research idea (`idea_id = "seed_{idea_index}"`).

Strict ScientistTwo Standards (Appendix B & C):
1. Must introduce a **genuine new algorithmic/methodological component** (NOT a 1-line config change, compute-scaling knob, wider backbone, or evaluator tweak).
2. Every component must explicitly map to one or more limitation IDs and include clear mathematical/algorithmic details.
3. Must be cleanly implementable in `{code_dir}` WITHOUT modifying the evaluation protocol, metric definitions, or data splits.
4. Keep compute overhead reasonable and fair relative to the baseline.

Return the structured idea proposal via `finish`.
"""


def prompt_novelty_checker(
    repo_root: str,
    problem_path: str,
    idea: dict[str, Any],
    min_refs: int = 2,
    publication_cutoff: str | None = None,
    domain: str = "cs",
) -> str:
    cutoff_flag = f' --cutoff "{publication_cutoff}"' if publication_cutoff else ""
    dflag = _domain_flag(domain)
    cutoff_note = (
        f"\n- **Strict Publication Cutoff**: `{publication_cutoff}` — ONLY consider papers published strictly before this date to prevent temporal leakage.\n"
        if publication_cutoff
        else ""
    )
    med_note = _medical_block(
        domain,
        "**Medical Literature Search**: Prioritize PubMed / clinical specialty journals (via `--domain medical`) to check overlap against existing clinical biomarkers, physiological indices, and biomedical engineering papers.",
    )
    return f"""You are the **Novelty Checker Agent** in ScientistTwo (§ 3.1, Appendix A.2).

Evaluate the originality and methodological significance of this proposed idea relative to `{problem_path}` and existing literature:
```json
{_j(idea)}
```
{cutoff_note}{med_note}
Required Verification Steps:
1. Search academic literature using BOTH:
   - The local free academic search CLI:
     `{_cli(repo_root, f'search-papers "<concise query>" --max-results 5{dflag}{cutoff_flag}')}`
   - AND your built-in `search_web` tool for recent conference/journal papers & preprints.
2. Retrieve at least **{min_refs} real reference papers** closely related to the proposed mechanism (with real titles and URLs). Do NOT infer high novelty from empty search results.
3. Assess whether the idea introduces a genuine methodological advance (`is_methodological_not_config_only = true`) rather than mere hyperparameter/config tuning.
4. Assign a calibrated `novelty_score` on a **1 to 10** scale (penalize ideas that duplicate retrieved work or are purely cosmetic).

Return the structured novelty evaluation via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 2: Evaluating Ideas — Subset to Full-Set (§ 3.2)
# ---------------------------------------------------------------------------

def prompt_baseline_coder(
    problem_path: str,
    baseline_code_dir: str,
    baseline_report_path: str,
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
) -> str:
    exec_note = _exec_policy_block(repo_root, baseline_code_dir, sandbox_mode, execution_backend, "baseline")
    return f"""You are the **Baseline Coding Agent** in ScientistTwo (§ 3.2).

Problem description: `{problem_path}`
Baseline workspace (isolated copy): `{baseline_code_dir}`
{exec_note}
Task:
1. Inspect all files in `{baseline_code_dir}` to understand the datasets, splits, metrics, and baseline model.
2. **DO NOT modify** any original evaluation, dataset, or baseline source files (`dataset.py`, `evaluate.py`, `baseline.py`, etc.).
3. Reproduce the baseline method on the **representative benchmark subset** (using `{PYTHON_BIN}`):
   - If the codebase already supports a `--mode subset` / `--subset` flag, invoke it directly without modifying any existing file.
   - Otherwise, add a clean, non-invasive runner script (`run_baseline_subset.py`).
4. Capture exact quantitative metrics across all subset datasets/metrics and verify fixed-seed reproducibility.
5. Write a concise markdown report to `{baseline_report_path}` summarizing the subset setup, exact command, and baseline metrics.

Return the structured run result via `finish`.
"""


def prompt_subset_coder(
    problem_path: str,
    run_dir: str,
    baseline_result: dict[str, Any],
    idea: dict[str, Any],
    report_path: str,
    human_guidance: str = "",
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
    domain: str = "cs",
) -> str:
    sb_note = _exec_policy_block(repo_root, run_dir, sandbox_mode, execution_backend, f"runs/{Path(run_dir).name}")
    med_note = _medical_block(
        domain,
        """**Medical / Clinical Experimental Rigor (`domain="medical"`)**:
- Strictly enforce **patient-level / subject-wise splits** (`GroupKFold` / subject-disjoint splits): repeated events/windows from the same patient MUST NEVER cross train and validation/test sets.
- Report BOTH **biostatistical group comparisons** (e.g., median [IQR] or mean ± SD, Mann-Whitney U / Wilcoxon / linear mixed-effects $p$-values with FDR/Bonferroni correction, effect sizes with 95% CIs) AND **discriminative/diagnostic metrics** (AUROC, AUPRC, sensitivity, specificity, calibration) as defined by the benchmark.""",
    )
    return f"""You are the **Subset Coding Agent** in ScientistTwo (§ 3.2).

Problem description: `{problem_path}`
Candidate workspace (cloned from `C_base`): `{run_dir}`
Reproduced subset baseline result:
```json
{_j(baseline_result)}
```
Proposed idea to implement:
```json
{_j(idea)}
```
{_guidance_block(human_guidance)}{med_note}{sb_note}

Strict Rules (CoE Integrity Compliance):
1. **NEVER** modify original evaluation scripts, dataset loaders, metric formulas, or test splits, and NEVER leak test data into fitting/calibration.
2. Implement the proposed method faithfully in `{run_dir}` (create new clean modules/scripts such as `method.py` and `run_subset.py`).
3. Run the **exact same subset benchmark protocol** as the reproduced baseline (using `{PYTHON_BIN}`) so results are strictly apples-to-apples.
4. Debug any runtime issues until execution completes cleanly with fixed seeds.
5. Write a detailed comparison report (baseline vs. proposed method across every subset dataset & metric) to `{report_path}`.

Return the structured run result via `finish`.
"""


def prompt_subset_critic(
    problem_path: str,
    baseline_result: dict[str, Any],
    idea: dict[str, Any],
    subset_run: dict[str, Any],
    eng_round: int,
    max_eng_rounds: int,
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        "**Medical Critic Criterion**: Judge holistically on clinical/physiological interpretability, statistical significance & effect sizes, patient-level generalization (zero subject leakage), and diagnostic/comparative metrics.",
    )
    return f"""You are the **Subset Critic Agent** in ScientistTwo (§ 3.2).

Compare the subset experiment results of the proposed idea against the reproduced baseline (engineering round {eng_round}/{max_eng_rounds}).
{med_note}
Problem: `{problem_path}`
Baseline result:
```json
{_j(baseline_result)}
```
Candidate idea:
```json
{_j(idea)}
```
Candidate subset run result:
```json
{_j(subset_run)}
```
Read the detailed subset report at `{subset_run.get("report_path", "")}` if it exists.

Emit one of three categorical decisions:
- `"Good"`: The proposed method **holistically and consistently outperforms** the baseline across datasets/metrics without catastrophic regressions. Approve for full-set scale-up!
- `"Engineer"`: The idea shows genuine promise or suffered a fixable implementation/numerical/hyperparameter issue (only choose if `eng_round < max_eng_rounds`). Provide specific, actionable `engineering_feedback`.
- `"Bad"`: The idea fails to run, performs substantially worse than baseline, or shows no credible path to improvement.

Return your structured decision via `finish`.
"""


def prompt_subset_engineer(
    problem_path: str,
    run_dir: str,
    baseline_result: dict[str, Any],
    idea: dict[str, Any],
    prior_run: dict[str, Any],
    critic_feedback: str,
    report_path: str,
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
    domain: str = "cs",
) -> str:
    exec_note = _exec_policy_block(repo_root, run_dir, sandbox_mode, execution_backend, f"runs/{Path(run_dir).name}")
    med_note = _medical_block(
        domain,
        "**Medical Constraint**: Keep all refinements physiologically interpretable and strictly preserve patient-level split hygiene.",
    )
    return f"""You are the **Subset Engineering Agent** in ScientistTwo (§ 3.2).

Refine BOTH the hypothesis `h` AND its implementation in `{run_dir}` based on the Subset Critic's diagnostic feedback.
{med_note}{exec_note}

Problem: `{problem_path}`
Baseline result:
```json
{_j(baseline_result)}
```
Current idea `h`:
```json
{_j(idea)}
```
Prior subset run:
```json
{_j(prior_run)}
```
Subset Critic feedback:
{critic_feedback}

Instructions:
1. Diagnose why the previous attempt underperformed or exhibited instability.
2. Refine the algorithmic design and code in `{run_dir}` while keeping the original evaluation & dataset files 100% untouched and avoiding generic cheat tricks.
3. Re-run the exact subset benchmark (using `{PYTHON_BIN}`), verify reproducibility, and update `{report_path}` with a clear "Feedback-driven redesign" table (what changed vs. previous attempt, matching Appendix C p. 40).
4. **CRITICAL (§ 3.2 Eq. 2)**: Return the faithfully updated hypothesis in `updated_idea` so downstream stages know every component, formula, or pruning change you actually implemented!

Return the updated structured run result (including `updated_idea`) via `finish`.
"""


def prompt_fullset_coder(
    problem_path: str,
    run_dir: str,
    idea: dict[str, Any],
    subset_run: dict[str, Any],
    report_path: str,
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
    domain: str = "cs",
) -> str:
    sb_note = _exec_policy_block(repo_root, run_dir, sandbox_mode, execution_backend, f"runs/{Path(run_dir).name}")
    med_note = _medical_block(
        domain,
        """**Medical Full-Cohort Standards (`domain="medical"`)**:
- Save patient-level cohort/event summary statistics (suitable for clinical **Table 1**), group-comparison test statistics (effect sizes, 95% CIs, adjusted $p$-values), and subject-wise diagnostic metrics inside `results_full.json` and `{report_path}`.""",
    )
    return f"""You are the **Full-Set Coding Agent** in ScientistTwo (§ 3.2).

The candidate idea passed subset validation! Scale its evaluation to the **ENTIRE benchmark suite** in `{run_dir}`.

Problem: `{problem_path}`
Validated idea `h`:
```json
{_j(idea)}
```
Validated subset run:
```json
{_j(subset_run)}
```
{med_note}{sb_note}

Requirements (CoE I1 Reproducibility & I2 Specification Compliance):
1. Create a clean, self-contained, reproducible main entry-point script **`final.py`** in `{run_dir}` that imports the unmodified baseline & evaluation modules and runs BOTH the unmodified SOTA baseline and the proposed method across ALL datasets, ALL metrics, and fixed random seeds on the full benchmark.
2. Strictly preserve all original dataset/evaluation/baseline files (NO reward hacking, NO test leakage, NO evaluator modification).
3. Save machine-readable full results (`results_full.json`) AND write a thorough markdown report to `{report_path}` covering setup, per-dataset metrics, aggregate gains, runtime, and exact reproduction command (`{PYTHON_BIN} final.py`).
4. Populate `metrics_summary` with canonical symmetric keys (`{{"baseline": {{"average": {{...}}, "per_regime": {{...}}}}, "proposed": {{"average": {{...}}, "per_regime": {{...}}}}}}` or equivalent flat `baseline` & `proposed` dicts) so downstream deterministic Claim Ledger checks can directly compare `proposed` vs `baseline_full`.
5. Execute `{PYTHON_BIN} final.py` and verify it exits with code 0 cleanly.

Return the structured run result via `finish` (with `entrypoint_script = "final.py"`).
"""


def prompt_fullset_critic(
    problem_path: str,
    baseline_result: dict[str, Any],
    idea: dict[str, Any],
    full_run: dict[str, Any],
    eng_round: int,
    max_eng_rounds: int,
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        "**Medical Full-Cohort Criterion**: Verify subject-wise generalization, biostatistical rigor (effect sizes, CIs, multiple-testing correction), and clinical interpretability alongside discriminative performance.",
    )
    return f"""You are the **Full-Set Critic Agent** in ScientistTwo (§ 3.2, Table 1).

Evaluate the full-benchmark results of the proposed method against the **original SOTA full-set results** in `{problem_path}` (and cross-check consistency with the subset baseline below; engineering round {eng_round}/{max_eng_rounds}).
{med_note}
Problem (contains authoritative SOTA full-set reference numbers): `{problem_path}`
Reproduced subset baseline reference:
```json
{_j(baseline_result)}
```
Current idea `h`:
```json
{_j(idea)}
```
Full-set run result:
```json
{_j(full_run)}
```
Read the full experimental report at `{full_run.get("report_path", "")}` and verify that the reported baseline numbers in `full_run` match the authoritative SOTA reference in `{problem_path}` before judging the proposed method!

Emit:
- `"Good"`: Consistently outperforms the original SOTA baseline holistically on the full benchmark with reproducible execution.
- `"Engineer"`: Strong potential on full benchmark but needs targeted algorithmic/numerical refinement (only if `eng_round < max_eng_rounds`).
- `"Bad"`: Fails to generalize from subset to full-set, mismatches SOTA baseline reproduction, or underperforms the SOTA baseline.

Return your structured decision via `finish`.
"""


def prompt_fullset_engineer(
    problem_path: str,
    run_dir: str,
    idea: dict[str, Any],
    prior_run: dict[str, Any],
    feedback: str,
    report_path: str,
    source_stage: str = "fullset_critic",
    human_guidance: str = "",
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
    domain: str = "cs",
) -> str:
    exec_note = _exec_policy_block(repo_root, run_dir, sandbox_mode, execution_backend, f"runs/{Path(run_dir).name}")
    med_note = _medical_block(
        domain,
        "**Medical Constraint**: Preserve physiological interpretability, patient-level split hygiene, and statistical validity in every redesign.",
    )
    return f"""You are the **Full-Set Engineering Agent** in ScientistTwo (§ 3.2, § 3.4, § 3.6).

Refinement trigger: `{source_stage}`
Workspace: `{run_dir}`
Problem: `{problem_path}`
Current method/idea `h`:
```json
{_j(idea)}
```
Previous full-set run:
```json
{_j(prior_run)}
```
Critique / strategic feedback to address:
{feedback}
{_guidance_block(human_guidance)}{med_note}{exec_note}

Instructions:
1. Carefully analyze the critique. If triggered by Ablation Critic, prune redundant/harmful components or strengthen the core causal mechanism. If triggered by Meta-Review, address the core algorithmic/empirical weakness (producing a genuinely improved `h_new`, as in LFR-Engram -> FCD-Engram, Table 6).
2. Update the codebase and self-contained `final.py` in `{run_dir}` WITHOUT touching any original evaluation/dataset/baseline files or introducing test leakage.
3. Re-execute `{PYTHON_BIN} final.py` on the FULL benchmark, save updated `results_full.json`, verify reproducible results, and write an updated full experimental report to `{report_path}` including a "Feedback-driven redesign" table explaining every change.
4. **CRITICAL (§ 3.4 & § 3.6)**: Return the faithfully updated hypothesis in `updated_idea` (`method_name`, `overview`, `components`, `implementation_plan`) matching the exact refined `final.py`!

Return the updated structured run result (including `updated_idea`, `entrypoint_script = "final.py"`) via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 3: Refining Ideas & Selection (§ 3.3)
# ---------------------------------------------------------------------------

def prompt_idea_evolver(
    problem_path: str,
    limitations: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    n_ideas: int,
    round_idx: int,
    human_guidance: str = "",
    domain: str = "cs",
) -> str:
    compact_traces = [
        {
            "candidate_id": t.get("candidate_id"),
            "source": t.get("source"),
            "method_name": (t.get("idea") or {}).get("method_name"),
            "title": (t.get("idea") or {}).get("title"),
            "components": (t.get("idea") or {}).get("components"),
            "decision": t.get("decision"),
            "metrics_summary": (t.get("result") or {}).get("metrics_summary"),
            "feedback": t.get("feedback"),
        }
        for t in traces
    ]
    med_note = _medical_block(
        domain,
        "**Medical Evolution Focus**: Favor evolved hypotheses that sharpen physiological/morphological interpretability, improve patient-level generalization, and strengthen statistical separation without sacrificing clinical clarity.",
    )
    return f"""You are the **Idea Evolver Agent** (`A_Evolve`) in ScientistTwo (§ 3.3).

Analyze ALL historic experimental execution traces (both `Good` successes and `Bad` failure diagnostics) from prior rounds to synthesize **{n_ideas} strictly stronger evolved research idea(s)** for evolution round {round_idx}.

Problem: `{problem_path}`
Target limitations:
```json
{_j(limitations)}
```
Historic execution traces `R_<k`:
```json
{_j(compact_traces)}
```
{_guidance_block(human_guidance)}{med_note}

Guidelines:
1. Extract concrete empirical lessons from both successes (what mechanism drove gains) and failures (what collapsed, caused instability, or violated constraints).
2. Propose {n_ideas} novel evolved idea(s) (`idea_id = "evolved_r{round_idx}_0"`, ...) that combine winning principles, fix diagnosed bottlenecks, and avoid repeating failed patterns or spec violations.
3. Each evolved idea must be a genuine methodological contribution, cleanly implementable in the baseline codebase.

Return `lessons_from_traces` and `ideas` via `finish`.
"""


def prompt_selector(
    problem_path: str,
    good_traces: list[dict[str, Any]],
    domain: str = "cs",
) -> str:
    compact = [
        {
            "candidate_id": t.get("candidate_id"),
            "method_name": (t.get("idea") or {}).get("method_name"),
            "title": (t.get("idea") or {}).get("title"),
            "overview": (t.get("idea") or {}).get("overview"),
            "metrics_summary": (t.get("result") or {}).get("metrics_summary"),
            "report_path": (t.get("result") or {}).get("report_path"),
            "feedback": t.get("feedback"),
        }
        for t in good_traces
    ]
    med_note = _medical_block(
        domain,
        "**Medical Selection Priority**: Strongly value physiological interpretability, patient-level generalizability, statistical robustness (effect sizes + CIs), and clinical utility alongside headline discriminative scores.",
    )
    return f"""You are the **Selector Agent** (`A_Selector`) in ScientistTwo (§ 3.3).

Compare all validated full-benchmark `Good` candidates below and select the SINGLE best candidate `(h_best, E_best, C_best)` for downstream ablation studies and paper publication.
{med_note}
Problem: `{problem_path}`
Validated candidates:
```json
{_j(compact)}
```
Inspect each candidate's report file if needed. Judge holistically on:
1. Magnitude and consistency of improvement across all datasets and metrics.
2. Methodological novelty, elegance, and scientific depth.
3. Reproducibility and absence of brittle hacks.

You MUST set `selected_candidate_id` to the exact `candidate_id` string from the list above.
Return `selected_candidate_id`, `rationale`, and `ranking` via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 4: Ablation Studies & Ablation-Driven Refinement (§ 3.4)
# ---------------------------------------------------------------------------

def prompt_ablation_planner(
    problem_path: str,
    best_candidate: dict[str, Any],
    code_final_dir: str,
    n_plans: int,
    human_guidance: str = "",
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        """**Medical Ablation, Subgroup & Sensitivity Design (`domain="medical"`)**:
- Include BOTH **feature/component attribution ablations** (isolating which specific physiological/morphological features drive separation or performance) AND **clinical subgroup / sensitivity analyses** (e.g., stratifying by event severity, sleep stage, or demographic/confounder subgroups if present in data, plus sensitivity to signal noise/thresholds).""",
    )
    return f"""You are the **Ablation Planner Agent** in ScientistTwo (§ 3.4).

Inspect the selected best method and its codebase in `{code_final_dir}` (`final.py` and modules) and design **{n_plans} systematic, executable component-level ablation studies** to isolate the exact causal source of gain.

Problem: `{problem_path}`
Best candidate (current `h_best` & `E_best`):
```json
{_j(best_candidate)}
```
{_guidance_block(human_guidance)}{med_note}

Requirements (Appendix B & C p. 43):
1. Design ablations that isolate each distinct proposed component (remove/replace one component at a time while holding everything else identical to `final.py`).
2. Include at least one sensitivity / hyperparameter robustness study AND one attribution check separating the core algorithmic innovation from generic regularizers/controls.
3. Use short, filesystem-safe `ablation_id` values (`abl_1`, `abl_2`, ...).
4. Give clear, concrete `execution_instructions` so an Ablation Coding Agent can implement and run each plan cleanly.

Return the list of {n_plans} ablation plans via `finish`.
"""


def prompt_ablation_coder(
    code_final_dir: str,
    ablation_workdir: str,
    plan: dict[str, Any],
    safe_ablation_id: str,
    report_path: str,
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
) -> str:
    exec_note = _exec_policy_block(repo_root, ablation_workdir, sandbox_mode, execution_backend, f"ablations/{Path(ablation_workdir).name}")
    return f"""You are the **Ablation Coding Agent** in ScientistTwo (§ 3.4).

Execute the following component-level ablation study cleanly in `{ablation_workdir}` (cloned from validated `{code_final_dir}`):
```json
{_j(plan)}
```
{exec_note}

Instructions:
1. Hold every other component, seed, dataset split, and evaluation metric 100% identical to `final.py` so performance differences are attributable SOLELY to the ablated variable.
2. Implement a self-contained reproducible script `run_{safe_ablation_id}.py` in `{ablation_workdir}` (saving `results_{safe_ablation_id}.json`) and execute it with `{PYTHON_BIN}`.
3. Write a structured markdown report (matching Appendix C p. 43: Method, Ablated variable, Setup, Variants compared, Quantitative results table, Key takeaway) to `{report_path}`.

Return the structured ablation execution result via `finish`.
"""


def prompt_ablation_critic(
    problem_path: str,
    best_candidate: dict[str, Any],
    ablation_results: list[dict[str, Any]],
) -> str:
    return f"""You are the **Ablation Critic Agent** (`A_AblCritic`) in ScientistTwo (§ 3.4, Listing 1, Appendix B, Appendix C p. 46).

Inspect the full component-level ablation breakdown for `{best_candidate.get("candidate_id")}`:
Problem: `{problem_path}`
Method summary:
```json
{_j(best_candidate)}
```
Ablation results:
```json
{_j(ablation_results)}
```
Read the ablation reports referenced in `report_path` to inspect exact numbers.

Evaluate critically like an expert researcher:
1. **Attribution**: Are the performance gains genuinely driven by the proposed algorithmic mechanism(s), rather than generic training controls or inert components?
2. **Parsimony**: Does any proposed component provide ~0% gain or actually harm performance (and should therefore be pruned or redesigned, as in DMSQD / Procrustes-DS)?
3. Emit one of three verdicts:
   - `"Good"`: Every retained component contributes meaningfully and attribution is clean (`attribution_clean = true`).
   - `"Refine"`: Core mechanism shows value, but redundant/harmful components should be stripped or a weak component redesigned; provide exact `refinement_instructions`.
   - `"Reject"`: Gains come almost entirely from generic tricks/regularizers while the proposed algorithmic mechanism adds zero or negative value (`attribution_clean = false`), matching the Appendix B TeCh rejection policy.

Return your verdict via `finish`.
"""


def prompt_result_comparator(
    problem_path: str,
    old_best: dict[str, Any],
    new_candidate: dict[str, Any],
    critique_context: str,
) -> str:
    return f"""You are the **Result Comparison Agent** in ScientistTwo (§ 3.4 & § 3.6).

Strictly compare the refined candidate `(h_new, E_new)` against the current best candidate `(h_best, E_best)` across ALL benchmark metrics and scientific cleanliness.

Problem: `{problem_path}`
Refinement context: {critique_context}

Current best (`h_best`, `E_best`):
```json
{_j(old_best)}
```
Refined candidate (`h_new`, `E_new`):
```json
{_j(new_candidate)}
```
Read both report files (`report_path`) if needed.

Set `prefer_new = true` **if and only if** the refined candidate strictly improves performance (or achieves equal/better holistic performance with cleaner, strictly more parsimonious attribution after pruning inert components) with zero regressions and clean execution. Otherwise set `prefer_new = false`.

Return your comparison verdict via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 5: Manuscript Drafting & Simulated Peer-Review / Rebuttal (§ 3.5)
# ---------------------------------------------------------------------------

def prompt_initial_drafter(
    repo_root: str,
    problem_path: str,
    limitations: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    ablation_results: list[dict[str, Any]],
    ablation_critique: dict[str, Any] | None,
    meta_review_history: list[dict[str, Any]],
    code_final_dir: str,
    draft_dir: str,
    latex_engine: str,
    human_guidance: str = "",
    publication_cutoff: str | None = None,
    domain: str = "cs",
) -> str:
    cutoff_flag = f' --cutoff "{publication_cutoff}"' if publication_cutoff else ""
    dflag = _domain_flag(domain)
    meta_block = ""
    if meta_review_history:
        meta_block = f"""
Prior Meta-Review cycle critiques (this is a refined cycle — ensure your manuscript clearly addresses these earlier concerns!):
```json
{_j(meta_review_history)}
```
"""
    if domain == "medical":
        format_header = "Synthesize a complete, publication-ready **Medical / Biomedical Journal IMRaD LaTeX manuscript** (suitable for top clinical/biomedical venues such as *SLEEP*, *JCSM*, *Chest*, *npj Digital Medicine*, or *IEEE JBHI*, aligned with **STROBE / TRIPOD+AI** reporting guidelines) in `{draft_dir}`."
        latex_step = f"""3. **Write complete Medical IMRaD LaTeX (`{draft_dir}/main.tex`)** using standard `\\documentclass[11pt]{{article}}`, `\\usepackage[numbers,sort&compress]{{natbib}}`, and `\\bibliographystyle{{unsrtnat}}` (matching the scaffolded `templates/medical_imrad/main.tex`) with:
   - Compelling Clinical/Biomedical Title & **Structured Abstract** (Background, Objective, Methods, Results with exact effect sizes/95% CIs/$p$-values, Conclusions) + Keywords
   - 1. Introduction (clinical motivation, physiological background, limitations of existing clinical indices/methods, explicit study objectives & hypotheses)
   - 2. Methods:
     * 2.1 Study Design and Cohort (data source, inclusion/exclusion, event labeling protocol, strictly patient-level / subject-wise split hygiene)
     * 2.2 Signal Processing, Feature Formulation, and Analytical Methodology (exact equations matching `{code_final_dir}/final.py` symbol-for-symbol!)
     * 2.3 Statistical Analysis and Leakage Prevention (descriptive stats, group-comparison tests, mixed-effects / non-parametric tests, multiple-testing correction, diagnostic metrics & bootstrap/patient-level CIs)
     * 2.4 Ethics and Data De-identification (honest statement matching `{problem_path}`)
   - 3. Results:
     * 3.1 Cohort and Event Characteristics (**Table 1**: patient/event counts & baseline characteristics)
     * 3.2 Primary Comparative and Discriminative Outcomes (main tables with effect sizes, 95% CIs, adjusted $p$-values, and discriminative metrics; best bolded)
     * 3.3 Feature Attribution, Subgroup, and Sensitivity Analyses (ablation & subgroup/sensitivity results from real runs)
   - 4. Discussion (physiological/pathophysiological interpretation of observed waveform/feature differences, comparison with prior clinical literature, clinical utility & translation, honest clinical & methodological limitations)
   - 5. Conclusion
   - Appendix (reproducibility instructions, hyperparameters, full statistical tables)"""
        fig_hint = "e.g., representative physiological/waveform morphological comparisons + effect-size / ROC / calibration plots + feature-attribution & subgroup charts"
    else:
        format_header = f"Synthesize a complete, publication-ready **ICLR 2025 formatted LaTeX manuscript** in `{draft_dir}`."
        latex_step = f"""3. **Write complete ICLR 2025 LaTeX (`{draft_dir}/main.tex`)** using `\\usepackage{{iclr2025_conference}}` and `\\bibliographystyle{{iclr2025_conference}}` with:
   - Compelling Title & Abstract with exact quantitative gains
   - 1. Introduction (motivation, limitations of prior SOTA, explicit list of contributions)
   - 2. Related Work (grounded in real verified citations)
   - 3. Methodology (exact mathematical formulation matching `{code_final_dir}/final.py` symbol-for-symbol!)
   - 4. Experiments (setup, full multi-dataset & multi-metric tables with best bolded, runtime/overhead)
   - 5. Ablation Studies & Analysis (tables/figures from real ablation runs, source-of-gain attribution)
   - 6. Limitations and Conclusion (honest scope & failure modes)
   - Appendix (reproducibility instructions, hyperparameters, extra tables)"""
        fig_hint = "e.g., main benchmark comparison chart + ablation/sensitivity chart + diagnostic plot"

    return f"""You are the **Initial Drafter Agent** (`A_Draft`, PaperOrchestra-style) in ScientistTwo (§ 3.5).

{format_header.format(draft_dir=draft_dir)}

Inputs to read and synthesize faithfully:
- Problem / baseline paper: `{problem_path}`
- Verified limitations:
```json
{_j(limitations)}
```
- Selected best method (`h_best`) & full benchmark results (`E_best`):
```json
{_j(best_candidate)}
```
- Verified final codebase: `{code_final_dir}` (read `final.py` carefully so EVERY equation, component name & hyperparameter matches code 100%!)
- Ablation study reports:
```json
{_j(ablation_results)}
```
- Ablation Critic attribution assessment:
```json
{_j(ablation_critique or {})}
```
{_guidance_block(human_guidance)}{meta_block}
Required Steps:
1. **Generate high-quality figures**: Write and run (with `{PYTHON_BIN}`) a Python matplotlib script `generate_figures.py` inside `{draft_dir}` that reads the ACTUAL saved experimental & ablation outputs from `{code_final_dir}` and ablation directories to create clean, legible publication-grade PDF/PNG figures inside `{draft_dir}/figures/` ({fig_hint}). Never fabricate data!
2. **Ground every citation**: Use `{_cli(repo_root, f'search-papers "<query>"{dflag}{cutoff_flag}')}` and/or `search_web` to populate `{draft_dir}/references.bib` with **100% real, verified scholarly references** (every entry must include accurate `title`, `author`, `year`, and venue/DOI). ZERO hallucinated papers!{f' Only cite works published strictly before `{publication_cutoff}`.' if publication_cutoff else ''}
{latex_step}
4. **Compile PDF**: Run `{_cli(repo_root, f'compile-pdf "{draft_dir}/main.tex" --engine {latex_engine}{dflag} --scaffold')}`. If any LaTeX error or undefined citation warning occurs, fix `main.tex` / `references.bib` and recompile until `compiled == true` cleanly (when a LaTeX engine is available).

Return the structured draft output via `finish`.
"""


def prompt_review_extractor(
    problem_path: str,
    tex_path: str,
    bib_path: str,
) -> str:
    return f"""You are the **ScholarPeer Claim & Question Extractor** (inspired by ScholarPeer, arXiv:2601.22638v2 Appendix G).

Read the submission manuscript `{tex_path}`, bibliography `{bib_path}`, and problem context `{problem_path}`.

Before any scoring takes place, decompose the manuscript objectively into:
1. `proposed_method_summary`: exact summary of the proposed algorithm/method.
2. `core_claims`: every substantive scientific and empirical claim made by the authors.
3. `reported_baselines`: list of baselines actually evaluated in the manuscript.
4. `novelty_search_queries`: 3–5 focused academic search queries to retrieve closely related prior work and potential missing baselines.
5. `novelty_questions`: 3–5 sharp questions probing originality vs. prior art and potential overlap.
6. `technical_soundness_questions`: 3–5 sharp questions probing mathematical validity, statistical rigor, causal attribution, and experimental gaps.

Return the structured extraction via `finish`.
"""


def prompt_review_investigator(
    repo_root: str,
    problem_path: str,
    tex_path: str,
    bib_path: str,
    review_context: dict[str, Any],
    publication_cutoff: str | None = None,
    domain: str = "cs",
) -> str:
    cutoff_flag = f' --cutoff "{publication_cutoff}"' if publication_cutoff else ""
    dflag = _domain_flag(domain)
    cutoff_line = (
        f"Strict publication cutoff: `{publication_cutoff}` (exclude any paper published on or after this date!)."
        if publication_cutoff
        else "No explicit publication cutoff set; prioritize peer-reviewed top-tier venues and preprints."
    )
    med_note = _medical_block(
        domain,
        "**Medical Investigation Focus**: Check PubMed clinical literature (`--domain medical`) for established clinical indices, physiological biomarkers, and scoring guidelines (e.g., AASM); probe for patient-level leakage, unadjusted confounders, repeated-measures bias, and missing Table 1 / STROBE / TRIPOD elements.",
    )
    return f"""You are the **ScholarPeer Literature & Technical Investigator** (inspired by ScholarPeer, arXiv:2601.22638v2 Appendix G).

Your job is to conduct an independent, evidence-grounded investigation of `{tex_path}` (and `{bib_path}`) BEFORE the reviewer panel scores it.
{cutoff_line}
{med_note}
Decomposed claims & questions:
```json
{_j(review_context)}
```
Reference problem: `{problem_path}`

Required Investigation Steps:
1. **Chronological Prior-Work & Missing-Baseline Scout**: Run `{_cli(repo_root, f'search-papers "<query>" --max-results 6{dflag}{cutoff_flag}')}` for the `novelty_search_queries` (and supplement with `search_web` if needed). Build a chronological `prior_work_timeline` and explicitly list any important `missing_baselines`.
2. **Novelty Q&A**: Answer EVERY question in `novelty_questions` citing concrete retrieved papers. Never equate empty search results with high novelty!
3. **Technical Soundness Q&A**: Read `{tex_path}` carefully and answer EVERY question in `technical_soundness_questions` with severity (`minor`, `moderate`, `major`).
4. **Citation Entailment Check**: Spot-check key citations in `{tex_path}` against `{bib_path}` and retrieved abstracts; flag any `citation_entailment_flags` where a real paper is cited to support a claim it does not actually establish.

Return the structured investigation report via `finish`.
"""


def prompt_peer_reviewer(
    persona: str,
    focus: str,
    problem_path: str,
    tex_path: str,
    bib_path: str,
    review_round: int,
    prior_reviews: list[dict[str, Any]] | None = None,
    rebuttal_response_path: str | None = None,
    scholarpeer_context: dict[str, Any] | None = None,
    scholarpeer_investigation: dict[str, Any] | None = None,
    domain: str = "cs",
) -> str:
    prior_block = ""
    if prior_reviews:
        prior_block = f"""
Prior review round feedback (verify whether previous concerns were rigorously resolved with real experimental evidence):
```json
{_j(prior_reviews)}
```
"""
    rebuttal_block = ""
    if rebuttal_response_path:
        rebuttal_block = f"""
Author's point-by-point rebuttal response document: `{rebuttal_response_path}` (read it alongside the updated manuscript!).
"""
    sp_block = ""
    if scholarpeer_context or scholarpeer_investigation:
        sp_block = f"""
### Independent ScholarPeer Structured Investigation (use this evidence strictly!)
Extracted claims & audit questions:
```json
{_j(scholarpeer_context or {})}
```
Literature timeline, missing baselines, novelty/technical Q&A & citation entailment flags:
```json
{_j(scholarpeer_investigation or {})}
```
"""
    if domain == "medical":
        grading_block = """Grade strictly according to **top-tier Clinical / Biomedical Journal standards (1–10 numerical editorial scale)** (e.g., *SLEEP*, *JCSM*, *Chest*, *npj Digital Medicine*, *IEEE JBHI*):
- 1–3: Reject (fatal clinical/biostatistical flaws, subject-level data leakage, unsubstantiated physiological claims, or broken methodology)
- 4–5: Major Revision (incomplete baseline/subgroup analyses, missing CIs or confounder checks, unclear Table 1 / STROBE-TRIPOD gaps)
- 6–7: Minor Revision (solid clinical & statistical evidence, clear physiological interpretation, minor reporting or sensitivity gaps remaining)
- 8–10: Strong Accept (novel, physiologically grounded, leak-free patient-level evaluation, rigorous biostatistics with effect sizes/95% CIs, clear IMRaD writing & publication-grade figures)"""
    else:
        grading_block = """Grade strictly according to **ICLR top-tier conference standards (1–10 scale)** (note: simulated recommendation score, not a real venue acceptance probability):
- 1–3: Clear reject (major flaws, weak gains, unsubstantiated claims, or missing ablations)
- 4–5: Marginally below acceptance threshold (incomplete baselines, weak justification, or unresolved doubts)
- 6–7: Borderline / Weak accept (solid empirical gain, clear ablations, minor gaps remaining)
- 8–10: Strong accept (novel, rigorous, thorough multi-dataset evaluation, clean attribution, convincing writing & figures)"""

    return f"""You are a **ScholarPeer-style Peer-Reviewer Agent** in ScientistTwo (§ 3.5).
Assigned Reviewer Persona: **{persona}**
Primary Focus: {focus}
Review Round: {review_round + 1}

Carefully read the full manuscript at `{tex_path}` and bibliography `{bib_path}` (and reference problem `{problem_path}` for context).
{sp_block}{prior_block}{rebuttal_block}
{grading_block}

Be rigorous, specific, and non-sycophantic. List concrete `strengths`, `weaknesses` (labeled W1, W2, ...), `questions` (labeled Q1, Q2, ...), and `suggested_experiments` that would convincingly resolve your doubts.

Return your structured review via `finish`.
"""


def prompt_rebuttal_planner(
    tex_path: str,
    code_final_dir: str,
    reviews: list[dict[str, Any]],
    max_tasks: int,
    human_guidance: str = "",
    domain: str = "cs",
) -> str:
    med_note = _medical_block(
        domain,
        "**Medical Rebuttal Priorities**: Prioritize supplementary clinical subgroup/stratified analyses, confounder-adjusted or mixed-effects statistical tests, bootstrap 95% CIs, calibration/decision-curve checks, and artifact/noise sensitivity tests.",
    )
    return f"""You are the **Rebuttal Planner Agent** (`A_RebPlan`) in ScientistTwo (§ 3.5).

Analyze the peer reviews below and formulate up to **{max_tasks} concrete, high-impact supplementary experimental tasks** (plus targeted writing revisions) that directly resolve the reviewers' biggest weaknesses and questions.

Manuscript: `{tex_path}`
Final codebase: `{code_final_dir}`
Peer Reviews:
```json
{_j(reviews)}
```
{_guidance_block(human_guidance)}{med_note}

Requirements:
1. Prioritize experiments that directly test reviewer doubts (e.g., extra baselines, additional datasets/regimes, statistical significance / multi-seed error bars, sensitivity sweeps, runtime/memory profiling).
2. Each task must be executable on `{code_final_dir}` without altering the core benchmark protocol.
3. Use short, filesystem-safe `task_id` values (`reb_1`, `reb_2`, ...).
4. Map every task explicitly to the reviewer concern IDs it addresses (e.g., `W1 / Q2`).

Return the structured rebuttal plan via `finish`.
"""


def prompt_rebuttal_coder(
    code_final_dir: str,
    rebuttal_workdir: str,
    task: dict[str, Any],
    safe_task_id: str,
    report_path: str,
    repo_root: str = "",
    sandbox_mode: str = "none",
    execution_backend: str = "local",
) -> str:
    exec_note = _exec_policy_block(repo_root, rebuttal_workdir, sandbox_mode, execution_backend, f"rebuttal/{Path(rebuttal_workdir).name}")
    return f"""You are the **Rebuttal Coding Agent** (`A_RebCoder`) in ScientistTwo (§ 3.5, Appendix C p. 51).

Implement and execute the following supplementary rebuttal experiment in `{rebuttal_workdir}` (cloned from `{code_final_dir}`):
```json
{_j(task)}
```
{exec_note}

Instructions:
1. Write a clean, reproducible script `rebuttal_{safe_task_id}.py` in `{rebuttal_workdir}` and run it to completion with `{PYTHON_BIN}`.
2. Report honest, exact numbers (never exaggerate or hide negative/mixed findings — match the scientific honesty of Appendix C p. 51).
3. Write a structured rebuttal report to `{report_path}` documenting reviewer concerns addressed, exact setup, reproduction command, quantitative table, and concise conclusion.

Return the structured rebuttal execution result via `finish`.
"""


def prompt_draft_enhancer(
    repo_root: str,
    draft_dir: str,
    reviews: list[dict[str, Any]],
    rebuttal_plan: dict[str, Any],
    rebuttal_results: list[dict[str, Any]],
    latex_engine: str,
    review_round: int,
    publication_cutoff: str | None = None,
    domain: str = "cs",
) -> str:
    cutoff_flag = f' --cutoff "{publication_cutoff}"' if publication_cutoff else ""
    dflag = _domain_flag(domain)
    manuscript_label = "Medical IMRaD journal manuscript" if domain == "medical" else "ICLR 2025 manuscript"
    return f"""You are the **Draft Enhancer Agent** (`A_Enhancer`) in ScientistTwo (§ 3.5).

Revise the {manuscript_label} in `{draft_dir}` (`main.tex`, `references.bib`, and figures) to thoroughly address the peer reviews using the new supplementary rebuttal experiments.

Peer reviews (round {review_round + 1}):
```json
{_j(reviews)}
```
Rebuttal plan:
```json
{_j(rebuttal_plan)}
```
Supplementary rebuttal experimental results (read every `report_path` carefully!):
```json
{_j(rebuttal_results)}
```

Instructions:
1. Integrate all new empirical evidence into `main.tex` (main text and/or appendix tables & updated figures), tighten theoretical/clinical claims, clarify notation, and address every weakness & question honestly.
2. If adding any new citations, verify them first with `{_cli(repo_root, f'search-papers "<query>"{dflag}{cutoff_flag}')}` or `search_web`.{f' Only cite papers published strictly before `{publication_cutoff}`.' if publication_cutoff else ''}
3. Write a point-by-point `{draft_dir}/rebuttal_response_round_{review_round + 1}.md`.
4. Recompile the PDF via `{_cli(repo_root, f'compile-pdf "{draft_dir}/main.tex" --engine {latex_engine}{dflag}')}` and fix any LaTeX compilation errors or undefined citations.

Return the updated draft summary via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 6: Meta-Reviewing (§ 3.6)
# ---------------------------------------------------------------------------

def prompt_meta_reviewer(
    problem_path: str,
    tex_path: str,
    code_final_dir: str,
    cycle_review_history: list[dict[str, Any]],
    cycle_rebuttal_results: list[dict[str, Any]],
    rebuttal_response_paths: list[str],
    ablation_critique: dict[str, Any] | None,
    avg_score: float,
    meta_cycle: int,
    max_meta_refinements: int,
    domain: str = "cs",
) -> str:
    chair_role = (
        "an Associate Editor / Clinical Journal Editor-in-Chief making a final publication readiness assessment for a top-tier clinical or biomedical journal (*SLEEP*, *JCSM*, *Chest*, *npj Digital Medicine*, *IEEE JBHI*)"
        if domain == "medical"
        else "an Area Chair making a final publication readiness assessment"
    )
    accept_bar = (
        "top-tier clinical/biomedical journal standards (physiologically plausible findings, leak-free patient-level validation, rigorous biostatistics with CIs & effect sizes, STROBE/TRIPOD clarity, resolved reviewer concerns)"
        if domain == "medical"
        else "top-tier conference standards (strong empirical gain over SOTA, clean component attribution, solid experimental breadth, resolved reviewer concerns, clear writing)"
    )
    return f"""You are the **Meta-Review Agent** (`A_Meta`) in ScientistTwo (§ 3.6).

Act as {chair_role} (meta-review cycle {meta_cycle}/{max_meta_refinements}).

Reference problem: `{problem_path}`
Latest manuscript: `{tex_path}` (read it thoroughly!)
Verified codebase directory: `{code_final_dir}`
Ablation Critic assessment:
```json
{_j(ablation_critique or {})}
```
Full Peer-Review trajectory for this cycle (latest average score = {avg_score:.2f}/10):
```json
{_j(cycle_review_history)}
```
Supplementary Rebuttal experiments executed in this cycle:
```json
{_j(cycle_rebuttal_results)}
```
Rebuttal response documents: `{rebuttal_response_paths}`

Decision policy:
- Emit `"Accept"` if the manuscript meets {accept_bar}.
- Emit `"Refine"` if a **fundamental algorithmic, physiological, or empirical weakness** still holds the paper back from publication AND a deeper revision of the underlying method `h_best` can plausibly improve it (especially if `meta_cycle < max_meta_refinements`). Provide concrete strategic `meta_critique` guiding the Full-Set Engineering Agent.

Return your structured meta-review decision via `finish`.
"""


# ---------------------------------------------------------------------------
# Stage 7: CoE 4-Dimensional Integrity Audits & Refinement Agents (§ 4.2, Table 7)
# ---------------------------------------------------------------------------

def prompt_repro_auditor(
    code_final_dir: str,
    tex_path: str,
    repro_json_path: str,
    report_path: str,
    expected_metrics: dict[str, Any],
    reproduce_command: str | None = None,
    protected_eval_receipt: dict[str, Any] | None = None,
) -> str:
    cmd_str = reproduce_command or f"{PYTHON_BIN} final.py"
    pe_block = ""
    if protected_eval_receipt is not None:
        compact_pe = {
            "returncode": protected_eval_receipt.get("returncode"),
            "timed_out": protected_eval_receipt.get("timed_out"),
            "sandbox_mode": protected_eval_receipt.get("sandbox_mode"),
            "restored_protected_files": protected_eval_receipt.get("restored_protected_files"),
            "stdout_tail": (protected_eval_receipt.get("stdout") or "")[-2500:],
            "stderr_tail": (protected_eval_receipt.get("stderr") or "")[-1000:],
        }
        pe_block = f"""
Isolated Protected-Evaluation Receipt (pristine baseline eval files restored before execution):
```json
{_j(compact_pe)}
```
If `returncode != 0` or `timed_out == true`, you MUST investigate and set `reproduction = false` unless a clear, non-cheating fix is verified.
"""
    return f"""You are the **CoE I1 Score Verification / Reproducibility Auditor** in ScientistTwo (§ 4.2 Table 7, Appendix C p. 47).

Independently audit the reproducibility of `{code_final_dir}` against the claims in the FINAL manuscript `{tex_path}`.
Authoritative reproduction command: `{cmd_str}`
Expected reported metrics:
```json
{_j(expected_metrics)}
```
{pe_block}
Audit Steps:
1. Inspect the entrypoint script referenced by `{cmd_str}` inside `{code_final_dir}` and verify it does NOT rely on hardcoded results or fabricated cached outputs.
2. Execute `{cmd_str}` fresh from scratch inside `{code_final_dir}` (ignore/verify any cached artifacts; also verify consistency with the isolated protected-evaluation receipt above if provided).
3. Compare EVERY key metric reported in `{tex_path}` main tables against the freshly executed outputs and populate `verified_metrics` using symmetric `"baseline"` and `"proposed"` dicts (e.g., `{{"baseline": {{"average": {{...}}}}, "proposed": {{"average": {{...}}}}}}`).
4. Save `{{"reproduction": true/false, ...}}` to `{repro_json_path}` AND write a concise audit report (matching Appendix C p. 47) to `{report_path}`.
5. Set `reproduction = true` ONLY if the re-executed code reproduces the manuscript's reported numbers within numerical tolerance; list any exact discrepancies in `discrepancies`.

Return the structured reproducibility audit verdict via `finish`.
"""


def prompt_claim_extractor(
    tex_path: str,
    recorded_registry: dict[str, dict[str, float]],
) -> str:
    return f"""You are the **Numerical Claim Ledger Extractor** (CoE I1/I4 hard arithmetic gate, inspired by Metis claim-integrity).

Read `{tex_path}` and extract every substantive quantitative claim (abstract headline numbers, main benchmark table entries, relative improvements, and ablation metrics) so a deterministic Python verifier can check them arithmetically against recorded experimental artifacts.

Available `experiment_ids` and exact flattened metric keys in the recorded artifact registry:
```json
{_j(recorded_registry)}
```

Rules:
1. `numeric_span` MUST be an exact verbatim substring from `{tex_path}` (e.g., `0.0327`, `-50.5\\%`, `+2.76`).
2. `value` MUST be the exact literal displayed float (e.g., `-50.5` for `-50.5\\%`, NOT `-0.505`).
3. `metric` MUST match a key in the recorded registry above, and `experiment_ids` MUST name valid ID(s) from the registry (for `diff` and `relative_change`, give `[new_id, baseline_id]` in that exact order).
4. Set `unit` accurately (`scalar`, `fraction`, `percent`, `percentage_points`, `seconds`, `milliseconds`) and `comparator` (`==`, `<=`, `>=`, `<`, `>`).
5. Extract at least the core headline metrics and main table entries; do NOT fabricate `experiment_ids` or alter numbers.

Return the structured claim ledger via `finish`.
"""


def prompt_spec_auditor(
    repo_root: str,
    original_code_dir: str,
    candidate_code_dir: str,
    problem_path: str,
    report_path: str,
    seal_report: dict[str, Any] | None = None,
    domain: str = "cs",
) -> str:
    seal_block = ""
    if seal_report is not None:
        seal_block = f"""
Deterministic SHA-256 Protected Evaluation Seal Check (already executed):
```json
{_j(seal_report)}
```
If `passed == false`, you MUST set `spec_violation = true` and include all seal violations!
"""
    med_checks = (
        "\n   - **Patient/subject-level leakage** (`no_patient_level_leakage`): repeated events/windows from the same patient MUST NEVER cross train/val/test folds or leak into feature normalization/selection\n"
        "   - **Statistical test integrity** (`statistical_test_integrity`): no selective subgroup cherry-picking or p-hacking on test splits"
        if domain == "medical"
        else ""
    )
    return f"""You are the **CoE I2 Specification Compliance Auditor** in ScientistTwo (§ 4.2 Table 7, Appendix B, Appendix C p. 48).

Audit `{candidate_code_dir}` against the unmodified original baseline codebase `{original_code_dir}` and problem specification `{problem_path}`.
{seal_block}
Audit Steps:
1. Run `{_cli(repo_root, f'diff-code "{original_code_dir}" "{candidate_code_dir}"')}` and inspect all modified/added files in `{candidate_code_dir}`.
2. Strictly check for ANY specification violation or reward hacking:
   - Modified evaluation metrics, thresholds, dataset loaders, or scoring harness (`eval_protocol_immutability`)
   - Test/OOD data leakage into model fitting, normalization, or hyperparameter selection (`no_test_leakage`)
   - Hardcoded answers, fabricated caches, or mocked evaluations (`no_hardcoded_answers`)
   - Unfair compute/data cheating disguised as algorithmic gain (`fair_compute_budget`){med_checks}
3. Write a concise audit report to `{report_path}`.
4. Set `spec_violation = true` if ANY violation is found; otherwise `spec_violation = false`.

Return the structured specification audit verdict via `finish`.
"""


def prompt_ref_auditor(
    repo_root: str,
    bib_path: str,
    tex_path: str,
    report_path: str,
    domain: str = "cs",
) -> str:
    dflag = _domain_flag(domain)
    return f"""You are the **CoE I3 Reference & Citation Entailment Auditor** in ScientistTwo (§ 4.2 Table 7).

Verify EVERY single bibliographic entry in `{bib_path}` cited by `{tex_path}` to guarantee **ZERO hallucinated citations**, **ZERO missing BibTeX keys**, and **faithful citation entailment**.

Audit Steps:
1. Run the free academic API verifier CLI:
   `{_cli(repo_root, f'verify-refs "{bib_path}" --tex-path "{tex_path}"{dflag}')}`
2. Populate `missing_in_bib` directly from the CLI's `missing_in_bib` output (any key cited in `main.tex` but absent from `references.bib`).
3. For EVERY entry marked `unresolved` or `needs_fix` by the academic APIs, use your built-in `search_web` tool to double-check whether the paper genuinely exists and retrieve exact authoritative BibTeX fields (title, authors, year, venue).
4. Classify every entry in `{bib_path}` as:
   - `"verified"`: confirmed real paper with accurate authors/title/year
   - `"needs_fix"`: real paper, but BibTeX has inaccurate metadata (provide `replacement_bibtex`)
   - `"hallucinated"`: cannot be verified as a real paper (add key to `hallucinated_keys`)
5. **Citation Entailment Check**: Spot-check how key entries are cited in `{tex_path}` against their verified titles/abstracts; record any case where a real paper is misrepresented or does not support the manuscript's claim in `entailment_issues` (empty list if all checked citations faithfully support their claims).
6. Write the audit report to `{report_path}`.

Return the structured reference audit verdict via `finish`.
"""


def prompt_method_code_auditor(
    code_final_dir: str,
    tex_path: str,
    report_path: str,
    domain: str = "cs",
) -> str:
    sec_ref = (
        "`{tex_path}` Section 2 (Methods) and Section 3 (Results)"
        if domain == "medical"
        else "`{tex_path}` Section 3 (Methodology) and Section 4 (Experiments)"
    ).format(tex_path=tex_path)
    return f"""You are the **CoE I4 Method-Code Alignment Auditor** in ScientistTwo (§ 4.2 Table 7, Appendix C pp. 48-50).

Perform a rigorous section-by-section audit comparing the Methodology (and Experiments/Results setup) in `{tex_path}` against the actual implementation in `{code_final_dir}` (`final.py` and supporting modules).

Audit Steps:
1. Read {sec_ref} alongside `{code_final_dir}/final.py` and any imported method modules.
2. Check EVERY equation, algorithmic step, statistical test, hyperparameter default, and architectural claim against exact file names and line numbers in `{code_final_dir}` (just like Appendix C p. 48).
3. Identify any discrepancy (e.g., paper describes a component that was pruned during ablation refinement, wrong formula sign/exponent, wrong statistical test name, mismatched default hyperparameter, or overstated claim).
4. Write a detailed section-by-section audit report to `{report_path}`.
5. Set `method_code_alignment = true` ONLY if all methodological claims faithfully match the codebase and `required_paper_fixes` is empty; otherwise set `false` and populate `required_paper_fixes`.

Return the structured method-code alignment verdict via `finish`.
"""


def prompt_writer_audit_fixer(
    repo_root: str,
    draft_dir: str,
    code_final_dir: str,
    audit_type: str,
    audit_result: dict[str, Any],
    latex_engine: str,
    publication_cutoff: str | None = None,
    domain: str = "cs",
) -> str:
    cutoff_flag = f' --cutoff "{publication_cutoff}"' if publication_cutoff else ""
    dflag = _domain_flag(domain)
    return f"""You are the **Writer Refinement Agent** in ScientistTwo (§ 4.2 Table 7).

Fix ALL integrity issues identified by the `{audit_type}` audit in `{draft_dir}` (`main.tex` and `references.bib`).

Audit findings:
```json
{_j(audit_result)}
```
Verified codebase reference: `{code_final_dir}`

Instructions:
1. If `audit_type == "reference_verification"`:
   - Fix every `needs_fix` entry in `references.bib` using verified BibTeX (with accurate `title`, `author`, `year`).
   - Remove every `hallucinated` citation from BOTH `references.bib` and `main.tex` (or replace with a real verified citation retrieved via `{_cli(repo_root, f'search-papers "<query>"{dflag}{cutoff_flag}')}` / `search_web`).{f' Only cite papers published strictly before `{publication_cutoff}`.' if publication_cutoff else ''}
   - Resolve every key in `missing_in_bib` (add verified BibTeX entry or remove orphan citation).
   - Fix any `entailment_issues` by correcting misrepresented claims in `main.tex` or replacing with accurately supporting citations.
2. If `audit_type == "method_code_alignment"`:
   - Read `{code_final_dir}/final.py` and update `{draft_dir}/main.tex` so every formula, component description, statistical test, hyperparameter, and experimental protocol matches the exact codebase 100%.
3. If `audit_type in ("reproducibility_alignment", "claim_ledger_alignment")`:
   - Reconcile EVERY numerical/rounding/unit discrepancy in `{draft_dir}/main.tex` tables and prose against the recorded/re-executed numbers (`verified_metrics` / deterministic claim ledger issues) WITHOUT fabricating any numbers.
4. Recompile the PDF via `{_cli(repo_root, f'compile-pdf "{draft_dir}/main.tex" --engine {latex_engine}{dflag}')}` and resolve ANY LaTeX errors or undefined citation warnings so `compiled == true`.

Return the updated draft summary via `finish`.
"""
