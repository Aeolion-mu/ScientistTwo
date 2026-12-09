# ScientistTwo Local Reproduction — Progress Log

## Milestone 1: Paper Study & Architecture Alignment (Completed)
- Thoroughly analyzed `ScientistTwo.pdf` (Nam et al., 2026; 71 pages including §3.1–3.6, §4.2 CoE Integrity Audit, Appendix A.2 hyperparameters, Appendix B AutoSOTA comparison & TeCh/DMSQD attribution cases, Appendix C artifact formats).
- Aligned local architecture on **AGY-native `run_workflow`** with dual-tier model routing (`flash` / Hydrogen for lightweight planning, verification & critics; `inherit` / Neon for coding, engineering, ideation, drafting & auditing).
- Installed local `Tectonic 0.17.0` LaTeX engine via Homebrew and verified fast ICLR 2025 PDF compilation.
- Registered optional remote high-CPU/RAM compute host support via local gitignored `config/remote_hosts.json` (template in `config/remote_hosts.example.json`).

## Milestone 2: Core System Implementation (Completed)
- `scientist_two/config.py`: `paper` (Appendix A.2 exact defaults), `fast`, and `smoke` profiles + `ModelRouting`.
- `scientist_two/schemas.py`: Strict JSON Schema Draft-07 contracts for all 20+ specialized agents.
- `scientist_two/state.py`: Appendix C directory layout, atomic JSON checkpointing/resume, atomic `promote_to_code_final`.
- `scientist_two/prompts.py`: Domain-agnostic prompts for Stages 1–6 and CoE I1–I4 auditors + writer fixers.
- `scientist_two/tools/academic_search.py`: Free academic APIs (OpenAlex + arXiv + Crossref + Semantic Scholar + DOI lookup) + hardened BibTeX verifier (paired with AGY `search_web`).
- `scientist_two/tools/latex_builder.py` & `templates/iclr2025/`: ICLR 2025 style file + Tectonic/pdflatex compiler + comment-aware citation extractor.
- `scientist_two/tools/workspace.py`: Isolated directory snapshotting, tamper-resistant baseline diff (original file diffs untruncated + binary inventory), and `SSHWorkspaceBackend`.
- `workflows/scientist_two.py` & `.agents/skills/scientist-two/SKILL.md`: Complete AGY `run_workflow` orchestrator and workspace skill.

## Milestone 3: Independent Adversarial Audit & Remediation (Completed)
- Dispatched independent read-only `Independent Paper Alignment Auditor` subagent against `ScientistTwo.pdf`.
- Fixed **11 P0 critical defects** and **12 P1 fidelity gaps**, including:
  - Fixed cross-process non-determinism in `tasks/demo_temp_scaling/code/dataset.py` (`hash()` -> `hashlib.sha256`).
  - Added `ENGINEERING_RUN_RESULT_SCHEMA` so `Subset Engineer` & `Full-Set Engineer` update hypothesis `h_new` across Stages 2, 4, and 6.
  - Added `Reject` verdict to `Ablation Critic` (Appendix B TeCh attribution rejection policy).
  - Hardened idempotent resume across Stages 1a, 4, 5, 6 (`meta_stage_done`), and 7 (`coe_audits_completed`).
  - Reordered CoE Stage 7 audits to **I2 (Spec) -> I4 (Method-Code) -> I3 (Reference) -> I1 (Reproducibility)** with strict failure gates and `missing_in_bib` enforcement.
  - Hardened `diff_against_baseline`, parallel worker exception isolation, path sanitization, and BibTeX/LaTeX parsers.
- Verified **8/8 unit & regression tests passing** (`tests/test_core.py`).

## Milestone 4: End-to-End Live Smoke Verification (Completed)
- Executed full pipeline on `tasks/demo_temp_scaling` (`smoke` profile, 6-regime multiclass calibration benchmark vs. Global Temperature Scaling baseline).
- Autonomously completed Stages 1–6 (including full Meta-Review `Refine` -> Cycle 1 re-ablation & re-drafting -> `Accept`) and Stage 7 CoE I1–I4 audits.
- Also verified idempotent `resume=True` recovery live after fixing an f-string escaping typo in `prompt_repro_auditor`.
- **Empirical Result (`RaoChan-Cal`, `r1_evolved_0_metaref0`) vs. SOTA Baseline (6-regime average)**:
  - ECE: `0.065992 -> 0.032692` (-50.5%)
  - Macro-ECE: `0.037096 -> 0.024404` (-34.2%)
  - NLL: `0.665278 -> 0.528754` (-20.5%)
  - Brier: `0.316369 -> 0.268641` (-15.1%)
  - Accuracy: `0.785819 -> 0.813406` (+2.76 pp)
- **CoE 4-Dimensional Integrity Audit**: `all_coe_passed = true` (I1 reproducible with 0 discrepancies, I2 0 spec violations, I3 31/31 verified refs with 0 hallucinated/missing, I4 7 discrepancies caught & fixed -> aligned=True; Tectonic PDF 0 errors / 0 warnings).

## Milestone 5: Human-in-the-Loop (HITL) Collaborative Discussion Gates (Completed)
- Implemented `autonomy_mode` (`"guided"` default vs `"autonomous"` strict paper mode) and 5 structured human review gates (`Gate 0` through `Gate 4`) in `scientist_two/gates.py`, `scientist_two/cli.py`, `scientist_two/prompts.py`, and `workflows/scientist_two.py`:
  - **Gate 0 (`gate_0_problem_brief`)**: Problem Familiarization Agent reads `problem.md` + `code/`, maps immutable eval files, recommends `local` vs `ssh:<host_name>`, and raises clarifying questions before Stage 1.
  - **Gate 1 (`gate_1_seed_ideas`)**: Pause after Stage 1 to review limitations & ranked seed ideas, filter/reorder seeds, inject human-authored hypotheses, or add hard design constraints.
  - **Gate 2 (`gate_2_best_selection`)**: Pause after Stage 3 to review evaluated traces & `h_best`, override candidate selection, or request an extra human-guided evolution round.
  - **Gate 3 (`gate_3_ablation_story_c{cycle}`)**: Pause after Stage 4 ablations to align attribution & paper narrative before Stage 5 drafting.
  - **Gate 4 (`gate_4_meta_decision_c{cycle}`)**: Pause after Stage 6 Meta-Review to decide whether to trigger Cycle 1 deep refactor or proceed straight to Stage 7 CoE I1–I4 audits.
- Added CLI helpers `gate-show` & `gate-approve`, updated `.agents/skills/scientist-two/SKILL.md`, and verified all 9 unit & HITL regression tests passing.

## Milestone 6: 5-Upgrade Hardening (Metis & Community Synthesis) + Second Adversarial Audit (Completed)
- **Upgrade 1 (Cryptographic Eval Sealing & Deterministic Claim Ledger)**:
  - Added `scientist_two/tools/integrity.py` (`seal_protected_files`, `verify_protected_files`, `restore_protected_files`, `verify_claim_ledger`).
  - SHA-256 seals immutable eval/dataset scripts + static benchmark data (`.csv`, `.tsv`, `.npy`, `.npz`, `.parquet`), enforced across Stages 2, 4, 5, 6, and fail-closed in Stage 7 CoE I2.
  - Added deterministic arithmetic Claim Ledger (`CLAIM_LEDGER_SCHEMA`) verifying verbatim spans (comment-stripped), rounding tolerances (commas, leading dots, LaTeX `\times 10^k`), units, and strict inequality checks against `baseline_subset` / `baseline_full` / candidate / ablation / rebuttal / `repro_verified` records.
- **Upgrade 2 (ScholarPeer Structured Review & Publication Cutoff)**:
  - Upgraded `academic_search.py` with `published_date`, upper/lower-bounded `filter_papers_by_cutoff` (preventing temporal leakage), and cutoff-aware over-fetching.
  - Added `review_protocol="scholarpeer"` (Claim/Question Extractor -> Cutoff-Filtered Literature & Technical Investigator -> Evidence-Grounded Peer-Reviewer Panel) and CoE I3 `entailment_issues` enforcement.
- **Upgrade 3 (6 Modular Run Modes)**:
  - Added `run_mode` (`"ideate"`, `"screen"`, `"ablate"`, `"review"`, `"audit"`, `"full"`) to save tokens and run individual research phases on demand without mutating external drafts.
- **Upgrade 4 (macOS Seatbelt Sandbox & Isolated Protected Evaluation)**:
  - Added `scientist_two/tools/sandbox.py` (`run_sandboxed` using `/usr/bin/sandbox-exec` + `/bin/zsh -f -c` with stripped credentials & Apple MPS preserved, plus `run_protected_evaluation` restoring pristine sealed files into isolated copies).
- **Upgrade 5 (Optional Official `PaperOrchestra` Writer Plugin)**:
  - Added `scientist_two/tools/paper_orchestra.py` exporting sanitized `raw_materials/` bundles and invoking upstream `google-research/paper-orchestra` `write_single_paper(...)` fail-closed (with `native` AGY + Tectonic kept as zero-dependency default).
- **Second Independent Adversarial Audit (`Post-Upgrade Code & Paper Alignment Auditor`)**:
  - Audited all 13 core files against `ScientistTwo.pdf` and upstream `google-research/paper-orchestra@ca1b3fa`; fixed **7 P0 critical bugs** (upstream PaperOrchestra API signature/output sync, `run_mode="review"` blank template skip & missing `code_final` crash, Gate 2 `--extra-evolution` infinite loop, Claim Ledger empty/inequality bypasses, Stage 4/5 seal gaps & Stage 7 receipt enforcement, `run_mode="audit"` in-place mutation) and **8 P1 bugs** (Seatbelt `-lc` RC leak, coarse cutoff date leak, stale PDF export, subset vs full-set baseline registry split, critic `success=True` guards, tolerance/comment parsing, rebuttal `try/except`, Stage 4 Reject resume).
- Verified **14/14 offline unit & regression tests passing** (`tests/test_core.py`, including live macOS `sandbox-exec` isolation check and mock upstream `PaperOrchestra` contract test).

## Milestone 7: Post-Audit Bugfixes, Official ICLR 2025 Template, Live M5/M6 E2E & Real NeurIPS 2025 Validation (Completed)
- **Code Defects & Security Fixes**:
  - Upgraded `build_recorded_metrics_registry` in `scientist_two/tools/integrity.py` to normalize both canonical (`baseline`/`proposed`) and real-world flat-prefixed (`baseline_average`/`baseline_per_regime`) keys plus optional `baseline_metric` in `CLAIM_LEDGER_SCHEMA`.
  - Fixed Stage 7 I1a `run_protected_evaluation` stale `cd <old_dir> && ...` escape bug (`_strip_leading_cd` in `scientist_two/tools/sandbox.py` + relative `entrypoint_script` execution in `workflows/scientist_two.py`) and eliminated wasted `writer_fixer` loops on code-level protected-eval failures.
  - Added `previous_cycle_snapshot` rollback in `workflows/scientist_two.py` so Cycle `c > 0` meta-refinement rejections in Stage 4 roll back cleanly to the validated Cycle `c - 1` `(P_new, C_best)` per § 3.6.
  - Fixed `REVIEWER_PERSONAS` silent truncation for `n_reviewers > 3`, propagated `sandbox_mode` & `execution_backend` across all coding/engineering/ablation/rebuttal prompts, wired `execution_backend="ssh:<host>"` end-to-end via `scientist_two.cli run-remote` + remote protected evaluation, and untracked personal `config/remote_hosts.json` (replaced in git with `config/remote_hosts.example.json`).
- **Official ICLR 2025 LaTeX Template**:
  - Replaced hand-written approximation with official `ICLR/Master-Template` `iclr2025_conference.sty`, `iclr2025_conference.bst`, and `natbib.sty`, verified with Tectonic (0 errors, 0 warnings on both template and full 26-page manuscript).
- **Live Milestone 5 & 6 E2E Verification (`tasks/smoke_m5_m6`, minimal `flash` budget)**:
  - **HITL Gate 0 + `run_mode="ideate"` + SHA-256 Eval Seal + Cutoff (`2026-09-01`)**: Clean pause at `gate_0_problem_brief`, human steering via `gate-approve --action steer` enforced (`CLARA`, 2-component closed-form calibrator, novelty 7.0/10), 2 protected files sealed.
  - **ScholarPeer Structured Review (`run_mode="review"`, `review_protocol="scholarpeer"`)**: Independently retrieved 31 pre-cutoff papers, flagged 6 missing SOTA baselines and 5 citation-entailment mismatches, and identified net-negative RL ablation (`4.0/10`, `Refine`).
  - **CoE Stage 7 Audit (`run_mode="audit"`, `sandbox_mode="macos_sandbox"`)**: SHA-256 Seal passed (`I2`), Deterministic Claim Ledger verified **316/316 quantitative claims** (`0` issues), official ICLR 2025 Tectonic PDF compiled with 0 errors/warnings, and live Seatbelt caught the `cd <old_dir>` escape bug (immediately fixed & covered by regression test).
- **Real NeurIPS 2025 Repository Validation (`tasks/treehfd_neurips2025`, `ThalesGroup/treehfd` from Appendix A.1 Table 12)**:
  - Executed `run_mode="screen"` (`macos_sandbox`, `publication_cutoff="2026-09-01"`, 1 seed budget) against unmodified official `treehfd` v1.4.3 across 4 regimes (`correlated_nonlinear`, `strong_collinear`, `high_order_mix`, `diabetes_real`).
  - Autonomously discovered **`Two-Scale TAG-HFD`** via Subset Critic -> Subset Engineer -> Full-Set Critic -> Full-Set Engineer, beating the real NeurIPS 2025 SOTA on **all 4 metrics simultaneously**: `resid_nmse` `0.012874 -> 0.012003` (-6.77%), `ortho_violation` `0.004677 -> 0.003880` (-17.04%, 4/4 regimes), `test_r2` `0.763919 -> 0.766195` (+0.0023), and `fit_time_sec` `0.6647s -> 0.2464s` (**2.70x faster**, 4/4 regimes), passing SHA-256 Seal & Inline CoE I2 Spec Filter.
- Verified **16/16 offline & live-sandbox regression tests passing** (`tests/test_core.py`).

## Milestone 8: Dual-Domain Support (`cs` vs `medical`) & Open-Source Release Hardening (Completed)
- **Seamless Domain Switching (`domain="cs"` default vs `domain="medical"`)**:
  - Added `VALID_DOMAINS = ("cs", "medical")` and `PipelineConfig.domain` in `scientist_two/config.py`, persisted `state.domain` in `scientist_two/state.py`, and surfaced domain metadata in HITL gate briefs (`scientist_two/gates.py`), CLI `status`, and `SUMMARY.md`.
  - Created Medical IMRaD LaTeX manuscript template (`templates/medical_imrad/main.tex`: Structured Abstract, IMRaD sections, Table 1 cohort summary, ethics/de-identification, Vancouver/numbered `unsrtnat` citations) and domain-aware `scaffold_draft(..., domain=...)` in `scientist_two/tools/latex_builder.py`, verified with Tectonic (0 errors, 0 warnings).
  - Integrated free **NCBI PubMed E-utilities API** (`search_pubmed`) into `scientist_two/tools/academic_search.py` with ISO publication-date normalization for `publication_cutoff` temporal-leakage filtering; `domain="medical"` prioritizes `pubmed -> openalex -> crossref -> arxiv`, and CLI commands (`search-papers`, `verify-refs`, `compile-pdf`) accept `--domain cs|medical`.
  - Added medical/clinical domain prompt specialization across Stages 1–7 (`scientist_two/prompts.py`), dedicated `MEDICAL_REVIEWER_PERSONAS` (Clinical/Physiology, Biostatistics, Reporting/Ethics, Signal Robustness, Translational Readiness) and Associate Editor Meta-Review in `workflows/scientist_two.py`, STROBE/TRIPOD+AI alignment, clinical subgroup/sensitivity ablations, and CoE I2 `no_patient_level_leakage` / `statistical_test_integrity` checks.
- **Open-Source Privacy & Hygiene Audit**:
  - Scrubbed private host IPs, personal SSH host aliases, and hardcoded local filesystem paths; ignored reference PDFs, local smoke fixtures, and secrets in `.gitignore`; added MIT `LICENSE`.
- Verified **17/17 offline, live-sandbox & Tectonic regression tests passing** (`tests/test_core.py`) plus live PubMed CLI retrieval.
