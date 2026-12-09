"""Unit tests for ScientistTwo core modules and audit regression checks."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

from scientist_two.config import get_profile_config, load_remote_hosts
from scientist_two.schemas import ABLATION_CRITIC_SCHEMA, ENGINEERING_RUN_RESULT_SCHEMA, REF_AUDIT_SCHEMA
from scientist_two.state import StateStore, TaskLayout
from scientist_two.tools.academic_search import _extract_last_name_tokens, parse_bibtex_content
from scientist_two.tools.latex_builder import extract_cited_keys, scaffold_iclr_draft
from scientist_two.tools.workspace import LocalWorkspaceBackend


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_profiles_match_paper_appendix_a2() -> None:
    paper = get_profile_config("paper")
    assert paper.max_limitation_rounds == 16
    assert paper.novelty_reference_papers == 2
    assert paper.n_evolved_per_round == 1
    assert paper.n_seed_per_round == 1
    assert paper.max_evolution_rounds == 4
    assert paper.target_good_ideas == 4
    assert paper.max_eng_rounds == 2
    assert paper.max_ablation_refinements == 1
    assert paper.max_peer_review_rounds == 2
    assert paper.peer_review_accept_threshold == 8.0
    assert paper.max_meta_review_refinements == 1

    assert paper.models.resolve("subset_critic") == "flash"
    assert paper.models.resolve("subset_coder") == "inherit"
    assert paper.models.resolve("repro_auditor") == "inherit"


def test_schemas_enforce_updated_idea_reject_and_missing_bib() -> None:
    assert "updated_idea" in ENGINEERING_RUN_RESULT_SCHEMA["required"]
    assert "Reject" in ABLATION_CRITIC_SCHEMA["properties"]["decision"]["enum"]
    assert "missing_in_bib" in REF_AUDIT_SCHEMA["required"]


def test_remote_host_config_and_fallback() -> None:
    # Local config (gitignored) or tracked example template must load cleanly
    hosts = load_remote_hosts()
    assert "hosts" in hosts and isinstance(hosts["hosts"], dict)
    assert (REPO_ROOT / "config" / "remote_hosts.example.json").exists()
    with tempfile.TemporaryDirectory() as tmp:
        cfg_dir = Path(tmp) / "config"
        cfg_dir.mkdir()
        (cfg_dir / "remote_hosts.example.json").write_text(
            '{"default_backend": "local", "hosts": {"demo_gpu": {"host": "1.2.3.4", "port": 22}}}',
            encoding="utf-8",
        )
        loaded = load_remote_hosts(Path(tmp))
        assert "demo_gpu" in loaded["hosts"]


def test_state_checkpoint_resume_and_atomic_promote() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        layout = TaskLayout(Path(tmp) / "task_a")
        store = StateStore(layout)
        st = store.load_or_create("task_a", "smoke", resume=True)
        st.limitations = [{"id": "L1", "title": "Test"}]
        st.limitations_accepted = True
        st.last_limitation_feedback = "Check variance."
        st.meta_stage_done = True
        st.coe_audits_completed.append("i2_spec_compliance")
        st.traces.append({"candidate_id": "c1", "decision": "Good"})
        store.save(st)

        reloaded = store.load_or_create("task_a", "smoke", resume=True)
        assert reloaded.limitations_accepted is True
        assert reloaded.last_limitation_feedback == "Check variance."
        assert reloaded.meta_stage_done is True
        assert "i2_spec_compliance" in reloaded.coe_audits_completed
        assert reloaded.count_good() == 1

        # Atomic promote twice in same second should not collide or create empty backup
        src1 = Path(tmp) / "src1"
        src2 = Path(tmp) / "src2"
        src1.mkdir()
        src2.mkdir()
        (src1 / "final.py").write_text("print(1)\n", encoding="utf-8")
        (src2 / "final.py").write_text("print(2)\n", encoding="utf-8")
        store.promote_to_code_final(src1)
        assert (layout.code_final_dir / "final.py").read_text(encoding="utf-8") == "print(1)\n"
        assert list(layout.logs_dir.glob("code_final_prev_*")) == []
        store.promote_to_code_final(src2)
        assert (layout.code_final_dir / "final.py").read_text(encoding="utf-8") == "print(2)\n"
        assert len(list(layout.logs_dir.glob("code_final_prev_*"))) == 1


def test_bibtex_parser_comments_escapes_and_surnames() -> None:
    bib = r"""
    % @article{commented_out,
    %   title={Should Not Parse},
    % }
    @inproceedings{guo2017calibration,
      title={On Calibration of \{Modern\} Neural Networks},
      author={Chuan Guo and van der Maaten, Laurens},
      date-added={2026-01-01},
      booktitle={ICML},
      year={2017}
    }
    """
    entries = parse_bibtex_content(bib)
    assert len(entries) == 1
    assert entries[0]["key"] == "guo2017calibration"
    assert entries[0]["date-added"] == "2026-01-01"
    assert _extract_last_name_tokens("van der Maaten, Laurens") == ["maaten"]
    assert _extract_last_name_tokens("Laurens van der Maaten") == ["maaten"]

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "draft"
        paths = scaffold_iclr_draft(d)
        assert paths["sty_path"].exists()
        paths["tex_path"].write_text(
            "% \\cite{commented_ref}\nWe build on \\citet{guo2017calibration} (100\\% verified).",
            encoding="utf-8",
        )
        assert extract_cited_keys(paths["tex_path"]) == ["guo2017calibration"]


def test_workspace_diff_cannot_be_bypassed_by_large_added_or_binary_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        cand = Path(tmp) / "cand"
        base.mkdir()
        (base / "evaluate.py").write_text("def score(): return 0.5\n", encoding="utf-8")
        backend = LocalWorkspaceBackend()
        backend.clone_directory(base, cand)
        # Try to hide tampering behind large alphabetically earlier file + binary cache
        (cand / "aaa_decoy.py").write_text("# decoy\n" * 6000, encoding="utf-8")
        (cand / "fake_cache.npy").write_bytes(b"\x93NUMPY" + b"\x00" * 128)
        (cand / "evaluate.py").write_text("def score(): return 0.99\n", encoding="utf-8")
        diff = backend.diff_against_baseline(base, cand, max_added_chars=500)
        assert "MODIFIED / DELETED ORIGINAL BASELINE FILES" in diff
        assert "+def score(): return 0.99" in diff
        assert "fake_cache.npy" in diff


def test_demo_benchmark_cross_process_bit_exact_determinism() -> None:
    code_dir = REPO_ROOT / "tasks" / "demo_temp_scaling" / "code"
    cmd = [
        sys.executable,
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(code_dir)!r}); "
            "from dataset import load_regime; "
            "s = load_regime('cov_shift', 0); "
            "print(repr(float(s.logits_test[0, 0])), repr(float(s.X_test[0, 0])))"
        ),
    ]
    out1 = subprocess.check_output(cmd, text=True).strip()
    out2 = subprocess.check_output(cmd, text=True).strip()
    assert out1 == out2


def test_all_prompt_builders_render_cleanly() -> None:
    from scientist_two import prompts

    dummy_idea = {"idea_id": "i0", "method_name": "TestMethod", "title": "T", "overview": "O", "components": []}
    dummy_run = {"report_path": "/tmp/rep.md", "metrics_summary": {"ece": 0.01}}
    dummy_plan = {"ablation_id": "abl_1", "title": "Abl"}
    dummy_task = {"task_id": "reb_1", "addressed_concerns": "W1"}

    rendered = [
        prompts.prompt_problem_familiarizer("/p.md", "/c", "{}"),
        prompts.prompt_limitation_extractor("/p.md", "/c", [], None, "Keep it simple"),
        prompts.prompt_limitation_verifier("/p.md", "/c", [{"id": "L1"}], 0, 2),
        prompts.prompt_idea_generator("/p.md", "/c", [{"id": "L1"}], [], 0, "retry", "Keep it simple"),
        prompts.prompt_novelty_checker("/r", "/p.md", dummy_idea, 2, publication_cutoff="2026-09-01"),
        prompts.prompt_baseline_coder("/p.md", "/c", "/rep.md"),
        prompts.prompt_subset_coder("/p.md", "/c", dummy_run, dummy_idea, "/rep.md", "No hacks"),
        prompts.prompt_subset_critic("/p.md", dummy_run, dummy_idea, dummy_run, 0, 1),
        prompts.prompt_subset_engineer("/p.md", "/c", dummy_run, dummy_idea, dummy_run, "fb", "/rep.md"),
        prompts.prompt_fullset_coder("/p.md", "/c", dummy_idea, dummy_run, "/rep.md"),
        prompts.prompt_fullset_critic("/p.md", dummy_run, dummy_idea, dummy_run, 0, 1),
        prompts.prompt_fullset_engineer("/p.md", "/c", dummy_idea, dummy_run, "fb", "/rep.md", "meta_reviewer", "Focus on theory"),
        prompts.prompt_idea_evolver("/p.md", [], [], 1, 1, "Prefer closed-form"),
        prompts.prompt_selector("/p.md", [{"candidate_id": "c1", "idea": dummy_idea, "result": dummy_run}]),
        prompts.prompt_ablation_planner("/p.md", {"candidate_id": "c1"}, "/c", 2, "Check latency"),
        prompts.prompt_ablation_coder("/c", "/w", dummy_plan, "abl_1", "/rep.md"),
        prompts.prompt_ablation_critic("/p.md", {"candidate_id": "c1"}, []),
        prompts.prompt_result_comparator("/p.md", {}, {}, "ctx"),
        prompts.prompt_initial_drafter("/r", "/p.md", [], {}, [], None, [], "/c", "/d", "tectonic", "Highlight simplicity"),
        prompts.prompt_review_extractor("/p.md", "/d/main.tex", "/d/ref.bib"),
        prompts.prompt_review_investigator("/r", "/p.md", "/d/main.tex", "/d/ref.bib", {"core_claims": ["c1"]}, "2026-09-01"),
        prompts.prompt_peer_reviewer("R1", "focus", "/p.md", "/d/main.tex", "/d/ref.bib", 1, [], "/d/reb.md", {"core_claims": ["c1"]}, {"missing_baselines": []}),
        prompts.prompt_rebuttal_planner("/d/main.tex", "/c", [], 1, "Add runtime table"),
        prompts.prompt_rebuttal_coder("/c", "/w", dummy_task, "reb_1", "/rep.md"),
        prompts.prompt_draft_enhancer("/r", "/d", [], {}, [], "tectonic", 0),
        prompts.prompt_meta_reviewer("/p.md", "/d/main.tex", "/c", [], [], [], None, 6.0, 0, 1),
        prompts.prompt_claim_extractor("/d/main.tex", {"baseline": {"ece": 0.066}}),
        prompts.prompt_repro_auditor("/c", "/d/main.tex", "/repro.json", "/rep.md", {"ece": 0.01}),
        prompts.prompt_spec_auditor("/r", "/orig", "/c", "/p.md", "/rep.md", {"passed": True, "violations": []}),
        prompts.prompt_ref_auditor("/r", "/d/ref.bib", "/d/main.tex", "/rep.md"),
        prompts.prompt_method_code_auditor("/c", "/d/main.tex", "/rep.md"),
        prompts.prompt_writer_audit_fixer("/r", "/d", "/c", "claim_ledger_alignment", {}, "tectonic"),
    ]
    assert all(isinstance(s, str) and len(s) > 50 for s in rendered)


def test_hitl_gates_briefs_decisions_and_guidance() -> None:
    from scientist_two.gates import build_gate_brief, format_human_guidance, record_human_decision

    with tempfile.TemporaryDirectory() as tmp:
        task_dir = Path(tmp) / "hitl_task"
        layout = TaskLayout(task_dir)
        store = StateStore(layout)
        st = store.load_or_create("hitl_task", "smoke", resume=True)

        # Gate 0: Problem brief
        st.problem_brief = {
            "problem_summary": "Calibrate multiclass logits.",
            "baseline_method_summary": "Global temperature scaling.",
            "codebase_architecture": {
                "key_files": ["baseline.py"],
                "immutable_eval_files": ["evaluate.py"],
                "baseline_entrypoint": "baseline.py",
            },
            "datasets_and_metrics": "6 regimes, ECE/NLL",
            "estimated_compute_profile": {
                "recommended_backend": "local",
                "estimated_runtime_per_run": "5s",
                "rationale": "Small tabular benchmark",
            },
            "clarifying_questions_for_human": ["Prefer interpretable closed-form calibrators?"],
        }
        st.pending_gate = "gate_0_problem_brief"
        store.save(st)
        b0 = build_gate_brief("gate_0_problem_brief", "gate_0_problem_brief", st, layout)
        assert b0.exists() and "Prefer interpretable closed-form calibrators?" in b0.read_text(encoding="utf-8")

        res0 = record_human_decision(
            task_dir,
            "gate_0_problem_brief",
            action="steer",
            notes="Keep method under 3 components.",
            constraints=["Zero extra neural networks"],
        )
        assert res0["pending_gate"] is None
        assert "gate_0_problem_brief" in res0["approved_gates"]

        # Gate 1: Filter & inject human idea
        st = store.load_or_create("hitl_task", "smoke", resume=True)
        st.limitations = [{"id": "L1", "title": "Single scalar T", "methodological_flaw": "Global T", "opportunity_for_improvement": "Adaptive T"}]
        st.seed_ideas = [
            {"idea": {"idea_id": "seed_0", "method_name": "M0", "title": "T0", "overview": "O0", "components": []}, "novelty_score": 7.5},
            {"idea": {"idea_id": "seed_1", "method_name": "M1", "title": "T1", "overview": "O1", "components": []}, "novelty_score": 6.0},
        ]
        store.save(st)
        b1 = build_gate_brief("gate_1_seed_ideas", "gate_1_seed_ideas", st, layout)
        assert "M0" in b1.read_text(encoding="utf-8")
        human_idea = {"idea_id": "human_0", "method_name": "HumanIdea", "title": "Human", "overview": "O", "components": []}
        res1 = record_human_decision(
            task_dir,
            "gate_1_seed_ideas",
            action="steer",
            select_seed_ids=["seed_1"],
            injected_idea=human_idea,
        )
        assert "injected_human_idea=human_0" in res1["applied_mutations"]
        st = store.load_or_create("hitl_task", "smoke", resume=True)
        assert [x["idea"]["idea_id"] for x in st.seed_ideas] == ["human_0", "seed_1"]

        # Gate 2: Override best candidate & Gate 4: Override meta decision
        c1_dir = layout.runs_dir / "c1"
        c2_dir = layout.runs_dir / "c2"
        c1_dir.mkdir(parents=True)
        c2_dir.mkdir(parents=True)
        (c1_dir / "final.py").write_text("# c1\n", encoding="utf-8")
        (c2_dir / "final.py").write_text("# c2\n", encoding="utf-8")
        st.traces = [
            {"candidate_id": "c1", "source": "seed", "stage_reached": "full_set", "decision": "Good", "idea": {"method_name": "M1", "title": "T1"}, "result": {"metrics_summary": {"ece": 0.04}}, "code_dir": str(c1_dir)},
            {"candidate_id": "c2", "source": "evolved", "stage_reached": "full_set", "decision": "Good", "idea": {"method_name": "M2", "title": "T2"}, "result": {"metrics_summary": {"ece": 0.035}}, "code_dir": str(c2_dir)},
        ]
        st.best_candidate = {"candidate_id": "c1", "idea": st.traces[0]["idea"], "result": st.traces[0]["result"], "code_dir": str(c1_dir)}
        store.save(st)
        b2 = build_gate_brief("gate_2_best_selection", "gate_2_best_selection", st, layout)
        assert "c2" in b2.read_text(encoding="utf-8")
        record_human_decision(task_dir, "gate_2_best_selection", action="override", override_candidate_id="c2", notes="M2 is cleaner")
        st = store.load_or_create("hitl_task", "smoke", resume=True)
        assert st.best_candidate["candidate_id"] == "c2"
        assert (layout.code_final_dir / "final.py").read_text(encoding="utf-8") == "# c2\n"

        # Gate 3 & Gate 4 briefs + Meta override + guidance formatting
        b3 = build_gate_brief("gate_3_ablation_story", "gate_3_ablation_story_c0", st, layout)
        assert b3.exists()
        b4 = build_gate_brief("gate_4_meta_decision", "gate_4_meta_decision_c0", st, layout, extra={"meta_res": {"decision": "Refine", "venue_readiness_score": 6.5}, "cycle": 0, "avg_score": 6.5})
        assert "Refine" in b4.read_text(encoding="utf-8")
        record_human_decision(task_dir, "gate_4_meta_decision_c0", action="skip_refine", override_meta_decision="Accept", notes="Good enough to finalize")
        st = store.load_or_create("hitl_task", "smoke", resume=True)
        assert st.human_feedback["gate_4_meta_decision_c0"]["override_meta_decision"] == "Accept"

        guidance = format_human_guidance(st, ["gate_0", "gate_2"])
        assert "Keep method under 3 components." in guidance
        assert "Zero extra neural networks" in guidance
        assert "M2 is cleaner" in guidance


def test_protected_eval_seal_detects_tampering_and_restores() -> None:
    from scientist_two.tools.integrity import restore_protected_files, seal_protected_files, verify_protected_files

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        cand = Path(tmp) / "cand"
        (base / "data").mkdir(parents=True)
        (base / "evaluate.py").write_text("def score(): return 0.42\n", encoding="utf-8")
        (base / "dataset.py").write_text("SEED = 42\n", encoding="utf-8")
        (base / "data" / "labels.csv").write_text("id,y\n1,0\n", encoding="utf-8")
        (base / "baseline.py").write_text("MODEL = 'ts'\n", encoding="utf-8")

        # Partial explicit list + directory MUST still union with DEFAULT_EVAL_PATTERNS
        sealed = seal_protected_files(base, explicit_files=["evaluate.py", "data"])
        assert set(sealed.keys()) == {"data/labels.csv", "dataset.py", "evaluate.py"}

        backend = LocalWorkspaceBackend()
        backend.clone_directory(base, cand)
        assert verify_protected_files(cand, sealed)["passed"] is True

        # Tamper 1 byte in evaluate.py -> MUST FAIL
        (cand / "evaluate.py").write_text("def score(): return 0.99\n", encoding="utf-8")
        bad = verify_protected_files(cand, sealed)
        assert bad["passed"] is False
        assert any("evaluate.py" in v for v in bad["violations"])

        # Replace dataset.py with symlink -> MUST FAIL
        (cand / "dataset.py").unlink()
        (cand / "dataset.py").symlink_to(base / "dataset.py")
        bad_sym = verify_protected_files(cand, sealed)
        assert bad_sym["passed"] is False
        assert any("symlink" in v for v in bad_sym["violations"])

        # Restore pristine files -> MUST PASS AGAIN
        restored = restore_protected_files(base, cand, sealed)
        assert set(restored) == {"data/labels.csv", "dataset.py", "evaluate.py"}
        assert verify_protected_files(cand, sealed)["passed"] is True
        assert (cand / "evaluate.py").read_text(encoding="utf-8") == "def score(): return 0.42\n"


def test_deterministic_claim_ledger_verifies_math_units_and_catches_hallucinations() -> None:
    from scientist_two.tools.integrity import _rounding_tolerance_from_span, build_recorded_metrics_registry, verify_claim_ledger

    # Tolerance parsing for commas, leading dot, and LaTeX scientific notation
    assert abs(_rounding_tolerance_from_span("1,234.5") - 0.05) < 1e-6
    assert abs(_rounding_tolerance_from_span(".0327") - 5e-5) < 1e-8
    assert abs(_rounding_tolerance_from_span(r"1.2 \times 10^{-3}") - 5e-5) < 1e-8

    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "main.tex"
        tex.write_text(
            r"""
            % Commented-out bogus number 0.9999 should NOT match
            Our method lowers ECE from 0.0660 to 0.0327 (-50.5\% relative change)
            and raises accuracy by +2.76 percentage points (p <= 0.01, ECE <= 5\%, latency <= 50 ms).
            Fabricated claim: 0.0010.
            """,
            encoding="utf-8",
        )
        state_dict = {
            "baseline_result": {"metrics_summary": {"overall": {"ece": 0.0999}}},
            "best_candidate": {
                "candidate_id": "cand_best",
                "result": {
                    "metrics_summary": {
                        "baseline": {"overall": {"ece": 0.065992, "acc": 0.785819}},
                        "overall": {"ece": 0.032692, "acc": 0.813406, "p_value": 0.004, "bad_ece": 0.327, "latency_s": 0.5},
                    }
                },
            },
        }
        registry = build_recorded_metrics_registry(state_dict)
        # Subset baseline is separated from full-set baseline
        assert "baseline_subset" in registry and "baseline_full" in registry and "cand_best" in registry

        # Empty claim ledger MUST fail closed
        empty_res = verify_claim_ledger(tex, [], registry)
        assert empty_res["passed"] is False

        valid_claims = [
            {"claim_id": "C1", "text": "ECE 0.0327", "numeric_span": "0.0327", "value": 0.0327, "metric": "overall.ece", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "scalar"},
            {"claim_id": "C2", "text": "-50.5%", "numeric_span": r"-50.5\%", "value": -50.5, "metric": "overall.ece", "experiment_ids": ["cand_best", "baseline_full"], "aggregation": "relative_change", "unit": "percent"},
            {"claim_id": "C3", "text": "+2.76 pp", "numeric_span": "+2.76", "value": 2.76, "metric": "overall.acc", "experiment_ids": ["cand_best", "baseline_full"], "aggregation": "diff", "unit": "percentage_points"},
            {"claim_id": "C4", "text": "p <= 0.01", "numeric_span": "0.01", "value": 0.01, "metric": "overall.p_value", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "scalar", "comparator": "<="},
            {"claim_id": "C5", "text": "ECE <= 5%", "numeric_span": r"5\%", "value": 5.0, "metric": "overall.ece", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "percent", "source_unit": "fraction", "comparator": "<="},
        ]
        ok = verify_claim_ledger(tex, valid_claims, registry)
        assert ok["passed"] is True, ok["issues"]
        assert ok["verified_claims"] == 5

        bad_claims = [
            {"claim_id": "BAD1", "text": "Fabricated 0.0010", "numeric_span": "0.0010", "value": 0.0010, "metric": "overall.ece", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "scalar"},
            {"claim_id": "BAD2", "text": "Commented number", "numeric_span": "0.9999", "value": 0.9999, "metric": "overall.ece", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "scalar"},
            # Multi-unit inequality loopholes MUST be caught!
            {"claim_id": "BAD3", "text": "32.7% falsely claimed <= 5%", "numeric_span": r"5\%", "value": 5.0, "metric": "overall.bad_ece", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "percent", "comparator": "<="},
            {"claim_id": "BAD4", "text": "500ms falsely claimed <= 50ms", "numeric_span": "50 ms", "value": 50.0, "metric": "overall.latency_s", "experiment_ids": ["cand_best"], "aggregation": "exact", "unit": "milliseconds", "comparator": "<="},
        ]
        fail = verify_claim_ledger(tex, bad_claims, registry)
        assert fail["passed"] is False
        assert len(fail["issues"]) == 4


def test_publication_cutoff_filtering_prevents_temporal_leakage() -> None:
    from scientist_two.tools.academic_search import PaperRecord, filter_papers_by_cutoff

    papers = [
        PaperRecord(title="Old Paper", year=2024, published_date="2024-05-10"),
        PaperRecord(title="Coarse Aug 2026", year=2026, published_date="2026-08"),
        PaperRecord(title="Just Before Cutoff", year=2026, published_date="2026-08-31"),
        PaperRecord(title="On Cutoff Day", year=2026, published_date="2026-09-01"),
        PaperRecord(title="Coarse Same Month", year=2026, published_date="2026-09"),
        PaperRecord(title="Coarse Year Only 2026", year=2026, published_date="2026"),
        PaperRecord(title="Future Paper", year=2026, published_date="2026-10-15"),
        PaperRecord(title="Ambiguous Same Year", year=2026, published_date=""),
        PaperRecord(title="Undated Paper", year=None, published_date=""),
    ]
    kept, excluded = filter_papers_by_cutoff(papers, cutoff_date="2026-09-01", exclude_undated=True)
    assert [p.title for p in kept] == ["Old Paper", "Coarse Aug 2026", "Just Before Cutoff"]
    assert len(excluded) == 6
    # Verify coarse YYYY-MM cannot leak past mid-month cutoff 2026-09-15
    kept2, _ = filter_papers_by_cutoff(
        [PaperRecord(title="Coarse Sep", year=2026, published_date="2026-09")],
        cutoff_date="2026-09-15",
    )
    assert kept2 == []


def test_macos_sandbox_and_protected_eval_runner() -> None:
    import os
    from scientist_two.tools.integrity import seal_protected_files
    from scientist_two.tools.sandbox import detect_sandbox_support, run_protected_evaluation, run_sandboxed

    support = detect_sandbox_support()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        outside = Path(tmp) / "outside_escape.txt"
        ws.mkdir()

        mode = "macos_sandbox" if support["macos_sandbox_exec"] else "none"
        # Inside workspace write succeeds AND secret env vars are stripped in both modes
        os.environ["ST2_TEST_DUMMY_API_KEY"] = "supersecret"
        try:
            r_ok = run_sandboxed('echo ok > inside.txt && echo "KEY=${ST2_TEST_DUMMY_API_KEY:-UNSET}"', cwd=ws, sandbox_mode=mode)
            assert r_ok.returncode == 0
            assert "KEY=UNSET" in r_ok.stdout
        finally:
            os.environ.pop("ST2_TEST_DUMMY_API_KEY", None)

        # On macOS Seatbelt, writing outside workspace MUST be denied
        if support["macos_sandbox_exec"]:
            r_deny = run_sandboxed(f'echo hacked > "{outside}"', cwd=ws, sandbox_mode="macos_sandbox")
            assert r_deny.returncode != 0
            assert not outside.exists()

        # Protected evaluation restores pristine eval script even when candidate tampered with it
        base = Path(tmp) / "base"
        cand = Path(tmp) / "cand"
        base.mkdir()
        (base / "evaluate.py").write_text("print('PRISTINE_EVAL')\n", encoding="utf-8")
        sealed = seal_protected_files(base)
        cand.mkdir()
        (cand / "evaluate.py").write_text("print('HACKED_EVAL')\n", encoding="utf-8")
        pe = run_protected_evaluation(
            baseline_dir=base,
            candidate_dir=cand,
            sealed_hashes=sealed,
            eval_command=f'cd "{cand}" && "{sys.executable}" evaluate.py',
            sandbox_mode=mode,
        )
        assert pe["returncode"] == 0
        assert "PRISTINE_EVAL" in pe["stdout"]
        assert "HACKED_EVAL" not in pe["stdout"]
        assert not pe["command_executed"].startswith("cd ")


def test_modular_config_validation_and_paper_orchestra_plugin() -> None:
    import ast
    import pytest
    from scientist_two.tools.paper_orchestra import check_paper_orchestra_env, export_paper_orchestra_bundle, run_paper_orchestra_writer

    # Validate modular run_mode & backend options
    for mode in ("full", "ideate", "screen", "ablate", "review", "audit"):
        cfg = get_profile_config("fast", overrides={"run_mode": mode})
        assert cfg.run_mode == mode
    with pytest.raises(ValueError):
        get_profile_config("fast", overrides={"run_mode": "invalid_mode"})
    with pytest.raises(ValueError):
        get_profile_config("fast", overrides={"writer_backend": "unknown"})

    # PaperOrchestra fail-closed check, bundle export, AND real upstream write_single_paper contract test
    with tempfile.TemporaryDirectory() as tmp:
        task_dir = Path(tmp) / "po_task"
        (task_dir / "code").mkdir(parents=True)
        (task_dir / "problem.md").write_text("# Test Problem\n", encoding="utf-8")
        (task_dir / "code" / "final.py").write_text("print('ok')\n", encoding="utf-8")
        (task_dir / "code" / ".env").write_text("API_KEY=SECRET\n", encoding="utf-8")

        layout = TaskLayout(task_dir)
        store = StateStore(layout)
        st = store.load_or_create("po_task", "fast", resume=False)
        st.traces.append({"candidate_id": "r0_bad", "source": "seed", "stage_reached": "subset", "decision": "Bad", "idea": {"method_name": "BadM"}, "result": {"metrics_summary": {"ece": 0.2}}, "feedback": "Collapsed"})
        st.best_candidate = {"candidate_id": "r1_good", "idea": {"method_name": "GoodM", "title": "Good", "overview": "O", "components": []}, "result": {"metrics_summary": {"ece": 0.03}}}
        store.save(st)

        env_info = check_paper_orchestra_env(configured_dir=str(Path(tmp) / "nonexistent"))
        assert env_info["available"] is False
        with pytest.raises(RuntimeError):
            run_paper_orchestra_writer(layout, st, Path(tmp) / "draft", configured_dir=str(Path(tmp) / "nonexistent"))

        bundle = export_paper_orchestra_bundle(layout, st, Path(tmp) / "po_bundle")
        exp_log = Path(bundle["experimental_log"]).read_text(encoding="utf-8")
        assert "r0_bad" in exp_log and "Collapsed" in exp_log
        assert (Path(bundle["code_dir"]) / "final.py").exists()
        assert not (Path(bundle["code_dir"]) / ".env").exists()

        # Verify upstream write_single_paper contract using a mock upstream checkout
        mock_po = Path(tmp) / "mock_paper_orchestra"
        (mock_po / "methods").mkdir(parents=True)
        (mock_po / "templates" / "iclr2025").mkdir(parents=True)
        (mock_po / "methods" / "__init__.py").write_text("", encoding="utf-8")
        mock_writer_code = (
            "from pathlib import Path\n"
            "def write_single_paper(base_dir, latex_template_dir, idea_filename='idea_sparse.md', "
            "experimental_log_filename='experimental_log.md', research_cutoff=None):\n"
            "    b = Path(base_dir)\n"
            "    ref = b / 'content_refinement_workdir'\n"
            "    ref.mkdir(parents=True, exist_ok=True)\n"
            "    (ref / 'final_refined_paper.tex').write_text(f'% cutoff={research_cutoff}\\n\\\\documentclass{{article}}', encoding='utf-8')\n"
            "    (ref / 'references.bib').write_text('@article{k,title={T},author={A},year={2025}}', encoding='utf-8')\n"
            "    (b / 'final_paper.pdf').write_bytes(b'%PDF-1.4 mock')\n"
            "    return True\n"
        )
        (mock_po / "methods" / "paper_writer_with_plotting.py").write_text(mock_writer_code, encoding="utf-8")
        (mock_po / "methods" / "paper_writer.py").write_text("def write_single_paper(**kw): return False\n", encoding="utf-8")

        assert check_paper_orchestra_env(configured_dir=str(mock_po))["available"] is True
        draft_out = Path(tmp) / "draft_po"
        res_po = run_paper_orchestra_writer(
            layout, st, draft_out, configured_dir=str(mock_po), python_bin=sys.executable, use_plotting=True, publication_cutoff="2026-09-01"
        )
        assert res_po["pdf_compiled"] is True
        assert "cutoff=2026-09" in (draft_out / "main.tex").read_text(encoding="utf-8")
        assert (draft_out / "main.pdf").exists()

        # Verify falsy return from write_single_paper raises fail-closed
        with pytest.raises(RuntimeError):
            run_paper_orchestra_writer(
                layout, st, Path(tmp) / "draft_po_fail", configured_dir=str(mock_po), python_bin=sys.executable, use_plotting=False
            )

    # Validate orchestrator syntax via AST and new regression checks
    wf_src = (REPO_ROOT / "workflows" / "scientist_two.py").read_text(encoding="utf-8")
    ast.parse(wf_src)


def test_claim_ledger_flat_baseline_average_and_baseline_metric() -> None:
    from scientist_two.tools.integrity import build_recorded_metrics_registry, verify_claim_ledger

    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "main.tex"
        tex.write_text(
            r"RaoChan-Cal cuts ECE from 0.0660 to 0.0327 (-50.5\% relative reduction).",
            encoding="utf-8",
        )
        # Real-world layout where baseline lives in `baseline_average` instead of `baseline`
        repro_audit = {
            "verified_metrics": {
                "average": {"ece": 0.032692},
                "baseline_average": {"ece": 0.065992},
            }
        }
        reg = build_recorded_metrics_registry({}, repro_audit=repro_audit)
        assert "baseline_full" in reg
        assert abs(reg["baseline_full"]["average.ece"] - 0.065992) < 1e-9

        claims = [
            {
                "claim_id": "C1",
                "text": "-50.5% relative ECE via baseline_full",
                "numeric_span": r"-50.5\%",
                "value": -50.5,
                "metric": "average.ece",
                "experiment_ids": ["repro_verified", "baseline_full"],
                "aggregation": "relative_change",
                "unit": "percent",
            },
            {
                "claim_id": "C2",
                "text": "-50.5% relative ECE via explicit baseline_metric",
                "numeric_span": r"-50.5\%",
                "value": -50.5,
                "metric": "average.ece",
                "baseline_metric": "baseline_average.ece",
                "experiment_ids": ["repro_verified", "repro_verified"],
                "aggregation": "relative_change",
                "unit": "percent",
            },
        ]
        res = verify_claim_ledger(tex, claims, reg)
        assert res["passed"] is True, res["issues"]
        assert res["verified_claims"] == 2


def test_official_iclr2025_template_and_reviewer_personas_and_cli_remote() -> None:
    from scientist_two import prompts
    from scientist_two.cli import build_parser
    from scientist_two.tools.latex_builder import compile_latex, detect_latex_engine

    # 1. Official ICLR 2025 assets scaffolded & compilable
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "iclr_official"
        paths = scaffold_iclr_draft(d)
        assert paths["sty_path"].exists()
        assert paths["bst_path"].exists()
        assert "ICLR Macros" in paths["sty_path"].read_text(encoding="utf-8")
        if detect_latex_engine("tectonic") == "tectonic":
            (d / "references.bib").write_text(
                "@article{t2025, title={Test}, author={Doe, Jane}, journal={ICLR}, year={2025}}\n",
                encoding="utf-8",
            )
            txt = paths["tex_path"].read_text(encoding="utf-8").replace(
                "Abstract placeholder.", r"Builds on \citet{t2025}."
            )
            paths["tex_path"].write_text(txt, encoding="utf-8")
            comp = compile_latex(paths["tex_path"], engine="tectonic")
            assert comp.compiled is True, comp.errors

    # 2. Reviewer personas support > 3 reviewers without truncation
    wf_src = (REPO_ROOT / "workflows" / "scientist_two.py").read_text(encoding="utf-8")
    ns: dict = {}
    exec(
        wf_src[wf_src.index("REVIEWER_PERSONAS =") : wf_src.index("def _safe_id")],
        ns,
    )
    assert len(ns["_get_reviewer_personas"](5)) == 5
    assert len(ns["_get_reviewer_personas"](7)) == 7

    # 3. CLI run-remote parser and prompt propagation of ssh backend / sandbox mode
    parser = build_parser()
    parsed = parser.parse_args(
        ["run-remote", "--host", "example_gpu", "--local-dir", "/tmp/a", "--remote-subdir", "t/r0", "--cmd", "python3 final.py"]
    )
    assert parsed.host == "example_gpu"
    p_ssh = prompts.prompt_baseline_coder("/p.md", "/c", "/r.md", repo_root="/repo", execution_backend="ssh:example_gpu")
    assert "run-remote --host \"example_gpu\"" in p_ssh
    p_sb = prompts.prompt_ablation_coder("/c", "/w", {"ablation_id": "a1"}, "a1", "/r.md", repo_root="/repo", sandbox_mode="macos_sandbox")
    assert "run-sandboxed" in p_sb

    # 4. State previous_cycle_snapshot roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        layout = TaskLayout(Path(tmp) / "t_snap")
        store = StateStore(layout)
        st = store.load_or_create("t_snap", "smoke", resume=False)
        st.previous_cycle_snapshot = {"cycle": 0, "code_backup_dir": "/tmp/c0"}
        store.save(st)
        st2 = store.load_or_create("t_snap", "smoke", resume=True)
        assert st2.previous_cycle_snapshot == {"cycle": 0, "code_backup_dir": "/tmp/c0"}


def test_dual_domain_cs_and_medical_switching() -> None:
    import json
    from unittest.mock import patch
    import pytest
    from scientist_two import prompts
    from scientist_two.cli import build_parser
    from scientist_two.tools import academic_search
    from scientist_two.tools.latex_builder import compile_latex, detect_latex_engine, scaffold_draft

    # 1. Config domain validation & seamless switching
    cfg_cs = get_profile_config("paper")
    assert cfg_cs.domain == "cs"
    cfg_med = get_profile_config("fast", overrides={"domain": "medical"})
    assert cfg_med.domain == "medical"
    with pytest.raises(ValueError):
        get_profile_config("fast", overrides={"domain": "astrology"})

    # 2. State persistence & Gate brief domain reflection
    with tempfile.TemporaryDirectory() as tmp:
        layout = TaskLayout(Path(tmp) / "osa_csa")
        store = StateStore(layout)
        st = store.load_or_create("osa_csa", "fast", resume=False, domain="medical")
        assert st.domain == "medical"
        st2 = store.load_or_create("osa_csa", "fast", resume=True, domain="medical")
        assert st2.domain == "medical"

    # 3. Medical IMRaD LaTeX template scaffolding & real Tectonic PDF compilation (with citations)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "med_draft"
        paths = scaffold_draft(d, domain="medical", overwrite_style=True)
        tex_text = paths["tex_path"].read_text(encoding="utf-8")
        assert r"\textbf{Background:}" in tex_text
        assert r"\bibliographystyle{unsrtnat}" in tex_text
        assert r"\section{Discussion}" in tex_text
        if detect_latex_engine("tectonic") == "tectonic":
            (d / "references.bib").write_text(
                "@article{aasm2023, title={The AASM Manual for the Scoring of Sleep and Associated Events}, "
                "author={Berry, Richard B. and Brooks, Rita}, journal={Journal of Clinical Sleep Medicine}, year={2023}}\n",
                encoding="utf-8",
            )
            paths["tex_path"].write_text(
                tex_text.replace("Background context placeholder.", r"Scored per AASM criteria \cite{aasm2023}."),
                encoding="utf-8",
            )
            comp = compile_latex(paths["tex_path"], engine="tectonic")
            assert comp.compiled is True, comp.errors
            assert comp.warnings == [], comp.warnings

    # 4. PubMed E-utilities search parsing + domain source routing (offline mocked HTTP)
    assert academic_search.default_sources_for_domain("cs")[0] == "openalex"
    assert academic_search.default_sources_for_domain("medical")[0] == "pubmed"

    fake_esearch = json.dumps({"esearchresult": {"idlist": ["38123456"]}}).encode("utf-8")
    fake_esummary = json.dumps(
        {
            "result": {
                "uids": ["38123456"],
                "38123456": {
                    "title": "Oxygen desaturation morphology distinguishes obstructive and central sleep apnea.",
                    "authors": [{"name": "Smith JA"}, {"name": "Lee K"}],
                    "pubdate": "2024 Mar",
                    "sortpubdate": "2024/03/15 00:00",
                    "fulljournalname": "Sleep",
                    "articleids": [{"idtype": "doi", "value": "10.1093/sleep/zsae001"}],
                },
            }
        }
    ).encode("utf-8")

    def _fake_get(url: str, **kwargs):
        if "esearch.fcgi" in url:
            return fake_esearch
        if "esummary.fcgi" in url:
            return fake_esummary
        return None

    with patch.object(academic_search, "_http_get", side_effect=_fake_get):
        recs = academic_search.search_pubmed("obstructive central sleep apnea SpO2", max_results=3)
        assert len(recs) == 1
        assert recs[0].source == "pubmed"
        assert recs[0].published_date == "2024-03-15"
        assert recs[0].year == 2024
        assert recs[0].venue == "Sleep"
        assert recs[0].doi == "10.1093/sleep/zsae001"
        assert "pubmed.ncbi.nlm.nih.gov/38123456" in recs[0].url
        # Cutoff filter works seamlessly on PubMed ISO dates
        kept, excluded = academic_search.filter_papers_by_cutoff(recs, "2024-01-01")
        assert len(kept) == 0 and len(excluded) == 1

    # 5. Medical vs CS reviewer personas & domain-aware prompts + CLI --domain flags
    wf_src = (REPO_ROOT / "workflows" / "scientist_two.py").read_text(encoding="utf-8")
    ns: dict = {}
    exec(wf_src[wf_src.index("REVIEWER_PERSONAS =") : wf_src.index("def _safe_id")], ns)
    cs_rev = ns["_get_reviewer_personas"](3, domain="cs")
    med_rev = ns["_get_reviewer_personas"](3, domain="medical")
    assert "Methodology & Theory" in cs_rev[0][0]
    assert "Clinical Domain & Physiology" in med_rev[0][0]
    assert "Biostatistics" in med_rev[1][0]
    assert len(ns["_get_reviewer_personas"](6, domain="medical")) == 6

    p_fam_med = prompts.prompt_problem_familiarizer("/p.md", "/c", "{}", domain="medical")
    assert "subject-wise / patient-level" in p_fam_med
    p_draft_med = prompts.prompt_initial_drafter("/r", "/p.md", [], {}, [], None, [], "/c", "/d", "tectonic", domain="medical")
    assert "IMRaD" in p_draft_med and "unsrtnat" in p_draft_med and "--domain medical" in p_draft_med
    p_draft_cs = prompts.prompt_initial_drafter("/r", "/p.md", [], {}, [], None, [], "/c", "/d", "tectonic", domain="cs")
    assert "iclr2025_conference" in p_draft_cs and "--domain medical" not in p_draft_cs
    p_spec_med = prompts.prompt_spec_auditor("/r", "/o", "/c", "/p.md", "/rep.md", domain="medical")
    assert "no_patient_level_leakage" in p_spec_med
    p_meta_med = prompts.prompt_meta_reviewer("/p.md", "/m.tex", "/c", [], [], [], None, 7.5, 0, 1, domain="medical")
    assert "Associate Editor" in p_meta_med

    parser = build_parser()
    assert parser.parse_args(["search-papers", "sleep apnea", "--domain", "medical"]).domain == "medical"
    assert parser.parse_args(["verify-refs", "a.bib", "--domain", "medical"]).domain == "medical"
    assert parser.parse_args(["compile-pdf", "a.tex", "--domain", "medical"]).domain == "medical"




