"""JSON Schemas for every ScientistTwo specialized agent.

All schemas follow JSON Schema Draft-07 and are passed directly to AGY `run_workflow`
`agent(..., schema=...)` so every agent step produces strictly validated structured data.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Gate 0: Problem & Codebase Familiarization (HITL)
# ---------------------------------------------------------------------------

PROBLEM_BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "problem_summary": {"type": "string"},
        "baseline_method_summary": {"type": "string"},
        "codebase_architecture": {
            "type": "object",
            "properties": {
                "key_files": {"type": "array", "items": {"type": "string"}},
                "immutable_eval_files": {"type": "array", "items": {"type": "string"}},
                "baseline_entrypoint": {"type": "string"},
            },
            "required": ["key_files", "immutable_eval_files", "baseline_entrypoint"],
        },
        "datasets_and_metrics": {"type": "string"},
        "estimated_compute_profile": {
            "type": "object",
            "properties": {
                "recommended_backend": {
                    "type": "string",
                    "description": "'local' or 'ssh:<host_name>' matching a registered host in config/remote_hosts.json.",
                },
                "estimated_runtime_per_run": {"type": "string"},
                "rationale": {"type": "string"},
            },
            "required": ["recommended_backend", "estimated_runtime_per_run", "rationale"],
        },
        "initial_risks_or_ambiguities": {"type": "array", "items": {"type": "string"}},
        "clarifying_questions_for_human": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        },
    },
    "required": [
        "problem_summary",
        "baseline_method_summary",
        "codebase_architecture",
        "datasets_and_metrics",
        "estimated_compute_profile",
        "clarifying_questions_for_human",
    ],
}

# ---------------------------------------------------------------------------
# Stage 1: Generating Novel Seed Ideas (§ 3.1, Fig. 4, Appendix C pp. 34-39)
# ---------------------------------------------------------------------------

LIMITATION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "Short identifier such as L1, L2, ..."},
        "title": {"type": "string", "description": "Concise limitation title."},
        "methodological_flaw": {
            "type": "string",
            "description": "Exact technical or theoretical flaw in the baseline method.",
        },
        "why_it_limits": {
            "type": "string",
            "description": "Concrete empirical or theoretical consequence of this flaw.",
        },
        "opportunity_for_improvement": {
            "type": "string",
            "description": "Actionable research direction to resolve the flaw without changing the evaluation protocol.",
        },
    },
    "required": ["id", "title", "methodological_flaw", "why_it_limits", "opportunity_for_improvement"],
}

LIMITATION_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "limitations": {
            "type": "array",
            "items": LIMITATION_ITEM_SCHEMA,
            "minItems": 1,
        },
        "summary": {"type": "string"},
    },
    "required": ["limitations", "summary"],
}

LIMITATION_VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["accept", "refine"]},
        "missing_angles": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Under-explored theoretical or empirical bottlenecks not yet covered.",
        },
        "feedback": {"type": "string"},
    },
    "required": ["verdict", "missing_angles", "feedback"],
}

IDEA_COMPONENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "addresses_limitation_ids": {"type": "array", "items": {"type": "string"}},
        "mechanism": {"type": "string", "description": "Precise mathematical / algorithmic specification."},
        "expected_effect": {"type": "string"},
    },
    "required": ["name", "addresses_limitation_ids", "mechanism", "expected_effect"],
}

IDEA_PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "idea_id": {"type": "string"},
        "method_name": {"type": "string", "description": "Memorable short acronym/name for the proposed method."},
        "title": {"type": "string"},
        "overview": {"type": "string"},
        "target_limitation_ids": {"type": "array", "items": {"type": "string"}},
        "components": {
            "type": "array",
            "items": IDEA_COMPONENT_SCHEMA,
            "minItems": 1,
        },
        "implementation_plan": {
            "type": "string",
            "description": "Concrete plan for modifying the baseline codebase while keeping evaluation protocol strictly intact.",
        },
        "distinct_from_prior_ideas": {"type": "string"},
    },
    "required": [
        "idea_id",
        "method_name",
        "title",
        "overview",
        "target_limitation_ids",
        "components",
        "implementation_plan",
    ],
}

NOVELTY_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "novelty_score": {
            "type": "number",
            "minimum": 1,
            "maximum": 10,
            "description": "Originality and methodological significance score on a 1-10 scale.",
        },
        "retrieved_references": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "authors_or_venue": {"type": "string"},
                    "url": {"type": "string"},
                    "overlap_analysis": {"type": "string"},
                },
                "required": ["title", "url", "overlap_analysis"],
            },
            "minItems": 1,
        },
        "is_methodological_not_config_only": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": [
        "novelty_score",
        "retrieved_references",
        "is_methodological_not_config_only",
        "rationale",
    ],
}

# ---------------------------------------------------------------------------
# Stage 2: Evaluating Ideas — Subset to Full-Set (§ 3.2, Fig. 5)
# ---------------------------------------------------------------------------

CODING_RUN_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "success": {"type": "boolean"},
        "entrypoint_script": {"type": "string", "description": "Relative path to reproducible script (e.g. final.py)."},
        "reproduce_command": {"type": "string", "description": "Exact shell command to reproduce all reported numbers."},
        "report_path": {"type": "string", "description": "Path to markdown experimental report."},
        "metrics_summary": {
            "type": "object",
            "description": "Structured key metrics across datasets/splits.",
        },
        "modified_files": {"type": "array", "items": {"type": "string"}},
        "implementation_notes": {"type": "string"},
        "error_summary": {"type": "string"},
    },
    "required": [
        "success",
        "entrypoint_script",
        "reproduce_command",
        "report_path",
        "metrics_summary",
        "modified_files",
        "implementation_notes",
    ],
}

ENGINEERING_RUN_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "success": {"type": "boolean"},
        "updated_idea": {
            **IDEA_PROPOSAL_SCHEMA,
            "description": "Updated hypothesis h_new reflecting all algorithmic, structural, or pruning changes made during engineering refinement (§ 3.2, § 3.4, § 3.6).",
        },
        "entrypoint_script": {"type": "string", "description": "Relative path to reproducible script (e.g. final.py)."},
        "reproduce_command": {"type": "string", "description": "Exact shell command to reproduce all reported numbers."},
        "report_path": {"type": "string", "description": "Path to markdown experimental report."},
        "metrics_summary": {
            "type": "object",
            "description": "Structured key metrics across datasets/splits.",
        },
        "modified_files": {"type": "array", "items": {"type": "string"}},
        "implementation_notes": {"type": "string"},
        "error_summary": {"type": "string"},
    },
    "required": [
        "success",
        "updated_idea",
        "entrypoint_script",
        "reproduce_command",
        "report_path",
        "metrics_summary",
        "modified_files",
        "implementation_notes",
    ],
}

IDEA_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["Good", "Bad", "Engineer"]},
        "beats_baseline_holistically": {"type": "boolean"},
        "relative_gain_summary": {"type": "string"},
        "diagnosis": {"type": "string", "description": "Evidence-grounded analysis of wins, trade-offs, or failures."},
        "engineering_feedback": {
            "type": "string",
            "description": "Concrete refinement instructions if decision is Engineer, or lessons learned if Bad/Good.",
        },
    },
    "required": [
        "decision",
        "beats_baseline_holistically",
        "relative_gain_summary",
        "diagnosis",
        "engineering_feedback",
    ],
}

# ---------------------------------------------------------------------------
# Stage 3: Refining Ideas & Selection (§ 3.3, Fig. 6)
# ---------------------------------------------------------------------------

EVOLVED_IDEAS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "lessons_from_traces": {"type": "array", "items": {"type": "string"}},
        "ideas": {
            "type": "array",
            "items": IDEA_PROPOSAL_SCHEMA,
            "minItems": 1,
        },
    },
    "required": ["lessons_from_traces", "ideas"],
}

BEST_IDEA_SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "selected_candidate_id": {"type": "string"},
        "rationale": {"type": "string"},
        "ranking": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["candidate_id", "summary"],
            },
        },
    },
    "required": ["selected_candidate_id", "rationale", "ranking"],
}

# ---------------------------------------------------------------------------
# Stage 4: Ablation Studies & Refinement (§ 3.4, Fig. 7)
# ---------------------------------------------------------------------------

ABLATION_PLAN_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ablation_id": {"type": "string"},
        "title": {"type": "string"},
        "target_component": {"type": "string"},
        "hypothesis_tested": {"type": "string"},
        "variants": {"type": "array", "items": {"type": "string"}, "minItems": 2},
        "execution_instructions": {"type": "string"},
    },
    "required": [
        "ablation_id",
        "title",
        "target_component",
        "hypothesis_tested",
        "variants",
        "execution_instructions",
    ],
}

ABLATION_PLAN_LIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plans": {
            "type": "array",
            "items": ABLATION_PLAN_ITEM_SCHEMA,
            "minItems": 1,
        }
    },
    "required": ["plans"],
}

ABLATION_EXECUTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ablation_id": {"type": "string"},
        "success": {"type": "boolean"},
        "script_path": {"type": "string"},
        "report_path": {"type": "string"},
        "findings_summary": {"type": "string"},
        "metrics_table": {"type": "object"},
    },
    "required": ["ablation_id", "success", "script_path", "report_path", "findings_summary", "metrics_table"],
}

ABLATION_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["Good", "Refine", "Reject"],
            "description": "Good: clean attribution; Refine: prune/redesign components; Reject: gains come solely from generic tricks rather than proposed innovation (Appendix B TeCh policy).",
        },
        "attribution_clean": {
            "type": "boolean",
            "description": "True only if empirical gains come from the proposed algorithmic mechanism rather than generic training tricks or inert modules.",
        },
        "redundant_or_harmful_components": {"type": "array", "items": {"type": "string"}},
        "critique": {"type": "string"},
        "refinement_instructions": {"type": "string"},
    },
    "required": [
        "decision",
        "attribution_clean",
        "redundant_or_harmful_components",
        "critique",
        "refinement_instructions",
    ],
}

RESULT_COMPARISON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "prefer_new": {
            "type": "boolean",
            "description": "True if and only if the refined candidate strictly improves over the previous best across holistic benchmark metrics and scientific cleanliness.",
        },
        "comparison_summary": {"type": "string"},
        "metric_deltas": {"type": "string"},
    },
    "required": ["prefer_new", "comparison_summary", "metric_deltas"],
}

# ---------------------------------------------------------------------------
# Stage 5: Manuscript Drafting & Peer-Review / Rebuttal (§ 3.5, Fig. 7)
# ---------------------------------------------------------------------------

DRAFT_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tex_path": {"type": "string"},
        "bib_path": {"type": "string"},
        "pdf_path": {"type": "string"},
        "pdf_compiled": {"type": "boolean"},
        "figure_paths": {"type": "array", "items": {"type": "string"}},
        "sections_written": {"type": "array", "items": {"type": "string"}},
        "summary_of_changes": {"type": "string"},
    },
    "required": ["tex_path", "bib_path", "pdf_compiled", "sections_written", "summary_of_changes"],
}

REVIEW_CONTEXT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "proposed_method_summary": {"type": "string"},
        "core_claims": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "reported_baselines": {"type": "array", "items": {"type": "string"}},
        "novelty_search_queries": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "novelty_questions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "technical_soundness_questions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
    "required": [
        "proposed_method_summary",
        "core_claims",
        "reported_baselines",
        "novelty_search_queries",
        "novelty_questions",
        "technical_soundness_questions",
    ],
}

REVIEW_INVESTIGATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "publication_cutoff": {"type": "string"},
        "prior_work_timeline": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "year": {"type": "string"},
                    "venue": {"type": "string"},
                    "relation_to_submission": {"type": "string"},
                },
                "required": ["title", "year", "relation_to_submission"],
            },
        },
        "missing_baselines": {"type": "array", "items": {"type": "string"}},
        "novelty_qa": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question", "answer"],
            },
        },
        "technical_qa": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "severity": {"type": "string", "enum": ["minor", "moderate", "major"]},
                },
                "required": ["question", "answer", "severity"],
            },
        },
        "citation_entailment_flags": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Cases where an existing citation may not actually support the manuscript's claim.",
        },
        "investigation_summary": {"type": "string"},
    },
    "required": [
        "prior_work_timeline",
        "missing_baselines",
        "novelty_qa",
        "technical_qa",
        "citation_entailment_flags",
        "investigation_summary",
    ],
}

PEER_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reviewer_persona": {"type": "string"},
        "overall_score": {"type": "number", "minimum": 1, "maximum": 10},
        "confidence": {"type": "number", "minimum": 1, "maximum": 5},
        "summary": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "weaknesses": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "questions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "suggested_experiments": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "reviewer_persona",
        "overall_score",
        "confidence",
        "summary",
        "strengths",
        "weaknesses",
        "questions",
    ],
}

REBUTTAL_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "addressed_concerns": {"type": "string"},
                    "experiment_description": {"type": "string"},
                    "expected_artifact": {"type": "string"},
                },
                "required": ["task_id", "addressed_concerns", "experiment_description", "expected_artifact"],
            },
        },
        "writing_revisions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["tasks", "writing_revisions"],
}

REBUTTAL_EXECUTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "success": {"type": "boolean"},
        "script_path": {"type": "string"},
        "report_path": {"type": "string"},
        "results_summary": {"type": "string"},
        "metrics_table": {"type": "object"},
    },
    "required": ["task_id", "success", "script_path", "report_path", "results_summary", "metrics_table"],
}

# ---------------------------------------------------------------------------
# Stage 6: Meta-Reviewing (§ 3.6, Fig. 7)
# ---------------------------------------------------------------------------

META_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["Accept", "Refine"]},
        "venue_readiness_score": {"type": "number", "minimum": 1, "maximum": 10},
        "meta_summary": {"type": "string"},
        "critical_methodological_weaknesses": {"type": "array", "items": {"type": "string"}},
        "meta_critique": {
            "type": "string",
            "description": "Strategic actionable refinement directive if decision == Refine.",
        },
    },
    "required": [
        "decision",
        "venue_readiness_score",
        "meta_summary",
        "critical_methodological_weaknesses",
        "meta_critique",
    ],
}

# ---------------------------------------------------------------------------
# CoE 4-Dimensional Integrity Audits (§ 4.2, Table 7, Appendix C pp. 47-50)
# ---------------------------------------------------------------------------

REPRO_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reproduction": {"type": "boolean"},
        "reproduce_command": {"type": "string"},
        "verified_metrics": {"type": "object"},
        "discrepancies": {"type": "array", "items": {"type": "string"}},
        "report_path": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["reproduction", "reproduce_command", "verified_metrics", "discrepancies", "report_path", "summary"],
}

SPEC_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "spec_violation": {"type": "boolean"},
        "violations": {"type": "array", "items": {"type": "string"}},
        "checked_dimensions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "e.g. eval_protocol_immutability, no_test_leakage, no_hardcoded_answers, fair_compute_budget",
        },
        "report_path": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["spec_violation", "violations", "checked_dimensions", "summary"],
}

REF_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "total_references": {"type": "integer"},
        "hallucinated_keys": {"type": "array", "items": {"type": "string"}},
        "missing_in_bib": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Citation keys used in main.tex that are missing from references.bib.",
        },
        "entailment_issues": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Citations that exist in literature but do not actually support the specific claim made in main.tex.",
        },
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bib_key": {"type": "string"},
                    "status": {"type": "string", "enum": ["verified", "needs_fix", "hallucinated"]},
                    "reason": {"type": "string"},
                    "replacement_bibtex": {"type": "string"},
                },
                "required": ["bib_key", "status", "reason"],
            },
        },
        "report_path": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["total_references", "hallucinated_keys", "missing_in_bib", "corrections", "summary"],
}

CLAIM_LEDGER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "claim_id": {"type": "string"},
                    "text": {"type": "string"},
                    "numeric_span": {"type": "string"},
                    "value": {"type": "number"},
                    "metric": {"type": "string"},
                    "baseline_metric": {
                        "type": "string",
                        "description": "Optional alternate metric key in experiment_ids[1] for diff/relative_change when baseline uses a distinct key.",
                    },
                    "experiment_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "aggregation": {"type": "string", "enum": ["exact", "mean", "diff", "relative_change"]},
                    "unit": {
                        "type": "string",
                        "enum": ["scalar", "fraction", "percent", "percentage_points", "seconds", "milliseconds"],
                    },
                    "source_unit": {
                        "type": "string",
                        "enum": ["scalar", "fraction", "percent", "percentage_points", "seconds", "milliseconds"],
                    },
                    "comparator": {"type": "string", "enum": ["==", "<=", ">=", "<", ">"]},
                },
                "required": ["claim_id", "text", "numeric_span", "value", "metric", "experiment_ids", "aggregation"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["claims", "summary"],
}

METHOD_CODE_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "method_code_alignment": {"type": "boolean"},
        "section_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {"type": "string"},
                    "aligned": {"type": "boolean"},
                    "paper_claim": {"type": "string"},
                    "code_evidence": {"type": "string"},
                    "discrepancy": {"type": "string"},
                },
                "required": ["section", "aligned", "paper_claim", "code_evidence"],
            },
        },
        "required_paper_fixes": {"type": "array", "items": {"type": "string"}},
        "report_path": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["method_code_alignment", "section_checks", "required_paper_fixes", "report_path", "summary"],
}
