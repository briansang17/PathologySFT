# Graph Report - pathology_text  (2026-12-22)

## Corpus Check
- 369 files · ~281,631 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 12 file(s) not represented in the graph (top: (none) 8, .ipynb 4)

## Summary
- 6213 nodes · 12970 edges · 288 communities (251 shown, 37 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 821 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `dd47f439`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- stage4_runner.py
- Task Generators & Preference Pairs
- resolve_path
- PathologyExample
- TTS Compute Tracking & Tests
- TTS Schemas & Verification Records
- pandas
- LLM Tasks & TCGA-242 Benchmark IO
- fake_llm.py
- CEOA Experiments & Evaluation
- re
- Visualization & Architecture Plots
- CLI, Parsing & DPO Trainer
- TTS Baseline A-vs-B Runner
- utils/metrics.py
- CEOA Salience Model (BioClinicalBERT)
- run_data_ablation.py
- fit_prompt
- Rule Extractor v1 & SFT Repair
- FlagIt Ontology & Preprocessing
- CEOA Preprocessing & Finding Tagger
- argparse
- HANCOCK External & Choice SFT
- CEOA Baselines
- FlagIt Validation & Missingness Taxonomy
- FlagIt Evidence & Extraction Metrics
- run_phase2_synthetic_generation
- CEOA Coverage Cross-Encoder
- Config: v3 SFT seed137
- Config: v3 SFT seed2026
- Config: v3 SFT seed42
- Project Overview (README & Report)
- CEOA Inference Auditor
- Config: v3 Eval
- FlagIt Schemas (YAML)
- normalize_report_text
- TTS Config: A adaptive
- TTS Config: B adaptive (sft_native)
- TTS Config: B adaptive (v1)
- Rule Extractor v2 (section-aware)
- Config: v2 Quality Filter
- Config: v2 Stage3 CEOA filter
- Config: v2 Stage3 no filter
- Config: v2 Stage3 weighted filter
- Config: v2 Stage4 extraction budget A
- Config: sft stage4 extraction budget b
- Config: sft stage4 multitask 40 25 20 15
- Config: sft stage4 qa budget a
- Config: sft stage4 qa budget b
- Config: sft stage4 summarization budget a
- Config: sft stage4 summarization budget b
- Config: sft stage4 uncertainty budget a
- Config: sft stage4 uncertainty budget b
- Config: sft stage5 multitask seed137
- Config: sft stage5 multitask seed2026
- Config: data v3
- Config: a s5 bon3 v1
- Config: b s5 bon3 sft native
- Config: b s5 bon3 v1
- Config: breast
- Config: lung
- normalization
- Config: a s4 ewsc3 v1
- Config: b s4 ewsc3 sft native
- Config: b s4 ewsc3 v1
- Config: data repaired
- Config: sft debug 0.5b
- Config: data ablation
- Config: self consistency
- build_report_rows
- ontology
- regex extractor
- review queue
- Config: a s3 sc3 v1
- Config: a s6 refine1 v1
- Config: a s7 chunked v1
- Config: b s3 sc3 sft native
- Config: b s3 sc3 v1
- Config: b s6 refine1 sft native
- Config: b s6 refine1 v1
- Config: b s7 chunked sft native
- Config: b s7 chunked v1
- Config: sft extraction
- Config: sft gemma3 ceoa
- Config: sft gemma3 choice
- Config: sft gemma3 choice curated
- Config: sft gemma3 cleaned
- Config: sft multitask
- Config: sft qa
- Config: sft summarization
- Config: a s2 schema retry v1
- Config: b s2 schema retry sft native
- Config: b s2 schema retry v1
- Config: data
- utils
- Figure: per field heatmap
- polarity tasks
- Config: a0 pilot sft native
- Config: a0 pilot v1
- Config: b0 pilot sft native
- Config: b0 pilot v1
- Config: a0 smoke
- Config: b0 smoke
- normalize
- Figure: architecture diagram
- Doc: EXPERIMENTS
- Config: colorectal
- Config: ceoa audit
- Config: ceoa sft filter
- Config: data variants
- Doc: v3-interview-guide
- Doc: v3-interview-guide (2)
- order_test.yaml
- mac mlx ablation suite
- Config: default config
- Doc: latest-results
- Doc: comparison report
- run_v2_gpu_pipeline.py
- run_report_pipeline
- tts/manifest.py
- AI System Design Field Guide
- Doc: ai-system-design-guide (2)
- Doc: complete-deep-dive
- Doc: how-it-works
- colab train sft dpo
- Figure: scorecard bars
- score_extraction_records
- robustness
- Doc: README
- transformations
- Doc: results
- summarize results
- copy
- Config: sft gemma3
- Config: sft llama32
- Doc: complete-deep-dive (2)
- Config: tfidf logreg
- make data variants
- score colab ablations
- Config: default config (2)
- Config: data mix 30 20 35 15
- Config: data mix 40 25 20 15
- Doc: ai-system-design-guide (3)
- test_router_and_manifest.py
- Doc: repo inspection
- Config: internal test summaries
- Config: round v3
- Doc: ai-system-design-guide (4)
- Doc: index
- Doc: pathology-sft-complete-story
- Config: tfidf lgbm
- Config: default config (3)
- Config: colab gpu train
- Config: sft llama32 (2)
- Config: retrieval eval
- Config: qwen qlora
- test ceoa audit
- Config: pathology default
- Doc: EXPERIMENTS (2)
- Config: colab gpu train (2)
- Config: colab gpu train (3)
- Config: model comparison
- Doc: ai-system-design-guide (5)
- Doc: codebase
- Doc: README (2)
- Config: baseline
- Config: qwen zero shot
- run_v3_round.py
- Config: default config (4)
- Config: narrative tasks
- Doc: ai-system-design-guide (6)
- Doc: v3-interview-guide (3)
- choice sft
- schema
- ceoa fast cpu
- run_experiment
- test_metrics_and_dpo.py
- streamlit app
- Doc: results (2)
- Config: hybrid
- Config: common
- src/verification/verifier.py verify_field_extraction
- run_comparison
- ._reconcile_chunks
- Config: default config (5)
- Doc: repo inspection (2)
- Config: data (2)
- Doc: how-it-works (2)
- Config: common (2)
- Config: common (3)
- Doc: README (3)
- Doc: AGENTS
- llm repair
- hallucination.py
- Config: default config (6)
- Config: default config (7)
- Config: data (3)
- Config: sft gemma3 (2)
- Config: infer v3
- Config: common (4)
- Config: common (5)
- Config: common (6)
- Config: common (7)
- Config: common (8)
- Config: common (9)
- Config: common (10)
- Config: common (11)
- Config: common (12)
- Config: common (13)
- Config: common (14)
- Config: common (15)
- colab train sft dpo (2)
- Config: default config (8)
- Doc: ai-system-design-guide (7)
- Doc: complete-deep-dive (3)
- Doc: complete-deep-dive (4)
- Doc: latest-results (2)
- Doc: pathology-sft-complete-story (2)
- Doc: v3-interview-guide (4)
- Config: common (16)
- Doc: technical report
- time_report
- Config: pathology default (2)
- Config: default config (9)
- Doc: dataset documentation
- Doc: research report
- Doc: pathology-sft-complete-story (3)
- _first_match
- label quality
- Config: pathology default (3)
- Config: pathology default (4)
- Config: pathology default (5)
- Config: pathology default (6)
- qa.py
- bootstrap
- Config: data (4)
- Config: data repaired (2)
- Config: data (5)
- Config: common (17)
- summarize
- Config: pathology default (7)
- Config: pathology default (8)
- Config: pathology default (9)
- Config: pathology default (10)
- Config: pathology default (11)
- Config: pathology default (12)
- Config: pathology default (13)
- Config: pathology default (14)
- Config: pathology default (15)
- Config: sft gemma3 (3)
- Config: sft llama32 (3)
- Doc: complete-deep-dive (5)
- training/train_sft.py
- colab train sft dpo (3)
- Doc: complete-deep-dive (6)
- Doc: index (2)
- Doc: repo inspection (3)
- run phase2 baselines
- run phase3 tts pilot
- Doc: README (4)
- Doc: repo inspection (4)
- Doc: latest-results (3)
- pyproject
- pyproject (2)
- pyproject (3)
- pyproject (4)
- _cap_conflicts
- save_snapshot
- write_stage4_sft_configs

## God Nodes (most connected - your core abstractions)
1. `resolve_path()` - 153 edges
2. `load_config()` - 114 edges
3. `iter_jsonl()` - 112 edges
4. `write_json()` - 93 edges
5. `SchemaSpec` - 82 edges
6. `extract_report()` - 76 edges
7. `VariablePrediction` - 67 edges
8. `PathologyExample` - 62 edges
9. `normalize_report_text()` - 60 edges
10. `extract_report_v2()` - 56 edges

## Surprising Connections (you probably didn't know these)
- `S3 self_consistency k=3 (A: 0.495, NS; unsupported rate 0.505)` --semantically_similar_to--> `E9_hybrid_validated_abstain (EM 0.4636, ECE 0.3546, 35.54% routed to review)`  [AMBIGUOUS] [semantically similar]
  tts/EXPERIMENTS.md → flagit_pathology/EXPERIMENTS.md
- `ExtractionStatus vocabulary (PRESENT/ABSENT/NOT_REPORTED/INDETERMINATE/CONFLICTING; NOT_REPORTED != ABSENT)` --semantically_similar_to--> `7-state missingness taxonomy (missing never collapses into negative)`  [INFERRED] [semantically similar]
  tts/AGENTS.md → flagit_pathology/STORY.md
- `tts-finance (JustinaChano04; architectural reference)` --semantically_similar_to--> `Flag-It (JustinaChano04/Flag-It)`  [INFERRED] [semantically similar]
  tts/AGENTS.md → flagit_pathology/README.md
- `Evidence verification: +6 to +14 pts claim precision, halves hallucination on unknown fields, lowers recall` --semantically_similar_to--> `Deterministic verifier verify_field_extraction (false accept 0.9%, false reject 3.5%)`  [INFERRED] [semantically similar]
  flagit_pathology/experiments/text_to_structured/reports/comparison_report.html → docs/v3-interview-guide.md
- `Rules extractor as one extra voter: outvoted 6:1 on lymph-node fields (recall ~0.09 vs ~0.40 rules alone)` --semantically_similar_to--> `Multi-station lymph node aggregation gap (~0.31-0.36 for all approaches on lymph_nodes_positive)`  [INFERRED] [semantically similar]
  docs/v3-interview-guide.md → flagit_pathology/experiments/text_to_structured/reports/comparison_report.html

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **CEOA three-model omission detection pipeline** — clinical_evidence_omission_auditor_docs_architecture_diagram_salience_classifier, clinical_evidence_omission_auditor_docs_architecture_diagram_coverage_cross_encoder, clinical_evidence_omission_auditor_docs_architecture_diagram_omission_prioritizer, clinical_evidence_omission_auditor_docs_architecture_diagram_explainer_streamlit_ui [EXTRACTED 1.00]
- **CEOA salience -> coverage -> prioritizer pipeline** — clinical_evidence_omission_auditor_readme_model_a_salience, clinical_evidence_omission_auditor_readme_model_b_coverage, clinical_evidence_omission_auditor_readme_model_c_prioritizer, clinical_evidence_omission_auditor_readme_explainability_dashboard [EXTRACTED 1.00]
- **cli pipeline: ingest -> overlap -> split -> generate -> preferences -> audit** — docs_codebase_ingest_reports, docs_codebase_compute_overlap, docs_codebase_split_reports, docs_codebase_generate_datasets, docs_codebase_generate_preferences, docs_codebase_audit_datasets [EXTRACTED 1.00]
- **v2 Stages 0-5 research pipeline** — docs_complete_deep_dive_stage0_firewall, docs_complete_deep_dive_rules_v2, docs_complete_deep_dive_stage2_context_problem, docs_complete_deep_dive_stage3_quality_filter, docs_complete_deep_dive_stage4_negative_transfer, docs_complete_deep_dive_stage5_frozen_eval [EXTRACTED 1.00]
- **CEOA salience -> coverage -> severity pipeline** — docs_ai_system_design_guide_bio_clinicalbert, docs_ai_system_design_guide_minilm_cross_encoder, docs_ai_system_design_guide_lightgbm_ranker, docs_ai_system_design_guide_ceoa [EXTRACTED 1.00]
- **PathologySFT report data flow: chunk -> retrieve -> infer -> verify** — docs_ai_system_design_guide_chunker_py, docs_ai_system_design_guide_bm25_py, src_training_fit_sequences, src_training_inference, docs_ai_system_design_guide_verifier_py [EXTRACTED 1.00]
- **Tiered cascade: rules -> 1B LoRA + verifier -> escalate** — docs_ai_system_design_guide_extract_report_v2, docs_ai_system_design_guide_task_adapter_router, docs_ai_system_design_guide_verifier_py, docs_ai_system_design_guide_medgemma_4b [EXTRACTED 1.00]
- **flagit_pathology A->J linear extraction/verification/review pipeline** — flagit_pathology_readme_module_a_normalize, flagit_pathology_readme_module_b_section_detection, flagit_pathology_readme_extraction, flagit_pathology_readme_module_d_ontology, flagit_pathology_readme_validation, flagit_pathology_readme_module_i_uncertainty, flagit_pathology_readme_module_j_review_queue [EXTRACTED 1.00]
- **flagit_pathology E0/E1/E1b/E2/E9 extractor experiments on TCGA-242** — flagit_pathology_experiments_text_to_structured_reports_comparison_report_e0_regex, flagit_pathology_experiments_text_to_structured_reports_comparison_report_e1_tfidf_logreg, flagit_pathology_experiments_text_to_structured_reports_comparison_report_e1b_tfidf_svm, flagit_pathology_experiments_text_to_structured_reports_comparison_report_e2_histgb, flagit_pathology_experiments_text_to_structured_reports_comparison_report_e9_hybrid [EXTRACTED 1.00]
- **v1 -> v2 -> v3 evolution of Gemma-3-1B LoRA pipeline evaluated on TCGA-242 final split** — docs_v3_interview_guide_v1, docs_v3_interview_guide_v2, docs_v3_interview_guide_v3, results_v3_eval_all_final_scorecard_e1_gemma3_ceoa, results_v3_eval_all_final_scorecard_v2_multitask, results_v3_eval_all_final_scorecard_v3_seed42_vote5 [EXTRACTED 1.00]
- **v3 inference-time tools** — docs_pathology_sft_complete_story_verifier, docs_pathology_sft_complete_story_verifier_weighted_voting, docs_pathology_sft_complete_story_rules_voter, docs_pathology_sft_complete_story_abstention_tool [EXTRACTED 1.00]
- **Phase 3 TTS strategies S2-S8 compared on dev_pilot** — tts_experiments_s2_schema_retry, tts_experiments_s3_self_consistency, tts_experiments_s4_evidence_weighted_sc, tts_experiments_s5_best_of_n, tts_experiments_s6_iterative_refinement, tts_experiments_s7_chunked_hierarchical, tts_experiments_s8_adaptive_budget [EXTRACTED 1.00]
- **Recall evaluation views (per-report and per-field)** — results_v3_figures_embedding_reports, results_v3_figures_per_field_heatmap, results_v3_figures_embedding_reports_per_report_raw_recall, results_v3_figures_per_field_heatmap_strict_recall [INFERRED 0.75]
- **Lexical/embedding baselines cluster near chance (~0.55-0.60)** — clinical_evidence_omission_auditor_docs_benchmark_comparison_keyword_baseline, clinical_evidence_omission_auditor_docs_benchmark_comparison_tfidf_baseline, clinical_evidence_omission_auditor_docs_benchmark_comparison_minilm_cosine_baseline, clinical_evidence_omission_auditor_docs_benchmark_comparison_pretrained_cross_encoder_baseline [INFERRED 0.85]
- **v3 anti-hallucination / grounding stack** — docs_v3_interview_guide_cuetrim, docs_v3_interview_guide_compact_target, docs_v3_interview_guide_quote_masking, docs_v3_interview_guide_verifier, docs_v3_interview_guide_self_consistency [INFERRED 0.85]
- **Abstention / over-abstention behavior** — results_v3_figures_risk_coverage_selective_abstention, results_v3_figures_scorecard_bars_qa_false_abstain, results_v3_figures_uncertainty_confusion_not_mentioned_collapse [INFERRED 0.85]
- **Consistent ranking across figures: rules_v2_tool > v3 > e1 > v2/gemma_base** — results_v3_figures_embedding_reports_rules_v2_tool, results_v3_figures_embedding_reports_v3_seed42_greedy, results_v3_figures_embedding_reports_e1_gemma3_ceoa, results_v3_figures_embedding_summaries_v2_multitask_seed42, results_v3_figures_embedding_summaries_gemma_base [INFERRED 0.85]
- **v3 evaluation figures comparing v2 vs v3 vs baselines** — results_v3_figures_scorecard_bars_figure, results_v3_figures_seed_variance_figure, results_v3_figures_uncertainty_confusion_figure, results_v3_figures_risk_coverage_figure [INFERRED 0.85]

## Communities (288 total, 37 thin omitted)

### Community 0 - "stage4_runner.py"
Cohesion: 0.12
Nodes (11): build_stage4_dev_prompts(), main(), score_uncertainty_prompts(), main(), prepare_filtered_mix_datasets(), score_stage4_adapter_comparison(), score_stage4_systems(), score_task_mix_comparison() (+3 more)

### Community 1 - "Task Generators & Preference Pairs"
Cohesion: 0.03
Nodes (80): Four Tasks (extraction/qa/summarization/uncertainty), e1_llama32 (Llama-3.2-1B-Instruct-4bit), MLX 0.32.5 / MLX-LM 0.32.2, audit_file(), _report_text(), _allocate(), generate_datasets(), _sample() (+72 more)

### Community 2 - "resolve_path"
Cohesion: 0.07
Nodes (22): compact_audit(), extract_report_from_prompt(), _import_ceoa(), load_summary_outputs(), load_system_summaries(), main(), run_audit(), save_resolved_config() (+14 more)

### Community 3 - "PathologyExample"
Cohesion: 0.07
Nodes (22): GenerationCache, LLM, build_strategy_from_config(), _deserialize_inference_result(), CandidateTrace, ComputeRecord, GenConfig, Generation (+14 more)

### Community 4 - "TTS Compute Tracking & Tests"
Cohesion: 0.04
Nodes (28): summarize_compute(), build_error_taxonomy(), build_manual_audit_sample(), classify_field_error(), _char_length_bin(), Evaluator, _compact_strata(), compute_calibration_metrics() (+20 more)

### Community 5 - "TTS Schemas & Verification Records"
Cohesion: 0.04
Nodes (30): canonical_value(), grade_from_answer(), ExtractionRecord, ExtractionStatus, FieldVerification, VerificationResult, VerificationStatus, _merge_critic_into_verification() (+22 more)

### Community 6 - "pandas"
Cohesion: 0.07
Nodes (20): main(), load_config(), resolve_path(), main(), _download_file(), ensure_raw_tcga_files(), load_raw_tcga_reports(), main() (+12 more)

### Community 7 - "LLM Tasks & TCGA-242 Benchmark IO"
Cohesion: 0.03
Nodes (64): build_choice_rows(), _counts(), main(), _grades(), iter_benchmark_reports(), _gold_files(), main(), map_gold() (+56 more)

### Community 8 - "fake_llm.py"
Cohesion: 0.06
Nodes (5): sha256_text(), test_cache_key_changes_when_any_identity_or_sampler_field_changes(), test_dev_subsplits_and_tcga242_split_have_zero_report_or_patient_leakage(), test_runner_persists_artifacts_and_resumes_without_duplicate_llm_calls(), _TinyMemoryTask

### Community 9 - "CEOA Experiments & Evaluation"
Cohesion: 0.06
Nodes (18): _evaluate_model_c_variant(), export_inspectable_eval_predictions(), run_ablation_study(), run_efficiency_benchmark(), run_generalization_breakdown(), run_phase7_experiments(), compute_binary_omission_metrics(), compute_multiclass_metrics() (+10 more)

### Community 10 - "re"
Cohesion: 0.03
Nodes (82): training/inference.py (greedy, temp 0), benchmark_body(), build_context(), extraction_prompt_v3(), qa_prompt_v3(), summary_prompt_v3(), uncertainty_prompt_v3(), missing_tokens() (+74 more)

### Community 11 - "Visualization & Architecture Plots"
Cohesion: 0.09
Nodes (18): _draw_arrow(), _draw_box(), generate_architecture_diagram(), generate_benchmark_charts(), _plot_bars(), score_prediction_file(), _embed(), main() (+10 more)

### Community 12 - "CLI, Parsing & DPO Trainer"
Cohesion: 0.05
Nodes (47): main(), _print(), audit_datasets(), main(), main(), main(), main(), content_hash() (+39 more)

### Community 13 - "TTS Baseline A-vs-B Runner"
Cohesion: 0.04
Nodes (16): compute_paired_comparison(), _load_predictions_map(), main(), verify_greedy_determinism(), benjamini_hochberg(), exact_mcnemar_test(), paired_patient_bootstrap_diff(), Task (+8 more)

### Community 14 - "utils/metrics.py"
Cohesion: 0.13
Nodes (10): documented_facts(), _mentions(), score_summary_records(), bertscore_optional(), label_counts(), lcs_length(), mean_or_none(), rouge_l() (+2 more)

### Community 15 - "CEOA Salience Model (BioClinicalBERT)"
Cohesion: 0.06
Nodes (16): safe_auroc(), extract_frozen_embeddings(), FocalLossWithLogits, PartialFineTuneSalienceModel, SalienceClassificationHead, SalienceMetadataEncoder, _build_loss(), evaluate_salience_predictions() (+8 more)

### Community 16 - "run_data_ablation.py"
Cohesion: 0.14
Nodes (10): write_scorecard_md(), core_score(), evaluate(), infer_variant(), main(), system_paths(), variant_sft_config(), _infer_cfg() (+2 more)

### Community 17 - "fit_prompt"
Cohesion: 0.22
Nodes (4): compact_report_body(), fit_prompt(), FakeTokenizer, test_late_diagnosis_window_keeps_the_diagnosis_tail()

### Community 18 - "Rule Extractor v1 & SFT Repair"
Cohesion: 0.05
Nodes (43): e1_gemma3_ceoa (CEOA-filtered SFT, 57.3% silver fact cov), Gemma-3-1B-IT-QAT-4bit, critical_drop_reason(), filter_split(), _import_ceoa(), main(), run_filter(), summary_matches_extractor() (+35 more)

### Community 19 - "FlagIt Ontology & Preprocessing"
Cohesion: 0.07
Nodes (12): OntologySchema, PreprocessedReport, BaseExtractor, _attribution_sentence_citation(), _build_classifier(), _find_section_name(), TraditionalMLExtractor, HybridExtractor (+4 more)

### Community 20 - "CEOA Preprocessing & Finding Tagger"
Cohesion: 0.07
Nodes (18): assign_patient_splits(), classify_finding_type(), classify_polarity(), compute_cap_proxy_salience(), main(), run_phase1_ingestion_and_preprocessing(), save_config_snapshot(), build_grounded_explanation() (+10 more)

### Community 21 - "argparse"
Cohesion: 0.03
Nodes (48): _coerce_value(), compact_to_json(), _fmt_value(), looks_compact(), main(), parse_compact(), render_compact(), _short_quote() (+40 more)

### Community 22 - "HANCOCK External & Choice SFT"
Cohesion: 0.08
Nodes (28): qa_prompt(), build_final_half_prompts(), build_internal_test_slice(), main(), score_final_suite(), score_hancock_v2_rules(), score_internal_test_slice(), score_rules_on_final() (+20 more)

### Community 23 - "CEOA Baselines"
Cohesion: 0.07
Nodes (10): evaluate_optional_llm_baseline(), KeywordOverlapBaseline, main(), MiniLMBiEncoderBaseline, PretrainedMiniLMCrossEncoderBaseline, run_phase3_baselines(), TfidfCosineBaseline, _tokenize_keywords() (+2 more)

### Community 24 - "FlagIt Validation & Missingness Taxonomy"
Cohesion: 0.11
Nodes (29): CheckResult, CheckSeverity, CitationKind, EvidenceSpan, MissingnessStatus, ReviewReason, Route, stable_id() (+21 more)

### Community 25 - "FlagIt Evidence & Extraction Metrics"
Cohesion: 0.08
Nodes (20): main(), main(), compute_evidence_metrics(), compute_extraction_metrics(), _macro_micro_f1(), _norm_val(), compute_costly_errors(), compute_slice_metrics() (+12 more)

### Community 26 - "run_phase2_synthetic_generation"
Cohesion: 0.14
Nodes (7): build_inspectable_eval_set(), _build_split_examples(), compute_proxy_severity(), main(), run_phase2_synthetic_generation(), _sample_eligible_reports(), _select_distinct_findings()

### Community 27 - "CEOA Coverage Cross-Encoder"
Cohesion: 0.07
Nodes (8): build_focused_summary_context(), predict_coverage_probabilities(), SemanticCoverageCrossEncoder, CoveragePairDataset, _evaluate_coverage_slice(), main(), run_phase5_coverage(), _collate()

### Community 28 - "Config: v3 SFT seed137"
Cohesion: 0.06
Nodes (35): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+27 more)

### Community 29 - "Config: v3 SFT seed2026"
Cohesion: 0.06
Nodes (35): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+27 more)

### Community 30 - "Config: v3 SFT seed42"
Cohesion: 0.06
Nodes (35): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+27 more)

### Community 31 - "Project Overview (README & Report)"
Cohesion: 0.08
Nodes (32): THCA held-out slice (n=150, silver vs E0_regex): E1b svm EM 0.7411, logreg 0.7022, histgb 0.7356, PathologySFT README, Colab GPU training (colab_train_sft_dpo.py, TRL DPOTrainer, 3B-7B/MedGemma), DPO e3_dpo / e3_dpo_gemma3_ceoa (two-phase cache-reference then train; not executed), Llama-3.2-1B-Instruct-4bit (e1_llama32), MLX 0.32.5 / MLX-LM 0.32.2 training stack (LoRA only, no DPO mode), PathologySFT: text-only SFT+DPO study of small LMs on surgical pathology reports (Apple M1 16 GB), Qwen2.5-1.5B e1_multitask (dry run, executed: false) (+24 more)

### Community 33 - "Config: v3 Eval"
Cohesion: 0.06
Nodes (32): context, field_coverage_k, max_chars, eval_config, out_dir, preds_dir, prompts_dir, extraction (+24 more)

### Community 34 - "FlagIt Schemas (YAML)"
Cohesion: 0.06
Nodes (32): allowed_units, data_type, description, max_value, min_value, missingness_allowed, normalization, priority_sections (+24 more)

### Community 35 - "normalize_report_text"
Cohesion: 0.04
Nodes (46): normalize_report_text(), extract_report_v2(), paired_bootstrap_mean_diff(), paired_bootstrap_ratio_diff(), score_summary_prompts(), write_rules_predictions(), main(), score_stage3_ablation() (+38 more)

### Community 36 - "TTS Config: A adaptive"
Cohesion: 0.06
Nodes (32): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+24 more)

### Community 37 - "TTS Config: B adaptive (sft_native)"
Cohesion: 0.06
Nodes (32): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+24 more)

### Community 38 - "TTS Config: B adaptive (v1)"
Cohesion: 0.06
Nodes (32): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+24 more)

### Community 39 - "Rule Extractor v2 (section-aware)"
Cohesion: 0.08
Nodes (40): mask_result(), _canonical_section_name(), _classify_measurement(), _extract_grade(), _extract_histology(), _extract_invasion_field(), _scan(), _extract_lymph_nodes() (+32 more)

### Community 40 - "Config: v2 Quality Filter"
Cohesion: 0.06
Nodes (30): ceoa_cache_path, ceoa_config, ceoa_root, eval_config, manifest_path, max_seq_length, min_score, model (+22 more)

### Community 41 - "Config: v2 Stage3 CEOA filter"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 42 - "Config: v2 Stage3 no filter"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 43 - "Config: v2 Stage3 weighted filter"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 44 - "Config: v2 Stage4 extraction budget A"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 45 - "Config: sft stage4 extraction budget b"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 46 - "Config: sft stage4 multitask 40 25 20 15"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 47 - "Config: sft stage4 qa budget a"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 48 - "Config: sft stage4 qa budget b"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 49 - "Config: sft stage4 summarization budget a"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 50 - "Config: sft stage4 summarization budget b"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 51 - "Config: sft stage4 uncertainty budget a"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 52 - "Config: sft stage4 uncertainty budget b"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 53 - "Config: sft stage5 multitask seed137"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 54 - "Config: sft stage5 multitask seed2026"
Cohesion: 0.06
Nodes (30): adapter_path, data, data_version, epochs, experiment, dropout, rank, scale (+22 more)

### Community 55 - "Config: data v3"
Cohesion: 0.06
Nodes (30): context, field_coverage_k, max_chars, data_version, drop_noisy_not_mentioned, manifest_path, max_questions_per_report, max_quote_chars (+22 more)

### Community 56 - "Config: a s5 bon3 v1"
Cohesion: 0.06
Nodes (30): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+22 more)

### Community 57 - "Config: b s5 bon3 sft native"
Cohesion: 0.06
Nodes (30): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+22 more)

### Community 58 - "Config: b s5 bon3 v1"
Cohesion: 0.06
Nodes (30): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+22 more)

### Community 59 - "Config: breast"
Cohesion: 0.07
Nodes (29): description, allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules (+21 more)

### Community 60 - "Config: lung"
Cohesion: 0.07
Nodes (29): description, allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules (+21 more)

### Community 61 - "normalization"
Cohesion: 0.10
Nodes (14): load_hancock(), _map_yes_no(), convert_length(), normalize_binary(), normalize_grade(), normalize_histology(), normalize_ln_status(), normalize_margin() (+6 more)

### Community 62 - "Config: a s4 ewsc3 v1"
Cohesion: 0.07
Nodes (29): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+21 more)

### Community 63 - "Config: b s4 ewsc3 sft native"
Cohesion: 0.07
Nodes (29): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+21 more)

### Community 64 - "Config: b s4 ewsc3 v1"
Cohesion: 0.07
Nodes (29): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+21 more)

### Community 65 - "Config: data repaired"
Cohesion: 0.07
Nodes (28): audit_sample_size, benchmark_zip, cancer_type_csv, csv_member, exclude_benchmark_overlap, filename_column, held_out_cancer_types, ingest_log_path (+20 more)

### Community 66 - "Config: sft debug 0.5b"
Cohesion: 0.07
Nodes (28): adapter_path, data, epochs, experiment, dropout, rank, scale, max_iters (+20 more)

### Community 67 - "Config: data ablation"
Cohesion: 0.07
Nodes (28): base_sft_config, eval_config, eval_split, full, epochs, max_iters, save_every, steps_per_eval (+20 more)

### Community 68 - "Config: self consistency"
Cohesion: 0.07
Nodes (28): k, max_tokens, include_greedy, k, min_agreement, model, k, max_tokens (+20 more)

### Community 69 - "build_report_rows"
Cohesion: 0.13
Nodes (10): build_report_rows(), focus_ctx(), pick_diverse(), _field_state(), mask_payload(), noisy_not_mentioned(), _qa_answer(), quote_in_context() (+2 more)

### Community 70 - "ontology"
Cohesion: 0.15
Nodes (5): load_ontology(), _read_yaml(), VariableSpec, content_hash(), prompt_hash()

### Community 71 - "regex extractor"
Cohesion: 0.35
Nodes (6): SectionSpan, VariablePrediction, _make_pred(), _not_reported(), RegexExtractor, _span_from_match()

### Community 72 - "review queue"
Cohesion: 0.15
Nodes (6): ExtractionRecord, ReviewItem, ReviewOutcome, enqueue_record_issues(), ReviewQueueStore, test_review_queue_separates_predictions_and_verified_sft_export()

### Community 73 - "Config: a s3 sc3 v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 74 - "Config: a s6 refine1 v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 75 - "Config: a s7 chunked v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 76 - "Config: b s3 sc3 sft native"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 77 - "Config: b s3 sc3 v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 78 - "Config: b s6 refine1 sft native"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 79 - "Config: b s6 refine1 v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 80 - "Config: b s7 chunked sft native"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 81 - "Config: b s7 chunked v1"
Cohesion: 0.07
Nodes (28): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+20 more)

### Community 82 - "Config: sft extraction"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 83 - "Config: sft gemma3 ceoa"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 84 - "Config: sft gemma3 choice"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 85 - "Config: sft gemma3 choice curated"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 86 - "Config: sft gemma3 cleaned"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 87 - "Config: sft multitask"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 88 - "Config: sft qa"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 89 - "Config: sft summarization"
Cohesion: 0.07
Nodes (27): adapter_path, data, epochs, experiment, dropout, rank, scale, mlx (+19 more)

### Community 90 - "Config: a s2 schema retry v1"
Cohesion: 0.07
Nodes (27): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+19 more)

### Community 91 - "Config: b s2 schema retry sft native"
Cohesion: 0.07
Nodes (27): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+19 more)

### Community 92 - "Config: b s2 schema retry v1"
Cohesion: 0.07
Nodes (27): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+19 more)

### Community 93 - "Config: data"
Cohesion: 0.07
Nodes (26): audit_sample_size, benchmark_zip, cancer_type_csv, csv_member, exclude_benchmark_overlap, filename_column, held_out_cancer_types, ingest_log_path (+18 more)

### Community 94 - "utils"
Cohesion: 0.08
Nodes (9): directory_size_mb(), get_device(), get_memory_usage_mb(), load_json(), materialize_model_weights(), release_memory(), save_json(), set_seed() (+1 more)

### Community 95 - "Figure: per field heatmap"
Cohesion: 0.10
Nodes (22): CueTrim sentence-space figure (t-SNE + log-odds kept vs dropped), CueTrim context trimming, Dropped-word signal: spec, frozen, rs, random, labeled, fresh, cassette, report, Kept-word signal: pn, measures, specified, nottingham, lobular, ductal, metastasis, Rule-evidence sentences kept: 83% (2119 kept / 4000 dropped), TCGA-242 report embedding colored by cancer type and per-report recall, e1_gemma3_ceoa model, Per-report raw recall (means: e1 0.23, rules_v2 0.46, v3_seed42 0.30) (+14 more)

### Community 96 - "polarity tasks"
Cohesion: 0.13
Nodes (12): baseline(), build_prompts(), _collapse(), phrase_polarity(), polarity_candidates(), polarity_prompt(), _prediction_from_status(), _ratio() (+4 more)

### Community 97 - "Config: a0 pilot sft native"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 98 - "Config: a0 pilot v1"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 99 - "Config: b0 pilot sft native"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 100 - "Config: b0 pilot v1"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 101 - "Config: a0 smoke"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 102 - "Config: b0 smoke"
Cohesion: 0.08
Nodes (24): dataset, allow_final_split, name, prompt_version, schema_path, split, description, experiment_id (+16 more)

### Community 103 - "normalize"
Cohesion: 0.13
Nodes (6): detect_duplicates(), detect_truncation(), normalize_with_offsets(), detect_report_sections(), get_prioritized_sections(), _match_section_name()

### Community 104 - "Figure: architecture diagram"
Cohesion: 0.11
Nodes (21): Experiment G: Component & Metadata Ablation Study (untouched test set), Fine-Tuned MiniLM Cross-Encoder Only (AUROC ~0.75, F1 ~0.65, NDCG@5 ~0.64), Full CEOA (AUROC ~0.98, Macro F1 ~0.96, NDCG@5 ~0.95), w/o Coverage Classifier (AUROC ~0.79, F1 ~0.75, NDCG@5 ~0.67), w/o Omission Prioritizer, heuristic p_sal*p_issue (AUROC ~0.95, F1 ~0.87, NDCG@5 ~0.82), w/o Salience Classifier (AUROC ~0.98, F1 ~0.97, NDCG@5 ~0.95), CEOA Multi-Stage Local CPU Architecture Diagram, Model B: Semantic Coverage Cross-Encoder (MiniLM-L6, 22.7M; Fully/Partially/Not Covered/Contradicted) (+13 more)

### Community 105 - "Doc: EXPERIMENTS"
Cohesion: 0.11
Nodes (19): 4 polarity labels (Positive/Negative/Uncertain/Not applicable), Experiments C-E: Model B coverage Macro F1 0.8187; paraphrase recall 90.18%; negative contradiction recall 97.56%, Generation cache key isolation (model, adapter sha, prompt sha, sampler, seed, sample index), Adaptive TTS loop (Phase 4: budgets {2,4,8,16}, field-level vote, early stop), Candidate sample: cache -> generate -> parse -> normalize -> DeterministicValidator, DeterministicValidator, Evidence verification pass (quote presence, substring, polarity, units, anatomy, section conflicts), Optional LLM EvidenceVerifier (independent, no ground truth) (+11 more)

### Community 106 - "Config: colorectal"
Cohesion: 0.09
Nodes (21): description, extends, allowed_values, data_type, description, missingness_allowed, normalization, priority_sections (+13 more)

### Community 107 - "Config: ceoa audit"
Cohesion: 0.10
Nodes (20): audits_dir, benchmark_zip, ceoa_config, ceoa_root, config_snapshot, path, source, path (+12 more)

### Community 108 - "Config: ceoa sft filter"
Cohesion: 0.10
Nodes (20): ceoa_config, ceoa_root, config_snapshot, critical_finding_types, drop_if_contradicted, limit, manifest_path, metrics_path (+12 more)

### Community 109 - "Config: data variants"
Cohesion: 0.10
Nodes (20): aggregate, kind, field_scores, keep_fraction, kind, keep_fraction, kind, keep_fraction (+12 more)

### Community 110 - "Doc: v3-interview-guide"
Cohesion: 0.11
Nodes (19): Pathology report LLM v1->v2->v3 interview guide, Balanced documentation states, noisy silver not_mentioned dropped (v1 predicted not_mentioned 100%), Caveman-inspired token reduction (read less / say less, never drop negations or numbers), Compact target (field: status=value | quote + END), parser tolerant of repeats, CueTrim (src/retrieval/cue_trim.py): verbatim query-aware sentence trimming, proxy recall 0.689 with 22% fewer chars, Quote masking: targets masked to unknown if quote not in context (0 / 7,425 ungrounded), Shared pipeline: report -> context builder -> prompt -> LoRA model -> parser -> verifier -> scorer, v3: CueTrim context, compact line targets (~144 tokens), 3,947 iters warmup+cosine, quote masking, balanced states (+11 more)

### Community 111 - "Doc: v3-interview-guide (2)"
Cohesion: 0.10
Nodes (19): Base model better on cautious metrics: false not-documented 0.00 and unsupported numbers 0.014 (fewer claims), ~43% of greedy v3 extraction claims dropped as quote_missing (paraphrased or invented quotes), Final-split results (119 reports): v3 vote5 ext F1 0.48, v3 greedy 0.39-0.42, QA 0.54-0.61, unc macro-F1 0.58-0.60; rules 0.62, Rules extractor v2 (section-aware, evidence spans): macro status 0.632 -> 0.722; standalone verified F1 0.62, Self-consistency (src/training/self_consistency.py): k=5 samples T=0.7, verifier-weighted per-field voting; extraction F1 0.39 -> 0.48, Deterministic verifier verify_field_extraction (false accept 0.9%, false reject 3.5%), Error pattern: v3 fabricated/paraphrased quotes (MARGINS: Negative, MARGINS ARE NEGOTIATED, GREY MARGIN POSITIVE), v3 scorecard, final split, TCGA-242 expert gold (all systems) (+11 more)

### Community 112 - "order_test.yaml"
Cohesion: 0.11
Nodes (17): bootstrap, n, seed, eval_config, min_agreement, out_dir, pairs, samples (+9 more)

### Community 113 - "mac mlx ablation suite"
Cohesion: 0.12
Nodes (15): Cross-Tokenizer Overflow NaN Loss, build_parser(), count_jsonl(), find_latest_mlx_adapter(), main(), prepare_eval_prompts(), prepare_fitted_sft_data(), prepare_omission_only_prefs() (+7 more)

### Community 114 - "Config: default config"
Cohesion: 0.10
Nodes (20): salience_model, backbone_name, dropout, embed_batch_size, focal_alpha, focal_gamma, frozen_epochs, frozen_lr (+12 more)

### Community 115 - "Doc: latest-results"
Cohesion: 0.14
Nodes (17): results/mac_ablation_suite/ablation_report.json, Clinical Fact Coverage, results/mac_ablation_suite/eval_prompts.jsonl, gemma3_1b_base, gemma3_1b_sft (0.630 silver fact cov), gemma3_1b_sft_dpo (DPO-512, 0.477), llama32_1b_base, llama32_1b_sft (0.705, best silver fact cov) (+9 more)

### Community 116 - "Doc: comparison report"
Cohesion: 0.14
Nodes (19): flagit_pathology vs LLM Approaches benchmark & architecture report, E0_regex (TCGA-242 n=242): EM 0.4636, status acc 0.5270, macro F1 0.3190, evidence precision 1.0 (849/849), 4.48 ms/report, E1_tfidf_logreg: EM 0.5017, macro F1 0.3288, ECE 0.0843, Brier 0.2527, evidence precision 0.0, 3.22 ms/report, E1b_tfidf_svm: EM 0.4843 (TCGA-242); THCA held-out EM 0.7411, ECE 0.0667, E2_tfidf_histgb_fallback: EM 0.3967, macro F1 0.2085, E9_hybrid_validated_abstain: EM 0.4636, ECE 0.3546, review rate 35.5% (156 auto-accept, 85 review, 1 abstain), Evidence verification: +6 to +14 pts claim precision, halves hallucination on unknown fields, lowers recall, flagit_pathology pipeline: offset preprocessing -> 9-section detector -> extractor -> evidence substring check -> clinical rules -> calibration/abstention -> human review queue (+11 more)

### Community 117 - "run_v2_gpu_pipeline.py"
Cohesion: 0.27
Nodes (13): _infer_cmd(), main(), _needs_adapter(), _needs_preds(), _run(), run_stage3(), run_stage4(), run_stage5() (+5 more)

### Community 118 - "run_report_pipeline"
Cohesion: 0.18
Nodes (11): run_report_pipeline(), test_cancer_specific_schema_inheritance(), test_concatenated_and_ocr_tnm_parsing(), test_lymph_node_fraction_and_counts(), test_multi_station_lymph_node_aggregation_and_citations(), test_multiple_specimens_and_synoptic_priority(), test_per_margin_checklist_and_ocr_lvi(), test_prompt_example_extraction() (+3 more)

### Community 119 - "tts/manifest.py"
Cohesion: 0.05
Nodes (11): collect_git_info(), collect_hardware_info(), inspect_adapter_hashes(), resolve_hf_cached_revision(), sha256_file(), write_manifest_and_config(), LocalLLM, _resolve_device() (+3 more)

### Community 120 - "AI System Design Field Guide"
Cohesion: 0.22
Nodes (11): End-to-End Architecture Map, Clinical Evidence Omission Auditor (CEOA), AI System Design Field Guide, Negative transfer, PathologySFT, quality_scorer.py HARD_REJECT_CATEGORIES, RunManifest (src/interfaces/manifest.py), 6-Week Hands-On Study Plan (+3 more)

### Community 121 - "Doc: ai-system-design-guide (2)"
Cohesion: 0.14
Nodes (12): Clinician audit sample (sample.jsonl), src/evaluation/bootstrap.py paired bootstrap, content_hash() SHA-256 dedup (parse_reports.py), DPO grade/margins collapse regression, HANCOCK external benchmark, Lab 4: Release Gate Evaluator, Pillar 5: Evaluation and Quality, src/evaluation/robustness.py perturbations (+4 more)

### Community 122 - "Doc: complete-deep-dive"
Cohesion: 0.13
Nodes (16): Rule Coverage Gap (size unknown 995x, 780 contain 'cm'), Dörrich et al., Nature Communications 2025, HANCOCK External Cohort (742 Erlangen notes), Histology Vocabulary Mismatch, Hybrid Rules-First + Verified LLM Pipeline (next step), Verifier Margin-Proximity Edge Case ('PRESENT 1.2 CM FROM MARGIN'), Rules v1->v2 Gain (+9.0 pts macro status, 63.2%->72.2%), Rules v2 Extractor (extract_v2.py) (+8 more)

### Community 123 - "Doc: how-it-works"
Cohesion: 0.12
Nodes (17): AdamW (lr 2e-5), Adapter safetensors (adapters/e1_gemma3), Answer-Only Cross-Entropy Loss, DPO Trainer (preference pairs written, not run), extract.py Rules, fit_sequences.py (1,024-token fit), Four Tasks (1,600/1,000/800/600 rows), Frozen 4-bit 1B Model (+9 more)

### Community 124 - "colab train sft dpo"
Cohesion: 0.20
Nodes (8): google-colab-cli, _find_latest_checkpoint(), load_jsonl(), _load_model_and_tokenizer(), main(), run_dpo(), run_predict(), run_sft()

### Community 125 - "Figure: scorecard bars"
Cohesion: 0.14
Nodes (19): Risk-coverage plot: majority-vote agreement as confidence (v3_seed42_vote5), Majority-vote agreement as confidence, Selective prediction / abstention by coverage, v3_seed42_vote5 (v3 model, seed 42, 5-sample vote), gemma_base and e1_gemma3_cesa baselines, Extraction F1 (verified), Extraction hallucination rate, v3 scorecard bar grid (11 metrics x 10 systems) (+11 more)

### Community 126 - "score_extraction_records"
Cohesion: 0.15
Nodes (7): field_status(), report_text(), score_run(), score_extraction_records(), exact_match_rate(), field_label(), test_extraction_json_validity_keeps_failures()

### Community 127 - "robustness"
Cohesion: 0.18
Nodes (5): abbreviate_invasion(), compare_perturbation(), status_map(), swap_size_unit(), test_abbreviation_and_unit_swap_keep_the_same_labels()

### Community 128 - "Doc: README"
Cohesion: 0.16
Nodes (15): 14 canonical CAP oncology finding categories, tcga_sentences.parquet (477,508 sentences, 9,522 reports, 32 cancer types), BioClinicalBERT (108.5M), Experiment A: Salience (frozen BioClinicalBERT+Sec/Pos/Pol AUROC 0.9858; beats top-2 fine-tune 0.9559), Experiment G: Ablation (w/o coverage AUROC 0.7876, FPR 98.16%; w/o prioritizer 0.9545), PubMedBERT (109.5M), CEOA research question: can a lightweight local multi-stage NLP system beat lexical/embedding/LLM-only auditing?, Clinical Evidence Omission Auditor (CEOA) (+7 more)

### Community 129 - "transformations"
Cohesion: 0.13
Nodes (8): _apply_synonym_paraphrase(), _contradict_diagnosis(), _contradict_grade_or_diff(), _contradict_invasion(), _contradict_numeric_size(), _convert_cm_to_mm_paraphrase(), transform_finding(), test_controlled_transformations_cover_all_four_classes()

### Community 130 - "Doc: results"
Cohesion: 0.12
Nodes (18): Dörrich et al., Nature Communications 2025, e1_gemma3_choice (line-choice SFT), HANCOCK (742 surgical notes), Always Answer G3 Baseline (60.3%), Dörrich et al., Nature Communications 2025, e1_gemma3_ceoa (CEOA-filtered repaired SFT), Gemma Base, HANCOCK (Erlangen, 742 notes) (+10 more)

### Community 131 - "summarize results"
Cohesion: 0.19
Nodes (6): main(), collect_summaries(), _fmt(), main(), render_markdown_table(), update_experiments_md()

### Community 132 - "copy"
Cohesion: 0.08
Nodes (9): vote_field_across_candidates(), make_clean_json_payload(), schema_spec(), synthetic_example(), test_ab_config_parity_passes_on_paired_phase2_configs_and_catches_drift(), test_genconfig_requires_explicit_sampler_parameters(), test_mlx_adapter_isolation_behavioral_difference_and_greedy_determinism(), test_strategy_rejects_unstripped_gold_labels() (+1 more)

### Community 133 - "Config: sft gemma3"
Cohesion: 0.12
Nodes (17): mlx, batch_size, clear_cache_threshold, fine_tune_type, grad_accumulation_steps, grad_checkpoint, learning_rate, mask_prompt (+9 more)

### Community 134 - "Config: sft llama32"
Cohesion: 0.12
Nodes (17): mlx, batch_size, clear_cache_threshold, fine_tune_type, grad_accumulation_steps, grad_checkpoint, learning_rate, mask_prompt (+9 more)

### Community 135 - "Doc: complete-deep-dive (2)"
Cohesion: 0.13
Nodes (14): e1_gemma3_ceoa (v1 baseline), gemma_base, Train/Test Prompt Shift on Extraction, Seed Instability in 1B LoRA SFT, Stage 4: Negative Transfer in Shared Adapter, Stage 5: Frozen Final Evaluation (3 seeds 42/137/2026), Task Router (router_config.json, merge_adapters: false), v2_multitask (filter_none, mix_30_20_35_15) (+6 more)

### Community 136 - "Config: tfidf logreg"
Cohesion: 0.12
Nodes (16): approach, dataset, manifest_path, max_eval, max_train, splits_path, experiment_id, model (+8 more)

### Community 137 - "make data variants"
Cohesion: 0.17
Nodes (7): build_variants(), describe(), heuristic_score(), load_field_scores(), lq_score(), main(), select()

### Community 138 - "score colab ablations"
Cohesion: 0.19
Nodes (6): discover_prediction_files(), _fmt(), load_prompt_cases(), render_markdown_report(), score_ablation_suite(), _silver_gold()

### Community 139 - "Config: default config (2)"
Cohesion: 0.12
Nodes (16): synthetic_data, inspectable_eval_pairs, llm_model, max_findings_per_report, min_salient_findings_per_report, num_generalization_test_reports, num_test_reports, num_train_reports (+8 more)

### Community 140 - "Config: data mix 30 20 35 15"
Cohesion: 0.12
Nodes (15): data_version, manifest_path, max_examples_cap, max_questions_per_report, output_dir, project_version, seed, splits_path (+7 more)

### Community 141 - "Config: data mix 40 25 20 15"
Cohesion: 0.12
Nodes (15): data_version, manifest_path, max_examples_cap, max_questions_per_report, output_dir, project_version, seed, splits_path (+7 more)

### Community 142 - "Doc: ai-system-design-guide (3)"
Cohesion: 0.18
Nodes (10): all-MiniLM-L6-v2 cosine baseline, Bio_ClinicalBERT salience model, src/retrieval/bm25.py BM25Okapi, src/retrieval/chunker.py chunk_report(), src/interfaces/contracts.py RetrievedChunk, Lab 2: Chunking & BM25 Explorer, ms-marco-MiniLM cross-encoder (CEOA Model B), Pillar 2: RAG and Retrieval (+2 more)

### Community 143 - "test_router_and_manifest.py"
Cohesion: 0.10
Nodes (7): TaskAdapterRouter, _parse_tokens_processed(), write_resolved_config(), _CharTokenizer, test_parse_tokens_processed_handles_progress_bar(), test_task_adapter_router_routes_by_task_and_never_merges(), test_truncation_safe_fitter_preserves_completion_numbers()

### Community 144 - "Doc: repo inspection"
Cohesion: 0.17
Nodes (11): Model A: Qwen2.5-1.5B-Instruct-4bit (MLX, no adapter), Model B: Qwen2.5-1.5B-Instruct-4bit + PathologySFT LoRA (qwen25_15b/sft), Model B LoRA config (r=8, scale 20, last 8 layers, 4-bit, max_seq 1024, 2000 iters), Model C: Qwen2.5-3B-Instruct-4bit (optional larger reference), PathologyExtraction 13-field schema (src/data/schema.py), Phase 2 prompt-fairness 2x2 pilot (A0 v1 0.475 vs B0 v1 0.380; B0 sft_native 0.485), S2 schema_retry (A: 0.570, 2.0 calls; matches S6 at half compute), v1 prompt (PRIMARY; explicit 13-key schema with status/value/unit/evidence) (+3 more)

### Community 145 - "Config: internal test summaries"
Cohesion: 0.13
Nodes (14): config_snapshot, metrics_path, model, predictions_dir, prompts_path, seed, size_tolerance_cm, source_jsonl (+6 more)

### Community 146 - "Config: round v3"
Cohesion: 0.13
Nodes (14): adapter_pattern, data_config, eval_config, eval_splits, infer_config, limit, seeds, sft_config_pattern (+6 more)

### Community 147 - "Doc: ai-system-design-guide (4)"
Cohesion: 0.20
Nodes (6): HIPAA Safe Harbor, Lab 5: Lethal Trifecta & PHI Sandbox, LightGBM severity prioritizer, Pillar 6: Reliability and Security, Simon Willison, CEOA Streamlit dashboard

### Community 148 - "Doc: index"
Cohesion: 0.13
Nodes (14): BioClinicalBERT / MiniLM / LightGBM (CEOA stack), Clinical Evidence Omission Auditor (CEOA), Clinician Audit Sample (50 rows, pending), December 12 Rule Repair (macro status 58.9% -> 63.2%), data/schemas/pathology_extraction.schema.json, Five-Stage Architecture, Four-Task SFT Mixture (30/20/35/15), Kefeli & Tatonetti 2024 (+6 more)

### Community 149 - "Doc: pathology-sft-complete-story"
Cohesion: 0.14
Nodes (14): Balanced Uncertainty/QA Classes, Canonical Value Matcher, Compact One-Line-per-Field Target (~144 tokens), Four Tasks (Extraction, QA, Summarization, Uncertainty), Label-Quality Classifier (logistic regression, OOF AUC 0.908), LoRA Setup (rank 8, 8 layers, batch 1, accum 4, lr 2e-5), Majority Voting k=5 for QA/Uncertainty, Patient-Cluster Bootstrap CIs (+6 more)

### Community 150 - "Config: tfidf lgbm"
Cohesion: 0.13
Nodes (14): approach, dataset, manifest_path, max_eval, max_train, splits_path, experiment_id, model (+6 more)

### Community 151 - "Config: default config (3)"
Cohesion: 0.14
Nodes (14): coverage_model, backbone_name, batch_size, epochs, eval_batch_size, gradient_clip, label_smoothing, learning_rate (+6 more)

### Community 152 - "Config: colab gpu train"
Cohesion: 0.14
Nodes (14): dpo, beta, bf16, eval_steps, gradient_accumulation_steps, learning_rate, logging_steps, lr_scheduler_type (+6 more)

### Community 153 - "Config: sft llama32 (2)"
Cohesion: 0.25
Nodes (7): adapter_path, data, epochs, experiment, model, tasks, adapters/e1_llama32 (11 MB)

### Community 154 - "Config: retrieval eval"
Cohesion: 0.14
Nodes (13): bm25, max_chars_per_chunk, max_total_chars, overlap_chars, top_k_per_field, eval_config, full_report_max_chars, max_tokens (+5 more)

### Community 155 - "Config: qwen qlora"
Cohesion: 0.14
Nodes (13): adapter_path, approach, backend, experiment_id, generation, batch_size, max_tokens, temperature (+5 more)

### Community 156 - "test ceoa audit"
Cohesion: 0.16
Nodes (8): aggregate_system_metrics(), gold_field_alignment(), _ratio(), test_aggregate_system_metrics_reports_omission_and_contradiction_rates(), test_extract_report_from_prompt_keeps_source_text(), test_extract_report_from_prompt_requires_marker(), test_gold_field_alignment_uses_matching_finding_type(), test_load_summary_outputs_blanks_failed_rows()

### Community 157 - "Config: pathology default"
Cohesion: 0.14
Nodes (14): status_aliases, absent, conflicting, equivocal, explicit, indeterminate, negative, not_applicable (+6 more)

### Community 158 - "Doc: EXPERIMENTS (2)"
Cohesion: 0.21
Nodes (12): CEOA Stage 5: Deterministic 7-field evidence cards + Streamlit dashboard, E0_regex (EM 0.4636, evidence precision 1.0, neg-vs-miss 0.6369), E1_tfidf_logreg (EM 0.5017, ECE 0.0843, 3.22 ms/report, evidence precision 0), E2_tfidf_histgb_fallback (TruncatedSVD32 + HistGradientBoosting; EM 0.3967), E9_hybrid_validated_abstain (EM 0.4636, ECE 0.3546, 35.54% routed to review), Flag-It categorize.py is a hash-versioned CSV lookup (not TF-IDF/GBM), TCGA-242 external human-annotated gold benchmark (n=242), Flag-It (JustinaChano04/Flag-It) (+4 more)

### Community 159 - "Config: colab gpu train (2)"
Cohesion: 0.15
Nodes (12): load_in_4bit, lora, lora_alpha, lora_dropout, r, target_modules, max_seq_length, model (+4 more)

### Community 160 - "Config: colab gpu train (3)"
Cohesion: 0.15
Nodes (13): sft, bf16, eval_steps, gradient_accumulation_steps, learning_rate, logging_steps, lr_scheduler_type, num_train_epochs (+5 more)

### Community 161 - "Config: model comparison"
Cohesion: 0.15
Nodes (12): max_tokens, metrics_dir, per_task, predictions_dir, runs, adapter_path, model, name (+4 more)

### Community 162 - "Doc: ai-system-design-guide (5)"
Cohesion: 0.25
Nodes (6): build_retrieved_context(), compact_report_body() head+tail compaction, Truncated-completion NaN loss, Pillar 4: Cost and Performance, qa_prompt(), train_dpo.py cache-reference phase

### Community 163 - "Doc: codebase"
Cohesion: 0.17
Nodes (13): audit.audit_datasets, src/cli.py (pipeline entry point), overlap.compute_overlap, evaluation/benchmark.py (58.9% status on TCGA-242), data/extract.py (only labeler), build_dataset.generate_datasets, generate_preferences.generate_preferences (1,700/300 pairs), parse_reports.ingest_reports (+5 more)

### Community 164 - "Doc: README (2)"
Cohesion: 0.15
Nodes (11): LoRA rank 8, scale 20, dropout 0.05, last 8 layers (~0.1% weights), mask_prompt, effective batch 4, v1 (e1_gemma3_ceoa): full report context, JSON target, 4,000 iters, LR 2e-5, Clinical Evidence Omission Auditor (CEOA) — evaluation-only silver auditor (BioClinicalBERT, MiniLM, LightGBM), CEOA SFT summary filter (data.ceoa_summary_filter), Gemma-3-1B-IT-QAT-4bit (LoRA SFT runs e1_gemma3, e1_gemma3_choice, e1_gemma3_choice_curated, e1_gemma3_ceoa), gemma_sft_ceoa internal-test summaries: silver fact coverage 0.573 (vs 0.450 base, 0.451 sft), unsupported_number_rate 0.107, Repaired SFT dataset build (configs/data_repaired.yaml, multitask_repaired), TCGA-242 CEOA audit (239 reports, 5,710 findings): substring gold fact coverage rules 0.274, base 0.273, SFT 0.290, SFT-CEOA 0.316 (+3 more)

### Community 165 - "Config: baseline"
Cohesion: 0.15
Nodes (12): approach, dataset, heldout_cancer_types, manifest_path, max_eval, max_train, patient_level_split, splits_path (+4 more)

### Community 166 - "Config: qwen zero shot"
Cohesion: 0.15
Nodes (12): approach, backend, experiment_id, generation, batch_size, max_tokens, temperature, model_name (+4 more)

### Community 167 - "run_v3_round.py"
Cohesion: 0.11
Nodes (14): _cosine_lr(), _done(), _latest_checkpoint(), main(), _resume_config(), _run(), step_data(), step_eval() (+6 more)

### Community 168 - "Config: default config (4)"
Cohesion: 0.17
Nodes (12): ingestion, cancer_type_filename, heldout_cancer_types, max_reports, max_sentence_chars, min_sentence_chars, raw_reports_filename, tcga_cancer_type_url (+4 more)

### Community 169 - "Config: narrative tasks"
Cohesion: 0.17
Nodes (11): adapter_path, benchmark_zip, metrics_dir, model, prompts_dir, qa_fields, qa_max_tokens, seed (+3 more)

### Community 170 - "Doc: ai-system-design-guide (6)"
Cohesion: 0.15
Nodes (7): chat_lengths(), CodedField.check_status_value, EXTRACTION_INSTRUCTIONS, Lab 1: Token Budget & Economics Simulator, 'Not documented' template leakage, Pillar 1: LLM Basics, src/data/schema.py (PathologyExtraction)

### Community 171 - "Doc: v3-interview-guide (3)"
Cohesion: 0.17
Nodes (11): Stage 4 negative transfer: per-task extraction/QA adapters +0.07/+0.08, summarization -0.10, uncertainty abstention 0.77 -> 0.13, Stage 5 router bug: read key adapters but config stores routes, routed runs = base model (identical md5, 119/119), Seed variance collapse: summary fact F1 v2 0.42 +/- 0.19 vs v3 0.55 +/- 0.03, Task-mix ablation 40/25/20/15 vs 30/20/35/15: ~3% valid JSON, inconclusive, v2 multitask: BM25 context, verbose JSON (~460 tokens), 240 iters, LR 3e-5, CEOA filter, routed adapters, Caveat: TCGA-242 text seen earlier in project (not pristine); v2_routed omitted due to router bug, v2_multitask seeds 42/137/2026 (final): ext F1 0.000, parse 0.000-0.017, sum fact F1 0.680/0.284/0.282, v2 final scorecard (final split, TCGA-242 expert gold; base, e1, v2 seeds) (+3 more)

### Community 172 - "choice sft"
Cohesion: 0.15
Nodes (8): choice_example(), _drop_smaller_sentinel(), _keep_span(), _sentence_before(), _size_sentence(), span_value(), test_choice_target_is_a_line_number_or_none(), test_curated_choice_drops_specimen_size_and_keeps_the_resection_count()

### Community 173 - "schema"
Cohesion: 0.20
Nodes (3): CodedField, CountField, MeasuredField

### Community 174 - "ceoa fast cpu"
Cohesion: 0.15
Nodes (8): _assemble_phase(), _build_salience_head(), __init__(), _infer_phase(), main(), _materialize(), _preprocess_phase(), run_fast_ceoa_pipeline()

### Community 175 - "run_experiment"
Cohesion: 0.07
Nodes (11): _model_identity_key(), run_sweep(), RunCheckpointStore, _apply_override(), main(), build_llm_from_config(), _diff_nested(), load_yaml_config() (+3 more)

### Community 176 - "test_metrics_and_dpo.py"
Cohesion: 0.21
Nodes (7): training/dpo_loss.py (Bradley-Terry), _mean_sd(), dpo_loss(), test_dpo_dry_run_does_not_claim_execution(), test_dpo_loss_matches_the_bradley_terry_formula(), test_model_json_failure_is_unknown_on_every_field(), test_rouge_l_is_one_for_identical_text_and_lower_when_reordered()

### Community 177 - "streamlit app"
Cohesion: 0.24
Nodes (3): load_auditor(), main(), _render_finding_cards()

### Community 178 - "Doc: results (2)"
Cohesion: 0.18
Nodes (10): BM25 Retrieval, Prompt Masking (mask_prompt), Stage 2: The 4K-Slide Problem (1,024-token window), Vision <-> LLM Rosetta Stone, Always-'uninvolved' Margins Baseline (89.7%), JSON Fine-Tune (finished Gemma LoRA), Metal Internal Error (choice run stopped at 4085/6262), results/metrics/narrative_tasks.json (+2 more)

### Community 179 - "Config: hybrid"
Cohesion: 0.18
Nodes (10): abstention_threshold, approach, enable_clinical_validation, enable_evidence_validation, experiment_id, llm_optional, output_dir, primary_sources (+2 more)

### Community 180 - "Config: common"
Cohesion: 0.18
Nodes (11): allowed_units, data_type, description, max_value, min_value, missingness_allowed, normalization, priority_sections (+3 more)

### Community 181 - "src/verification/verifier.py verify_field_extraction"
Cohesion: 0.29
Nodes (5): extract_report_v2() deterministic rules, Lab 3: Tiered Routing Simulator, Pillar 3: AI System Architecture, retrieve_field_chunks(), src/verification/verifier.py verify_field_extraction()

### Community 182 - "run_comparison"
Cohesion: 0.31
Nodes (6): main(), _render_markdown(), run_comparison(), _score_internal_validation(), _score_tcga242_dev(), _verify_v2_spans()

### Community 184 - "Config: default config (5)"
Cohesion: 0.20
Nodes (10): baselines, batch_size, cross_encoder_model, embedding_model, max_length, similarity_thresholds, tfidf_max_features, keyword (+2 more)

### Community 185 - "Doc: repo inspection (2)"
Cohesion: 0.20
Nodes (6): TCGA-Reports (compbiomed; Kefeli & Tatonetti 2023; 9,523 raw OCR reports), E1b_tfidf_svm (gold EM 0.4843; THCA EM 0.7411, ECE 0.0667), THCA cross-cancer held-out slice (n=150, silver agreement), Internal silver corpus (TCGA_Reports.csv.zip -> manifest.jsonl, 9,504 reports; THCA held out), TCGA-242 Digital Registrar gold (239 scored reports; Zenodo 10.5281/zenodo.20263861), Manual evidence-support audit (A0 v1 53.3% verbatim vs B0 sft_native 93.3%)

### Community 186 - "Config: data (2)"
Cohesion: 0.20
Nodes (10): pubmedqa, downloaded, hub_id, local_dir, requested_hub_id, role, rows, pqa_artificial (+2 more)

### Community 187 - "Doc: how-it-works (2)"
Cohesion: 0.42
Nodes (10): PathologySFT Codebase Guide (7 Dec 2026 snapshot), requirements.txt pins (mlx 0.32.5, mlx-lm 0.32.2, datasets 5.2.0), PathologySFT Complete Deep Dive (19 Dec 2026), Autoregressive Next-Token Generation, Causal Attention, How PathologySFT Works (interactive), Greedy Decoding (temperature 0), PathologySFT Project Overview (15 Dec 2026) (+2 more)

### Community 188 - "Config: common (2)"
Cohesion: 0.20
Nodes (10): data_type, description, max_value, min_value, missingness_allowed, normalization, priority_sections, unit (+2 more)

### Community 189 - "Config: common (3)"
Cohesion: 0.20
Nodes (10): data_type, description, max_value, min_value, missingness_allowed, normalization, priority_sections, unit (+2 more)

### Community 190 - "Doc: README (3)"
Cohesion: 0.20
Nodes (9): Multi-station lymph node summation gap (EM 0.25-0.31), Extraction modules (C LLM, E0 Regex, G Traditional ML, E8/E9 Hybrid), LLMExtractor (local MLX-LM / HF backends, optional adapter_path), Module A: offset-preserving normalization, Module B: 9-section clinical detector + priority ordering, Module D: versioned YAML ontologies + normalization rules, Bug: negation overlap in regex extractor (false conflicting_evidence), flagit next steps (run LLMExtractor E3-E6, multi-station LN aggregation, clinician ReviewOutcomes before DPO E7) (+1 more)

### Community 191 - "Doc: AGENTS"
Cohesion: 0.22
Nodes (9): flagit_pathology (Flag-It-adapted text-to-structured extraction + verification + HITL review), PathologySFT (parent repository), PathologySFT small-LM SFT/DPO study (Gemma-3-1B, Llama-3.2-1B, Qwen2.5-1.5B on MLX), Evaluator (strategy/backend-agnostic, consumes only InferenceResult + gold), Four swappable seams (Strategy, Verifier, Task, Model backend), InferenceResult contract (candidates, final_prediction, verifier_decisions, compute), Pathology-TTS (test-time scaling framework for pathology extraction), tts-finance (JustinaChano04; architectural reference) (+1 more)

### Community 192 - "llm repair"
Cohesion: 0.16
Nodes (8): _grade_from_quote(), grounded_field(), llm_only(), merge_repair(), _number_in(), quote_in_report(), _size_from_quote(), test_repair_keeps_a_quoted_size_and_rejects_a_guess()

### Community 193 - "hallucination.py"
Cohesion: 0.22
Nodes (5): preference_factuality(), score_uncertainty_records(), classification_report(), test_preference_proxy_prefers_the_closer_fact_count(), test_uncertainty_false_assertion()

### Community 194 - "Config: default config (6)"
Cohesion: 0.22
Nodes (9): prioritization_model, colsample_bytree, learning_rate, max_depth, min_child_samples, model_type, n_estimators, num_leaves (+1 more)

### Community 195 - "Config: default config (7)"
Cohesion: 0.25
Nodes (8): paths, checkpoints_dir, docs_dir, local_fallback_raw_dir, processed_dir, raw_dir, results_dir, synthetic_dir

### Community 196 - "Config: data (3)"
Cohesion: 0.25
Nodes (8): config, downloaded, hub_id, local_dir, role, rows, skipped_config, medqa

### Community 197 - "Config: sft gemma3 (2)"
Cohesion: 0.25
Nodes (7): adapter_path, data, epochs, experiment, model, tasks, adapters/e1_gemma3 (7.7 MB)

### Community 198 - "Config: infer v3"
Cohesion: 0.25
Nodes (7): max_tokens, extraction, qa, summarization, uncertainty, model, temperature

### Community 199 - "Config: common (4)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, biomarker_status

### Community 200 - "Config: common (5)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, histologic_type

### Community 201 - "Config: common (6)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, lymph_node_status

### Community 202 - "Config: common (7)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, lymphovascular_invasion

### Community 203 - "Config: common (8)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, m_stage

### Community 204 - "Config: common (9)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, margin_location

### Community 205 - "Config: common (10)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, margin_status

### Community 206 - "Config: common (11)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, n_stage

### Community 207 - "Config: common (12)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, necrosis

### Community 208 - "Config: common (13)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, perineural_invasion

### Community 209 - "Config: common (14)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, t_stage

### Community 210 - "Config: common (15)"
Cohesion: 0.25
Nodes (8): allowed_values, data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, tumor_grade

### Community 211 - "colab train sft dpo (2)"
Cohesion: 0.25
Nodes (3): build_parser(), _filter_kwargs(), load_yaml_defaults()

### Community 212 - "Config: default config (8)"
Cohesion: 0.29
Nodes (6): evaluation, ece_bins, efficiency_benchmark_reports, llm_cost_per_1k_input_tokens_usd, llm_cost_per_1k_output_tokens_usd, top_k_values

### Community 213 - "Doc: ai-system-design-guide (7)"
Cohesion: 0.38
Nodes (4): Gemma-3-1B-IT-QAT-4bit, Llama-3.2-1B-Instruct-4bit, MedGemma-4B (Colab escalation), Qwen2.5-1.5B-Instruct-4bit

### Community 214 - "Doc: complete-deep-dive (3)"
Cohesion: 0.29
Nodes (6): results/v2/stage0/baseline_audit.json, .gitignore models/ -> /models/ Fix, Kefeli & Tatonetti 2024 (TCGA-Reports, CC BY 4.0), OCR-Variant Leakage (22 reports), TCGA-Reports Corpus (9,504 kept), THCA Holdout (486 reports)

### Community 215 - "Doc: complete-deep-dive (4)"
Cohesion: 0.29
Nodes (7): CEOA Neural Auditor, Metric Column Decoder (Ext JSON, Ext Ver., Sum Cov, Unsup #, Unc F1, Hard Reject), ROUGE-L, Stage 3: Quality Filtering Ablation, Weighted Penalty Rubric / Q-Score, CEOA / Weighted Summary-Quality Filter, MBR (Medoid) Summary Selection

### Community 216 - "Doc: latest-results (2)"
Cohesion: 0.33
Nodes (6): BM25 Section-Aware Retrieval, Deterministic Post-Generation Verifier, Next Phase: TCGA-242 split + BM25 + deterministic verifier, TCGA-242, Tumor-Size Coverage Regression after SFT, Unsupported Number Rate

### Community 217 - "Doc: pathology-sft-complete-story (2)"
Cohesion: 0.38
Nodes (7): Base Gemma-3-1B-IT (no fine-tuning), PathologySFT: The Complete Story (base, v1, v2, v3, DCLM), results/v3/eval/all_final/scorecard.md, v1 First Fine-Tune (e1_gemma3_ceoa), v2 Many-Changes Regression, docs/v3-interview-guide.md, Verbose Nested JSON Target (~460 tokens)

### Community 218 - "Doc: v3-interview-guide (4)"
Cohesion: 0.33
Nodes (7): Canonical value matcher value_match_v3: v3 vote5 0.33 -> 0.48, rules 0.48 -> 0.62 verified F1, Data-selection ablation (training/run_data_ablation.py): random70 / heuristic70 / lq70 / lq50 at 1,000 iters, DCLM-style curation (arXiv 2406.11794): decontamination 0/3,057 >50% 13-gram overlap, 14/3,057 near-duplicates, v3 evaluator (src/evaluation/eval_v3.py): balanced accuracy, macro-F1, verified F1, false not-documented, patient-cluster bootstrap CIs, Label-quality classifier (filtering/label_quality.py): out-of-fold AUC 0.91 vs 0.87 prior, Data ablation dev results: verified F1 lq70 0.3474, random70 0.3589, heuristic70 0.3418, lq50 0.3189 (all below full 0.4025), Scorecard metric definitions: verified extraction F1/recall, hallucination, parse valid, QA balanced acc, summary fact F1, false not-documented, unsupported numbers, uncertainty macro-F1

### Community 219 - "Config: common (16)"
Cohesion: 0.29
Nodes (7): data_type, description, missingness_allowed, normalization, priority_sections, validation_rules, tumor_location

### Community 220 - "Doc: technical report"
Cohesion: 0.33
Nodes (7): flagit E0/E9 per-variable EM: PNI 0.942, tumor_grade 0.669, tumor_size 0.533, LVI 0.504, lymph_nodes_examined 0.252, n_stage 0.248, Dec 12 rule repair (extract.py): TCGA-242 macro status 0.589->0.632, value 0.503->0.545, TCGA-242 Pathology Benchmark (Zenodo, external evaluation only), Conditional TCGA-242 metrics (gold-known): histology 0.962, LVI 0.693, laterality 0.857, grade 0.223, stage 0.308, TCGA-242 overlap removal: 242 reports, 237 patients reserved, 220 hash matches, 22 barcode-only, Rule extractor vs TCGA-242 (n=239): macro status 0.632, value 0.545; grade 0.255/0.243, histology 0.962/0.289, Recomputed tcga242_conditional.json: laterality 0.327->0.857, LVI 0.197->0.693, nodes positive 0.159->0.374, tumor size value 0.061->0.235

### Community 221 - "time_report"
Cohesion: 0.25
Nodes (4): greedy_flagged(), sample_k(), time_report(), timed()

### Community 222 - "Config: pathology default (2)"
Cohesion: 0.29
Nodes (7): tumor_size, allow_absent, canonical_unit, category, scored_in_tcga242, tolerance, value_type

### Community 223 - "Config: default config (9)"
Cohesion: 0.33
Nodes (6): project, device, log_level, name, num_threads, seed

### Community 224 - "Doc: dataset documentation"
Cohesion: 0.33
Nodes (4): 6 held-out cancer types (ESCA, PAAD, PRAD, SARC, SKCM, TGCT), inspectable_eval_250 (250 manually inspectable pairs), Phase 2 synthetic 4-class omission benchmark (Fully/Partially/Not covered/Contradicted), Experiment F: Cross-cancer generalization (AUROC 0.9818; coverage F1 0.7593)

### Community 225 - "Doc: research report"
Cohesion: 0.40
Nodes (6): Baseline 5: LLM-only API evaluator (skipped; est. $0.000188/report gpt-4o-mini), Experiment B: CEOA vs baselines (0.9789 vs <=0.5916 AUROC; paraphrase FPR 10.43% vs 24.5-36.8%), Experiment H: M1 efficiency (3,009 ms/report, P95 6,139 ms, <10% of 16 GB), CEOA Baselines 1-4 (keyword, TF-IDF, MiniLM cosine, pretrained cross-encoder; AUROC 0.549-0.592), CEOA headline: AUROC 0.9789 / Macro F1 0.9627 in-domain; AUROC 0.9818 on 6 unseen cancers, CEOA M1 CPU efficiency (131.26M params, 501.82 MB, 1,553 MB RSS, 3.01 s/report, $0)

### Community 226 - "Doc: pathology-sft-complete-story (3)"
Cohesion: 0.33
Nodes (6): DataComp-LM (arXiv 2406.11794), DCLM-Style Data-Selection Ablation, Dedup & Decontamination Check (13-gram), lq50 (top 50% by label quality), random70 / lq70 / heuristic70 Proxies, training.run_data_ablation

### Community 227 - "_first_match"
Cohesion: 0.29
Nodes (3): _first_match(), _negated_invasion_window(), _polarity()

### Community 229 - "Config: pathology default (3)"
Cohesion: 0.33
Nodes (6): fields, histology, allow_absent, category, scored_in_tcga242, value_type

### Community 230 - "Config: pathology default (4)"
Cohesion: 0.33
Nodes (6): histologic_grade, allow_absent, allowed_values, category, scored_in_tcga242, value_type

### Community 231 - "Config: pathology default (5)"
Cohesion: 0.33
Nodes (6): laterality, allow_absent, allowed_values, category, scored_in_tcga242, value_type

### Community 232 - "Config: pathology default (6)"
Cohesion: 0.33
Nodes (6): margins, allow_absent, category, present_canonical_value, scored_in_tcga242, value_type

### Community 233 - "qa.py"
Cohesion: 0.33
Nodes (3): score_qa_records(), safe_div(), test_qa_unsupported_answer_is_counted()

### Community 235 - "Config: data (4)"
Cohesion: 0.40
Nodes (5): downloaded, role, url, optional_sources, mimic_iv_note

### Community 236 - "Config: data repaired (2)"
Cohesion: 0.40
Nodes (5): task_proportions, extraction, qa, summarization, uncertainty

### Community 237 - "Config: data (5)"
Cohesion: 0.40
Nodes (5): task_proportions, extraction, qa, summarization, uncertainty

### Community 238 - "Config: common (17)"
Cohesion: 0.40
Nodes (4): description, schema_id, variables, version

### Community 240 - "Config: pathology default (7)"
Cohesion: 0.40
Nodes (4): schema_name, schema_version, size_tolerance_cm, statuses

### Community 241 - "Config: pathology default (8)"
Cohesion: 0.40
Nodes (5): allow_absent, category, scored_in_tcga242, value_type, cancer_type

### Community 242 - "Config: pathology default (9)"
Cohesion: 0.40
Nodes (5): histologic_subtype, allow_absent, category, scored_in_tcga242, value_type

### Community 243 - "Config: pathology default (10)"
Cohesion: 0.40
Nodes (5): lymph_nodes_examined, allow_absent, category, scored_in_tcga242, value_type

### Community 244 - "Config: pathology default (11)"
Cohesion: 0.40
Nodes (5): lymph_nodes_positive, allow_absent, category, scored_in_tcga242, value_type

### Community 245 - "Config: pathology default (12)"
Cohesion: 0.40
Nodes (5): lymphovascular_invasion, allow_absent, category, scored_in_tcga242, value_type

### Community 246 - "Config: pathology default (13)"
Cohesion: 0.40
Nodes (5): pathologic_stage, allow_absent, category, scored_in_tcga242, value_type

### Community 247 - "Config: pathology default (14)"
Cohesion: 0.40
Nodes (5): perineural_invasion, allow_absent, category, scored_in_tcga242, value_type

### Community 248 - "Config: pathology default (15)"
Cohesion: 0.40
Nodes (5): primary_site, allow_absent, category, scored_in_tcga242, value_type

### Community 249 - "Config: sft gemma3 (3)"
Cohesion: 0.50
Nodes (4): dropout, rank, scale, lora_parameters

### Community 250 - "Config: sft llama32 (3)"
Cohesion: 0.50
Nodes (4): dropout, rank, scale, lora_parameters

### Community 251 - "Doc: complete-deep-dive (5)"
Cohesion: 0.50
Nodes (4): Act I: v1 + 3-SLM Mac Benchmark (Dec 6-17), Act II: v2 Stages 0-5 (Dec 16-19), DPO-512 Collapse (1,339/1,700 pairs dropped), PathologySFT Project

### Community 252 - "training/train_sft.py"
Cohesion: 0.50
Nodes (4): training/fit_sequences.py, mlx_lm lora, Qwen2.5 1.5B LoRA (stopped; earlier NaN run), training/train_sft.py

### Community 253 - "colab train sft dpo (3)"
Cohesion: 0.50
Nodes (3): _format_chat_prompt(), to_dpo_record(), to_sft_record()

### Community 254 - "Doc: complete-deep-dive (6)"
Cohesion: 0.67
Nodes (3): Qwen3.5-4B (local M1 tier), Qwen4-35B-A3B (MoE), Teacher-Student Distillation

### Community 255 - "Doc: index (2)"
Cohesion: 0.67
Nodes (3): e3_dpo_gemma3_ceoa (next planned DPO), Qwen2.5-1.5B Comparison (dry run, memory blocked), src/training/train_dpo.py (two-phase DPO)

## Ambiguous Edges - Review These
- `S3 self_consistency k=3 (A: 0.495, NS; unsupported rate 0.505)` → `E9_hybrid_validated_abstain (EM 0.4636, ECE 0.3546, 35.54% routed to review)`  [AMBIGUOUS]
  tts/EXPERIMENTS.md · relation: semantically_similar_to
- `v3_seed42_greedy (dev): ext F1 0.403, halluc 0.097, QA 0.575, sum F1 0.548, unc 0.644` → `v3_seed42_full_base (dev n=120): verified F1 0.4025, raw F1 0.5384, hallucination 0.0974 -> 0.0437 after verification`  [AMBIGUOUS]
  results/v3/eval/v3_dev/scorecard.md · relation: conceptually_related_to
- `v3 models (greedy and vote5)` → `Uncertainty-label confusion matrices per system`  [AMBIGUOUS]
  results/v3/figures/uncertainty_confusion.png · relation: references
- `Clinical Evidence Omission Auditor (CEOA)` → `Qwen SFT+DPO checkpoint excluded (summary-preference DPO collapsed fact coverage 0.686 -> 0.101)`  [AMBIGUOUS]
  tts/docs/repo_inspection.md · relation: references
- `e1_gemma3_ceoa (final): ext F1 0.222, halluc 0.363, parse 0.899, QA false abstain 0.934, unc over-abstain 1.000` → `e1_gemma3_ceoa (v2_final_final): ext F1 0.187, recall 0.113 (other metrics identical to all_final)`  [AMBIGUOUS]
  results/v3/eval/v2_final_final/scorecard.md · relation: conceptually_related_to
- `e1_gemma3_ceoa (v2_final_final): ext F1 0.187, recall 0.113 (other metrics identical to all_final)` → `Canonical value matcher value_match_v3: v3 vote5 0.33 -> 0.48, rules 0.48 -> 0.62 verified F1`  [AMBIGUOUS]
  results/v3/eval/v2_final_final/scorecard.md · relation: conceptually_related_to

## Knowledge Gaps
- **173 isolated node(s):** `PYTHONPATH`, `PYTHONPATH`, `clinical-evidence-omission-auditor`, `flagit-pathology`, `pathology-tts` (+168 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 3693 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **37 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `iter_jsonl()` connect `LLM Tasks & TCGA-242 Benchmark IO` to `stage4_runner.py`, `Task Generators & Preference Pairs`, `resolve_path`, `re`, `Visualization & Architecture Plots`, `CLI, Parsing & DPO Trainer`, `Rule Extractor v1 & SFT Repair`, `argparse`, `HANCOCK External & Choice SFT`, `normalize_report_text`, `polarity tasks`, `mac mlx ablation suite`, `make data variants`, `score colab ablations`, `run_comparison`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **What connects `PYTHONPATH`, `PYTHONPATH`, `clinical-evidence-omission-auditor` to the rest of the system?**
  _173 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `stage4_runner.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12169312169312169 - nodes in this community are weakly interconnected._
- **Why does `dpo` connect `Config: colab gpu train` to `Config: colab gpu train (2)`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Should `Task Generators & Preference Pairs` be split into smaller, more focused modules?**
  _Cohesion score 0.026134055517941773 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `S3 self_consistency k=3 (A: 0.495, NS; unsupported rate 0.505)` and `E9_hybrid_validated_abstain (EM 0.4636, ECE 0.3546, 35.54% routed to review)`?**
  _Edge tagged AMBIGUOUS (relation: semantically_similar_to) - confidence is low._
- **What is the exact relationship between `v3_seed42_greedy (dev): ext F1 0.403, halluc 0.097, QA 0.575, sum F1 0.548, unc 0.644` and `v3_seed42_full_base (dev n=120): verified F1 0.4025, raw F1 0.5384, hallucination 0.0974 -> 0.0437 after verification`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._