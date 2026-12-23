# PathologySFT: Development Roadmap

## Completed Milestones

- [x] **M1 — Corpus Ingestion & Patient-Safe Splitting:** Ingested 9,523 TCGA reports (9,504 kept), excluded all 237 TCGA-242 overlapping patients, held out `THCA` (486), and created patient-stratified train/val/test splits (`data/processed/splits.jsonl`).
- [x] **M2 — Deterministic Rule Extractors (v1 → v2):** Built section-aware, span-grounded rule extractor v2 (`src/data/extract_v2.py`), reaching `0.616` verified Extraction F1 (`0.622` dev) on TCGA-242 expert gold.
- [x] **M3 — 3-SLM SFT vs. DPO Ablation (`mac_ablation_suite`):** Evaluated Gemma-3-1B, Qwen2.5-1.5B, and Llama-3.2-1B on Apple M1. Demonstrated that LoRA SFT improves all three SLMs over base, whereas DPO causes severe regressions on both Gemma and Qwen → **DPO archived**.
- [x] **M4 — v3 Pipeline Breakthrough:** Fixed v2 regressions via matched 1-epoch budget (~3,947 iters), CueTrim verbatim context, compact line targets (`1.000` parse validity across 3 seeds), quote masking, balanced documentation states, verifier-weighted self-consistency voting (`0.480` verified Extraction F1, `0.604` Uncertainty Macro-F1, `0.567–0.612` QA Balanced Accuracy), and canonical v3 evaluation.
- [x] **M5 — Repository Audit, Restructuring & Unified Evaluation:** Audited all scripts/experiments, archived DPO and deprecated v2 experiments with `WHY_NOT_USED.md`, consolidated `configs/`, `scripts/`, `experiments/`, `evaluation/`, `results/comparisons/`, `docs/`, built comprehensive per-category evaluation & automated error analysis, and verified Apple M1 + CPU-safe test suite.

## Next Priority Milestones (Evidence-Driven)

- [ ] **M6 — Close the Verbatim-Quote Gap in SLM Extraction:** ~43% of v3 greedy SLM claims are dropped by strict substring verification (`quote_missing`). Train with exact-span copy supervision or constrained span-selection decoding to recover verified recall without loosening the verifier.
- [ ] **M7 — Per-Field Hybrid Ensemble (Rules v2 + v3 SLM):** Replace uniform 6:1 voting (where 6 SLM votes outvote the rules tool on lymph-node counts) with per-field calibrated routing validated strictly on `TCGA-242 dev`: route structured numeric/staging fields (`lymph_nodes_*`, `pathologic_stage`, `tumor_size`) to Rules v2 + verifier, and semantic/paraphrased fields (`histology`, `histologic_grade`, `margins`, `laterality`, QA, uncertainty) to v3 SLM.
- [ ] **M8 — Multi-SLM v3 Comparison (Qwen2.5-1.5B & Llama-3.2-1B on v3 Recipe):** Run the exact v3 CueTrim + compact + balanced-state recipe on `Qwen2.5-1.5B-Instruct-4bit` and `Llama-3.2-1B-Instruct-4bit` (currently only Gemma-3-1B has v3 adapters; Qwen2.5-1.5B + TTS achieved `0.600` canonical accuracy on `dev_pilot` without SFT).
- [ ] **M9 — Complete Clinician Gold Audit (`data/processed/audit/sample.jsonl`):** Complete pathologist review of the 50-row audit sample and run cross-cancer `THCA` holdout evaluation to validate generalization beyond the 5 TCGA-242 organ types.
- [ ] **M10 — Multi-Station Lymph Node & Nottingham Grade Rule Upgrades:** Improve silver training targets for the three weakest fields (`lymph_nodes_positive`, `lymph_nodes_examined`, `tumor_size`) before the next SFT round.
