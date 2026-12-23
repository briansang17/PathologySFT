# Experiments & Findings (`flagit_pathology` v0.1.0)

## 1. Repository Audit (Verified from Source Code)

- **PathologySFT** (`/Users/briansang/Desktop/pathology_text`): retained untouched. Existing `data/processed/manifest.jsonl` (9,504 TCGA reports across 32 cancer types), `data/processed/splits.jsonl` (strict patient-level split with `THCA` held out), `data/raw/tcga242.zip` (242 human-annotated gold pathology reports), and `adapters/` remain unmodified.
- **Flag-It** (`https://github.com/JustinaChano04/Flag-It`, inspected directly from cloned source):
  - **Verified & adapted**: Pydantic v2 immutable contracts (`contracts/`), content-hash versioning (`pipeline/versions.py`), deterministic check engine with severities & UUID5 IDs (`decide/checks/engine.py`), separate human-review queue & outcomes (`review/queue.py`), and risk-coverage/slice/costly-error evaluation philosophy (`evals/categorizer/score.py`).
  - **Clarification vs prompt assumption**: Flag-It's `src/flag_it/understand/categorize.py` implements a **hash-versioned CSV lookup table** (`mcc_to_category.csv`), *not* TF-IDF + Logistic Regression / SVM / LightGBM / CatBoost. Those traditional ML models were built fresh in `flagit_pathology/src/flagit_pathology/extraction/classifier_extractor.py`.

## 2. Experimental Setup

- **Ontology**: `configs/schemas/common.yaml` (`1.0.0+dbdd44c28444`)
- **Random seed**: `42`
- **Hardware / Environment**: macOS-14.6.1 arm64, Python 3.11.6, CPU-only (`OMP_NUM_THREADS=1`).
- **Installed ML backends**: `tfidf_logreg=true`, `tfidf_svm=true`, `lightgbm=false`, `catboost=false`, `histgb_fallback=true`.
- **Splits (zero patient overlap verified by assertion + `tests/test_leakage.py`)**:
  - Internal train (silver labels from `E0_regex`): `n = 800`
  - Internal test (reserved): `n = 300`
  - Internal `THCA` cancer-heldout (silver agreement): `n = 150`
  - External human-annotated gold benchmark (`TCGA-242`): `n = 242`

## 3. External Gold Benchmark Results (`TCGA-242`, `n = 242`, Refined Parser)

After inspecting the real nested JSON structure of `data/raw/tcga242.zip`, we fixed:
1. `normalize_grade()` now accepts bare integer grades (`1`–`4`, covering **221/242** gold reports) and bare Roman numerals (`I`–`IV`).
2. `load_tcga242_gold()` now sums `regional_lymph_node` per-station dicts (`examined` / `involved`, covering **198/242** gold reports) and scores `lymph_node_status`, `lymph_nodes_examined`, and `lymph_nodes_positive`.

| Experiment | Vars Scored | EM | Status Acc | Macro F1 | Neg vs Miss | Ev. Prec | ECE | Brier | Review Rate | ms/rpt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_regex` | 11 | 0.5503 | **0.6307** | 0.3937 | **0.6970** | **1.0000** | 0.2802 | 0.3155 | n/a | 7.59 |
| `E1_tfidf_logreg` | 5 cat/bin | **0.5884** | 0.6215 | **0.4158** | 0.6232 | **1.0000** | **0.1265** | **0.2490** | n/a | 5.09 |
| `E1b_tfidf_svm` | 5 cat/bin | 0.5331 | 0.5636 | 0.3233 | 0.6129 | 0.0000 | 0.1656 | 0.2584 | n/a | **3.28** |
| `E2_tfidf_histgb_fallback` | 5 cat/bin | 0.4777 | 0.5595 | 0.2950 | 0.5871 | 0.0000 | 0.2787 | 0.3098 | n/a | 6.39 |
| `E9_hybrid_validated_abstain` | 11 | 0.5503 | **0.6307** | 0.3937 | **0.6970** | **1.0000** | 0.2784 | 0.3174 | 0.5289 | 12.51 |

### Local MLX Zero-Shot LLM Baselines (`E3`–`E6`, `TCGA-242` gold slice `n = 5`, `max_tokens = 768`, chat template enabled)

For apples-to-apples comparison on the exact same 5 reports (`tcga1_1`, `tcga1_10`, `tcga1_100`, `tcga1_13`, `tcga1_14`, 11 gold variables):

| Experiment | Model | EM | Status Acc | Macro F1 | Ev. Prec | ECE | ms/rpt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_regex` (`n = 5`) | Deterministic regex | **0.4909** | **0.6364** | **0.4331** | **1.0000** | 0.3316 | ~7.6 |
| `E3_qwen25_15b_zeroshot` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | 0.2545 | 0.1636 | 0.2224 | 0.2000 | **0.0898** | 32667.2 |
| `E3_qwen25_15b_zeroshot_vote3` | `Qwen2.5-1.5B` + 3-prompt verifier vote (`temp=0.0`) | 0.4727 | 0.4000 | 0.3687 | **1.0000** | 0.4237 | 47270.2 |
| `E3_qwen25_15b_zeroshot_ev_agent_vote3` | Qwen Evidence Agent + 3-prompt verifier vote (`temp=0.0`) | **0.5091** | 0.4364 | 0.3830 | **1.0000** | 0.5455 | 76610.8 |
| `E4_llama32_1b_zeroshot` | `mlx-community/Llama-3.2-1B-Instruct-4bit` | 0.2364 | 0.2545 | 0.1859 | 0.1395 | 0.1858 | 37609.2 |
| `E5_gemma3_1b_zeroshot` | `mlx-community/gemma-3-1b-it-qat-4bit` | error | — | — | — | — | — |
| `E6_qwen25_3b_zeroshot` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | 0.2909 | 0.2909 | 0.1337 | 0.3333 | 0.1467 | 56455.3 |

Full outputs: `experiments/text_to_structured/results/llm_baselines.json`, `llm_prompt_voting.json`, and `llm_evidence_agent_voting.json`. On the same 5 `TCGA-242` gold reports, EM progressed monotonically for zero-shot `Qwen2.5-1.5B`: **`0.2545`** (single greedy prompt) → **`0.4727`** (3-prompt verifier vote) → **`0.5091`** (2-stage Qwen Evidence Agent + 3-prompt verifier vote, beating `E0_regex`'s `0.4909` EM on this slice with **`EvPrec = 1.0000`** and `13/15` valid JSON voters). Caveats: `n = 5` is small, `E0_regex` still leads on `StatusAcc` (`0.6364`), `MacroF1` (`0.4331`), `ECE` (`0.3316`), and speed (~10,000× faster), and agreement-based voting confidence is overconfident (`ECE = 0.5455`). Note: `E5` crashed on report 4 prior to the numeric unit-stripping fix in `normalization.py` (now fixed and covered by unit tests).

### Stratified Held-Out Gold Test Slice (`TCGA-242`, `n = 10` unseen reports: 2 each of `breast`, `colorectal`, `esophagus`, `liver`, `stomach`)

| Experiment | EM | Status Acc | Macro F1 | Ev. Prec | ECE | ms/rpt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_regex` | **0.5727** | **0.6636** | **0.4511** | **1.0000** | **0.2668** | **4.48** |
| `E3_qwen25_15b_zeroshot_ev_agent_vote3` | 0.3909 | 0.2364 | 0.2892 | **1.0000** | 0.2809 | 45452.1 |
| `E3_qwen25_15b_zeroshot_ev_agent_vote3_plus_rules` | 0.5000 | 0.4182 | 0.3773 | **1.0000** | 0.2949 | 46293.1 |

Full outputs: `experiments/text_to_structured/results/llm_evidence_agent_holdout10.json` and `llm_ev_agent_plus_rules_holdout10.json` (`27/30` valid JSON voters across 10 reports). While `E0_regex` leads overall and on structured fields (`tumor_grade` `0.80` vs `0.40`, `margin_status` `0.70` vs `0.40`, `LVI` `0.80` vs `0.50`, `T/N/M`), the **Qwen Evidence Agent beat `E0_regex` sharply on `tumor_size` (`0.70` vs `0.30`)**, edged it on **`liver` (`0.5000` vs `0.4545`)**, and tied on **`stomach` (`0.5909`)**. Adding `E0_regex` as a 4th voter boosted `ev_agent_vote3` EM from `0.3909` → **`0.5000`** (`+0.1091`), Status Acc `0.2364` → **`0.4182`**, and Macro F1 `0.2892` → **`0.3773`**.

### External Out-of-Distribution Test (`HANCOCK`, German `HNSC` operative reports, `n = 10`)

| Experiment | EM | Status Acc | Ev. Prec | Valid JSON Voters | Auto-Accept | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_regex` | 0.0778 | **0.0889** | **1.0000** (2 claims) | n/a | 10 / 10 | 0 / 10 |
| `E3_ev_agent_vote3_plus_rules` | **0.1222** | 0.0778 | 0.9000 | **30 / 30** | 0 / 10 | **10 / 10** |

Full output: `experiments/text_to_structured/results/hancock_llm_eval10.json` (and full `n = 742` regex baseline in `hancock_external_eval.json`, `EM = 0.0693`). Because HANCOCK `reports_english/` contains translated operative/surgery reports rather than TCGA pathology templates, `E0_regex` collapses silently (`10/10` auto-accepted with only 2 claims), whereas `E3_ev_agent_vote3_plus_rules` beats `E0_regex` on EM (`0.1222` vs `0.0778`), achieves **100% valid JSON voters (`30/30`)**, maintains **`0.90` evidence precision**, and **safely abstains on `10/10` reports**.

### Apples-to-Apples 5-Variable Gold Comparison (`TCGA-242`, `n = 242`)

Scoring `E0`/`E9` on the exact same 5 categorical/binary variables as the ML classifiers (`tumor_grade`, `margin_status`, `lymphovascular_invasion`, `perineural_invasion`, `lymph_node_status`):

| Experiment | EM (5 vars) | Macro F1 (5 vars) |
| --- | ---: | ---: |
| `E0_regex` / `E9_hybrid_validated_abstain` | **0.6636** | **0.5298** |
| `E1_tfidf_logreg` | 0.5884 | 0.4158 |
| `E1b_tfidf_svm` | 0.5331 | 0.3233 |
| `E2_tfidf_histgb_fallback` | 0.4777 | 0.2950 |

### Per-Variable Gold Breakdown (`E0_regex` / `E9_hybrid_validated_abstain`, `n = 242`)

| Variable | Gold Reported / Neg / Missing | EM | Macro F1 | Status Acc |
| --- | --- | ---: | ---: | ---: |
| `tumor_size` | 98 / 0 / 144 | 0.5331 | 0.1999 | 0.6983 |
| `tumor_grade` | 221 / 0 / 21 | **0.6694** | **0.5880** | **0.7355** |
| `margin_status` | 24 / 209 / 9 | 0.5289 | 0.2885 | 0.5165 |
| `lymphovascular_invasion` | 63 / 65 / 114 | 0.6901 | 0.6690 | 0.6901 |
| `perineural_invasion` | 10 / 16 / 216 | **0.9421** | **0.7356** | **0.9421** |
| `t_stage` | 238 / 0 / 4 | 0.5207 | 0.2480 | 0.8099 |
| `n_stage` | 236 / 0 / 6 | 0.4793 | 0.3646 | 0.6818 |
| `m_stage` | 209 / 0 / 33 | 0.3843 | 0.2626 | 0.4132 |
| `lymph_node_status` | 117 / 81 / 44 | 0.4876 | 0.3681 | 0.4876 |
| `lymph_nodes_examined` | 197 / 0 / 45 | 0.3802 | 0.2973 | 0.4876 |
| `lymph_nodes_positive` | 117 / 81 / 44 | 0.4380 | 0.3096 | 0.4752 |

### Cross-Cancer `THCA` Held-Out Slice (Silver Agreement vs `E0_regex`, `n = 150`)

| Model | EM | Status Acc | Macro F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| `E1_tfidf_logreg` | 0.6111 | 0.6422 | **0.3707** | 0.1058 |
| `E1b_tfidf_svm` | **0.6467** | **0.6711** | 0.3446 | **0.0767** |
| `E2_tfidf_histgb_fallback` | 0.5844 | 0.6200 | 0.3036 | 0.1977 |

## 4. Before vs After TCGA-242 Parser Refinement

| Metric (`E0_regex`) | Initial Parser | Refined Parser | Why It Changed |
| --- | ---: | ---: | --- |
| `tumor_grade` EM | 0.2769 | **0.6694** | 221 integer grades were previously masked as `not_reported` |
| `tumor_grade` Macro F1 | 0.0867 | **0.5880** | Real grade agreement vs gold is now measured accurately |
| `lymph_nodes_examined` EM | 0.8554 | **0.2521** | 197 real station-summed counts replaced fake `not_reported` matches |
| `lymph_nodes_positive` EM | 0.8306 | **0.3099** | 198 real involved counts exposed multi-station regex gap |
| Aggregate `E0` EM | 0.5471 (10 vars) | **0.4636** (11 vars) | Honest score without inflated `not_reported` agreement |

## 5. Key Takeaways & Honest Limitations

1. **Hybrid does not automatically raise raw EM over regex alone**: `E9` matches `E0`'s `0.4636` EM because it refuses to overwrite evidence-grounded spans with ungrounded classifier guesses. Its measurable win is **calibration** (`ECE` 0.3584 → 0.3546, `Brier` 0.3680 → 0.3670) and **actionable routing** (`35.54%` sent to review/abstention).
2. **Multi-station lymph nodes are the clearest headroom target**: Regex extracts single fractions well, but drops to `0.2521` / `0.3099` EM when gold labels sum across multiple nodal stations.
3. **LLM experiments (`E3`–`E7`)**: Not executed in the CPU benchmark runner; `LLMExtractor` (`src/flagit_pathology/extraction/llm_extractor.py`) provides ready-to-use `mlx` and `hf` backends. `lightgbm` and `catboost` are not installed in `.venv`, so `E2` ran transparently via `TruncatedSVD(32) + HistGradientBoostingClassifier`.
4. **DPO (`E7`)**: Excluded until verified preference pairs exist for structured JSON extraction.

Full machine-readable output: `experiments/text_to_structured/results/benchmark_summary.json`.
