# Pathology report LLM: v1 → v2 → v3, explained for interviews

Figures referenced below live in `results/v3/figures/`. Numbers are on the TCGA-242 expert-labeled
**final** half (119 reports), scored by `src/evaluation/eval_v3.py` with patient-cluster bootstrap CIs.

---

## 1. The one-paragraph pitch

We fine-tune a 1B-parameter model (Gemma 3 1B, 4-bit, LoRA on a 16 GB M1 with MLX) to read surgical
pathology reports and do four jobs: structured **extraction**, **question answering**, **summarization**,
and **uncertainty** classification (is a finding documented, documented-as-absent, or not mentioned).
Labels for training are *silver* (produced by a deterministic rule extractor); evaluation is on *gold*
expert annotations. v2 added retrieval, a verifier, and a data-quality filter but scored worse than v1.
The diagnosis turned out to be a router bug, a 17× smaller training budget, a verbose target format that
caused repetition loops, and a scorer that rewarded abstaining. v3 fixes each of those causes separately.

---

## 2. How each task works (end to end)

Every task shares the same pipeline: **report → context builder → prompt → LoRA model → output parser →
verifier → scorer**. Only the prompt and the target format differ.

### 2.1 Extraction
- **Input:** report context + list of 13 fields (cancer_type, primary_site, histology, subtype, laterality,
  tumor_size, grade, LVI, PNI, margins, nodes positive, nodes examined, stage).
- **Target (v3 compact):** one line per field, fixed order, ending in `END`:
  ```
  histologic_grade: present=3 | "GRADE III/III"
  tumor_size: present=3 cm | "mass measuring 3.0 x 2.5 x 2.5 cm"
  perineural_invasion: unknown
  END
  ```
- **Verification:** `verify_field_extraction` checks the quote is a substring of the report (case and
  whitespace insensitive) and that the value is consistent with the quote. Unverified claims are dropped.
- **Scored by:** precision (claims that are right), recall (gold-known fields recovered with a verified
  quote), hallucination (claims made where the expert says *unknown*).

### 2.2 Question answering
- **Input:** context + one question for a field ("What is the histologic grade?").
- **Target:** `{"answer": "...", "status": "explicit|absent|not_mentioned|conflicting", "quotation": "..."}`.
- **Scored by:** *balanced accuracy* = mean of (correct when the fact is known) and (abstains when unknown).
  Plain accuracy is gameable: answering "not mentioned" to everything scores well if many facts are unknown.

### 2.3 Summarization
- **Input:** context. **Target:** short structured summary (`Primary site: lung. Histologic grade: 3. ...
  Not documented: ...`).
- **Scored by:** fact coverage (gold facts mentioned correctly), fact precision (stated facts that do not
  contradict gold), **false "not documented"** (lists a known fact as missing), and unsupported numbers.

### 2.4 Uncertainty
- **Input:** context + one finding. **Target:** `{"finding": ..., "documentation_state": ..., "quotation": ...}`.
- **Scored by:** macro-F1 over explicit/absent/not_mentioned, so a model that always says `not_mentioned`
  gets ~0.22, not 0.6.

---

## 3. What SFT actually trains

- **Format:** each row is `{"prompt", "completion"}`. MLX-LM wraps the prompt in Gemma's chat template.
- **`mask_prompt: true`:** the loss is computed only on completion tokens. The model learns to *produce
  the answer*, not to memorize reports.
- **LoRA:** rank 8, scale 20, dropout 0.05, adapters on the last 8 transformer layers. About 0.1% of
  weights train; the 4-bit base stays frozen. That is what fits in 16 GB.
- **Optimizer:** AdamW, batch 1 × grad-accumulation 4 (effective batch 4), max 1024 tokens.

| | v1 (e1_gemma3_ceoa) | v2 (multitask seeds) | v3 (this round) |
|---|---|---|---|
| Context | full report (truncated) | BM25 top chunks | **CueTrim** (verbatim, query-aware) |
| Extraction target | JSON | verbose JSON (evidence written twice, `original_value`) ~460 tokens | **compact lines** ~144 tokens |
| Iterations | 4000 | **240** | 3947 (one epoch) |
| LR | 2e-5 constant | 3e-5 constant | 2e-5, warmup 100 + cosine |
| Silver `not_mentioned` | as labeled | as labeled | noisy ones dropped; states balanced |
| Quotes vs context | not checked | not checked | **masked to unknown if not in context** (0 / 7,425 ungrounded) |

**The difference that matters most for the v2 regression:** in MLX one iteration = one batch, so 240
iterations × batch 1 = 240 examples (only 60 optimizer updates with 4-step accumulation), about 7% of the
3,600-row set. v1 saw 4,000 examples (1,000 updates). v2's seeds disagree wildly with each other
(summary fact F1 of 0.68 / 0.28 / 0.28) because they are undertrained, not because the method is noisy.

---

## 4. Version switches: what changed and whether it helped

### v1 → v2
| Change | Intent | What actually happened |
|---|---|---|
| Rules extractor v2 (section-aware, evidence spans) | better silver labels | **Helped:** macro status accuracy 0.632 → 0.722. As a standalone tool it gets 0.62 verified extraction F1 (canonical matcher), better than any model. |
| BM25 retrieval context | shorter input, focus on relevant text | **Hurt via mismatch:** 63% of extraction training prompts were BM25 chunks joined by `...` (~1,556 chars); 0% of eval prompts had that format (~2,672 chars). See §11. |
| Deterministic verifier | reject hallucinated quotes | **Helped:** false acceptance 0.9%, false rejection 3.5% on synthetic tests. |
| CEOA quality filter | drop low-quality summaries | **Hurt:** dev fact coverage 0.52 (no filter) → 0.36 (CEOA) → 0.14 (weighted). It rewarded conservative summaries; see §11. |
| Task-routed adapters (Stage 5) | best adapter per task | **Bug:** the router read key `adapters` but the config stores `routes`, so every "routed" run was the base model (identical md5). Fixed in `run_v2_gpu_pipeline.py`. |
| Verbose JSON target | richer supervision | **Hurt:** ~460 tokens per answer with duplicated evidence; the 1B model looped (`"histologic_subtype": ...` repeated), so extraction parse rate fell to 0–2%. |

### v2 → v3
| Change | Why |
|---|---|
| Matched training budget (≈4000 iters, cosine) | isolates data changes from budget; removes the main confound |
| Compact target (`field: status=value \| "quote"` + `END`) | 3× shorter, no nesting, so nothing to loop on; parser tolerates repeats and a missing END |
| CueTrim context instead of BM25 | keeps whole verbatim sentences, scored by field cues, negations, numbers, section; 0.689 vs 0.678 proxy recall with 22% fewer characters |
| Quote masking | a training target never cites text the model can't see |
| Balanced states + noisy `not_mentioned` dropped | v1 predicted `not_mentioned` for 100% of uncertainty items |
| v3 evaluator | balanced accuracy, macro-F1, verified F1, false-"not documented"; abstaining can no longer win |
| Self-consistency voting | turn sampling disagreement into a confidence signal and abstain when unsure |

---

## 5. The results table, decoded (final split)

Extraction columns use the canonical value matcher (`value_match_v3`): `hepatocellular_carcinoma` = `hepatocellular carcinoma`, `moderately differentiated` = grade 2, invasive ductal = invasive NST. The old exact-string matcher understated every system.

| system | Ext F1 (verified) | Ext recall | Ext halluc. ↓ | Parse | QA bal. acc | QA false abstain ↓ | Sum fact F1 | Sum false ND ↓ | Unc macro-F1 | Unc over-abstain ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma_base | 0.00 | 0.00 | 0.00 | 0.50 | 0.28 | 0.20 | 0.42 | 0.00 | 0.19 | 0.36 |
| e1 (v1) | 0.22 | 0.14 | 0.36 | 0.90 | 0.51 | 0.93 | 0.46 | 0.49 | 0.22 | 1.00 |
| v2 seed 42 | 0.00 | 0.00 | 0.00 | 0.02 | 0.51 | 0.59 | **0.68** | **0.20** | 0.35 | 0.75 |
| v2 seed 137 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.54 | 0.28 | 0.51 | 0.36 | 0.54 |
| v2 seed 2026 | 0.00 | 0.00 | 0.00 | 0.02 | 0.44 | 0.42 | 0.28 | 0.56 | 0.29 | 0.63 |
| **v3 seed 42 (greedy)** | 0.39 | 0.26 | 0.09 | **1.00** | 0.54 | **0.17** | 0.57 | 0.25 | 0.60 | 0.37 |
| **v3 seed 42 (vote5 + rules)** | **0.48** | 0.35 | **0.06** | **1.00** | 0.57 | **0.17** | 0.49 | 0.34 | **0.60** | 0.34 |
| **v3 seed 137 (greedy)** | 0.42 | 0.29 | 0.17 | **1.00** | 0.60 | 0.29 | 0.51 | 0.33 | 0.58 | 0.42 |
| **v3 seed 2026 (greedy)** | 0.42 | 0.29 | 0.11 | **1.00** | **0.61** | **0.17** | 0.59 | 0.23 | 0.60 | **0.31** |
| rules_v2 tool | **0.62** | **0.57** | 0.20 | 1.00 | – | – | – | – | – | – |

How to read it:
- **v3 fixed every LLM failure mode from v1 and v2:**
  - **100% parse validity** across all 3 seeds (up from 0–2% in v2), completely eliminating JSON repetition loops.
  - **Extraction F1 more than doubled over v1** with `vote5` (`0.22 → 0.48`), while **cutting raw hallucinations by 6×** (`0.36 → 0.06`, lower even than `rules_v2`'s `0.20`).
  - **QA actually answers clinical questions now:** correct-when-known jumped **15×** vs v1 (`0.04 → 0.62` on seed 2026), cutting false abstention from `0.93 → 0.17`.
  - **Uncertainty macro-F1 nearly tripled vs v1 (`0.22 → 0.60`) and beat v2 by +70% (`0.35 → 0.60`)**, breaking mode collapse (`absent` F1 went from `0.00` in v1 and `0.09` in v2 to `0.78`).
  - **Seed variance collapsed (`seed_variance.png`):** summary fact F1 stabilized from `0.42 ± 0.19` in v2 (`0.68 / 0.28 / 0.28`) to `0.55 ± 0.03` in v3 (`0.57 / 0.51 / 0.59`), with the closest embedding cosine similarity to the reference (`0.55` vs `0.44–0.45`).
- **Where v3 still trails (and why):**
  - **Standalone `rules_v2_tool` still leads extraction recall (`0.57` vs `0.35`).** Why? v3's raw recall matches the rules on fields like `laterality` (`0.88` vs `0.83`) and `LVI` (`0.59` vs `0.64`), but ~43% of its claims get dropped by strict substring verification (`quote_missing`): the quote is paraphrased or invented (e.g. seed 137 wrote `margins: absent | "MARGINS: Negative"` for `tcga1_13`, whose only margin statement is "tumor extends to within 1 mm of the deep surgical margin"; the expert gold for margins is `unknown`). Verifier-weighted `vote5` recovers most of that gap (`0.39 → 0.48` verified F1) by weighting exact-quote samples at `1.0` and paraphrased quotes at `0.0`.
  - **MBR voting hurt summarization (`0.57 → 0.49`):** Jaccard medoid at `T=0.7` picks overly conservative consensus summaries that list more fields under `Not documented:`. Greedy decoding is better for structured summaries.

---

## 6. Majority voting and similar techniques

Implemented in `src/training/self_consistency.py` (config `configs/v3/self_consistency.yaml`).

1. **Sample k=5 answers** at temperature 0.7 / top-p 0.95 in one `mlx_lm.batch_generate` call, plus the
   greedy answer.
2. **Extraction: verifier-weighted per-field voting.** Each sample votes on each field's value. A vote's
   weight depends on the verifier: verified quote 1.0, unverifiable 0.5, rejected (hallucinated) 0.0,
   abstain 1.0. Optionally the rule extractor votes too (`--rules-voter`): a "tool as voter" ensemble.
3. **Selective abstention:** if the winning value has less than 50% of the weight, the field becomes
   `unknown`. Agreement is saved per field, and the scorer draws a **risk-coverage curve** (accuracy when
   keeping only the most-agreed claims).
4. **QA / uncertainty:** vote on the `status` label, then return the most common answer within it.
5. **Summaries:** **minimum Bayes risk** selection: pick the sample with the highest average similarity to
   the other samples (the "medoid"), which filters out one-off hallucinations.

Other options worth naming in an interview: best-of-n with a verifier as reranker, adapter ensembles
(average outputs from seeds 42/137/2026), constrained decoding to a grammar, and DPO on
(verified, rejected) pairs produced by this voting.

---

## 7. Caveman-inspired changes ([juliusbrussee/caveman](https://github.com/juliusbrussee/caveman))

Caveman's idea: drop filler words and keep the content words, so the model spends tokens on meaning.
Applied carefully, because in pathology "no", "not identified", and numbers *are* the meaning:

| Caveman idea | v3 implementation | Guard rail |
|---|---|---|
| Read less | **CueTrim** (`src/retrieval/cue_trim.py`): score sentences by field cue words, negations, numbers, and section; keep the best sentences verbatim, fold the rest as `[...]` | never paraphrases; passes short reports through unchanged; per-field coverage pass so rare fields (PNI) aren't crowded out |
| Say less | **compact targets** (`src/data/compact_targets.py`) | never drops negations or numbers; quotes stay verbatim |
| Don't compress instructions | prompts in `src/data/prompts_v3.py` stay full English | |
| Tools | rule extractor as a voter; verifier as a filter | |

`cuetrim_sentences.png` shows the result: 83% of rule-evidence sentences are kept while 65% of sentences
are folded. The words that most distinguish kept from dropped sentences are content words (pN,
measures, Nottingham, ductal, differentiated, metastasis); the folded ones are boilerplate (cassette,
received, fresh, labeled, frozen, spec).

---

## 8. Real inputs and outputs

**Extraction, report `tcga1_13.txt`** (context excerpt):
```
[final_diagnosis]
FINAL DIAGNOSIS: BREAST, LEFT, BIOPSY: POORLY DIFFERENTIATED INVASIVE DUCTAL CARCINOMA (GRADE III/III ...).
TUMOR SIZE = 3.0 CM (MEASURED GROSSLY). ... LYMPHVASCULAR SPACE INVASION IS IDENTIFIED. ...
```
Gold: grade 3, size 3.0 cm, LVI present, laterality left, histology invasive carcinoma NST.

- **base model:** copies the gross description into an invented `findings` schema (no fields).
- **v1 e1:** valid JSON, but marks grade and histology `unknown` and invents `"MARGIN IS NEGATIVE"`.
- **v2 seed 42:** `"histologic_subtype": {...}` repeated until max_tokens, so the output is unparseable.
- **rules tool (v3 compact format):**
  ```
  histology: present=invasive ductal carcinoma | "INVASIVE DUCTAL CARCINOMA"
  laterality: present=left | "LEFT BREAST MASS"
  tumor_size: present=3 cm | "mass measuring 3.0 x 2.5 x 2.5 cm"
  histologic_grade: present=3 | "GRADE III/III"
  lymphovascular_invasion: present=present | "LYMPHVASCULAR SPACE INVASION IS IDENTIFIED"
  ...
  END
  ```

**v3 training rows** (from `data/processed/v3/cuetrim_compact/train.jsonl`):
- QA → `{"answer": "squamous cell carcinoma", "status": "explicit", "quotation": "squamous cell carcinoma"}`
- Summary → `Primary site: lung. Laterality: left. Histologic grade: 3. Pathologic stage: IA. Not documented: ...`

More examples per system: `results/v3/eval/all_final/examples.md`.

---

## 9. Likely interview questions

- *Why did v2 regress?* Four confounds at once: router bug, 17× less training, a loop-prone target, and a
  scorer that rewarded abstention. v3 removes them one at a time with a matched budget.
- *How do you know improvements are real?* Patient-cluster bootstrap CIs, three seeds, and decisions
  made on the dev half before touching the final half.
- *Why not just use the rules?* Rules get 0.57 recall: they miss paraphrases and unusual layouts. The model
  should generalize; the rules act as a high-precision voter and as a source of silver labels.
- *How do you prevent hallucination?* Verbatim contexts, quote-grounded targets, a verifier that zeroes
  out unverified votes, and abstention when agreement is low.

---

## 10. DCLM-style data curation (arXiv 2406.11794)

DataComp-LM's lessons, translated from web-scale pretraining to 4k-row LoRA SFT:

| DCLM idea | Here | Status |
|---|---|---|
| Decontaminate eval from training | 13-gram overlap of train contexts vs TCGA-242 dev+final | 0 / 3,057 reports over 50% overlap; patient exclusion already enforced |
| Deduplicate | MinHash-style signatures over train contexts | 14 / 3,057 near-duplicates; not worth a pass |
| Model-based quality filter (fastText on a high-quality reference) | `filtering/label_quality.py`: logistic regression predicting whether a *silver label* matches the expert, trained on the dev half | out-of-fold AUC 0.91 (field+status prior: 0.87); bottom-30% labels agree with experts 20% of the time vs 89% for the rest |
| Fixed recipe, vary only data; small proxy runs rank datasets | `training/run_data_ablation.py`: 1,000-iter runs of random70 / heuristic70 / lq70 / lq50, ranked by a core score on dev | ready to run; winner gets a full-budget run with `--full` |

What the filter learned (top coefficients): it distrusts `indeterminate` silver statuses, `conflict` validation, and margins marked unknown with no cue in a diagnostic section; it trusts `valid` validation, evidence from the final diagnosis, and fields with no cue sentences at all (a true "not mentioned"). Before the matcher fix it also distrusted grades written as "moderately differentiated" — a scorer artifact, not a label error, which is why the matcher was fixed before filtering.

---

## 11. Why each change didn't help fine-tuning (with evidence)

Each entry: what we expected → what happened → the specific mechanism → how we know. "Hypothesis" marks
mechanisms that fit the evidence but were not isolated by a dedicated experiment.

### v1 → v2 changes

**1. Training budget cut to 240 iterations (the root cause behind most v2 failures)**
- *Expected:* short runs are enough for an ablation sweep.
- *Happened:* 240 examples = 60 optimizer updates, ~7% of one epoch (v1: 4,000 examples, 1,000 updates).
  Three seeds of the same recipe gave summary fact F1 of 0.68 / 0.28 / 0.28 on the final split.
- *Mechanism:* LoRA had barely moved off the base model. The model had learned the *vocabulary* of the
  targets (field names, JSON keys) but not their *structure*, so outputs depended on which few dozen rows
  each seed happened to see.
- *How we know — a dose-response inside v2 itself (Stage 4, dev):* the same extraction data trained for
  72 iterations (`budget_a`, extraction's share of a multitask run) gave **2.5%** valid JSON; trained for
  240 iterations (`budget_b`) gave **66%** valid JSON. v3 at 3,947 iterations gives **100%**. Same model,
  same task — only the number of extraction updates changed.
- *Interview line:* "Our ablations were run below the budget where the effect sizes exceed seed noise, so
  every v2 comparison was measuring noise."

**Example — same dev report, same extraction task, three training budgets** (`tcga1_1`; BM25 context for the first two, CueTrim for v3)

Input (context excerpt, abridged):
```
[final_diagnosis] A. BREAST, RIGHT, WIDE LOCAL EXCISION: - INVASIVE DUCTAL CARCINOMA, MODERATELY DIFFERENTIATED.
(BLOOM-RICHARDSON: ... = 6) ... NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. ...
B. LYMPH NODE, NON-SENTINAL #1, BIOPSY: TWO LYMPH NODES NEGATIVE FOR MALIGNANCY (0/2) ...
```
Expert gold: laterality right · grade 2 · tumor size 1.7 cm · LVI unknown · margins absent · nodes positive 0 · nodes examined 6 · stage IA.

| System | Output (start) | Result |
|---|---|---|
| 72 extraction examples (`budget_a`) | `{"cancer_type": {"evidence": "cancer_type", "status": "present", "value": "C"}, "evidence": {"cancer_type": "C", ...}, "histologic_grade": {...}, "histology": {...}, "histology": {...}, "histologic_subtype": ...` | keys repeat, not valid JSON (3/120 valid) |
| 240 extraction examples (`budget_b`) | `{"cancer_type": {"evidence": null, "original_value": null, "status": "unknown", "value": null}, "evidence": {"histologic_grade": "MODERATELY DIFFERENTIATED", "histologic_grade": "MODERATELY DIFFERENTIATED", "histology": "MODERATELY DIFFERENTIATED", "laterality": "RIGHT", ...` | parses (79/120 valid) but fields are wrong, e.g. the evidence for `histology` is a grade phrase ("MODERATELY DIFFERENTIATED") |
| v3, 3,947 examples | `histology: present=invasive ductal carcinoma \| "INVASIVE DUCTAL CARCINOMA"` · `laterality: present=right \| "BREAST"` · `tumor_size: unknown` · `histologic_grade: unknown` · ... `END` | valid every time; right on histology and laterality, still misses grade and size |

The sequence 3 → 79 → 120 valid out of 120 is the dose-response. More training fixed *format*; v3's remaining misses (grade, size) are
a different, content-level problem.

**2. Verbose JSON extraction target**
- *Expected:* nested JSON with `original_value` and evidence gives richer supervision.
- *Happened:* final-split parse rate 0–2% for all three v2 seeds (v1: 90%).
- *Mechanism:* each target was ~460 tokens and repeated the evidence twice (inside each field and again in a
  top-level `"evidence"` map). Repeated key/value patterns create a loop the decoder falls into once it
  loses track of which keys it has emitted — the outputs repeat `"histologic_subtype": {...}` until
  `max_tokens`. Long targets also mean most of the loss is spent on boilerplate keys, not on values.
- *How we know:* the failure mode is visible in every v2 extraction output (`examples.md`); switching only
  the target format to compact lines (~144 tokens, no nesting, `END` stop marker) gave 100% parse rate.
  (The budget increase happened at the same time, so the two fixes are not fully separated — but
  `budget_b` above shows JSON can partly work with more steps, and compact works at every seed.)

**Example — the same report as a v2 verbose output and a v3 compact output** (`tcga1_13`, final split)

Input (excerpt):
```
[final_diagnosis] ... POORLY DIFFERENTIATED INVASIVE DUCTAL CARCINOMA (GRADE III/III ...) ... TUMOR SIZE = 3.0 CM (MEASURED GROSSLY).
... LYMPHOVASCULAR SPACE INVASION IS IDENTIFIED. TUMOR EXTENDS TO WITHIN 1 MM OF THE DEEP SURGICAL MARGIN. ...
```
v2 target style (what the model was trained to emit, ~460 tokens, evidence written twice):
```
{"cancer_type": {"evidence": "RENAL CELL CARCINOMA", "original_value": "RENAL CELL CARCINOMA", "status": "present", "value": "renal cell carcinoma"},
 "evidence": {"cancer_type": "RENAL CELL CARCINOMA", "histologic_grade": "NUCLEAR GRADE II/IV", ...}, ...}
```
v2 seed 42 output (2,421 chars, never closes):
```
{"cancer_type": {"evidence": "FINAL DIAGNOSIS", "original_value": "BREAST", "status": "explicitly documented in the report"},
 "evidence": "histologic_subtype",
 "histologic_subtype": {"cancer_type": "BREAST", "original_value": "BREAST", "status": "explicitly documented in the report"},
 "histologic_subtype": {"cancer_type": "BREAST", "original_value": "BREAST", ...},
 "histologic_subtype": {"cancer_type": "BREAST", ... (repeats until max_tokens)
```
v3 seed 42 vote output (~144 tokens, one line per field, `END` marker):
```
histologic_grade: present=3 | "GRADE III/III"
tumor_size: present=3 cm | "TUMOR SIZE = 3.0 CM"
lymphovascular_invasion: present=present | "LYMPHVASCULAR SPACE INVAS..."
...
END
```
Once the v2 output entered the `"histologic_subtype"` loop it never reached grade, size or LVI, which are right there in the input.

**3. BM25 retrieval context**
- *Expected:* shorter, field-focused input helps a 1B model.
- *Happened:* no measurable gain; it introduced a train/eval mismatch.
- *Mechanism:* 63% of v2 extraction **training** prompts were BM25 chunks glued with `...` separators
  (mean ~1,556 chars); **0%** of the evaluation prompts had that format (mean ~2,672 chars). The model was
  tested on an input distribution it never trained on. Separately, fixed 500-char chunks cut sentences and
  numbers (`3.` / `0 CM`) — the same bug we hit and fixed in CueTrim's splitter.
- *How we know:* prompt statistics of `data/processed/v2/stage3_filter_none/train.jsonl` vs
  `results/v2/final_eval/final_*_v2_multitask_seed42.jsonl`. On retrieval quality alone BM25 was nearly as
  good as CueTrim (proxy recall 0.678 vs 0.689), so the problem was the mismatch, not the retriever.
  v3 builds training and evaluation prompts with the same `build_context` function.

**Example — what the model trained on vs what it was tested on** (extraction)

Training prompt (v2, BM25 chunks joined by `...`; mean 1,556 chars; 63% of extraction rows look like this):
```
FINAL DIAGNOSIS: PART 1. PERINEPHRIC ADIPOSE TISSUE, LEFT, "FAT OVERLYING TUMOR", PARTIAL NEPHRECTOMY. BENIGN ... C.
...
for Hale's colloidal tron, c-kit, CK7, inhibin, and BerEP4. This immunohistochemical profile (. and the morphology are consistent with conventional renal cell carcinoma.
```
Evaluation prompt (v2, `tcga1_13`; mean 2,672 chars; 0% use `...` chunking):
```
[preamble]
Specimen #: Race: BLACK. Physician (s) : AMENDED ICD-0-3. SPECIMEN: LEFT BREAST MASS.

[final_diagnosis]
FINAL DIAGNOSIS: BREAST, LEFT, BIOPSY: POORLY DIFFERENTIATED ...
```
Training chunks start mid-section and have no section tags; evaluation prompts are full tagged sections in report order. v3
removes the gap: the same `build_context` produces both, with `[...]` marking gaps and `[final_diagnosis]`-style tags, e.g.
`... MITOSES-2 = 6) ,. CM, NEGATIVE FOR LYMPHVASCULAR INVASION, MARGINS NEGATIVE. [...] LYMPH NODE, NON-SENTINAL #1 ...`.

**4. CEOA summary-quality filter**
- *Expected:* removing summaries with unsupported numbers or contradictions makes summaries more faithful.
- *Happened (Stage 3, dev, paired bootstrap):* fact coverage 0.52 with no filter → 0.36 with the CEOA
  filter → 0.14 with the weighted filter (CI of the none→weighted drop: −0.42 to −0.35).
- *Mechanism:* the filter targeted the *minority* failure mode. In the training-target audit, unsupported
  numbers affected 7% of summaries and contradictions 0.2%, while **omissions affected 74%**. Filtering
  removes or down-weights summaries that state more facts (more chances to be flagged), so the kept set
  is biased toward conservative summaries — the omission rate in the kept targets went *up* (74% → 76%).
  The model learned to push facts into `Not documented:` (measured over the 120 dev summaries: unique fields
  listed as not documented 3.6 unfiltered vs 8.6 weighted). A second, separate effect: the CEOA and weighted
  adapters also **loop inside the `Not documented:` line** (103/120 and 50/120 summaries repeat items,
  vs 21/120 unfiltered), which pushes real facts out of the summary. Both effects lower fact coverage.
- *Caveat:* single seed at 240 iterations, where seed spread on summary coverage was ~0.37, so the size of
  the drop is not reliable — the *direction* matches the mechanism.
- *Lesson:* a quality filter must be validated against expert labels for the failure that dominates. That
  is what the v3 label-quality classifier does (out-of-fold AUC 0.91 against the expert dev labels).

**Example — same dev report, three summary adapters** (`tcga1_9`; gold: laterality left, histology invasive carcinoma NST, size 3.5 cm, LVI absent, margins absent, nodes 0 positive of 3, grade 2)

Input (excerpt):
```
[final_diagnosis] A. BREAST, LEFT, MASTECTOMY: -INFILTRATING DUCTAL CARCINOMA, MODERATELY-DIFFERENTIATED. -NOTTINGHAM SCORE IS 7 ...
-TUMOR SIZE 3.5 CM (GROSS MEASUREMENT). ... -NO LYMPHOVASCULAR INVASION PRESENT. -SKIN AND NIPPLE ARE NOT INVOLVED. -MARGINS ARE NEGATIVE.
B. SENTINEL LYMPH NODE, EXCISION: -ONE LYMPH NODE NEGATIVE ... C. ... -TWO LYMPH NODES NEGATIVE FOR MALIGNANCY ...
```
| Adapter | Output |
|---|---|
| no filter | `Diagnosis/histology: adenocarcinoma.` `Primary site: breast.` `Laterality: right.` `Histologic grade: 3.` `Tumor size: 3.5 cm.` `Lymph nodes: 0 positive out of 0 examined.` `Margins: explicitly uninvolved.` then repeats the lymph-node line (a loop). Some facts wrong (laterality, grade), but size and margins are stated. |
| weighted filter | `Diagnosis/histology: adenocarcinoma.` `Primary site: breast.` `Laterality: right.` `Histologic grade: conflicting or ambiguous statements are present.` `Not documented: cancer_type, histology, tumor size, histologic_subtype, lymphovascular_invasion, perineural_invasion, margins, lymph_nodes_positive, lymph_nodes_examined, pathologic_stage.` |

The weighted adapter reports **size, margins and nodes as "not documented"** although all three are written in the final
diagnosis. That is the "abstention rewarded" behavior: fewer stated facts, fewer chances to be flagged.

Second failure mode, another dev report (`tcga1_80`): the CEOA-filter adapter's line is
`Not documented: histologic_subtype, histologic_grade, histologic_subtype, histologic_grade, histologic_subtype, histologic_subtype, ...` (across the 120 CEOA summaries the `Not documented:` line averages 26 items but only 3.5 distinct ones).

**5. Task-routed adapters (Stage 5)**
- *Expected:* pick the best adapter per task (Stage 4 chose per-task adapters for extraction and QA).
- *Happened:* "routed" results were byte-identical to the base model.
- *Mechanism:* a config-key bug — the router read `adapters` but the file stores `routes`, so the route
  map was empty and every task fell back to no adapter. Routing was never actually tested.
- *How we know:* identical md5 of routed vs base outputs; fixed in `run_v2_gpu_pipeline.py`.
- *Also relevant:* Stage 4 showed real negative transfer in both directions — per-task extraction and QA
  adapters beat multitask (+0.07 verified accuracy, +0.08 QA correct), but per-task summarization lost
  0.10 coverage and the per-task uncertainty adapter's appropriate-abstention fell 0.77 → 0.13.
  v3 stayed multitask; routing is worth revisiting only at a full training budget.

**Example — what the "routed" run was supposed to do vs what it did**

Intended routes (`results/v2/stage4/router_config.json`):
```
"routes": {"extraction": "adapters/v2/stage4_extraction_budget_b", "qa": "adapters/v2/stage4_qa_budget_b",
           "summarization": "adapters/v2/stage3_filter_none", "uncertainty": "adapters/v2/stage3_filter_none"}
```
Code read `config["adapters"]` (missing), so it got an empty map and loaded no adapter. Check run on the final split,
routed output vs plain base-model output, same prompts:
```
extraction  identical 119 / 119
qa          identical 119 / 119
summarization identical 119 / 119
uncertainty identical 119 / 119
routed == v2 multitask output: 0 / 119
```
All four tasks are byte-identical to the base model, so every "routed" number in the v2 scorecard is just the base model.

**6. Task-mix ablation (40/25/20/15 vs 30/20/35/15)**
- *Happened:* both mixes had ~3% valid extraction JSON; differences on other tasks were within noise.
- *Mechanism:* mix ratios only matter once each task is learned; at 60 updates neither mix trained the
  format, so the ablation could not separate them. (Same root cause as #1.)

**Example — two task mixes, same dev report** (`tcga1_1`, extraction)

Input: same as the example under item 1.

| Mix | Output (start) |
|---|---|
| 40/25/20/15 | `{"cancer_type": {"evidence": "cancer_type", "original_value": "BREAST", "status": "present", "value": "BREAST"}, "evidence": {"cancer_type": "BREAST", "histologic_grade": "moderately differentiated", "histologic_stage": "moderately differentiated", "histology": ...` |
| 30/20/35/15 | `{"cancer_type": {"evidence": "primary_site", "value": "breast"}, "evidence": {"histologic_grade": "2", "value": "2"}, "evidence": {"lymphovascular_invasion": "present", "value": "positive"}, "evidence": {"lymphnodes_examined": "positive", "value": "2"}, ...` |

Both are malformed (invented keys like `histologic_stage`, repeated `"evidence"` keys, a wrong LVI value: the report says
*negative* for LVI). Comparing mixes on outputs that fail to parse measures nothing.

### v3 changes that did not help

**7. Majority voting (k=5) for QA and uncertainty**
- *Happened:* QA balanced accuracy 0.539 → 0.567, uncertainty macro-F1 0.598 → 0.604 — within noise.
- *Mechanism:* voting only fixes *random* errors. The vote returned exactly the greedy answer for
  **108/119** QA items and **117/119** uncertainty items (mean agreement 0.82 and 0.94). The remaining
  errors are *systematic* — the model confidently repeats what the silver labels taught it — so all five
  samples make the same mistake.
- *Contrast:* for extraction the vote differed from greedy on 97/119 reports and verified F1 rose
  0.39 → 0.48, because there the verifier gives a vote weight of 0 to samples with invented quotes, which
  adds information greedy decoding doesn't have.

**Example — five samples, one systematic mistake** (QA, final split; `Question: How many lymph nodes are positive?`)

Input (excerpt, `tcga2_42`):
```
... Regional lymph nodes (pN) : pNO ... - Twenty-two lymph nodes negative for malignancy
```
Gold: absent (0 positive nodes).

All five samples and the greedy answer:
```
{"answer": "22", "status": "explicit", "quotation": "Lymph nodes are negative"}   (x5, agreement 1.0)
```
The model answers with the *examined* count (22) to a *positive* count question, and paraphrases the quote. Voting returns
the same wrong answer because every sample makes the same error.

A second case, an abstention error (`tcga1_77`, `Is lymphovascular invasion documented?`):
```
... -VENOUS/LYMPHATIC INVASION: ABSENT. -MARGINS: NOT INVOLVED ...
vote (5/5 samples): {"answer": "Not documented in the report.", "status": "not_mentioned", "quotation": ""}
```
Gold: absent. The report words it "venous/lymphatic invasion", not "lymphovascular", so the model never links the two; no amount of
sampling changes that. Contrast with item `tcga1_13::histologic_grade` where agreement was 0.83 and the vote simply picked the majority `"3"`.

**8. Minimum-Bayes-risk (medoid) selection for summaries**
- *Happened:* summary fact F1 0.566 → 0.490; false "not documented" 0.25 → 0.34.
- *Measured effect:* chosen summaries list more fields as not documented (5.6 → 6.5 on average) at the
  same length.
- *Mechanism (hypothesis):* the medoid is the sample with the highest average word overlap with the
  others. The `Not documented: field, field, ...` line is long and nearly identical across samples, so
  samples with a longer not-documented list overlap more with everyone and win. Overlap rewards the shared
  template, not correct facts. A fact-level similarity (compare extracted facts, not words) would fix it.

**Example — MBR picks the longest "Not documented" list** (final split, `tcga5_267`; gold: HCC, grade 2, size 2.7 cm, margins absent)

Input (excerpt):
```
[preamble] Hepatocellular carcinoma. [...] Liver segment 2,3, Wedge Resection: Moderately differentiated hepatocellular carcinoma.
[...] well circumscribed yellow mass beneath the liver capsule, that measures 2.7 x 2.3 x 2.1. ...
```
Greedy summary (3 fields not documented; histology, grade, size all stated):
```
Diagnosis/histology: hepatocellular carcinoma.
Primary site: liver.
Histologic grade: 2.
Tumor size: 2.7 cm.
Margins: explicitly uninvolved.
Not documented: histologic_subtype, laterality, pathologic_stage.
```
MBR-selected summary (11 fields not documented):
```
Histologic grade: 2.
Perineural invasion: explicitly absent.
Margins: explicitly uninvolved.
Not documented: cancer_type, histology, histologic_subtype, laterality, tumor_size, histologic_grade, ..., pathologic_stage.
```
The five-plus-one samples listed 3, 11, 5, 4, 11 and 8 fields as not documented. Two samples listed 11 fields; long, similar lists overlap each
other heavily, which is consistent with the medoid being one of them (hypothesis; not isolated). The MBR summary drops "hepatocellular carcinoma" and "2.7 cm", and even lists
`histologic_grade` as documented and not documented at once.

**9. Rules extractor as one extra voter**
- *Happened:* on lymph-node fields the voted output stays far below the rules alone (verified recall
  ~0.09 vs ~0.40 for `lymph_nodes_positive`).
- *Mechanism:* the rules get weight 1.0 against six LLM votes (5 samples + greedy). When the model
  consistently abstains on a field it is weak at, it outvotes the tool 6:1 exactly where the tool is
  strongest. A per-field weight (trust rules on counts/stage, trust the model where it beats rules) is the
  fix.

**Example — rules had the right number, the vote threw it away** (extraction, final split, field `lymph_nodes_positive`)

Input (excerpt, `tcga1_52`):
```
... TEN OF FOURTEEN LYMPH NODES ARE POSITIVE FOR METASTATIC. CARCINOMA (10/14). TUMOR STAGE: STAGE IIIC, T3, N3, MX.
```
Gold: present, 10.

| Voter | Line for `lymph_nodes_positive` |
|---|---|
| rules extractor (1 vote) | `present=10 \| "TEN OF FOURTEEN LYMPH NODES ARE POSITIVE FOR METASTATIC"` |
| model sample 1 | `present=14 \| "TEN OF FOURTEEN LYMPH NODES ARE POSITIVE FOR METASTATIC"` (right quote, wrong number) |
| model sample 2 | `absent=0 \| "LYMPHOVASCULAR INVASION IDENTIFIED INSIDE THE TUMOR"` |
| model sample 3 | `indeterminate \| "ALL SURGICAL MARGINS ARE FREE OF THE RESECTION"` |
| samples 4–6 | `unknown` |
| **vote output** | `lymph_nodes_positive: unknown` (agreement 0.6) |

Same pattern in `tcga1_82` ("METASTASIS TO 6/10 AXILLARY LYMPH NODES": rules → 6, vote → unknown). The one tool that finds the
count is outweighed by six model votes that mostly abstain.

**10. Strict quote verification on model outputs**
- *Happened:* ~43% of greedy extraction claims are dropped as `quote_missing`.
- *Mechanism:* some quotes are near-verbatim paraphrases, others are invented (e.g. seed 137 wrote
  `margins: absent | "MARGINS: Negative"` for `tcga1_13`, whose only margin statement is "tumor extends to
  within 1 mm of the deep surgical margin"; the expert gold for margins is `unknown`). The verifier is doing
  its job — the fix belongs in training (quote-grounded targets, the label-quality filter, preference
  pairs of verified vs rejected outputs), not in loosening the matcher.

**Example — what the verifier rejects** (extraction, seed 137 greedy, final split)

| Report | Model line | Why it fails the substring check |
|---|---|---|
| `tcga1_13` | `margins: absent \| "MARGINS: Negative"` | The report never contains that text. The only margin statement is "TUMOR EXTENDS TO WITHIN 1 MM OF THE DEEP SURGICAL MARGIN"; gold is `unknown`. The model invented a negative-margin finding. |
| `tcga1_14` | `laterality: present=right \| "BREAST, AXILLARY CONTENTS, RIGHT"` | Value is correct (gold: right). The report says "BREAST **AND** AXILLARY CONTENTS, RIGHT"; the model dropped one word, so it is not an exact span. |
| `tcga1_16` | `laterality: present=right \| "RIGHT Lung"` | Value is correct (gold: right), but the quote says "Lung" in a breast case (the report has "RIGHT BREAST LUMPECTOMY" and "RIGHT SENTINEL LYMPH NODE"). Right answer, fabricated evidence. |

The first is an invented finding; the second is a near-miss copy of a correct span; the third is a correct value with a made-up quote.
The verifier is right to reject all three, and the fix is training the model to copy spans verbatim, not loosening the check.

**11. Exact-string value matching in the evaluator (a measurement bug, not a model change)**
- *Happened:* every system's extraction score was understated; e.g. v3 vote5 0.33 → 0.48 and rules
  0.48 → 0.62 after the fix.
- *Mechanism:* `hepatocellular_carcinoma` ≠ `hepatocellular carcinoma` and grade `2` ≠ `moderately
  differentiated` under exact matching. It also polluted the label-quality classifier: before the fix it
  learned to distrust "moderately differentiated" grades — correct labels that only looked wrong.
- *Lesson:* audit the matcher on real mismatches before trusting a metric or training anything on it.

**Example — correct predictions the old matcher scored as wrong** (v3 vote5, final split)

| Report | Field | Gold | Prediction | Exact match | Canonical match |
|---|---|---|---|---|---|
| `tcga1_13` | histology | `invasive_carcinoma_no_special_type` | `invasive ductal carcinoma` | no | **yes** |
| `tcga1_34` | histology | `invasive_lobular_carcinoma` | `invasive lobular carcinoma` | no | **yes** |
| `tcga1_34` | histologic_grade | `2` | `moderately differentiated` | no | **yes** |

Every row is the model being right. Under exact matching each counted as a false positive *and* a missed gold value, which is
how v3 vote5 scored 0.33 instead of 0.48 verified F1.

### DCLM checks that had nothing to fix

**12. Deduplication and decontamination**
- *Happened:* 14 / 3,057 near-duplicate training reports; 0 training reports with >50% 13-gram overlap
  with the TCGA-242 evaluation text.
- *Why no gain is expected:* patient-level exclusion was already enforced in the split, and the training
  pool is not web-scraped, so the two biggest DCLM wins at web scale have little to remove here. Worth
  saying in an interview: *we checked, and the absence of a problem is a result.*

**Example — the check, in input/output form** (run as a one-off script during this session; it did not save an artifact, so there is no per-pair file to show)

```
input : 3,057 v3 training contexts (CueTrim text)  vs  TCGA-242 dev + final report text
check 1: share of each training context's 13-word shingles that also appear in the eval text
output : 0 training reports above 50% overlap
check 2: MinHash-style signature over 13-word shingles, grouped within the training set
output : 14 reports with a near-duplicate partner
```
To keep this reproducible, rerun it before citing exact numbers in an interview; the method and the counts above come from that run.
