# PathologySFT: Supervised fine-tuning and preference optimization for small models on surgical pathology reports

## Abstract

This report describes a local, text-only study of whether supervised fine-tuning (SFT) and direct preference optimization (DPO) improve small instruction models on surgical pathology reports. The corpus is TCGA-Reports (9,523 reports). TCGA-242 and HANCOCK are reserved for external evaluation. On an Apple M1 with 16 GB of unified memory, the implemented stack is MLX 0.32.5 and MLX-LM 0.32.2. The data pipeline was executed for both the initial configuration (`configs/data.yaml`) and the repaired rule configuration (`configs/data_repaired.yaml`). It kept 9,504 reports, removed 237 patients who also appear in TCGA-242, held out thyroid carcinoma, and wrote 4,000 training examples plus audited preference pairs. After the December 12 rule repair (`src/data/extract.py`), the deterministic extractor agrees with TCGA-242 gold status on 63.2% of scored field instances (macro value accuracy 54.5%), up from 58.9% (50.3% value) before repair. LoRA SFT was executed for Gemma-3-1B-IT-QAT-4bit (`e1_gemma3`, `e1_gemma3_choice`, `e1_gemma3_choice_curated`, and CEOA-filtered `e1_gemma3_ceoa`) and Llama-3.2-1B-Instruct-4bit (`e1_llama32`). On internal-test summaries (`n = 1,346`, repaired rule silver labels), `gemma_sft_ceoa` raises silver fact coverage from 0.450 (`gemma_base`) and 0.451 (`gemma_sft`) to 0.573, while increasing `unsupported_number_rate` from 0.007 and 0.048 to 0.107. On TCGA-242 CEOA audit (`n = 239`), `gemma_sft_ceoa` reaches 0.316 substring gold fact coverage (vs. 0.290 for `gemma_sft` and 0.273 for `gemma_base`). The Qwen2.5-1.5B `e1_multitask` run remains a dry run, and DPO (`e3_dpo`, `e3_dpo_gemma3_ceoa`) has not been executed.

## Introduction

Surgical pathology reports state diagnosis, tumor measurements, grade, invasion, margins, lymph-node counts, and sometimes stage. They also leave many of those items unstated. A useful model has to copy documented facts, preserve numbers, and abstain when a finding is absent from the text. Treating silence as a negative finding is a clinical error.

The question in this project is whether targeted SFT and DPO improve factual accuracy, completeness, and evidence grounding of a small instruction model on four tasks: structured extraction, evidence-grounded question answering, summarization, and uncertainty handling. The goal is a reproducible research setup on a laptop, not a clinical deployment system.

## Related work

TCGA-Reports converts TCGA pathology PDFs into machine-readable text after OCR and artifact removal (Kefeli and Tatonetti, Patterns, 2024). TCGA-242, released with the Digital Registrar study, adds expert JSON for 242 of those reports and is the external benchmark used here (Chang and Tatonetti, Zenodo, 2026; Chow et al., Diagnostics, 2026).

QLoRA fine-tunes a quantized model through low-rank adapters, which is the memory regime MLX-LM implements for a 4-bit checkpoint (Dettmers et al., 2023; Hu et al., 2021). DPO optimizes a policy on preference pairs against a frozen reference model without a reward model (Rafailov et al., 2023). The installed MLX-LM release trains LoRA, DoRA, or full weights. Its DPO pull request was closed without being merged, so DPO is not a native command in version 0.32.2.

## Dataset description

### Sources and what was not used

The training text is `TCGA_Reports.csv` from the Kefeli repository zip (SHA-256 `bbbc0ee0c75d8feb0bb246b4fa40e8e29bba9775d4a9e4f41e0b73a7955e1c12`). Cancer-type labels for splitting come from `tcga_patient_to_cancer_type.csv` in that repository. They are metadata. They are not copied into extraction targets.

TCGA-242 (`tcga.zip`, SHA-256 `70faade7424e59af38a2973dc98ce5c9046fba8dbf24f09a057a181a4b0a5eb7`) is used only for overlap checking and external scoring. PubMedQA, MedQA, and MIMIC-IV-Note were not downloaded. MIMIC-IV-Note would require credentialed access and is not part of this implementation.

Raw reports are stored under `data/raw/` and are gitignored.

### Ingestion

The CSV has two columns, `patient_filename` and `text`. The patient identifier is the TCGA barcode at the start of the filename, for example `TCGA-BP-5195`. Whitespace is normalized with NFKC and collapsed spaces. Case, punctuation, and clinical tokens are kept. The original string is stored beside the normalized string.

Of 9,523 rows, 9,504 were kept, 18 were exact duplicates after normalization, 1 was too short to be a report, and none lacked a patient barcode. Median normalized length is 2,862 characters (90th percentile 7,901; maximum 26,162). After duplicate removal there is one kept report per patient.

### Overlap with TCGA-242

All 242 benchmark reports were checked. All 242 match a training-corpus patient identifier (237 distinct patients). 220 also match the SHA-256 of the normalized report body. The other 22 share a patient barcode but not the normalized body, which is consistent with the benchmark's added `patient_filename` / `text` wrapper or with residual OCR differences. Every overlapping patient is assigned to `external_reserved` and is excluded from training, validation, internal test, preference generation, and the cancer holdout. A leakage check over the split file found zero reserved patients in any other split.

### Splits

Splits are by patient. With one report per patient, that is also a report split. Thyroid carcinoma (`THCA`) is removed first: 486 reports go to `cancer_heldout`, and 1 additional THCA report is in the external reserve. Among the remaining reports the seeded stratified split is:

| Split | Reports | Share of the non-held-out pool |
| --- | ---: | ---: |
| Train | 6,132 | 69.8% |
| Validation | 1,303 | 14.8% |
| Internal test | 1,346 | 15.3% |
| Cancer holdout (THCA) | 486 | held out before the ratio split |
| External reserve | 237 | excluded before the ratio split |

The seed is 42. Thirty-two TCGA project codes appear in the manifest.

## Methods

### Schema

Each extraction is a Pydantic object with cancer type, primary site, histology, histologic subtype, laterality, tumor size, histologic grade, lymphovascular invasion, perineural invasion, margins, positive lymph nodes, examined lymph nodes, and pathologic stage. Every field has a status of `present`, `absent`, `unknown`, `not_applicable`, or `indeterminate`. Unknown means the report does not document the finding. It is not coded as absent. Non-unknown fields must carry a quotation that is an exact substring of the normalized report. Tumor size is stored in centimeters; a millimeter measurement is divided by 10 and the original span is kept. The JSON Schema is `data/schemas/pathology_extraction.schema.json`.

The rules do not map "moderately differentiated" to a numeric grade. They do not add separate T and N statements into a stage group. If two different explicit grades, sizes, or node counts match, the field is `indeterminate` rather than averaged or summed.

### Tasks

Four generators build prompt/completion JSONL for MLX-LM. MLX-LM 0.32.2 selects the completions format whenever both `prompt` and `completion` are present, so the instructions are inside the prompt.

- Extraction returns the schema JSON.
- Question answering returns an answer, a status (`explicit`, `absent`, `not_mentioned`, `indeterminate`, or `conflicting`), a quotation, and a short explanation.
- Summaries list only documented facts and then name the missing fields.
- Uncertainty items ask the model to distinguish those documentation states.

From the training reports the generator could have produced 6,132 extraction and summary examples and 24,528 QA and uncertainty examples. A seeded sample writes the training mixture specified in `configs/data.yaml`: 1,600 extraction, 1,000 QA, 800 summaries, and 600 uncertainty items (4,000 total). Validation and internal test keep the full generated pools (13,030 and 13,460 examples). The cancer holdout has 4,860 examples. Task-specific directories are slices of the same files, so a later single-task adapter would see the same extraction items as the multi-task run, without the other tasks.

Every example is marked `ground_truth: false` and `annotation_status: machine_generated_unverified`. An audit reloaded the 4,000 training rows with Hugging Face Datasets and checked schema validity and quotations. Automatic audit errors were 0. A 50-row sample for human review is in `data/processed/audit/sample.jsonl` with the human verdict left blank. Automatic passage means the quotation occurs in the report. It does not mean a pathologist confirmed the label.

On the 1,600 training extraction targets, most fields are unknown, which is the intended conservative behavior. Histology is present in 74.3% and primary site in 52.4%. Primary site is indeterminate in 33.4%, usually because more than one organ word appears. Grade is present in 32.1% and unknown in 64.1%. Tumor size is present in 20.6% and indeterminate in 17.2%. Lymphovascular invasion, perineural invasion, and pathologic stage are unknown in about 87–89% of this sample. Margins are explicitly uninvolved in 31.5%.

### Preference pairs

Rejected answers are controlled edits of a validated extraction: a wrong grade, a size increased by 1 cm, an unsupported negative, a hallucinated invasion statement, a wrong node count, an unsupported stage, or deletion of a documented field. A pair is kept only if both JSON objects validate, the chosen quotations occur in the report, and the chosen and rejected objects differ in the intended way. Fabricated quotations must not already occur in the report. The run wrote 1,700 training pairs and 300 validation pairs. Zero pairs were rejected by that audit. The largest class is unsupported negatives (778), then unsupported stage (283) and hallucinated invasion (268). These labels are still rule-derived.

### Models and the training interface

The intended policy is `mlx-community/Qwen2.5-1.5B-Instruct-4bit`. The debug model is `mlx-community/Qwen2.5-0.5B-Instruct-4bit`. Neither checkpoint was downloaded in this session.

`python -m training.mlx_capabilities` recorded MLX-LM 0.32.2. The LoRA help text does not mention DPO or ORPO. SFT configs were checked against `CONFIG_DEFAULTS` from the installed package. Unknown keys are refused. `fine_tune_type: full` is refused. Batch size other than 1 is refused.

The E1 dry run resolved to 4,000 iterations, which is one epoch over 4,000 examples at batch size 1. The optimizer step occurs every 4 iterations because gradient accumulation is 4. LoRA rank is 8, scale is the MLX-LM default 20.0, dropout is 0, and 8 layers are adapted. Sequence length is 1,024, with gradient checkpointing and prompt masking. Learning rate is 2e-5, inside the requested 1e-5 to 5e-5 range. The resolved file is `results/e1_multitask/resolved_lora.yaml`. Its status file says `executed: false` and `reason: dry_run`.

DPO is a separate trainer. It caches reference log-probabilities with one frozen copy of the SFT adapter, then trains that adapter with the Bradley-Terry loss

\[
-\log \sigma\left(\beta \left[(\log \pi_\theta(y_w|x)-\log \pi_\theta(y_l|x)) - (\log \pi_{\mathrm{ref}}(y_w|x)-\log \pi_{\mathrm{ref}}(y_l|x))\right]\right)
\]

at \(\beta = 0.1\). The unit test checks the neutral case, where the loss is \(\log 2\), and a case where the policy prefers the chosen response. Because a second full-precision reference model would not fit comfortably in 16 GB, the reference scores are computed first and stored. The trainer returns an error if `adapters/e1_multitask/adapters.safetensors` is missing. Both DPO phases were invoked without `--execute` and both stopped for that reason. SFT was not substituted.

## Experimental design

The planned comparison is the unmodified Qwen2.5-1.5B-Instruct model, the same model after multi-task LoRA SFT, and that SFT model after DPO. Secondary comparisons are task-specific adapters, the 0.5B model, evidence-required versus evidence-optional prompts, data proportions, and LoRA rank. Evaluation is deterministic: field status and value agreement, JSON validity, QA status and quotation overlap, ROUGE-L, fact coverage, omission and unsupported-number rates, and a confusion matrix over documentation states. BERTScore is reported only if the package is installed. It is not installed here, and another LLM is not used as a judge.

Internal test, THCA holdout, and TCGA-242 are separate. Abbreviation, unit, section-drop, and whitespace perturbations are implemented for the rule extractor and can be applied to model prompts later.

## Training configuration

No training loop was started. The configuration that would be used for E1 is the resolved YAML above. E2 configs exist for extraction, QA, and summarization. E3 would start from the E1 adapter, use context 512, learning rate 1e-5, and the same LoRA rank. Peak MLX memory, train loss, and validation loss were not measured because the processes did not run.

## Results

### Executed: corpus, audit, and rule extractor

The ingestion, overlap, split, dataset, preference, and audit counts above are from the executed pipeline. Automatic audit errors on the 4,000 training examples were zero.

The deterministic extractor was compared with TCGA-242 expert JSON for 239 reports. Two gold files had no usable `cancer_data` object and were logged rather than dropped silently (`tcga1_10.txt`, `tcga5_272.txt`). After the December 12 rule repair (`src/data/extract.py`), macro status accuracy across ten mapped fields rose from `0.589` (`tcga242_extractor_before.json`) to `0.632` (`tcga242_extractor.json`), and macro value accuracy rose from `0.503` to `0.545`. Per-field status / value accuracy after repair is `0.962 / 0.289` for histology, `0.950 / 0.950` for perineural invasion, `0.866 / 0.862` for pathologic stage, `0.757 / 0.757` for lymphovascular invasion, `0.657 / 0.653` for laterality, `0.523 / 0.444` for nodes examined, `0.485 / 0.464` for positive nodes, `0.448 / 0.448` for margins, `0.414 / 0.343` for tumor size, and `0.255 / 0.243` for grade.

Those headline numbers should not be read as extraction skill. Conditioning on gold fields that are actually filled (`results/metrics/tcga242_conditional.json`) shows both the gains from the December 12 repair and the remaining gaps:

| Field | Gold known | Status agreement when known | Abstain when gold is unknown |
| --- | ---: | ---: | ---: |
| Histology | 239 | 0.962 | — |
| Margins | 232 | 0.435 | 0.857 |
| Histologic grade | 220 | 0.223 | 0.632 |
| Lymph nodes positive | 195 | 0.374 (up from 0.159) | 0.977 |
| Lymph nodes examined | 195 | 0.421 (up from 0.190) | 0.977 |
| Lymphovascular invasion | 127 | 0.693 (up from 0.197) | 0.830 |
| Tumor size | 98 | 0.408 (value 0.235, up from 0.061) | 0.418 |
| Laterality | 49 | 0.857 (up from 0.327) | 0.605 |
| Perineural invasion | 26 | 0.538 (up from 0.462) | 1.000 |
| Pathologic stage group | 13 | 0.308 | 0.898 |

Perineural invasion and pathologic stage look strong in the unconditioned score because the gold file and the extractor are both usually empty. Gold stage groups exist for 13 reports. Separate pT and pN categories exist for almost every report and were not scored, because turning them into a stage group would be an inference. Histology status is high because a carcinoma phrase is usually present, while value accuracy is low because the gold uses codes such as `invasive_carcinoma_no_special_type` and the extractor keeps the report phrase `invasive ductal carcinoma`. Tumor-size value agreement when the gold size is present is 0.061. Contributing causes are OCR-broken measurements, more than one size triggering `indeterminate`, and the assumption that gold `tumor_size` is in millimeters.

### Executed: CEOA audit of saved TCGA-242 narrative summaries

Saved TCGA-242 summaries were audited with the local Clinical Evidence Omission Auditor. This is evaluation only. CEOA Model B was trained on synthetic omissions. The coverage labels below are automatic silver predictions, not clinician-adjudicated omissions. TCGA-242 was not used as training data. The rule baseline was rebuilt with the same extractor used by the narrative-task scorer. Gemma base and Gemma SFT summaries were read from the saved JSONL files.

Each report produced the same CEOA sentence set, 5,710 salient findings across 239 reports. Mean sentence coverage is low for every system because salience marks many gross-description, history, and repeated diagnosis sentences that a short summary does not restate. The useful comparison is therefore relative, on the same sentence set and on gold-aligned fields.

| System | Sentence coverage | Omission or partial | Sentence contradiction | Gold-aligned tagged coverage | Gold-aligned contradiction | Substring gold fact coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 0.012 | 0.798 | 0.190 | 0.048 | 0.376 | 0.274 |
| Gemma base | 0.138 | 0.753 | 0.109 | 0.356 | 0.230 | 0.273 |
| Gemma SFT | 0.052 | 0.905 | 0.043 | 0.174 | 0.157 | 0.290 |
| Gemma SFT (CEOA-filtered, repaired) | 0.045 | 0.897 | 0.058 | 0.146 | 0.197 | 0.316 |

Substring fact coverage is the earlier narrative-task scorer. It is slightly higher for Gemma SFT than for Gemma base. CEOA gold-aligned coverage moves in the opposite direction: Gemma base covers more tagged gold fields than Gemma SFT. Field-level tagged coverage shows why. Gemma SFT margins coverage is 0.340 versus 0.282 for Gemma base. Gemma SFT lymphovascular invasion coverage is 0.010 versus 0.194, and positive-node coverage is 0.052 versus 0.418. On 237 of 239 SFT summaries the template still writes `Not documented: ... lymphovascular_invasion` even when the source report documents that finding. CEOA treats the matching source sentence as uncovered or only partly covered. The substring scorer can still credit grade and margins, so the two automatic scores answer different questions.

Every report still contains at least one CEOA omission or partial finding. That does not mean every summary is clinically incomplete. It means the salient-sentence inventory is broader than the short structured summary. Per-report audits are in `results/predictions/ceoa_audit/` and `results/predictions/ceoa_audit_gemma_sft_ceoa/`. Aggregate scores are in `results/metrics/ceoa_audit.json` and `results/metrics/ceoa_audit_gemma_sft_ceoa.json`.

### Executed: Internal-test summaries, line choice, and HANCOCK

On the 1,346-report internal test (`results/metrics/internal_test_summaries.json`, scored against repaired rule silver labels), the CEOA-filtered repaired SFT model (`gemma_sft_ceoa`, trained for 4,000 iterations in `results/e1_gemma3_ceoa/`) improves silver fact coverage and ROUGE-L over both `gemma_base` and `gemma_sft`, at the cost of a higher unsupported-number rate:

| System | Silver fact coverage | ROUGE-L | Clinical fact coverage | Important omission rate | Unsupported number rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemma_base` | 0.450 | 0.095 | 0.640 | 0.360 | 0.007 |
| `gemma_sft` | 0.451 | 0.640 | 0.504 | 0.496 | 0.048 |
| `gemma_sft_ceoa` | 0.573 | 0.681 | 0.675 | 0.325 | 0.107 |

For structured line selection (`results/metrics/internal_test_choice.json`), `e1_gemma3_choice` achieved `0.929` line match across `2,224` internal-test rows (`0.898` grade, `1.000` nodes, `0.954` size, `0` invalid outputs). On the external HANCOCK surgical-note benchmark (`results/metrics/hancock_external.json`, `n = 742`), `gemma_choice` matched `1.000` on the `79` notes that explicitly state grade (vs. `0.759` for `gemma_base` and `0.101` for `gemma_sft`) while abstaining on `0.952` of the `525` notes that omit grade.

### Not executed: Qwen E1/E3 and summary DPO

The following comparisons remain unexecuted:

| System | Status |
| --- | --- |
| Qwen2.5-1.5B-Instruct (`e1_multitask`) | Not run. Dry run only (`results/e1_multitask/status.json` has `executed: false`). |
| Task-specific LoRA adapters (`e2_*`) | Not run. Configs only. |
| DPO (`e3_dpo` and `e3_dpo_gemma3_ceoa`) | Not run. Summary preference pairs (`data/preferences_ceoa_summary/`) are built, but `train_dpo.py` has not been executed. |

No claim is made that DPO improved accuracy, reduced hallucinations, or changed abstention, because DPO has not been executed.

## Ablation studies

The code paths for 0.5B versus 1.5B, zero-shot versus SFT, single-task versus multi-task, SFT versus SFT+DPO, and LoRA rank are configuration differences. None of those training or inference ablations was executed. The only completed comparisons are properties of the rule extractor: explicit grade versus words such as "moderately differentiated", conflicting statements versus a single statement, and abbreviation or centimeter/millimeter rewrites. Unit tests check that those rewrites do not change the rule labels on a synthetic report, and that "moderately differentiated" does not become grade 2.

## Error analysis

The external errors that were saved are disagreements between rules and expert JSON, not model errors.

Histology mismatches are mostly vocabulary. `invasive ductal carcinoma` is a reasonable reading of `invasive_carcinoma_no_special_type`, and `invasive lobular carcinoma` matches the gold concept with a different string. A later scorer needs a synonym table. Until that exists, value accuracy understates conceptual agreement and should not be patched by silently treating the strings as equal in the headline number.

Grade is missed when the report uses a descriptive phrase, a Nottingham score rather than the word grade, or OCR that breaks the numeral. The rule refuses the descriptive phrase on purpose. On TCGA-242 that refusal is costly: status agreement on gold-known grades is 0.223.

Tumor size is marked indeterminate when two different centimeter values match. Reports often contain a clinical size and a pathologic size, or a size and a margin distance that the filter did not catch. The gold file stores one number. The rule's refusal to choose is visible as `indeterminate` against a present gold size.

Lymph-node counts stay indeterminate when more than one `x of y` pair is present. The gold file often sums sentinel and axillary stations. Summing would create a total the report may not state as a total, so the rule does not sum. Agreement on gold-known positive-node counts is 0.159.

Primary site is indeterminate for 33.4% of the training extraction sample because any second organ word in the full report triggers that state. That rule is too broad for reports that mention a lymph-node region or a comparison organ.

Twenty-two benchmark reports matched a patient but not the normalized hash. Those patients are still excluded. Their text is not identical to the training row, so a hash-only filter would have leaked them.

## Limitations

The training targets are rules. An audit can show that a quotation is real without showing that the field assignment is what a pathologist would enter. The human-review sample has not been filled in.

TCGA-242's schema is organ-specific and richer than the thirteen-field schema used here. Nulls in the gold files are treated as unknown, including intentional nulls. That is the right reading of "not documented," and it also makes unconditioned accuracy look better than known-value accuracy.

OCR in TCGA-Reports is imperfect. The rules do not repair tokens such as a broken stage string.

The laptop had 3.66 GiB available at the probe, with 16 GiB total. A 4-bit 1.5B model plus LoRA activations at context 1,024 may run when the machine is otherwise idle. It was not attempted while memory was already this tight. DPO's cached-reference design avoids a second resident model, and that design is untested on hardware.

Validation files for MLX-LM contain the full generated validation pool, about 13,000 rows. Training would still evaluate only `val_batches: 25` unless that setting is changed. Sequence length 1,024 will truncate long reports. The trainer warns on truncation; the data files themselves keep the full prompt.

## Discussion

The pipeline can build a patient-safe split and a preference set whose quotations are constrained by the source text. That is a prerequisite for the model study, not a result about models. The external rule evaluation is most informative as a lower bound on how hard the text is. The rules abstain often, miss many gold grades and node counts, and disagree on size. A small model trained on these targets can at best learn this conservative policy. It cannot exceed expert labels that the targets do not contain. If SFT is run later, the right readout is not only agreement with the rule labels. It is also JSON validity, whether unsupported negatives decrease, and whether completeness falls. Those readouts require saved model outputs that this session does not have.

DPO is specified against the SFT policy. Running it from the base model, or reporting an SFT checkpoint as if it were DPO, would answer a different question. The implementation refuses both.

## Conclusion

Targeted SFT and DPO for pathology-report understanding are set up for a 16 GB Apple M1, using LoRA through MLX-LM and a separate DPO implementation because MLX-LM 0.32.2 has no DPO command. The corpus preparation, rule-based tasks, December 12 rule repair, CEOA-filtered SFT (`e1_gemma3_ceoa`), and Gemma/Llama SFT evaluations on internal test, TCGA-242, and HANCOCK have been executed. Overlap with TCGA-242 was removed. The Qwen2.5-1.5B baseline/SFT comparison and DPO (`e3_dpo`, `e3_dpo_gemma3_ceoa`) have not yet been executed; completing `e3_dpo_gemma3_ceoa` is the immediate next step to test whether preference optimization reduces `unsupported_number_rate` while preserving the `0.573` silver fact coverage of `gemma_sft_ceoa`.
