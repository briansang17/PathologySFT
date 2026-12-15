# PathologySFT

Reproducible, text-only study of whether supervised fine-tuning and direct preference optimization improve small language models on surgical pathology reports. Training and inference are intended for an Apple M1 with 16 GB unified memory. The stack is MLX and MLX-LM. No NVIDIA GPU, whole-slide image, or image encoder is required.

This repository does not contain raw pathology reports. Those files are downloaded locally and ignored by git.

## What has been run

The data pipeline (both initial `configs/data.yaml` and repaired `configs/data_repaired.yaml`), unit tests, overlap audit, and deterministic extractor comparison against TCGA-242 have been executed on this machine. After the December 12 rule repair (`src/data/extract.py`), macro status accuracy on TCGA-242 rose from `0.589` to `0.632` and macro value accuracy rose from `0.503` to `0.545` (`results/metrics/tcga242_extractor.json` and `results/metrics/tcga242_conditional.json`).

LoRA SFT has been executed for Gemma-3-1B-IT-QAT-4bit (`e1_gemma3`, `e1_gemma3_choice`, `e1_gemma3_choice_curated`, and the CEOA-filtered repaired run `e1_gemma3_ceoa`) and Llama-3.2-1B-Instruct-4bit (`e1_llama32`). External evaluations have been run on TCGA-242 (`results/metrics/tcga242_models.json`, `ceoa_audit.json`, `ceoa_audit_gemma_sft_ceoa.json`) and HANCOCK (`hancock_external.json`), alongside internal-test evaluations (`internal_test_choice.json`, `internal_test_summaries.json`). On internal-test summaries (`n = 1,346`, repaired rule silver labels), `gemma_sft_ceoa` improved silver fact coverage from `0.450` (`gemma_base`) and `0.451` (`gemma_sft`) to `0.573`, while increasing `unsupported_number_rate` from `0.007` (`gemma_base`) and `0.048` (`gemma_sft`) to `0.107`.

The Qwen2.5-1.5B `e1_multitask` run remains a dry run (`executed: false`), DPO (`e3_dpo` and `e3_dpo_gemma3_ceoa`) has not been executed yet, and `data/processed/audit/sample.jsonl` awaits clinician review. See `reports/technical_report.md` and `UPDATE_SUMMARY.md`.

## Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

The development environment used Python 3.11.6, MLX 0.32.5, and MLX-LM 0.32.2.

Record the installed training interface before any experiment:

```bash
python -m cli inspect-env
```

MLX-LM 0.32.2 trains LoRA with `python -m mlx_lm lora`. Its CLI has no DPO mode. Preference optimization is implemented separately in `training/train_dpo.py` and is not replaced by SFT.

## Licenses checked before download

| Resource | Terms used here | Local path | In git |
| --- | --- | --- | --- |
| TCGA-Reports, Mendeley `10.17632/hyg5xkznpx.1`, also distributed as `TCGA_Reports.csv.zip` in [jkefeli/tcga-path-reports](https://github.com/jkefeli/tcga-path-reports) | Corpus described and redistributed as CC BY 4.0. Processing code in that repository is MIT. Cite Kefeli and Tatonetti, Patterns 2024. | `data/raw/TCGA_Reports.csv.zip` | No |
| Cancer-type table from the same processing repository | Metadata used only to stratify splits | `data/raw/tcga_patient_to_cancer_type.csv` | No |
| TCGA-242 Pathology Benchmark, Zenodo `10.5281/zenodo.20263861` | CC BY 4.0. External evaluation only. | `data/raw/tcga242.zip` | No |
| PubMedQA, MedQA, MIMIC-IV-Note | Not downloaded. MIMIC-IV-Note requires credentialed PhysioNet access and is not required. | — | No |

SHA-256 of the files fetched on 6 December 2026:

- `TCGA_Reports.csv.zip`: `bbbc0ee0c75d8feb0bb246b4fa40e8e29bba9775d4a9e4f41e0b73a7955e1c12`
- Zenodo `tcga.zip`: `70faade7424e59af38a2973dc98ce5c9046fba8dbf24f09a057a181a4b0a5eb7`

## Data pipeline

```bash
python -m cli pipeline --config configs/data.yaml
python -m evaluation.benchmark --config configs/eval.yaml
python -m pytest
```

The pipeline writes a manifest, a patient-level split, four task JSONL datasets in the MLX-LM prompt/completion format, an audit sample, and preference pairs. TCGA-242 patients are removed before the split. Thyroid carcinoma (`THCA`) is held out of train, validation, and internal test. Generated labels are machine rules. They are not expert ground truth.

Task mix for the 4,000 training examples: 40% extraction, 25% question answering, 20% summarization, 15% uncertainty.

The repaired SFT rebuild raises the summarization share and rewrites invasion, node, and laterality labels from the source report. It writes a new directory and does not replace the original multitask files. TCGA-242 stays out of training.

```bash
python -m data.build_dataset --config configs/data_repaired.yaml
python -m training.fit_sequences \
  --src data/processed/mlx/multitask_repaired \
  --dst data/processed/mlx/multitask_gemma_repaired_1024 \
  --limit 1024 \
  --model mlx-community/gemma-3-1b-it-qat-4bit

HF_HUB_OFFLINE=1 PYTHONPATH=src \
  clinical-evidence-omission-auditor/.venv/bin/python -m data.ceoa_summary_filter \
  --config configs/ceoa_sft_filter.yaml

python -m data.generate_summary_preferences --config configs/data_repaired.yaml
python -m training.train_sft --config configs/sft_gemma3_ceoa.yaml
```

The CEOA filter uses automatic silver labels. It scores train and validation summaries only. A summary is dropped when it lists an extractor-documented field as missing, or when CEOA marks a critical finding contradicted and the summary also disagrees with the repaired extractor. A CEOA contradiction alone does not remove a summary that still states the source label. The SFT command above is a dry run until `--execute` is added. After a new adapter exists, regenerate TCGA-242 summaries and rerun `evaluation.ceoa_audit`.

Internal-test summaries use the repaired rule references. Build the prompt file, generate each system with `--execute`, then score. These labels are machine silver, not clinician gold.

```bash
python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --build
python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --generate --execute --name gemma_base
python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --generate --execute --name gemma_sft
python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --generate --execute --name gemma_sft_ceoa
python -m evaluation.internal_test_summaries --config configs/internal_test_summaries.yaml --score
```

## Training commands

These commands do not train unless `--execute` is present. SFT uses only arguments that exist on the installed MLX-LM build. Full fine-tuning is refused. Batch size is fixed at 1.

```bash
python -m training.train_sft --config configs/sft_multitask.yaml
python -m training.train_sft --config configs/sft_multitask.yaml --execute

python -m training.train_sft --config configs/sft_extraction.yaml --execute
python -m training.train_sft --config configs/sft_qa.yaml --execute
python -m training.train_sft --config configs/sft_summarization.yaml --execute
python -m training.train_sft --config configs/sft_gemma3_ceoa.yaml --execute
```

DPO has two phases so that only one 4-bit model is resident. The reference is the E1 adapter, not the untouched base model.

```bash
python -m training.train_dpo --config configs/dpo.yaml --phase cache-reference --execute
python -m training.train_dpo --config configs/dpo.yaml --phase train --execute
```

A short debug configuration for Qwen2.5-0.5B is in `configs/sft_debug_0.5b.yaml`. It is not an E1 result.

## Inference and scoring

```bash
python -m training.inference \
  --config configs/eval.yaml \
  --data data/processed/mlx/multitask/test.jsonl \
  --output results/predictions/e0_test.jsonl \
  --limit 20 \
  --execute

python -m evaluation.extraction --predictions results/predictions/e0_test.jsonl
```

Saved TCGA-242 narrative summaries can be audited with the local Clinical Evidence Omission Auditor. This is evaluation-only. CEOA is trained on synthetic omissions, and the scores are automatic silver labels rather than clinician review. Run it with the CEOA virtual environment so BioClinicalBERT, MiniLM, and LightGBM stay off the PathologySFT interpreter. Load Gemma and CEOA encoders in separate processes on a 16 GB machine.

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src \
  clinical-evidence-omission-auditor/.venv/bin/python -m evaluation.ceoa_audit \
  --config configs/ceoa_audit.yaml
```

A short smoke test uses `--limit 3`. The resolved parameters are snapshotted to `results/ceoa_audit_resolved_config.yaml`. Per-report audits go to `results/predictions/ceoa_audit/`, and the comparison metrics go to `results/metrics/ceoa_audit.json`.

## Google Colab GPU & `google-colab-cli`

For GPU training beyond the 16 GB Apple M1 (4,096-token context, `all-linear` LoRA rank 16, larger 3B–7B / MedGemma models, and native TRL `DPOTrainer`), use `src/training/colab_train_sft_dpo.py` with `configs/colab_gpu_train.yaml` or open the Colab notebook directly:

- **Open single-run notebook in Colab:** https://colab.research.google.com/github/briansang17/PathologySFT/blob/main/notebooks/colab_train_sft_dpo.ipynb
- **Open 3-SLM + ablation suite in Colab:** https://colab.research.google.com/github/briansang17/PathologySFT/blob/main/notebooks/colab_ablation_suite.ipynb
- **Official CLI (`google-colab-cli`):**
  ```bash
  pip install google-colab-cli
  colab run --gpu A100 python src/training/colab_train_sft_dpo.py \
    --config configs/colab_gpu_train.yaml \
    --stage all \
    --sft-train data/processed/mlx/multitask_repaired/train.jsonl \
    --sft-valid data/processed/mlx/multitask_repaired/valid.jsonl \
    --dpo-train data/preferences_ceoa_summary/train.jsonl \
    --dpo-valid data/preferences_ceoa_summary/valid.jsonl \
    --predict-prompts results/predictions/internal_test_summaries.jsonl \
    --output-dir outputs/gemma3_4b_sft_dpo
  ```

Keep private TCGA JSONL splits in Google Drive or remote Colab storage rather than committing them to git. Summary preference generation (`src/data/generate_summary_preferences.py`) now builds both `false_not_documented` omissions and `unsupported_number` numeric-hallucination hard negatives.

## Layout

`configs/` stores the parameters. `src/data/` ingests reports and builds tasks. `src/training/` wraps MLX-LM LoRA and the separate DPO trainer. `src/evaluation/` scores extraction, QA, summaries, uncertainty, and the external benchmark without using another LLM as a judge. `tests/` holds the unit tests. `reports/technical_report.md` is the research write-up.
