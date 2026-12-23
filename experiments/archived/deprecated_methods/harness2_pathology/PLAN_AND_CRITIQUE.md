# Harness² Evaluation & Critique for `pathology_text`

> **Status:** Planning / critique document only. No existing `PathologySFT`, `tts/`, `clinical-evidence-omission-auditor/`, or `flagit_pathology/` files have been modified.

Reference: [google-research/harness2](https://github.com/google-research/harness2) (*Harness²: Recursive Agent Harnessing for an Open World*).

---

## 1. Feasibility Summary

**Conceptually:** Yes — partially. Harness² optimizes the **surrounding harness** (system prompts, tool instructions, guardrails, scripts, memory, skills) via a **Propose–Probe–Compose** loop without modifying model weights. `flagit_pathology/` already isolates modular, plain-text/code components that fit that pattern:
- Extraction prompts and strategies (regex / ML / LLM / hybrid)
- Versioned YAML ontologies and normalization rules
- Deterministic validation checks (`validation/clinical_validator.py`) and exact-substring evidence verification (`validation/evidence_validator.py`)
- Uncertainty/abstention thresholds (`uncertainty/`)

**Directly running `google-research/harness2` as-is:** Requires custom adapters on this machine.

| Requirement in `harness2` | Current workspace | Gap |
| --- | --- | --- |
| **OS & Python** | Full benchmark setup targets **Linux** and **Python 3.12 / 3.13** | This workspace is **macOS (Apple M1)** on **Python 3.11.6**. Only the credential-free demo (`harness2-demo`) is documented to run locally on macOS. |
| **Executor / Substrate** | Ships with **OpenCode** (`--substrate oc`) and **Codex** (`--substrate cx`) | No built-in **MLX / MLX-LM** substrate. Requires implementing `materialise`, `execute`, `read_trajectory`, and `preflight`. |
| **Models & Auth** | Built around **Google Cloud Vertex AI** (`gcloud` ADC) | Local 1B–1.5B models (Gemma-3-1B, Llama-3.2-1B, Qwen2.5-1.5B) can act as the *executor*, but are too weak to reliably act as the *editor/composer*. |
| **Benchmarks** | Ships with `LAB`, `JobBench`, and `WorkBuddy-Bench` | Requires a custom pathology extraction/summarization benchmark adapter. |

---

## 2. Critical Review of the Plan

Applying Harness² directly to `pathology_text` right now has six serious weaknesses:

1. **Goodhart's Law / label-free & silver-label trap**
   - Harness² assumes behavioral diffs without ground truth are enough to improve a harness. In clinical pathology, optimizing against proxy checks (silver rules, schema checks, exact-substring checks) invites gaming.
   - Precedent in this repo: `gemma_sft_ceoa` improved silver fact coverage (`0.451` → `0.573`) while more than doubling `unsupported_number_rate` (`0.048` → `0.107`).
   - Exact-substring evidence precision (`1.0000` in `flagit_pathology`) proves the quote exists verbatim, **not** that it is from the right section, un-negated, or attributed to the right specimen.

2. **Wrong tool for the biggest known errors**
   - Harness² targets open-world, multi-step, tool-using agents with long trajectories. Single-report extraction is mostly short and single-pass, giving an editor/composer very little trajectory to contrast.
   - The biggest documented gap in `flagit_pathology` — multi-station lymph node summation (`0.2521` / `0.3099` EM on `TCGA-242`) — is a deterministic parsing bug better fixed with explicit aggregation logic and unit tests than with LLM-proposed regex edits.

3. **Overfitting disguised as self-improvement**
   - Running Propose–Probe–Compose on a small dev slice risks memorizing TCGA template and institutional phrasing quirks.
   - Even with `TCGA-242` held out, a persistent improvement library can silently encode shortcuts that fail on `THCA` or external hospital reports.

4. **Compute & model capability mismatch**
   - Staying 100% local on M1 16 GB with 1B–1.5B models acting as editor/composer risks noisy prompt drift and broken schemas.
   - Using a frontier API model as editor/composer raises two issues:
     - You should measure the frontier model's direct zero-shot upper bound first.
     - While TCGA is public (CC BY 4.0), that setup does not generalize to PHI-bearing clinical reports without local frontier-grade weights.

5. **Noisy ground truth and evaluator risk**
   - Fixing the `TCGA-242` JSON parser alone moved `tumor_grade` EM from `0.2769` to `0.6694` and dropped lymph node EM from `0.8554` to `0.2521`.
   - `data/processed/audit/sample.jsonl` still awaits clinician review. Automating harness optimization before evaluators and labels are locked down chases phantom errors.

6. **Weak scientific attribution**
   - Without matched compute/iteration budgets, fixed ablations, and locked external eval splits, gains look like uncounted LLM-driven prompt/regex engineering rather than evidence that recursive harnessing works.

---

## 3. Recommended Preconditions & Narrow Scope

Do **not** use Harness² to fix known deterministic bugs or chase silver labels. Only run a Harness²-style experiment **after**:

1. Fixing deterministic extraction bugs (e.g., multi-station lymph node aggregation) and running baseline `LLMExtractor` experiments (`E3–E6`).
2. Locking evaluator parsers and incorporating clinician review on `data/processed/audit/sample.jsonl` where possible.
3. Defining a narrow, genuinely multi-step problem where fixed rules fall short — e.g., **routing/orchestration** (when to escalate from regex → ML → fine-tuned LLM → chunked retry → human review).
4. Enforcing evaluation discipline:
   - Probe only on a designated internal dev split.
   - Keep `THCA` and `TCGA-242` completely frozen for final evaluation.
   - Compare against a matched-budget simple baseline (fixed router or manual/random edit baseline).
