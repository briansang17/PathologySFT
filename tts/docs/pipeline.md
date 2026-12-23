# Pathology-TTS Pipeline Overview (`tts/docs/pipeline.md`)

These diagrams mirror `tts/src/tts/` and illustrate:
1. End-to-end experiment execution (`config.yaml` $\to$ `results/<run_group>/`),
2. Single-sample generation, parsing, and deterministic validation,
3. Evidence verification pass (deterministic + LLM verifier), and
4. Adaptive TTS decision loop (Phase 4).

---

## 1. End-to-End Experiment Flow

```mermaid
flowchart LR
    CFG["configs/**/*.yaml"] --> RUN["runner.py::run_experiment"]
    RUN --> MAN["Write resolved_config.yaml + run_manifest.json"]
    RUN --> MODEL["LLM Backend (MLXLLM or LocalLLM)"]
    RUN --> TASK["PathologyTask.load() (dev_smoke / dev_pilot / dev_prompt / dev_cal / final)"]
    TASK --> LOOP{"For each PathologyExample (gold stripped before strategy)"}
    LOOP --> STRAT["InferenceStrategy.run(example_input, llm, verifier)"]
    STRAT -->|"InferenceResult (candidates, final_prediction, verifier_decisions, compute)"| CKPT["Append per-example JSONL (interrupt-safe resume)"]
    CKPT --> LOOP
    CKPT --> EVAL["Evaluator.evaluate(results, examples) (strategy-agnostic)"]
    EVAL --> OUT[("results/<run_group>/<experiment_id>.json + audit_sample.jsonl")]
```

---

## 2. One Candidate Sample: Generate $\to$ Parse $\to$ Deterministic Validation

```mermaid
flowchart TD
    P["Task.build_prompt(report_text)"] --> CACHE{"GenerationCache hit? (model+adapter_sha+prompt_sha+rid+sampler+seed+idx)"}
    CACHE -->|yes| GEN["Cached Generation (tokens, latency recorded)"]
    CACHE -->|no| LLM["LLM.generate(prompt, GenConfig)"]
    LLM --> GEN
    GEN --> PARSE["parse_extraction_response(raw_text)"]
    PARSE --> VALID{"Valid JSON object?"}
    VALID -->|no| TRUNC{"Hit max_new_tokens or unclosed brace?"}
    TRUNC -->|yes| E1["error_type = truncated (error_source = model)"]
    TRUNC -->|no| E2["error_type = invalid_json (error_source = model)"]
    VALID -->|yes| NORM["Normalize 13 fields -> ExtractedField (unknown/not_applicable -> NOT_REPORTED; never ABSENT)"]
    NORM --> DVAL["DeterministicValidator.verify(report_text, extraction)"]
    DVAL --> CAND["CandidateTrace (extraction, verification, generation, error_type)"]
    E1 --> CAND
    E2 --> CAND
```

---

## 3. Evidence Verification Pass

```mermaid
flowchart TD
    EXT["Candidate ExtractedField (status != NOT_REPORTED)"] --> HASQ{"Non-empty evidence quote?"}
    HASQ -->|no| REJ1["REJECTED: missing_evidence_quote"]
    HASQ -->|yes| SUB["Locate exact / normalized substring in report_text -> (char_start, char_end)"]
    SUB -->|not found| REJ2["REJECTED: quote_not_in_report"]
    SUB -->|found| CHECKS["Check polarity/negation, numeric & unit (mm<->cm), pos<=exam nodes, anatomy/laterality, section conflicts"]
    CHECKS -->|contradiction / mismatch| REJ3["REJECTED / CONFLICTING (with reason codes)"]
    CHECKS -->|consistent| LLMV{"Optional LLM EvidenceVerifier enabled?"}
    LLMV -->|no| VER["VERIFIED"]
    LLMV -->|yes| JUDGE["Independent verification prompt over source report (no ground truth)"]
    JUDGE --> VER
```

---

## 4. Adaptive TTS Loop (Phase 4 Specification)

```mermaid
flowchart TD
    INIT["Sample 1 (greedy or T=0.7)"] --> SCORE["Deterministic + calibrated field uncertainty check"]
    SCORE --> UNC{"Uncertain / unsupported / conflicting fields > 0 and budget remaining?"}
    UNC -->|no| STOP["Stop early: emit ExtractionRecord + log stop_reason"]
    UNC -->|yes| MORE["Draw incremental candidates up to budget {2, 4, 8, 16}"]
    MORE --> VOTE["Field-level compatible vote + verification"]
    VOTE --> UNC
```
