# v3 scorecard (dev split, TCGA-242 expert gold)

> Labels: TCGA-242 expert human JSON. Report text was seen earlier in the project, so this is not pristine.

| system | Extraction F1 (verified) | Extraction recall (verified) | Extraction hallucination | Parse valid | QA balanced acc | QA false abstain | Summary fact F1 | Summary false 'not documented' | Summary unsupported numbers | Uncertainty macro-F1 | Uncertainty over-abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3_seed42_greedy | 0.403 | 0.278 | 0.097 | 1.000 | 0.575 | 0.118 | 0.548 | 0.256 | 0.093 | 0.644 | 0.367 |
| v3_seed137_greedy | 0.412 | 0.293 | 0.189 | 1.000 | 0.611 | 0.250 | 0.466 | 0.375 | 0.071 | 0.559 | 0.417 |
| v3_seed2026_greedy | 0.425 | 0.303 | 0.125 | 1.000 | 0.639 | 0.184 | 0.552 | 0.256 | 0.106 | 0.640 | 0.300 |
| rules_v2_tool | 0.622 | 0.583 | 0.197 | 1.000 | - | - | - | - | - | - | - |

## What each column means

- **Extraction F1 (verified)**: Harmonic mean of claim precision and recall after the deterministic verifier.
- **Extraction recall (verified)**: Gold-known fields extracted correctly with a verified quote.
- **Extraction hallucination**: Raw claims made on fields the expert marked unknown (lower is better).
- **Parse valid**: Share of outputs that parse (JSON or compact).
- **QA balanced acc**: Mean of correct-when-known and abstain-when-unknown.
- **QA false abstain**: Known findings answered not_mentioned (lower is better).
- **Summary fact F1**: F1 of fact coverage and fact precision (contradictions lower precision).
- **Summary false 'not documented'**: Known facts the summary lists as not documented (lower is better).
- **Summary unsupported numbers**: Numbers in the summary that are not in the report (lower is better).
- **Uncertainty macro-F1**: Macro-F1 over explicit/absent/not_mentioned (always-abstain cannot win).
- **Uncertainty over-abstain**: Documented findings called not_mentioned (lower is better).
