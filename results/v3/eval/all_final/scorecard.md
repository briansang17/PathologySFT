# v3 scorecard (final split, TCGA-242 expert gold)

> Labels: TCGA-242 expert human JSON. Report text was seen earlier in the project, so this is not pristine.
> v2_routed_* omitted: the Stage 5 router read key 'adapters' but the config stores 'routes', so 'routed' runs were the base model (identical md5).

| system | Extraction F1 (verified) | Extraction recall (verified) | Extraction hallucination | Parse valid | QA balanced acc | QA false abstain | Summary fact F1 | Summary false 'not documented' | Summary unsupported numbers | Uncertainty macro-F1 | Uncertainty over-abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma_base | 0.000 | 0.000 | 0.000 | 0.496 | 0.275 | 0.197 | 0.423 | 0.000 | 0.014 | 0.186 | 0.356 |
| e1_gemma3_ceoa | 0.222 | 0.135 | 0.363 | 0.899 | 0.508 | 0.934 | 0.464 | 0.489 | 0.071 | 0.224 | 1.000 |
| v2_multitask_seed42 | 0.000 | 0.000 | 0.000 | 0.017 | 0.507 | 0.592 | 0.680 | 0.196 | 0.079 | 0.351 | 0.746 |
| v2_multitask_seed137 | 0.000 | 0.000 | 0.000 | 0.000 | 0.502 | 0.539 | 0.284 | 0.506 | 0.010 | 0.358 | 0.542 |
| v2_multitask_seed2026 | 0.000 | 0.000 | 0.000 | 0.017 | 0.439 | 0.421 | 0.282 | 0.558 | 0.060 | 0.291 | 0.627 |
| v3_seed42_greedy | 0.388 | 0.260 | 0.091 | 1.000 | 0.539 | 0.171 | 0.566 | 0.248 | 0.085 | 0.598 | 0.373 |
| v3_seed42_vote5 | 0.480 | 0.349 | 0.061 | 1.000 | 0.567 | 0.171 | 0.490 | 0.340 | 0.110 | 0.604 | 0.339 |
| v3_seed137_greedy | 0.422 | 0.291 | 0.174 | 1.000 | 0.600 | 0.289 | 0.511 | 0.333 | 0.070 | 0.576 | 0.424 |
| v3_seed2026_greedy | 0.417 | 0.285 | 0.110 | 1.000 | 0.612 | 0.171 | 0.586 | 0.231 | 0.102 | 0.601 | 0.305 |
| rules_v2_tool | 0.616 | 0.570 | 0.197 | 1.000 | - | - | - | - | - | - | - |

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
