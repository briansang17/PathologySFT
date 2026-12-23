# Comprehensive Extraction Evaluation (`TCGA-242 dev`, `n = 120`)

## 1. Unified Model Comparison

| System | Macro-F1 (Status) | Balanced Acc | Micro-F1 | Weighted-F1 | Verified Ext F1 (95% CI) | Num Acc | Cat Acc | Missing Acc | Negation Acc | Ev. Grounding | Parse Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rules_v2_tool` | 0.734 | 0.707 | 0.733 | 0.734 | **0.648** [0.609, 0.685] | 0.392 | 0.705 | 0.811 | 0.612 | 0.958 | 1.000 |
| `v3_seed42_greedy` | 0.670 | 0.646 | 0.692 | 0.685 | **0.410** [0.369, 0.450] | 0.200 | 0.584 | 0.907 | 0.472 | 0.640 | 1.000 |
| `v3_seed137_greedy` | 0.679 | 0.652 | 0.699 | 0.697 | **0.418** [0.377, 0.458] | 0.208 | 0.639 | 0.821 | 0.477 | 0.598 | 1.000 |
| `v3_seed2026_greedy` | 0.681 | 0.657 | 0.699 | 0.695 | **0.436** [0.396, 0.475] | 0.163 | 0.630 | 0.887 | 0.500 | 0.637 | 1.000 |

## 2. Per-Category Breakdown: `v3_seed2026_greedy`

| Category | Gold Known | Status Macro-F1 | Balanced Acc | Known Value Acc | Verified P | Verified R | Verified F1 | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `histologic_grade` | 111 | 0.531 | 0.548 | 0.820 | 1.000 | 0.613 | **0.760** | 0.775 |
| `tumor_size` | 50 | 0.680 | 0.678 | 0.540 | 0.476 | 0.200 | **0.282** | 0.667 |
| `lymph_nodes_positive` | 95 | 0.259 | 0.400 | 0.084 | 0.667 | 0.021 | **0.041** | 0.267 |
| `lymph_nodes_examined` | 95 | 0.348 | 0.575 | 0.042 | 0.333 | 0.011 | **0.020** | 0.233 |
| `margins` | 117 | 0.302 | 0.330 | 0.521 | 0.933 | 0.239 | **0.381** | 0.517 |
| `lymphovascular_invasion` | 63 | 0.727 | 0.716 | 0.635 | 1.000 | 0.175 | **0.297** | 0.733 |
| `perineural_invasion` | 13 | 0.651 | 0.605 | 0.385 | 1.000 | 0.385 | **0.556** | 0.917 |
| `pathologic_stage` | 8 | 0.483 | 0.500 | 0.000 | 0.000 | 0.000 | **0.000** | 0.933 |
| `laterality` | 25 | 0.725 | 0.765 | 0.640 | 0.500 | 0.520 | **0.510** | 0.775 |
| `histology` | 120 | 0.970 | 0.942 | 0.625 | 0.702 | 0.608 | **0.652** | 0.625 |

## 2. Per-Category Breakdown: `v3_seed42_greedy`

| Category | Gold Known | Status Macro-F1 | Balanced Acc | Known Value Acc | Verified P | Verified R | Verified F1 | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `histologic_grade` | 111 | 0.589 | 0.688 | 0.739 | 0.983 | 0.531 | **0.690** | 0.725 |
| `tumor_size` | 50 | 0.668 | 0.666 | 0.500 | 0.467 | 0.140 | **0.215** | 0.658 |
| `lymph_nodes_positive` | 95 | 0.289 | 0.433 | 0.137 | 0.750 | 0.032 | **0.061** | 0.308 |
| `lymph_nodes_examined` | 95 | 0.383 | 0.596 | 0.105 | 0.333 | 0.021 | **0.040** | 0.283 |
| `margins` | 117 | 0.288 | 0.419 | 0.462 | 0.913 | 0.179 | **0.300** | 0.467 |
| `lymphovascular_invasion` | 63 | 0.699 | 0.672 | 0.540 | 0.917 | 0.175 | **0.293** | 0.708 |
| `perineural_invasion` | 13 | 0.717 | 0.645 | 0.462 | 1.000 | 0.462 | **0.632** | 0.933 |
| `pathologic_stage` | 8 | 0.483 | 0.500 | 0.000 | 0.000 | 0.000 | **0.000** | 0.933 |
| `laterality` | 25 | 0.733 | 0.771 | 0.680 | 0.480 | 0.480 | **0.480** | 0.792 |
| `histology` | 120 | 0.943 | 0.892 | 0.617 | 0.737 | 0.608 | **0.667** | 0.617 |
