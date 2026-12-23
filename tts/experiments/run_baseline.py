"""Paired Model A (`A0`) vs Model B (`B0`) baseline runner and statistical comparator.

Enforces strict A/B config parity (`validate_ab_config_parity`), executes `A0`
and `B0` sequentially (freeing unified memory between runs), optionally verifies
greedy decoding determinism (`--check-determinism`), and writes paired
patient-cluster bootstrap + exact McNemar + BH-FDR comparison JSON.

Example:
    PYTHONPATH=tts/src:src .venv/bin/python tts/experiments/run_baseline.py \
        --config-a tts/configs/pilot-dev-20r/a0_pilot_v1.yaml \
        --config-b tts/configs/pilot-dev-20r/b0_pilot_v1.yaml \
        --out tts/results/pilot-dev-20r/ab_comparison_v1.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tts.evaluation.stats import (
    benjamini_hochberg,
    exact_mcnemar_test,
    paired_patient_bootstrap_diff,
)
from tts.runner import (
    _deserialize_inference_result,
    build_llm_from_config,
    load_yaml_config,
    run_experiment,
    validate_ab_config_parity,
)
from tts.schemas import ExtractedField, GenConfig, PathologyExample
from tts.tasks.pathology import PathologyTask
from tts.verifiers.matching import fields_match_gold


def verify_greedy_determinism(cfg: dict[str, Any], n_probe: int = 2) -> dict[str, Any]:
    """Run two uncached greedy passes on `n_probe` reports and assert exact token/text equality."""
    ds_cfg = cfg["dataset"]
    task = PathologyTask(
        dataset_name=str(ds_cfg.get("name", "tcga242")),
        split=str(ds_cfg.get("split", "dev_smoke")),
        prompt_version=str(ds_cfg.get("prompt_version", "v1")),
        schema_path=ds_cfg.get("schema_path"),
        max_examples=n_probe,
    )
    examples = task.load()
    llm = build_llm_from_config(cfg["model"])
    try:
        gen_cfg = GenConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=float(cfg["strategy"].get("repetition_penalty", 1.0)),
            max_new_tokens=int(cfg["strategy"].get("max_new_tokens", 768)),
            seed=int(cfg.get("seed", 42)),
            sample_index=0,
        )
        checks: list[dict[str, Any]] = []
        for ex in tqdm(examples, desc="Checking greedy determinism", unit="report"):
            prompt = task.build_prompt(ex)
            g1 = llm.generate(prompt, gen_cfg)
            g2 = llm.generate(prompt, gen_cfg)
            identical = (g1.text == g2.text) and (g1.output_tokens == g2.output_tokens)
            if not identical:
                raise AssertionError(
                    f"Greedy determinism failed on {ex.id}: len1={len(g1.text)} vs len2={len(g2.text)}"
                )
            checks.append(
                {
                    "example_id": ex.id,
                    "identical": identical,
                    "input_tokens": g1.input_tokens,
                    "output_tokens": g1.output_tokens,
                    "run1_tok_s": g1.output_tokens_per_sec,
                    "run2_tok_s": g2.output_tokens_per_sec,
                }
            )
        return {"deterministic": True, "n_checked": len(checks), "checks": checks}
    finally:
        llm.close()


def _load_predictions_map(jsonl_path: str | Path) -> dict[str, Any]:
    """Load saved predictions JSONL keyed by example_id."""
    out = {}
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                row = json.loads(ln)
                out[row["example_id"]] = _deserialize_inference_result(row)
    return out


def compute_paired_comparison(
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    examples: list[PathologyExample],
    schema_path: str | None = None,
) -> dict[str, Any]:
    """Compute paired patient-cluster bootstrap CIs, exact McNemar p-values, and BH-FDR q-values."""
    from tts.tasks.pathology import load_schema_spec

    schema = load_schema_spec(schema_path)
    preds_a = _load_predictions_map(summary_a["artifacts"]["predictions_jsonl"])
    preds_b = _load_predictions_map(summary_b["artifacts"]["predictions_jsonl"])

    rows_a: list[tuple[str, float, float]] = []
    rows_b: list[tuple[str, float, float]] = []
    bin_a: list[bool] = []
    bin_b: list[bool] = []
    per_field_bin: dict[str, tuple[list[bool], list[bool]]] = {
        f: ([], []) for f in schema.scored_field_names
    }

    for ex in examples:
        if not ex.gold_fields or ex.id not in preds_a or ex.id not in preds_b:
            continue
        ra = preds_a[ex.id].final_prediction
        rb = preds_b[ex.id].final_prediction
        ca = cb = den = 0
        for fname in schema.scored_field_names:
            gf = ex.gold_fields[fname]
            fa = ra.fields.get(fname) or ExtractedField(field_name=fname)
            fb = rb.fields.get(fname) or ExtractedField(field_name=fname)
            _, oka = fields_match_gold(fname, fa, gf, size_tolerance_cm=schema.fields[fname].tolerance)
            _, okb = fields_match_gold(fname, fb, gf, size_tolerance_cm=schema.fields[fname].tolerance)
            den += 1
            ca += int(oka)
            cb += int(okb)
            bin_a.append(oka)
            bin_b.append(okb)
            per_field_bin[fname][0].append(oka)
            per_field_bin[fname][1].append(okb)
        rows_a.append((ex.patient_id, float(ca), float(den)))
        rows_b.append((ex.patient_id, float(cb), float(den)))

    overall_boot = paired_patient_bootstrap_diff(rows_a, rows_b)
    overall_mcnemar = exact_mcnemar_test(bin_a, bin_b)

    field_tests: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    for fname, (fa_list, fb_list) in per_field_bin.items():
        mc = exact_mcnemar_test(fa_list, fb_list)
        raw_pvals[fname] = mc["p_mcnemar_exact"]
        acc_a = round(sum(fa_list) / len(fa_list), 4) if fa_list else None
        acc_b = round(sum(fb_list) / len(fb_list), 4) if fb_list else None
        field_tests[fname] = {
            "acc_a": acc_a,
            "acc_b": acc_b,
            "diff_b_minus_a": round((acc_b or 0.0) - (acc_a or 0.0), 4),
            **mc,
        }
    qvals = benjamini_hochberg(raw_pvals)
    for fname, q in qvals.items():
        field_tests[fname]["q_bh_fdr"] = q

    return {
        "experiment_a": summary_a["experiment_id"],
        "experiment_b": summary_b["experiment_id"],
        "split": summary_a["dataset"]["split"],
        "prompt_a": summary_a["dataset"]["prompt_version"],
        "prompt_b": summary_b["dataset"]["prompt_version"],
        "overall_canonical_accuracy_paired_bootstrap": overall_boot,
        "overall_cell_mcnemar": overall_mcnemar,
        "macro_f1_a": summary_a["overall"]["headline"]["macro_claim_f1"],
        "macro_f1_b": summary_b["overall"]["headline"]["macro_claim_f1"],
        "macro_f1_diff_b_minus_a": round(
            (summary_b["overall"]["headline"]["macro_claim_f1"] or 0.0)
            - (summary_a["overall"]["headline"]["macro_claim_f1"] or 0.0),
            4,
        ),
        "per_field_mcnemar_with_bh_fdr": field_tests,
    }


def main(argv: list[str] | None = None) -> int:
    """Run paired A0 and B0 configs and save statistical comparison JSON."""
    parser = argparse.ArgumentParser(description="Run paired A0 vs B0 baselines.")
    parser.add_argument("--config-a", required=True, help="Model A YAML config path.")
    parser.add_argument("--config-b", required=True, help="Model B YAML config path.")
    parser.add_argument("--out", required=True, help="Output JSON path for paired comparison.")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Run uncached 2-report greedy determinism check before main runs.",
    )
    args = parser.parse_args(argv)

    cfg_a = load_yaml_config(args.config_a)
    cfg_b = load_yaml_config(args.config_b)
    validate_ab_config_parity(cfg_a, cfg_b)

    det_report = None
    if args.check_determinism:
        det_report = {
            "model_a": verify_greedy_determinism(copy.deepcopy(cfg_a), n_probe=2),
            "model_b": verify_greedy_determinism(copy.deepcopy(cfg_b), n_probe=2),
        }

    summary_a = run_experiment(cfg_a)
    summary_b = run_experiment(cfg_b)

    ds_cfg = cfg_a["dataset"]
    task = PathologyTask(
        dataset_name=str(ds_cfg.get("name", "tcga242")),
        split=str(ds_cfg.get("split", "dev_pilot")),
        prompt_version=str(ds_cfg.get("prompt_version", "v1")),
        schema_path=ds_cfg.get("schema_path"),
        start_example=int(ds_cfg.get("start_example", 0)),
        max_examples=ds_cfg.get("max_examples"),
    )
    paired = compute_paired_comparison(
        summary_a, summary_b, task.load(), schema_path=ds_cfg.get("schema_path")
    )
    if det_report is not None:
        paired["greedy_determinism"] = det_report

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(paired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(paired["overall_canonical_accuracy_paired_bootstrap"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
