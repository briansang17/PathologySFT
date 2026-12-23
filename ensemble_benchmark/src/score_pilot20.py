"""Score the 20-report dev pilot across the 4 base SLMs (+ rules_v2 reference)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ensemble_benchmark.src.metrics import score_predictions
from ensemble_benchmark.src.normalize import NormalizedField, normalize_field_entry, normalize_gold_record, parse_strict_json
from ensemble_benchmark.src.phase3_baselines_and_power import _load_compact_preds
from ensemble_benchmark.src.prompts import SCORED_FIELDS
from ensemble_benchmark.src.voting import pairwise_disagreement_matrix, vote_record
from evaluation.narrative_tasks import load_cases
from evaluation.tcga242_split import filter_cases_by_split, load_tcga242_split


def _lenient_json_parse(raw: str) -> tuple[bool, dict[str, NormalizedField]]:
    t = raw.strip()
    if "```" in t:
        s = t.find("{")
        e = t.rfind("}")
        if s != -1 and e > s:
            t = t[s : e + 1]
    else:
        s = t.find("{")
        e = t.rfind("}")
        if s != -1 and e > s:
            t = t[s : e + 1]
    try:
        obj = json.loads(t)
        if not isinstance(obj, dict):
            return False, {f: NormalizedField("invalid", None) for f in SCORED_FIELDS}
    except Exception:
        return False, {f: NormalizedField("invalid", None) for f in SCORED_FIELDS}
    out = {}
    for f in SCORED_FIELDS:
        if f in obj:
            out[f] = normalize_field_entry(f, obj[f])
        else:
            out[f] = NormalizedField("unknown", None)
    return True, out


def main() -> None:
    cases = load_cases({"benchmark_zip": "data/raw/tcga242.zip"})
    split = load_tcga242_split("data/splits/tcga242_split_v1.json")
    dev20 = sorted(filter_cases_by_split(cases, split, "dev"), key=lambda x: x["report_id"])[:20]
    rids = [c["report_id"] for c in dev20]
    golds = [normalize_gold_record(c["gold"]) for c in dev20]

    model_files = {
        "gemma3_1b_base": ROOT / "ensemble_benchmark/results/raw/pilot20_gemma3_1b_base_P1.jsonl",
        "qwen25_15b_base": ROOT / "ensemble_benchmark/results/raw/pilot20_qwen25_15b_base_P1.jsonl",
        "llama32_1b_base": ROOT / "ensemble_benchmark/results/raw/pilot20_llama32_1b_base_P1.jsonl",
        "qwen25_3b_base": ROOT / "ensemble_benchmark/results/raw/pilot20_qwen25_3b_base_P1.jsonl",
    }

    summary = {}
    strict_preds_all = {}
    lenient_preds_all = {}
    for name, path in model_files.items():
        if not path.exists():
            print(f"MISSING: {path}")
            continue
        by_id = {json.loads(line)["report_id"]: json.loads(line) for line in path.open() if line.strip()}
        sp, lp, sv, lv, lats, toks = [], [], [], [], [], []
        for rid in rids:
            rec = by_id.get(rid)
            if rec is None:
                sp.append({f: NormalizedField("invalid", None) for f in SCORED_FIELDS})
                lp.append({f: NormalizedField("invalid", None) for f in SCORED_FIELDS})
                sv.append(False); lv.append(False); lats.append(0.0); toks.append(0)
                continue
            raw = rec.get("raw_output", "")
            ok_s, nf_s, _ = parse_strict_json(raw)
            ok_l, nf_l = _lenient_json_parse(raw)
            sp.append(nf_s); lp.append(nf_l)
            sv.append(ok_s); lv.append(ok_l)
            lats.append(float(rec.get("latency_sec", 0.0)))
            toks.append(int(rec.get("total_tokens", 0)))
        ms = score_predictions(sp, golds, json_valid_flags=sv, latencies=lats, tokens=toks)
        ml = score_predictions(lp, golds, json_valid_flags=lv, latencies=lats, tokens=toks)
        summary[name] = {
            "n_done": sum(1 for rid in rids if rid in by_id),
            "strict_json_valid": ms["json_validity_rate"],
            "strict_macro_f1": ms["macro_f1"],
            "lenient_json_valid": ml["json_validity_rate"],
            "lenient_macro_f1": ml["macro_f1"],
            "lenient_bal_acc": ml["balanced_accuracy_categorical"],
            "lenient_halluc_rate": ml["hallucination_rate"],
            "latency_mean_sec": ms["latency_mean_sec"],
            "latency_p95_sec": ms["latency_p95_sec"],
            "tokens_mean": ms["tokens_mean"],
        }
        strict_preds_all[name] = sp
        lenient_preds_all[name] = lp

    # Add rules_v2 reference on the same 20 dev reports
    r_preds, r_valid = _load_compact_preds(ROOT / "results/v3/preds/dev_ext_rules_v2.jsonl", rids)
    rm = score_predictions(r_preds, golds, json_valid_flags=r_valid)
    summary["rules_v2_ref"] = {
        "n_done": 20,
        "strict_json_valid": None,
        "strict_macro_f1": None,
        "lenient_json_valid": rm["json_validity_rate"],
        "lenient_macro_f1": rm["macro_f1"],
        "lenient_bal_acc": rm["balanced_accuracy_categorical"],
        "lenient_halluc_rate": rm["hallucination_rate"],
        "latency_mean_sec": 0.01,
        "latency_p95_sec": 0.01,
        "tokens_mean": 0,
    }

    # Preview E3 (4 base SLMs majority, lenient parse) & E3_hybrid (+ rules_v2)
    slm_keys = [k for k in model_files if k in lenient_preds_all]
    if len(slm_keys) >= 2:
        e3_preds = [{f: vr[f].prediction for f in SCORED_FIELDS} for vr in (vote_record([lenient_preds_all[k][i] for k in slm_keys], primary_idx=0) for i in range(20))]
        e3m = score_predictions(e3_preds, golds)
        dis = pairwise_disagreement_matrix([lenient_preds_all[k] for k in slm_keys])
        summary["E3_4slm_majority_lenient_preview"] = {
            "lenient_macro_f1": e3m["macro_f1"],
            "lenient_bal_acc": e3m["balanced_accuracy_categorical"],
            "lenient_halluc_rate": e3m["hallucination_rate"],
            "mean_pairwise_disagreement": round(float(dis[np.triu_indices(len(slm_keys), 1)].mean()), 4),
        }
        hyb_preds = [{f: vr[f].prediction for f in SCORED_FIELDS} for vr in (vote_record([lenient_preds_all[k][i] for k in slm_keys] + [r_preds[i]], primary_idx=len(slm_keys)) for i in range(20))]
        hm = score_predictions(hyb_preds, golds)
        summary["E3_hybrid_4slm_plus_rules_preview"] = {
            "lenient_macro_f1": hm["macro_f1"],
            "lenient_bal_acc": hm["balanced_accuracy_categorical"],
            "lenient_halluc_rate": hm["hallucination_rate"],
        }

    out = ROOT / "ensemble_benchmark/results/pilot20_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {out}")
    print("\n=== PILOT 20 SUMMARY (dev[:20]) ===")
    for k, v in summary.items():
        if "latency_mean_sec" in v:
            print(f"  {k:22s} n={v['n_done']:2d}  strict_OK={str(v['strict_json_valid']):>5s}  strict_F1={str(v['strict_macro_f1']):>6s}  len_OK={v['lenient_json_valid']:.2f}  len_F1={v['lenient_macro_f1']:.4f}  halluc={v['lenient_halluc_rate']:.3f}  lat={v['latency_mean_sec']:.1f}s")
        else:
            print(f"  {k:36s} len_F1={v['lenient_macro_f1']:.4f}  bal_acc={v['lenient_bal_acc']:.4f}  halluc={v['lenient_halluc_rate']:.3f}")


if __name__ == "__main__":
    main()
