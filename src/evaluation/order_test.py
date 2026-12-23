"""Does the ORDER of "check the evidence" and "vote" matter for extraction?

All arms read the SAME saved samples per report (greedy + 5 temperature samples written by
`training.self_consistency`), the same deterministic verifier and the same scorer
(`evaluation.eval_v3.score_extraction` semantics), so any difference comes from the order alone.

Arms (field-level, 13 fields):
  greedy             the greedy answer (1 LM call)
  plain_vote         majority vote over all ballots, no evidence check
  check_then_vote    every ballot is verified BEFORE it is counted (weights 1 / .5 / 0)  [= v3 vote5]
  vote_then_check    plain vote first; the winning claim must then have a verified quote among its
                     voters, otherwise the field is abstained (final verify + abstain)
  vote_gate_check    plain vote first; accept the winner unchecked if its share >= tau (picked on dev),
                     otherwise run check_then_vote for that field ("check only when the vote splits")
  escalate_field     verify the greedy answer first; only fields that fail are re-decided by
                     check_then_vote (S8-style "check, then escalate to voting")
  escalate_report    same, but the whole report escalates if ANY greedy field fails (or parse fails)

LM calls per report: greedy 1; voting arms 6; escalate arms 1 if the greedy answer is clean else 6.
The verifier is deterministic and costs milliseconds, so "how many LM calls" is the real cost.

Protocol: tau is chosen on the dev half; the final half is scored once with that value.

Example:
    PYTHONPATH=src .venv/bin/python -m evaluation.order_test --config configs/v3/order_test.yaml   # all seeds in the config
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm import tqdm

from data.compact_targets import COMPACT_FIELDS, render_compact
from data.extract import normalize_report_text
from data.extract_v2 import extract_report_v2
from evaluation.eval_retrieval_extraction import FIELDS as SCORE_FIELDS
from evaluation.eval_v3 import load_split_cases, parse_extraction_any, score_extraction, value_match_v3
from training.self_consistency import _context_of, _parse_samples_extraction, _value_key
from utils.config import load_config, resolve_path
from utils.io import iter_jsonl
from verification.verifier import verify_extraction_bundle, verify_field_extraction

UNKNOWN = {"status": "unknown", "value": None, "evidence": None}
UNKNOWN_KEY = ("unknown", "")
FIELDS = tuple(COMPACT_FIELDS)          # 13 fields the model emits and the vote decides
# the scorer / gold cover the 10 SCORE_FIELDS (grade, size, nodes, margins, LVI, PNI, stage, laterality, histology)
BASE_ARMS = ["greedy", "plain_vote", "check_then_vote", "vote_then_check", "escalate_field", "escalate_report"]


# ----------------------------------------------------------------------------- ballots
def build_ballots(row: dict) -> list[dict | None]:
    """Parse every saved sample into per-field ballots (key, candidate, verifier_status).

    ballots[0] is the greedy answer. A sample that does not parse is None (it casts no vote,
    exactly like `vote_extraction`). The verifier checks each claim against the CueTrim context.
    """
    ctx = _context_of(row["prompt"])
    v2 = extract_report_v2(normalize_report_text(ctx))   # computed once per report, reused for every ballot
    out: list[dict | None] = []
    for payload in _parse_samples_extraction(row["samples"]):
        if payload is None:
            out.append(None)
            continue
        per: dict[str, tuple] = {}
        for f in FIELDS:
            cand = payload.get(f) if isinstance(payload.get(f), dict) else dict(UNKNOWN)
            key = _value_key(f, cand)
            vs = "abstained" if key[0] == "unknown" else verify_field_extraction(f, cand, ctx, v2_result=v2).verifier_status
            per[f] = (key, cand, vs)
        out.append(per)
    return out


# ----------------------------------------------------------------------------- decision rules
def tally(field: str, ballots: list[dict | None], weight_fn) -> tuple[tuple, float, tuple | None]:
    """Weighted vote for one field. Returns (winning key, share of total weight, (weight, cand, vstatus))."""
    score: dict[tuple, float] = defaultdict(float)
    best: dict[tuple, tuple] = {}
    for b in ballots:
        if b is None:
            continue
        key, cand, vs = b[field]
        w = weight_fn(vs)
        score[key] += w
        if key not in best or w > best[key][0]:
            best[key] = (w, cand, vs)
    total = sum(score.values())
    if not score or total <= 0:
        return UNKNOWN_KEY, 0.0, None
    key, s = max(score.items(), key=lambda kv: kv[1])
    return key, s / total, best[key]


def decide(key: tuple, share: float, best: tuple | None, min_agreement: float) -> dict:
    """Turn a tally into a candidate; a claim below `min_agreement` becomes unknown."""
    if best is None or key[0] == "unknown" or share < min_agreement:
        return dict(UNKNOWN)
    return best[1]


def field_decisions(ballots: list[dict | None], cfg: dict, tau: float) -> tuple[dict[str, dict[str, dict]], dict[str, int]]:
    """Apply every arm to one report. Returns ({arm: {field: candidate}}, {arm: LM calls})."""
    w = cfg["weights"]
    ev_w = {"verified": w["verified"], "unverifiable": w["unverifiable"], "rejected": w["rejected"], "abstained": w["abstain"]}
    ev_fn = lambda vs: float(ev_w.get(vs, w["rejected"]))   # noqa: E731  (evidence-weighted ballot)
    plain_fn = lambda vs: 1.0                                # noqa: E731  (every ballot counts once)
    min_a = float(cfg["min_agreement"])
    n_calls = len(ballots)
    greedy = ballots[0]
    arms: dict[str, dict[str, dict]] = {a: {} for a in BASE_ARMS}
    arms.update({f"vote_gate_check@{t}": {} for t in cfg["tau_grid"]})
    flagged_any = greedy is None   # a greedy answer that does not parse always escalates
    for f in FIELDS:
        ck, cs, cb = tally(f, ballots, ev_fn)
        cv = decide(ck, cs, cb, min_a)                       # check -> vote
        pk, ps, pb = tally(f, ballots, plain_fn)
        pv = decide(pk, ps, pb, min_a)                       # plain vote
        if pk[0] != "unknown" and ps >= min_a:               # vote -> check: need a verified voter for the winner
            ver = next((b[f][1] for b in ballots if b is not None and b[f][0] == pk and b[f][2] == "verified"), None)
            vc = ver if ver is not None else dict(UNKNOWN)
        else:
            vc = dict(UNKNOWN)
        g_key, g_cand, g_vs = greedy[f] if greedy else (UNKNOWN_KEY, dict(UNKNOWN), "abstained")
        flagged = g_key[0] != "unknown" and g_vs != "verified"
        flagged_any = flagged_any or flagged
        arms["greedy"][f] = g_cand if greedy else dict(UNKNOWN)
        arms["plain_vote"][f] = pv
        arms["check_then_vote"][f] = cv
        arms["vote_then_check"][f] = vc
        arms["escalate_field"][f] = cv if (flagged or greedy is None) else g_cand
        for t in cfg["tau_grid"]:
            arms[f"vote_gate_check@{t}"][f] = pv if ps >= float(t) else cv   # confident vote: accept unchecked; split vote: check
    arms["escalate_report"] = dict(arms["check_then_vote"]) if flagged_any else dict(arms["greedy"])
    calls = {a: n_calls for a in arms}
    calls["greedy"] = 1
    calls["escalate_field"] = n_calls if flagged_any else 1
    calls["escalate_report"] = n_calls if flagged_any else 1
    return arms, calls


# ----------------------------------------------------------------------------- scoring
def report_counts(case: dict, output: str, tol: float) -> dict[str, dict]:
    """Per-field outcome of one rendered output, mirroring `score_extraction` (raw + verified)."""
    cands, _ = parse_extraction_any(output)
    cands = cands or {f: {"status": "unknown", "value": None} for f in SCORE_FIELDS}
    ver = verify_extraction_bundle(cands, case["text"])
    res = {}
    for f in SCORE_FIELDS:
        g = case["gold"][f]
        known = g.get("status") in {"present", "absent"}
        v_claim = ver[f].verifier_status == "verified"
        pred = {"status": ver[f].status.value, "value": ver[f].value} if v_claim else {"status": "unknown", "value": None}
        res[f] = {"known": known, "v_claim": v_claim, "ok": bool(v_claim and known and value_match_v3(f, g, pred, tol)),
                  "raw_claim": cands[f]["status"] != "unknown"}
    return res


def counts_vector(per_field: dict[str, dict]) -> list[int]:
    """[correct, verified claims, known, hallucinated raw claims, gold-unknown fields]."""
    return [sum(v["ok"] for v in per_field.values()), sum(v["v_claim"] for v in per_field.values()),
            sum(v["known"] for v in per_field.values()), sum(v["raw_claim"] and not v["known"] for v in per_field.values()),
            sum(not v["known"] for v in per_field.values())]


def metrics_from(vec) -> dict[str, float | None]:
    """Verified precision / recall / F1 and raw hallucination rate from summed counts."""
    c, cl, k, h, u = [float(x) for x in vec]
    p = c / cl if cl else 0.0
    r = c / k if k else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "hallucination": round(h / u, 4) if u else None}


def f1_vec(m: np.ndarray) -> np.ndarray:
    """Vectorised F1 for an (n_boot, 5) array of summed counts."""
    c, cl, k = m[:, 0], m[:, 1], m[:, 2]
    p = np.divide(c, cl, out=np.zeros_like(c, dtype=float), where=cl > 0)
    r = np.divide(c, k, out=np.zeros_like(c, dtype=float), where=k > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def bootstrap(pat_vecs: dict[str, np.ndarray], n: int, seed: int, pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Patient-cluster bootstrap: F1 CI per arm and paired F1 difference (A - B) per pair."""
    arms = list(pat_vecs)
    n_pat = pat_vecs[arms[0]].shape[0]
    idx = np.random.default_rng(seed).integers(0, n_pat, size=(n, n_pat))
    boots = {a: f1_vec(pat_vecs[a][idx].sum(axis=1)) for a in arms}
    out: dict[str, Any] = {"f1_ci95": {a: [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)] for a, b in boots.items()}, "paired": {}}
    for a, b in pairs:
        if a in boots and b in boots:
            d = boots[a] - boots[b]
            out["paired"][f"{a} - {b}"] = {"diff_f1": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                                            "p_a_better": round(float((d > 0).mean()), 3), "p_tie_or_worse": round(float((d <= 0).mean()), 3)}
    return out


# ----------------------------------------------------------------------------- one split
def run_split(split: str, cfg: dict, ev_cfg: dict, tau: float | None, pairs: list[tuple[str, str]], seed: int) -> dict[str, Any]:
    """Score every arm on one split. If `tau` is None the best tau on this split is returned (dev)."""
    tol = float(ev_cfg.get("size_tolerance_cm", 0.15))
    cases = {str(c["report_id"]): c for c in load_split_cases(ev_cfg, split)}
    rows = [r for r in iter_jsonl(resolve_path(cfg["samples"][split].format(seed=seed))) if str(r["report_id"]) in cases]
    grid_tau = tau if tau is not None else float(cfg["tau_grid"][0])
    per_arm_counts: dict[str, dict[str, list[int]]] = defaultdict(dict)   # arm -> rid -> vec
    per_arm_field: dict[str, dict[str, dict]] = defaultdict(dict)
    per_arm_keys: dict[str, dict[str, dict]] = defaultdict(dict)
    arm_out: dict[str, dict[str, str]] = defaultdict(dict)
    calls_sum: dict[str, int] = defaultdict(int)
    matches_saved = 0
    for row in tqdm(rows, desc=f"seed{seed} {split}: ballots + arms + scoring", unit="report"):
        rid = str(row["report_id"])
        arms, calls = field_decisions(build_ballots(row), cfg, grid_tau)
        for arm, cand_map in arms.items():
            out = render_compact({f: cand_map[f] for f in FIELDS})
            arm_out[arm][rid] = out
            pf = report_counts(cases[rid], out, tol)
            per_arm_field[arm][rid] = pf
            per_arm_counts[arm][rid] = counts_vector(pf)
            per_arm_keys[arm][rid] = {f: _value_key(f, cand_map[f]) for f in SCORE_FIELDS}
            calls_sum[arm] += calls[arm]
        matches_saved += int(arm_out["check_then_vote"][rid].strip() == (row.get("output") or "").strip())
    rids = sorted(per_arm_counts["greedy"])
    pids = {rid: str(cases[rid].get("patient_id") or rid) for rid in rids}
    uniq = sorted(set(pids.values()))
    result: dict[str, Any] = {"n_reports": len(rids), "n_patients": len(uniq), "arms": {}, "sanity": {}}
    for arm in per_arm_counts:
        result["arms"][arm] = {**metrics_from(np.sum([per_arm_counts[arm][r] for r in rids], axis=0)), "lm_calls_per_report": round(calls_sum[arm] / len(rids), 2)}
    # sanity: my re-implementation vs the shipped scorer and vs the saved vote output
    for arm in ("greedy", "check_then_vote"):
        shipped = score_extraction(list(cases[r] for r in rids), {r: {"output": arm_out[arm][r]} for r in rids}, tol)["verified"]["f1"]
        result["sanity"][f"{arm}_f1_matches_eval_v3"] = bool(abs(shipped - result["arms"][arm]["f1"]) < 1e-3)
    result["sanity"]["check_then_vote_equals_saved_output_frac"] = round(matches_saved / len(rids), 3)
    # tau selection (dev) or application (final)
    taus = [float(t) for t in cfg["tau_grid"]]
    chosen = tau if tau is not None else max(taus, key=lambda t: (result["arms"][f"vote_gate_check@{t}"]["f1"], t))
    result["tau"] = chosen
    for arm in list(per_arm_counts):
        if arm.startswith("vote_gate_check@") and float(arm.split("@")[1]) == chosen:
            for d in (per_arm_counts, per_arm_field, per_arm_keys, arm_out, result["arms"]):
                d["vote_gate_check"] = d[arm]
    # bootstrap + per-field wins/losses
    pat_vecs = {}
    for arm in per_arm_counts:
        pv = np.zeros((len(uniq), 5))
        for r in rids:
            pv[uniq.index(pids[r])] += np.array(per_arm_counts[arm][r])
        pat_vecs[arm] = pv
    bs = bootstrap(pat_vecs, int(cfg["bootstrap"]["n"]), int(cfg["bootstrap"]["seed"]), pairs)
    for arm, ci in bs["f1_ci95"].items():
        result["arms"][arm]["f1_ci95"] = ci
    result["paired"] = bs["paired"]
    result["disagreements"], result["examples"] = {}, {}
    for a, b in pairs:
        if a not in per_arm_field or b not in per_arm_field:
            continue
        dis = defaultdict(int)
        ex = []
        for r in rids:
            for f in SCORE_FIELDS:
                fa, fb = per_arm_field[a][r][f], per_arm_field[b][r][f]
                ka, kb = per_arm_keys[a][r][f], per_arm_keys[b][r][f]
                if ka != kb:
                    dis["fields_differ"] += 1
                dis["only_a_correct"] += int(fa["ok"] and not fb["ok"])
                dis["only_b_correct"] += int(fb["ok"] and not fa["ok"])
                dis["only_a_wrong_claim"] += int(fa["v_claim"] and not fa["ok"] and not (fb["v_claim"] and not fb["ok"]))
                dis["only_b_wrong_claim"] += int(fb["v_claim"] and not fb["ok"] and not (fa["v_claim"] and not fa["ok"]))
                if ka != kb and fa["ok"] != fb["ok"] and len(ex) < 6:
                    g = cases[r]["gold"][f]
                    ex.append({"report_id": r, "field": f, "gold": f"{g.get('status')}={g.get('value')}", a: str(ka), b: str(kb)})
        result["disagreements"][f"{a} vs {b}"] = dict(dis)
        result["examples"][f"{a} vs {b}"] = ex
    result["_arm_out"] = arm_out
    return result


# ----------------------------------------------------------------------------- report
def write_report(res: dict[str, dict], path: Path, seed: int) -> None:
    """Markdown summary: per-split arm table, paired differences, disagreements."""
    L = [f"# Order test: evidence check vs vote (v3 seed{seed}, extraction)", ""]
    for split, r in res.items():
        L += [f"## {split}  (n={r['n_reports']} reports, {r['n_patients']} patients; tau={r['tau']})", "",
              "| arm | verified F1 | 95% CI | precision | recall | hallucination | LM calls/report |", "|---|---|---|---|---|---|---|"]
        for arm, m in r["arms"].items():
            if arm.startswith("vote_gate_check@"):
                continue
            ci = m.get("f1_ci95", ["", ""])
            L.append(f"| {arm} | {m['f1']} | {ci[0]}..{ci[1]} | {m['precision']} | {m['recall']} | {m['hallucination']} | {m['lm_calls_per_report']} |")
        L += ["", "tau grid (vote_gate_check): " + ", ".join(f"{a.split('@')[1]}: {m['f1']}" for a, m in r["arms"].items() if a.startswith("vote_gate_check@")), "",
              "Paired F1 difference (A - B, patient bootstrap):", "", "| pair | diff | 95% CI | P(A>B) |", "|---|---|---|---|"]
        for k, v in r["paired"].items():
            L.append(f"| {k} | {v['diff_f1']:+} | {v['ci95'][0]}..{v['ci95'][1]} | {v['p_a_better']} |")
        L += ["", "Field-level disagreements:", ""]
        for k, v in r["disagreements"].items():
            L.append(f"- {k}: {v}")
        L += ["", f"sanity: {r['sanity']}", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def summarize(all_res: dict[int, dict[str, dict]], pairs: list[tuple[str, str]], path: Path) -> None:
    """Across-seed summary: mean +- sd of F1 per arm, and per-pair paired difference per seed."""
    seeds = sorted(all_res)
    L = [f"# Order test across seeds {seeds} (v3 extraction, verified F1)", "",
         "Each seed = a different trained adapter; tau picked on that seed's dev half. Same reports in every seed, so seeds are not independent samples of reports.", ""]
    for split in ("dev", "final"):
        arms = [a for a in all_res[seeds[0]][split]["arms"] if "@" not in a]
        L += [f"## {split}", "", "| arm | " + " | ".join(f"seed{s}" for s in seeds) + " | mean | sd | LM calls |", "|---|" + "---|" * (len(seeds) + 3)]
        for a in arms:
            v = [all_res[s][split]["arms"][a]["f1"] for s in seeds]
            L.append(f"| {a} | " + " | ".join(f"{x:.4f}" for x in v) + f" | {np.mean(v):.4f} | {np.std(v, ddof=1):.4f} | {np.mean([all_res[s][split]['arms'][a]['lm_calls_per_report'] for s in seeds]):.2f} |")
        L += ["", "Paired F1 difference A - B (per seed; `*` = 95% patient-bootstrap CI excludes 0):", "",
              "| pair | " + " | ".join(f"seed{s}" for s in seeds) + " | mean diff | seeds A better / worse / unclear |", "|---|" + "---|" * (len(seeds) + 2)]
        for a, b in pairs:
            key = f"{a} - {b}"
            ds = [all_res[s][split]["paired"].get(key) for s in seeds]
            if any(d is None for d in ds):
                continue
            cells = [f"{d['diff_f1']:+.4f}{'*' if d['ci95'][0] > 0 or d['ci95'][1] < 0 else ''}" for d in ds]
            better = sum(d["ci95"][0] > 0 for d in ds)
            worse = sum(d["ci95"][1] < 0 for d in ds)
            L.append(f"| {key} | " + " | ".join(cells) + f" | {np.mean([d['diff_f1'] for d in ds]):+.4f} | {better} / {worse} / {len(ds) - better - worse} |")
        L += [""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    """For each seed: dev (pick tau) then final (apply tau); write per-seed outputs and an across-seed summary."""
    ap = argparse.ArgumentParser(description="Order test: evidence check vs vote.")
    ap.add_argument("--config", default="configs/v3/order_test.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="Override the seeds in the config (e.g. --seeds 42 137).")
    args = ap.parse_args()
    cfg = load_config(resolve_path(args.config))
    if args.seeds:
        cfg["seeds"] = args.seeds
    ev_cfg = load_config(resolve_path(cfg["eval_config"]))
    pairs = [tuple(p) for p in cfg["pairs"]]
    out_root = resolve_path(cfg["out_dir"])
    all_res: dict[int, dict[str, dict]] = {}
    for seed in cfg["seeds"]:
        out_dir = out_root / f"seed{seed}"
        (out_dir / "preds").mkdir(parents=True, exist_ok=True)
        res = {"dev": run_split("dev", cfg, ev_cfg, None, pairs, seed)}
        res["final"] = run_split("final", cfg, ev_cfg, res["dev"]["tau"], pairs, seed)
        for split, r in res.items():
            for arm, outs in r.pop("_arm_out").items():
                if "@" in arm:
                    continue
                with (out_dir / "preds" / f"{split}_{arm}.jsonl").open("w", encoding="utf-8") as fh:
                    for rid, o in outs.items():
                        fh.write(json.dumps({"report_id": rid, "task": "extraction", "output": o}, ensure_ascii=False) + "\n")
        (out_dir / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        write_report(res, out_dir / "report.md", seed)
        all_res[seed] = res
    (out_root / "config_used.yaml").write_text(yaml.safe_dump({**cfg, "tau_chosen_on_dev": {s: r["dev"]["tau"] for s, r in all_res.items()}}, sort_keys=False), encoding="utf-8")
    summarize(all_res, pairs, out_root / "summary.md")
    print(f"wrote {out_root}/summary.md")


if __name__ == "__main__":
    main()
