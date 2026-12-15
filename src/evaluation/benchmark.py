"""External TCGA-242 scoring and saved-prediction evaluation.

The extractor-versus-gold numbers are rule performance, not an LLM result.
TCGA-242 is never written into a training file by this module.

Example:
    python -m evaluation.benchmark --config configs/eval.yaml
"""

import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from data.extract import extract_report
from data.overlap import iter_benchmark_reports
from data.schema import evidence_supported
from evaluation.extraction import score_extraction_records
from utils.config import load_config, resolve_path
from utils.logging import get_logger, write_json
from utils.version import PROJECT_VERSION

LOGGER = get_logger("benchmark")


def _gold_files(archive: zipfile.ZipFile) -> dict[str, dict]:
    gold = {}
    for name in archive.namelist():
        if "/annotations/gold/" in name and name.endswith(".json"):
            payload = json.loads(archive.read(name))
            filename = (payload.get("_meta") or {}).get("filename")
            if filename:
                gold[filename] = payload
    return gold


def _sum_nodes(nodes) -> tuple[str, int | None, int | None]:
    if not isinstance(nodes, list) or not nodes:
        return "unknown", None, None
    involved = 0
    examined = 0
    for node in nodes:
        if not isinstance(node, dict):
            return "indeterminate", None, None
        if node.get("involved") is None or node.get("examined") is None:
            return "unknown", None, None
        involved += int(node["involved"])
        examined += int(node["examined"])
    positive_status = "absent" if involved == 0 else "present"
    return positive_status, involved, examined


def map_gold(payload: dict) -> dict | None:
    """Map one Digital Registrar gold file onto the fields this project scores.

    Null gold values are unknown, including fields listed as intentional nulls.
    A false invasion flag is an explicit absent finding. Tumor size is stored
    by the benchmark in millimeters and is converted to centimeters here.
    """
    data = payload.get("cancer_data")
    if not isinstance(data, dict):
        return None
    mapped = {}
    laterality = data.get("cancer_laterality")
    mapped["laterality"] = {"status": "present", "value": str(laterality).lower()} if laterality else {"status": "unknown", "value": None}
    histology = data.get("histology")
    mapped["histology"] = {"status": "present", "value": str(histology)} if histology else {"status": "unknown", "value": None}
    if data.get("tumor_size") is None:
        mapped["tumor_size"] = {"status": "unknown", "value": None}
    else:
        mapped["tumor_size"] = {"status": "present", "value": round(float(data["tumor_size"]) / 10.0, 2)}
    for source, target in (
        ("lymphovascular_invasion", "lymphovascular_invasion"),
        ("perineural_invasion", "perineural_invasion"),
    ):
        value = data.get(source) if source in data else None
        if source not in data or value is None:
            mapped[target] = {"status": "unknown", "value": None}
        elif value is True:
            mapped[target] = {"status": "present", "value": "present"}
        elif value is False:
            mapped[target] = {"status": "absent", "value": None}
        else:
            mapped[target] = {"status": "indeterminate", "value": None}
    margins = data.get("margins")
    if isinstance(margins, list) and margins:
        flags = [item.get("margin_involved") for item in margins if isinstance(item, dict)]
        if any(flag is True for flag in flags):
            mapped["margins"] = {"status": "present", "value": "involved"}
        elif flags and all(flag is False for flag in flags):
            mapped["margins"] = {"status": "absent", "value": None}
        else:
            mapped["margins"] = {"status": "unknown", "value": None}
    else:
        mapped["margins"] = {"status": "unknown", "value": None}
    positive_status, involved, examined = _sum_nodes(data.get("regional_lymph_node"))
    if positive_status == "unknown":
        mapped["lymph_nodes_positive"] = {"status": "unknown", "value": None}
        mapped["lymph_nodes_examined"] = {"status": "unknown", "value": None}
    elif positive_status == "indeterminate":
        mapped["lymph_nodes_positive"] = {"status": "indeterminate", "value": None}
        mapped["lymph_nodes_examined"] = {"status": "indeterminate", "value": None}
    else:
        mapped["lymph_nodes_positive"] = {"status": positive_status, "value": involved}
        mapped["lymph_nodes_examined"] = {"status": "present", "value": examined}
    grade = data.get("grade")
    mapped["histologic_grade"] = (
        {"status": "present", "value": str(int(grade))} if isinstance(grade, (int, float)) and not isinstance(grade, bool) else {"status": "unknown", "value": None}
    )
    stage = data.get("pathologic_stage_group") or data.get("stage_group") or data.get("overall_stage")
    mapped["pathologic_stage"] = {"status": "present", "value": str(stage).upper()} if stage else {"status": "unknown", "value": None}
    return mapped


def _status_match(gold: dict, pred: dict) -> bool:
    return gold.get("status") == pred.get("status")


def _value_match(name: str, gold: dict, pred: dict, tolerance: float) -> bool:
    if gold.get("status") != pred.get("status"):
        return False
    if gold.get("status") in {"unknown", "absent"}:
        return True
    if name == "tumor_size":
        if gold.get("value") is None or pred.get("value") is None:
            return False
        return abs(float(gold["value"]) - float(pred["value"])) <= tolerance
    return str(gold.get("value")).lower() == str(pred.get("value")).lower()


def score_extractor_on_benchmark(config: dict) -> dict:
    """Compare the deterministic extractor with TCGA-242 expert JSON."""
    archive_path = resolve_path(config["benchmark_zip"])
    tolerance = float(config.get("size_tolerance_cm", 0.15))
    fields = [
        "laterality",
        "histology",
        "tumor_size",
        "lymphovascular_invasion",
        "perineural_invasion",
        "margins",
        "lymph_nodes_positive",
        "lymph_nodes_examined",
        "histologic_grade",
        "pathologic_stage",
    ]
    per_field = {name: {"status_correct": 0, "value_correct": 0, "n": 0} for name in fields}
    errors = []
    skipped = []
    reports = {Path(item["benchmark_path"]).name: item for item in iter_benchmark_reports(archive_path)}
    with zipfile.ZipFile(archive_path) as archive:
        gold = _gold_files(archive)
        for filename, payload in tqdm(gold.items(), desc="Scoring TCGA-242", unit="report"):
            mapped = map_gold(payload)
            report = reports.get(filename)
            if mapped is None or report is None:
                skipped.append({"filename": filename, "reason": "missing_text_or_cancer_data"})
                continue
            extraction, _rules = extract_report(report["text_normalized"])
            predicted = extraction.model_dump(mode="json")
            unsupported = evidence_supported(extraction, report["text_normalized"])
            for name in fields:
                per_field[name]["n"] += 1
                gold_field = mapped[name]
                pred_field = predicted[name]
                status_ok = _status_match(gold_field, pred_field)
                value_ok = _value_match(name, gold_field, pred_field, tolerance)
                per_field[name]["status_correct"] += int(status_ok)
                per_field[name]["value_correct"] += int(value_ok)
                if not value_ok and len(errors) < 40:
                    errors.append(
                        {
                            "filename": filename,
                            "field": name,
                            "gold": gold_field,
                            "predicted_status": pred_field.get("status"),
                            "predicted_value": pred_field.get("value"),
                            "evidence": pred_field.get("evidence"),
                            "evidence_in_report": name not in unsupported,
                        }
                    )
    rows = []
    for name, stats in per_field.items():
        rows.append(
            {
                "field": name,
                "n": stats["n"],
                "status_accuracy": 0 if not stats["n"] else stats["status_correct"] / stats["n"],
                "value_accuracy": 0 if not stats["n"] else stats["value_correct"] / stats["n"],
            }
        )
    frame = pd.DataFrame(rows)
    metrics_dir = resolve_path(config.get("metrics_dir", "results/metrics"))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metrics_dir / "tcga242_extractor_by_field.csv", index=False)
    _plot_bars(frame, metrics_dir / "tcga242_extractor_by_field.png")
    summary = {
        "project_version": PROJECT_VERSION,
        "evaluation": "deterministic_extractor_vs_tcga242_gold",
        "model_was_used": False,
        "n_gold_files": len(gold),
        "n_scored": int(frame["n"].max()) if not frame.empty else 0,
        "n_skipped": len(skipped),
        "macro_status_accuracy": float(frame["status_accuracy"].mean()) if not frame.empty else 0.0,
        "macro_value_accuracy": float(frame["value_accuracy"].mean()) if not frame.empty else 0.0,
        "per_field": rows,
        "error_examples": errors,
        "skipped": skipped,
        "size_unit_assumption": "TCGA-242 tumor_size is treated as millimeters and divided by 10.",
        "histology_note": "Gold histology codes and the extractor's free-text phrases often differ, so histology value accuracy is expected to be low.",
    }
    write_json(metrics_dir / "tcga242_extractor.json", summary)
    LOGGER.info(
        "TCGA-242 extractor macro status accuracy %.3f",
        summary["macro_status_accuracy"],
    )
    return summary


def score_prediction_file(path: Path) -> dict:
    """Score a saved extraction prediction file if one exists."""
    from utils.io import iter_jsonl

    records = list(iter_jsonl(path))
    return score_extraction_records(records)


def _plot_bars(frame: pd.DataFrame, path: Path) -> None:
    """Save a bar chart of per-field value accuracy."""
    if frame.empty:
        return
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(frame["field"], frame["value_accuracy"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Value accuracy")
    axis.set_title("Deterministic extractor vs TCGA-242 gold")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Score the extractor on TCGA-242.")
    parser.add_argument("--config", default="configs/eval.yaml")
    args = parser.parse_args()
    summary = score_extractor_on_benchmark(load_config(args.config))
    print(json.dumps({"macro_status_accuracy": summary["macro_status_accuracy"], "n_scored": summary["n_scored"]}))


if __name__ == "__main__":
    main()
