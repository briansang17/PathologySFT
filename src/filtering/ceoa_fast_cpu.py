"""Fast, mathematically equivalent CPU-only 3-phase runner for CEOA.

Why 3 subprocess phases?
- Importing `lightgbm` (used only by Model C prioritizer) in the same process as
  PyTorch on macOS arm64 triggers OpenMP deadlocks unless `OMP_NUM_THREADS=1`.
- Isolating Model A (BioClinicalBERT) and Model B (MiniLM-L6) inference into a
  clean subprocess that NEVER imports `lightgbm` allows safe 4-thread CPU PyTorch
  (`torch.set_num_threads(4)`) plus length-sorted dynamic batch padding (~8x-10x
  speedup on CPU with zero numerical approximation and zero GPU/MPS usage).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


def _preprocess_phase(
    pairs_path: Path,
    tmp_dir: Path,
    ceoa_root: Path,
    ceoa_config: Path,
) -> None:
    """Phase 1 (OMP_NUM_THREADS=1): preprocess reports, build metadata & focused contexts."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root_str = str(ceoa_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    import torch

    torch.set_num_threads(1)
    from src.inference.auditor import CEOAuditor
    from src.models.coverage_model import build_focused_summary_context
    from src.models.salience_model import SalienceMetadataEncoder

    auditor = CEOAuditor(config_path=ceoa_config.resolve(), low_memory_mode=True)
    use_partial = auditor.salience_ckpt_partial.exists()
    sal_ckpt = auditor.salience_ckpt_partial if use_partial else auditor.salience_ckpt_frozen
    sal_payload = torch.load(sal_ckpt, map_location="cpu", weights_only=False)
    cov_payload = torch.load(auditor.coverage_ckpt, map_location="cpu", weights_only=False)
    meta_enc = SalienceMetadataEncoder(**sal_payload["meta_config"])

    items = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Deduplicate reports so shared dev/final evaluation reports are preprocessed & salience-scored once
    unique_reports: dict[str, int] = {}
    frames = []
    report_sent_spans: list[tuple[int, int]] = []
    all_source_sentences: list[str] = []
    meta_parts: list[np.ndarray] = []

    pair_report_idx: list[int] = []
    cov_src: list[str] = []
    cov_sum: list[str] = []
    pair_cov_spans: list[tuple[int, int]] = []

    for rec in tqdm(items, desc="CEOA preprocess", unit="pair"):
        rep_text = rec["report_text"]
        if rep_text not in unique_reports:
            r_idx = len(frames)
            unique_reports[rep_text] = r_idx
            df = auditor.preprocess_report(rep_text)
            frames.append(df)
            s0 = len(all_source_sentences)
            if not df.empty:
                sents = df["source_sentence"].tolist()
                all_source_sentences.extend(sents)
                meta_parts.append(meta_enc.transform(df))
            report_sent_spans.append((s0, len(all_source_sentences)))
        else:
            r_idx = unique_reports[rep_text]
            df = frames[r_idx]
        pair_report_idx.append(r_idx)

        c0 = len(cov_src)
        if not df.empty:
            summary_txt = rec["summary"]
            for s in df["source_sentence"].tolist():
                cov_src.append(s)
                cov_sum.append(build_focused_summary_context(s, summary_txt))
        pair_cov_spans.append((c0, len(cov_src)))

    meta_feats = np.vstack(meta_parts).astype(np.float32) if meta_parts else np.zeros((0, meta_enc.output_dim), dtype=np.float32)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    np.save(tmp_dir / "meta_feats.npy", meta_feats)
    bundle = {
        "items_meta": [{k: v for k, v in rec.items() if k != "report_text"} for rec in items],
        "frames": frames,
        "pair_report_idx": pair_report_idx,
        "report_sent_spans": report_sent_spans,
        "all_source_sentences": all_source_sentences,
        "cov_src": cov_src,
        "cov_sum": cov_sum,
        "pair_cov_spans": pair_cov_spans,
        "sal_ckpt": str(sal_ckpt),
        "use_partial": use_partial,
        "cov_ckpt": str(auditor.coverage_ckpt),
        "sal_thresh": float(auditor.cfg["salience_model"]["salience_threshold"]),
        "sal_backbone": str(sal_payload["backbone_name"]),
        "sal_max_len": int(sal_payload.get("max_length", 96)),
        "cov_backbone": str(cov_payload["backbone_name"]),
        "cov_max_len": int(cov_payload.get("max_length", 256)),
    }
    with (tmp_dir / "bundle.pkl").open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _build_salience_head(nn_mod, embed_dim: int, meta_dim: int, hidden_dim: int, dropout: float):
    """Exact mirror of CEOA SalienceClassificationHead state_dict layout (`net.*`)."""
    mid_dim = max(64, hidden_dim // 2)

    class _Head(nn_mod.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn_mod.Sequential(
                nn_mod.Linear(embed_dim + meta_dim, hidden_dim),
                nn_mod.LayerNorm(hidden_dim),
                nn_mod.GELU(),
                nn_mod.Dropout(dropout),
                nn_mod.Linear(hidden_dim, mid_dim),
                nn_mod.LayerNorm(mid_dim),
                nn_mod.GELU(),
                nn_mod.Dropout(dropout * 0.5),
                nn_mod.Linear(mid_dim, 1),
            )

        def forward(self, text_emb, meta_feats):
            x = torch.cat([text_emb, meta_feats], dim=-1) if meta_feats.shape[1] > 0 else text_emb
            return self.net(x).squeeze(-1)

    return _Head()


def _materialize(model, torch_mod):
    """Clone mmap-backed safetensors weights/buffers into contiguous RAM for macOS arm64 stability."""
    with torch_mod.no_grad():
        for p in model.parameters():
            p.data = p.data.contiguous().clone()
        for b in model.buffers():
            b.data = b.data.contiguous().clone()
    return model


def _infer_phase(tmp_dir: Path, batch_size: int = 64, num_threads: int = 4) -> None:
    """Phase 2 (CPU 4-thread PyTorch WITHOUT lightgbm): run length-sorted Model A + Model B."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    global torch
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(1, int(num_threads)))
    dev = torch.device("cpu")

    with (tmp_dir / "bundle.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    meta_feats = np.load(tmp_dir / "meta_feats.npy")

    # ---- Model A: Salience ----
    all_sents: list[str] = bundle["all_source_sentences"]
    n_sal = len(all_sents)
    sal_probs = np.zeros(n_sal, dtype=np.float32)
    if n_sal > 0:
        sal_payload = torch.load(bundle["sal_ckpt"], map_location="cpu", weights_only=False)
        backbone = bundle["sal_backbone"]
        sal_tok = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
        encoder = _materialize(AutoModel.from_pretrained(backbone, local_files_only=True), torch).to(dev)
        embed_dim = int(encoder.config.hidden_size)
        head = _build_salience_head(
            nn,
            embed_dim=embed_dim,
            meta_dim=int(meta_feats.shape[1]),
            hidden_dim=int(sal_payload["hidden_dim"]),
            dropout=float(sal_payload["dropout"]),
        ).to(dev)

        if bundle["use_partial"]:
            enc_sd = {k[len("encoder.") :]: v.contiguous().clone() for k, v in sal_payload["state_dict"].items() if k.startswith("encoder.")}
            head_sd = {k[len("head.") :]: v.contiguous().clone() for k, v in sal_payload["state_dict"].items() if k.startswith("head.")}
            encoder.load_state_dict(enc_sd)
            head.load_state_dict(head_sd)
        else:
            head.load_state_dict({k: v.contiguous().clone() for k, v in sal_payload["state_dict"].items()})
        encoder.eval()
        head.eval()

        tok_lens = [len(ids) for ids in sal_tok(all_sents, padding=False, truncation=True, max_length=bundle["sal_max_len"])["input_ids"]]
        order = sorted(range(n_sal), key=tok_lens.__getitem__)
        meta_t = torch.from_numpy(meta_feats)

        with torch.no_grad():
            for start in tqdm(range(0, n_sal, batch_size), desc="CEOA Model A (CPU)", unit="batch"):
                b_idx = order[start : start + batch_size]
                enc = sal_tok(
                    [all_sents[i] for i in b_idx],
                    padding=True,
                    truncation=True,
                    max_length=bundle["sal_max_len"],
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(dev)
                mask = enc["attention_mask"].to(dev)
                out = encoder(input_ids=ids, attention_mask=mask)
                m = mask.unsqueeze(-1).float()
                pooled = (out.last_hidden_state * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
                logits = head(pooled, meta_t[b_idx].to(dev))
                sal_probs[b_idx] = torch.sigmoid(logits).cpu().numpy().astype(np.float32)

        del encoder, head, sal_payload, tok_lens
        gc.collect()

    np.save(tmp_dir / "sal_probs.npy", sal_probs)

    # ---- Model B: Coverage ----
    cov_src: list[str] = bundle["cov_src"]
    cov_sum: list[str] = bundle["cov_sum"]
    n_cov = len(cov_src)
    cov_probs = np.zeros((n_cov, 4), dtype=np.float32)
    if n_cov > 0:
        cov_payload = torch.load(bundle["cov_ckpt"], map_location="cpu", weights_only=False)
        cov_backbone = bundle["cov_backbone"]
        cov_tok = AutoTokenizer.from_pretrained(cov_backbone, local_files_only=True)
        cfg = AutoConfig.from_pretrained(cov_backbone, num_labels=4, local_files_only=True)
        cov_model = _materialize(
            AutoModelForSequenceClassification.from_pretrained(
                cov_backbone, config=cfg, ignore_mismatched_sizes=True, local_files_only=True
            ),
            torch,
        )
        sd = {
            (k[len("model.") :] if k.startswith("model.") else k): v.contiguous().clone()
            for k, v in cov_payload["state_dict"].items()
        }
        cov_model.load_state_dict(sd)
        cov_model.to(dev).eval()

        cov_lens = [
            len(ids)
            for ids in cov_tok(cov_src, cov_sum, padding=False, truncation=True, max_length=bundle["cov_max_len"])["input_ids"]
        ]
        order_c = sorted(range(n_cov), key=cov_lens.__getitem__)

        with torch.no_grad():
            for start in tqdm(range(0, n_cov, batch_size), desc="CEOA Model B (CPU)", unit="batch"):
                b_idx = order_c[start : start + batch_size]
                enc = cov_tok(
                    [cov_src[i] for i in b_idx],
                    [cov_sum[i] for i in b_idx],
                    padding=True,
                    truncation=True,
                    max_length=bundle["cov_max_len"],
                    return_tensors="pt",
                )
                kwargs = {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev)}
                if "token_type_ids" in enc:
                    kwargs["token_type_ids"] = enc["token_type_ids"].to(dev)
                logits = cov_model(**kwargs).logits
                cov_probs[b_idx] = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

        del cov_model, cov_payload, cov_lens
        gc.collect()

    np.save(tmp_dir / "cov_probs.npy", cov_probs)


def _assemble_phase(tmp_dir: Path, out_path: Path, ceoa_root: Path, ceoa_config: Path) -> None:
    """Phase 3 (OMP_NUM_THREADS=1): run LightGBM prioritizer and assemble CEOA JSONL."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root_str = str(ceoa_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    import torch

    torch.set_num_threads(1)
    from src.inference.auditor import CEOAuditor

    auditor = CEOAuditor(config_path=ceoa_config.resolve(), low_memory_mode=True)
    with (tmp_dir / "bundle.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    sal_probs = np.load(tmp_dir / "sal_probs.npy")
    cov_probs = np.load(tmp_dir / "cov_probs.npy")
    sal_thresh = float(bundle["sal_thresh"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for meta, r_idx, (c0, c1) in zip(
            bundle["items_meta"], bundle["pair_report_idx"], bundle["pair_cov_spans"]
        ):
            df = bundle["frames"][r_idx]
            s0, s1 = bundle["report_sent_spans"][r_idx]
            sal = sal_probs[s0:s1]
            cov = cov_probs[c0:c1]
            audit = auditor._assemble_audit(df, sal, cov, meta["summary"], sal_thresh, 0.0)
            row = {k: v for k, v in meta.items() if k != "summary"}
            row["overview"] = audit.get("overview")
            row["all_findings"] = audit.get("all_findings") or []
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_fast_ceoa_pipeline(
    *,
    pairs: list[dict[str, Any]],
    out_path: Path,
    ceoa_root: Path,
    ceoa_config: Path,
    tmp_dir: Path,
    ceoa_python: Path,
    batch_size: int = 64,
    num_threads: int = 4,
    keep_tmp: bool = False,
) -> Path:
    """Execute the 3-subprocess CPU-only CEOA pipeline and return `out_path`."""
    import shutil
    import subprocess

    tmp_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = tmp_dir / "pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as handle:
        for p in pairs:
            handle.write(json.dumps(p, ensure_ascii=False) + "\n")

    env_base = dict(os.environ)
    env_base["HF_HUB_OFFLINE"] = "1"
    env_base["TOKENIZERS_PARALLELISM"] = "false"
    env_base.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

    # Phase 1: preprocess (1-thread)
    env1 = dict(env_base, OMP_NUM_THREADS="1")
    subprocess.run(
        [
            str(ceoa_python),
            "-m",
            "filtering.ceoa_fast_cpu",
            "--phase",
            "preprocess",
            "--pairs",
            str(pairs_path),
            "--tmp-dir",
            str(tmp_dir),
            "--ceoa-root",
            str(ceoa_root),
            "--ceoa-config",
            str(ceoa_config),
        ],
        env=env1,
        check=True,
    )

    # Phase 2: infer (4-thread CPU PyTorch, zero LightGBM)
    env2 = dict(env_base, OMP_NUM_THREADS=str(num_threads))
    subprocess.run(
        [
            str(ceoa_python),
            "-m",
            "filtering.ceoa_fast_cpu",
            "--phase",
            "infer",
            "--tmp-dir",
            str(tmp_dir),
            "--batch-size",
            str(batch_size),
            "--threads",
            str(num_threads),
        ],
        env=env2,
        check=True,
    )

    # Phase 3: assemble (1-thread with LightGBM prioritizer)
    subprocess.run(
        [
            str(ceoa_python),
            "-m",
            "filtering.ceoa_fast_cpu",
            "--phase",
            "assemble",
            "--tmp-dir",
            str(tmp_dir),
            "--output",
            str(out_path),
            "--ceoa-root",
            str(ceoa_root),
            "--ceoa-config",
            str(ceoa_config),
        ],
        env=env1,
        check=True,
    )

    if not keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="3-phase CPU-only CEOA inference helper.")
    parser.add_argument("--phase", required=True, choices=["preprocess", "infer", "assemble"])
    parser.add_argument("--pairs", default="")
    parser.add_argument("--tmp-dir", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--ceoa-root", default="clinical-evidence-omission-auditor")
    parser.add_argument("--ceoa-config", default="clinical-evidence-omission-auditor/configs/default_config.yaml")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    tmp_dir = Path(args.tmp_dir).resolve()
    if args.phase == "preprocess":
        _preprocess_phase(Path(args.pairs).resolve(), tmp_dir, Path(args.ceoa_root), Path(args.ceoa_config))
    elif args.phase == "infer":
        _infer_phase(tmp_dir, batch_size=args.batch_size, num_threads=args.threads)
    elif args.phase == "assemble":
        _assemble_phase(tmp_dir, Path(args.output).resolve(), Path(args.ceoa_root), Path(args.ceoa_config))


if __name__ == "__main__":
    main()
