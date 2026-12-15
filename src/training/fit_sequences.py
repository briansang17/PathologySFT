"""Keep each training completion inside the MLX sequence window.

MLX-LM keeps the start of a sequence and drops the end. If the prompt alone
is longer than max_seq_length, the completion is dropped and the loss is NaN.
When the report is too long, this keeps a short opening plus the diagnosis
tail so late synoptic findings stay inside the window.

Example:
    python -m training.fit_sequences \
        --src data/processed/mlx/multitask \
        --dst data/processed/mlx/multitask_1024 \
        --limit 1024
"""

import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from utils.io import iter_jsonl

DIAGNOSIS_MARKERS = re.compile(
    r"(?i)\b(final diagnosis|addendum|pathologic staging|pathologic stage|microscopic diagnosis)\b"
)


def split_report(prompt: str) -> tuple[str, str, str]:
    """Split a task prompt into instructions, report body, and closing line."""
    marker = "\nReport:\n"
    position = prompt.rfind(marker)
    if position < 0:
        return "", prompt, ""
    prefix = prompt[: position + len(marker)]
    body = prompt[position + len(marker) :]
    suffix = ""
    closing = "\n\nReturn the JSON object now."
    if body.endswith(closing):
        suffix = closing
        body = body[: -len(closing)]
    return prefix, body, suffix


def chat_lengths(tokenizer, prompt: str, completion: str) -> tuple[int, int]:
    """Return full length and prompt length, using the same template as MLX-LM."""
    user = [{"role": "user", "content": prompt}]
    full = tokenizer.apply_chat_template(
        user + [{"role": "assistant", "content": completion}],
        return_dict=False,
    )
    prompt_ids = tokenizer.apply_chat_template(
        user,
        add_generation_prompt=True,
        return_dict=False,
    )
    return len(full), len(prompt_ids)


def fit_prompt(tokenizer, prompt: str, completion: str, limit: int) -> tuple[str | None, str]:
    """Return a prompt whose completion survives truncation, and a status label."""
    # Two characters per token is denser than these reports. Skip the tokenizer then.
    if len(prompt) + len(completion) <= 1200:
        return prompt, "kept"
    full_len, prompt_len = chat_lengths(tokenizer, prompt, completion)
    if full_len <= limit and prompt_len < limit:
        return prompt, "kept"
    completion_len = max(1, full_len - prompt_len)
    budget = limit - completion_len
    if budget < 16:
        return None, "completion_too_long"
    prefix, body, suffix = split_report(prompt)
    _, overhead = chat_lengths(tokenizer, prefix + suffix, completion)
    room = budget - overhead
    if room < 1:
        return None, "instructions_too_long"
    candidate_body = compact_report_body(body, tokenizer, room)
    candidate = prefix + candidate_body + suffix
    for _ in range(6):
        fitted_len, fitted_prompt_len = chat_lengths(tokenizer, candidate, completion)
        if fitted_len <= limit and fitted_prompt_len < limit:
            return candidate, "truncated"
        overflow = max(fitted_len - limit, fitted_prompt_len - (limit - 1), 1)
        room = max(1, room - overflow - 1)
        candidate_body = compact_report_body(body, tokenizer, room)
        candidate = prefix + candidate_body + suffix
    return None, "could_not_fit"


def compact_report_body(body: str, tokenizer, room: int) -> str:
    """Keep diagnosis findings when a long report cannot fit in the token budget.

    If the diagnosis starts early, the opening window is kept. If the diagnosis
    starts late, a short opening is kept together with the diagnosis tail.
    """
    body_ids = tokenizer.encode(body, add_special_tokens=False)
    if len(body_ids) <= room:
        return body
    match = DIAGNOSIS_MARKERS.search(body)
    diagnosis_late = bool(match) and match.start() >= max(80, int(len(body) * 0.35))
    if not diagnosis_late:
        return tokenizer.decode(body_ids[:room])
    head_room = max(24, room // 5)
    tail_room = max(1, room - head_room)
    head = tokenizer.decode(body_ids[:head_room]).strip()
    tail_ids = body_ids[-tail_room:]
    tail = tokenizer.decode(tail_ids).strip()
    return f"{head}\n...\n{tail}"


def fit_jsonl(src: Path, dst: Path, tokenizer, limit: int, rejected_path: Path) -> dict:
    """Rewrite one JSONL split so every kept completion fits in the window."""
    counts = {"rows": 0, "kept": 0, "truncated": 0, "rejected": 0}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as out, rejected_path.open("a", encoding="utf-8") as rejected:
        for row in tqdm(iter_jsonl(src), desc=src.name, unit="row"):
            counts["rows"] += 1
            prompt, status = fit_prompt(tokenizer, row["prompt"], row["completion"], limit)
            if prompt is None:
                counts["rejected"] += 1
                rejected.write(
                    json.dumps(
                        {"source": str(src), "reason": status, "task": row.get("task")},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            counts[status] += 1
            fitted = dict(row)
            fitted["prompt"] = prompt
            fitted["prompt_fit"] = status
            out.write(json.dumps(fitted, ensure_ascii=False) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit prompt/completion rows to a token limit.")
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--splits", default="train.jsonl,valid.jsonl,test.jsonl")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    src = Path(args.src)
    dst = Path(args.dst)
    rejected_path = dst / "rejected.jsonl"
    if rejected_path.exists():
        rejected_path.unlink()
    summary = {"limit": args.limit, "model": args.model, "splits": {}}
    for name in [part.strip() for part in args.splits.split(",") if part.strip()]:
        source = src / name
        if not source.exists():
            continue
        summary["splits"][name] = fit_jsonl(
            source,
            dst / name,
            tokenizer,
            args.limit,
            rejected_path,
        )
    (dst / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
