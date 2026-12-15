"""Streaming JSONL helpers. Rows are read and written one at a time."""

import json
from pathlib import Path
from typing import Iterator


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield JSON objects from a JSONL file without holding the whole file.

    Example:
        python -c "from pathlib import Path; from utils.io import iter_jsonl; print(sum(1 for _ in iter_jsonl(Path('data/processed/manifest.jsonl'))))"
    """
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc


def write_jsonl(path: Path, records: Iterator[dict]) -> int:
    """Write records incrementally. Returns the number of lines written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
