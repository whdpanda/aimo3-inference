"""Strict labeled input and an order-sensitive fingerprint."""

import csv
import hashlib
import json
from pathlib import Path


def read_labeled(path: Path) -> tuple[list[dict], str]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"id", "problem", "answer"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected a labeled CSV with id, problem, answer")
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            key = (row["id"] or "").strip()
            question = (row["problem"] or "").replace("\r\n", "\n").strip()
            answer = (row["answer"] or "").strip()
            if not key or key in seen or not question:
                raise ValueError(f"Empty or repeated example at row {line}")
            if not answer.isascii() or not answer.isdecimal() or int(answer) > 99999:
                raise ValueError(f"Invalid answer at row {line}")
            seen.add(key)
            rows.append({"id": key, "problem": question, "answer": int(answer)})
    if not rows:
        raise ValueError("No labeled examples")
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return rows, hashlib.sha256(raw).hexdigest()
