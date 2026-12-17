"""Solve a math problem or a JSONL batch with one local GPT-OSS-120B server."""

import argparse
import json
import os
import sys
from pathlib import Path

from tools.prepare_public import verify_public

from .config import Settings
from .runtime import start_solver


def load_problems(args, limit):
    if args.jsonl is None:
        if args.problem is None and sys.stdin.isatty():
            raise ValueError(
                "Supply --problem, --jsonl or a question on standard input"
            )
        text = args.problem if args.problem is not None else sys.stdin.read()
        if not text.strip():
            raise ValueError("A problem must contain text")
        return [("1", text.strip())]

    rows = []
    seen = set()
    with args.jsonl.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(rows) >= limit:
                raise ValueError(f"A session accepts at most {limit} problems")
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}") from exc
            if not isinstance(item, dict) or set(item) != {"id", "problem"}:
                raise ValueError(f"Expected only id and problem on line {line_no}")
            key, text = item["id"], item["problem"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Expected a unique string id on line {line_no}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing problem text on line {line_no}")
            seen.add(key)
            rows.append((key, text.strip()))
    if not rows:
        raise ValueError("Empty problem file")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m aimo3", description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--problem", help="One problem, otherwise read standard input")
    inputs.add_argument("--jsonl", type=Path, help="One id and problem per line")
    inputs.add_argument("--check", action="store_true", help="Only verify local files")
    parser.add_argument("--data-dir", type=Path, default=Path("data/public"))
    args = parser.parse_args(argv)
    cfg = Settings()
    weights = args.data_dir / "gpt-oss-120b"
    encodings = args.data_dir / "encodings"
    try:
        if not args.check:
            rows = load_problems(args, cfg.problems)
        verify_public(weights, encodings)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.check:
        print("Verified GPT-OSS-120B and token encodings.")
        return

    os.environ.update(
        TIKTOKEN_ENCODINGS_BASE=str(encodings.resolve()),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
    )
    with start_solver(weights, cfg) as solver:
        for key, text in rows:
            decision = solver.solve(text)
            record = {
                "id": key,
                "answer": decision.answer,
                "fallback": decision.fallback,
                "attempts": len(decision.completed),
                "early_stop": decision.early_stop,
            }
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
