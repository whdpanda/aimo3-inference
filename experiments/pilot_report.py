"""Summarize paired local generations without exporting per-question records."""

import argparse
import json
import statistics
from pathlib import Path

from .figures import pilot
from .pilot import MODEL, OPTIONS, PROMPTS
from .report import pair


def summarize_pilot(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    meta = json.loads(lines[0])
    if (meta["model"], meta["options"], meta["prompts"], meta["think"]) != (
        MODEL,
        OPTIONS,
        PROMPTS,
        False,
    ):
        raise ValueError("Unexpected pilot configuration")
    trials = [json.loads(line) for line in lines[1:]]
    n = meta["n"]
    expected = [
        (i, name)
        for i in range(1, n + 1)
        for name in (list(PROMPTS) if i % 2 else list(reversed(PROMPTS)))
    ]
    if n < 1 or [(t["row"], t["condition"]) for t in trials] != expected:
        raise ValueError("Incomplete or unpaired local generations")
    groups = {k: [r for r in trials if r["condition"] == k] for k in PROMPTS}
    results = {}
    for name, rows in groups.items():
        if any(r["correct"] and not r["valid"] for r in rows):
            raise ValueError("Cannot score an unparsed answer as correct")
        results[name] = {
            "parsed": sum(r["valid"] for r in rows),
            "correct": sum(r["correct"] for r in rows),
            "length_stops": sum(r["stop"] == "length" for r in rows),
            "completion_tokens": sum(r["tokens"] for r in rows),
            "wall_s": round(sum(r["wall_s"] for r in rows), 3),
            "median_s": round(statistics.median(r["wall_s"] for r in rows), 3),
        }
    paired = {
        k: pair([r[k] for r in groups["standard"]], [r[k] for r in groups["concise"]])
        for k in ("valid", "correct")
    }
    return {"run": meta, "conditions": results, "concise_vs_standard": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = summarize_pilot(args.file)
    summary = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        if args.out.suffix != ".json":
            parser.error("--out must name a JSON file")
        args.out.write_bytes(summary.encode())
        args.out.with_suffix(".svg").write_bytes(pilot(data))
    else:
        print(summary, end="")
