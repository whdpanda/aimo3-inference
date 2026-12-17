"""Validate paired reference runs and export aggregate results only."""

import argparse
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from aimo3.selection import Attempt
from . import figures
from .findings import analysis
from .campaign import (
    REFERENCE_SEED,
    REPLAYS,
    read_trial,
    schedule,
    source_identity,
    trial_path,
)
from .variants import decide, resolve_plan

ROOT = Path(__file__).resolve().parents[1]

# Read the first published run under its original filenames. Never rewrite traces.
ORIGINAL_RUNNER = "b1646851317ca1a348654af93e8f65f1f47480d416eb5cbd2bc6f118af2868d1"
ORIGINAL_LABELS = {"S2": "S3", "S4": "S5", "S5": "S6", "S6": "S7"}


def replay(row, vote, quorum=None):
    """Recover anonymous candidates and apply a policy in observed completion order."""
    records, hits = [], set()
    for raw in row["attempts"]:
        item = dict(raw)
        hit = item.pop("hit")
        if item["entropy"] is None:
            item["entropy"] = math.inf
        a = Attempt(**item)
        if (
            not 0 <= a.entropy
            or min(a.tokens, a.calls, a.errors) < 0
            or a.errors > a.calls
        ):
            raise ValueError("Invalid attempt statistics")
        if a.answer is not None and (type(a.answer) is not int or a.answer < 1):
            raise ValueError("Expected a positive anonymous label")
        if hit:
            if a.answer is None:
                raise ValueError("Missing answers cannot be correct")
            hits.add(a.answer)
        records.append(a)
    if len(hits) > 1 or any(
        (a.answer in hits) != entry["hit"] for a, entry in zip(records, row["attempts"])
    ):
        raise ValueError("Inconsistent correctness labels")
    decision = decide(records, vote, quorum)
    selected = decision.completed
    success = not decision.fallback and decision.answer in hits
    found = any(a.answer in hits for a in selected)
    category = (
        "correct"
        if success
        else (
            "fallback"
            if decision.fallback
            else "selection_miss"
            if found
            else "generation_miss"
        )
    )
    return {
        "outcome": category,
        "quorum": decision.early_stop,
        "used": len(selected),
        "tokens": sum(a.tokens for a in selected),
        "calls": sum(a.calls for a in selected),
        "errors": sum(a.errors for a in selected),
        "failures": sum(bool(a.failure) for a in selected),
    }


def summarize(rows, cfg, live, peak=None):
    observations = [replay(row, cfg.vote, cfg.quorum) for row in rows]
    counts = Counter(x["outcome"] for x in observations)
    if live:
        for row, scored in zip(rows, observations):
            numbers = [r["number"] for r in row["attempts"]]
            if (
                not numbers
                or len(set(numbers)) != len(numbers)
                or not all(1 <= n <= cfg.samples for n in numbers)
            ):
                raise ValueError("Bad attempt indices")
            if not math.isfinite(row["wall_s"]) or row["wall_s"] < 0:
                raise ValueError("Invalid duration")
            if scored["used"] != len(numbers) or row["correct"] != (
                scored["outcome"] == "correct"
            ):
                raise ValueError("Inconsistent recorded decision")
            if row["fallback"] != (scored["outcome"] == "fallback"):
                raise ValueError("Inconsistent fallback")
            if not row["fallback"] and row["gateway_match"] != row["correct"]:
                raise ValueError("Inconsistent gateway answer")
    totals = {
        key: sum(r[key] for r in observations)
        for key in ("used", "tokens", "calls", "errors", "failures")
    }
    summary = {
        "n": len(rows),
        "correct": counts["correct"],
        "fallback": counts["fallback"],
        "selection_miss": counts["selection_miss"],
        "generation_miss": counts["generation_miss"],
        "wall_s": round(sum(r["wall_s"] for r in rows), 2) if live else None,
        "median_s": round(statistics.median(r["wall_s"] for r in rows), 2)
        if live
        else None,
        "device_peak_mib": peak if live else None,
        # A deadline also leaves a short trace. Only count an observed quorum.
        "early_stops": sum(
            r["quorum"] and r["used"] < cfg.samples for r in observations
        )
        if live
        else None,
        **totals,
    }
    return summary, [x["outcome"] for x in observations]


def pair(left, right):
    if len(left) != len(right):
        raise ValueError("Unpaired samples")
    wins = sum(not a and b for a, b in zip(left, right))
    losses = sum(a and not b for a, b in zip(left, right))
    return {"wins": wins, "losses": losses, "unchanged": len(left) - wins - losses}


def compile_results(folder, *, cases=None):
    plan = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    specs = resolve_plan(plan)
    current = source_identity(ROOT)
    revision = None
    shared = None
    table, flags = {}, {}
    for stage, seed in schedule():
        # Both schedules start with S0. Its manifest selects one layout for the batch.
        recorded = (
            ORIGINAL_LABELS.get(stage, stage) if revision == ORIGINAL_RUNNER else stage
        )
        path = trial_path(folder, recorded, seed)
        meta, rows, peak = read_trial(path)
        if revision is None:
            revision = meta["runner_sha256"]
        if (
            revision not in (current, ORIGINAL_RUNNER)
            or meta["runner_sha256"] != revision
            or meta["schema"] != 1
        ):
            raise ValueError(f"Different runner revision in {path.name}")
        if (
            meta["stage"] != recorded
            or meta["seed"] != seed
            or meta["variant"] != asdict(specs[stage])
        ):
            raise ValueError(f"Treatment mismatch in {path.name}")
        identity = {
            k: meta[k]
            for k in (
                "dataset_sha256",
                "n",
                "model",
                "model_config_and_sizes",
                "packages",
            )
        }
        if shared is None:
            shared = identity
        elif shared != identity:
            raise ValueError(
                f"Incompatible model, data order or runtime in {path.name}"
            )
        if peak is not None and (type(peak) is not int or peak <= 0):
            raise ValueError("Invalid GPU reading")
        outputs = [(stage, True)]
        outputs.extend(
            (code, False) for code, source in REPLAYS.items() if source == stage
        )
        for code, live in outputs:
            cfg = specs[code]
            key = f"{code}-{seed}"
            table[key], outcomes = summarize(rows, cfg, live, peak)
            flags[key] = [v == "correct" for v in outcomes]
            if cases is not None:
                cases[code] = outcomes
            table[key]["source"] = "measured" if live else "replay " + stage
    changes = {}
    for second, spec in plan.items():
        first = spec["parent"]
        if first is not None:
            changes[f"{first} to {second} ({REFERENCE_SEED})"] = pair(
                flags[f"{first}-{REFERENCE_SEED}"], flags[f"{second}-{REFERENCE_SEED}"]
            )
    return {
        "inputs": shared,
        "runner_sha256": revision,
        "runs": table,
        "paired": changes,
    }


def render(data=None):
    if data is None or data["inputs"]["n"] == 10:
        pilot = json.loads((ROOT / "results/pilot.json").read_bytes())
        lines = analysis(pilot, data)
        if data is None:
            return "\n".join(lines)
    else:
        lines = ["# GPT-OSS-120B reference evaluation", ""]
    lines += [
        "## Run totals",
        "",
        "| Run | Source | Correct | No answer | Generation miss | Selection miss | Attempts | Tokens | Tool calls | Tool errors | Total s | Median s | Peak MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in sorted(data["runs"].items()):
        values = [
            r[k]
            for k in (
                "source",
                "correct",
                "fallback",
                "generation_miss",
                "selection_miss",
                "used",
                "tokens",
                "calls",
                "errors",
                "wall_s",
                "median_s",
                "device_peak_mib",
            )
        ]
        lines.append(
            "| "
            + " | ".join([name] + ["—" if v is None else str(v) for v in values])
            + " |"
        )
    lines.extend(
        [
            "",
            "## Matched outcomes",
            "",
            "A win means the second policy solved a question the first missed.",
            "",
            "| Contrast | Wins | Losses | Unchanged |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, counts in data["paired"].items():
        lines.append(
            f"| {name} | {counts['wins']} | {counts['losses']} | {counts['unchanged']} |"
        )
    lines.extend(
        [
            "",
            "## Measurement boundaries",
            "",
            "A generation miss means every parsed answer was wrong. A selection miss means the vote discarded a correct candidate. A problem with no parsed answer is counted separately.",
            "Time excludes model startup. Memory is the peak sampled device-wide footprint during each run.",
            "Replay uses the observed prefix only. Token counts cover collected attempts and exclude abandoned work. Live timings include cancellation.",
            "S3 reuses S2 candidates. Other comparisons use fresh generations. Completion order can vary even with a fixed seed.",
            "The reference set is for development. These figures do not establish leaderboard performance.",
            "",
        ]
    )
    return "\n".join(lines)


def files(data):
    output = {
        "reference.json": (json.dumps(data, indent=2, allow_nan=False) + "\n").encode(),
        "reference.md": render(data).encode(),
    }
    if data["inputs"]["n"] == 10:
        output.update(
            {
                "outcomes.svg": figures.outcomes(data),
                "paired.svg": figures.changes(data),
                "runtime.svg": figures.cost(data),
            }
        )
    return output


def export_results(folder, dest):
    data = compile_results(folder)
    dest.mkdir(exist_ok=True, parents=True)
    for name, payload in files(data).items():
        (dest / name).write_bytes(payload)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/report"))
    args = parser.parse_args()
    export_results(args.folder, args.out)
