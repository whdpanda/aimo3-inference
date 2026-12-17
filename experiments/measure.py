"""Collect per-attempt diagnostics locally. Suppress problem and generation text."""

import json
import math
import os
import subprocess
import threading
import time
from dataclasses import asdict

from .variants import decide


class DeviceMemory:
    """Sample device-wide usage in MiB. Missing telemetry stays null."""

    def __init__(self):
        self.peak = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stop.is_set():
            try:
                raw = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=subprocess.DEVNULL,
                    timeout=4,
                    text=True,
                )
                self.peak = max(self.peak or 0, int(raw.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=5)


def observe(solver, row, number, variant):
    start = time.monotonic()
    batch = solver.solve(row["problem"])
    duration = time.monotonic() - start
    decision = decide(batch.completed, variant.vote, variant.quorum)
    if variant.vote == "entropy" and decision.answer != batch.answer:
        raise AssertionError("Selection drift relative to the competition solver")
    target = row["answer"]
    groups = {}
    attempts = []
    for record in decision.completed:
        # Within-problem labels preserve equality and tie order without saving integers.
        label = None
        if record.answer is not None:
            label = groups.setdefault(record.answer, len(groups) + 1)
        entry = asdict(record)
        entry["answer"] = label
        entry["hit"] = record.answer == target
        if not math.isfinite(record.entropy):
            entry["entropy"] = None
        attempts.append(entry)
    return {
        "row": number,
        "wall_s": round(duration, 4),
        "correct": not decision.fallback and decision.answer == target,
        "fallback": decision.fallback,
        "gateway_match": decision.answer == target,
        "early_stop": len(attempts) < variant.samples and decision.early_stop,
        "attempts": attempts,
    }


def save_trial(solver, variant, rows, manifest, output):
    """Commit a completed trial by atomic rename. Interrupted trials restart from row 1."""
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix(".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as stream:

        def emit(record):
            print(
                json.dumps(record, allow_nan=False, separators=(",", ":")),
                file=stream,
                flush=True,
            )

        emit({"manifest": manifest})
        with DeviceMemory() as gpu:
            for number, row in enumerate(rows, 1):
                sample = observe(solver, row, number, variant)
                emit(sample)
                print(
                    manifest["stage"],
                    number,
                    "/",
                    len(rows),
                    sample["wall_s"],
                    "s",
                    flush=True,
                )
        emit({"complete": True, "device_peak_mib": gpu.peak})
        os.fsync(stream.fileno())
    partial.replace(output)
