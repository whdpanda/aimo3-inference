"""Derive one aggregate report from a completed, private GPU study."""

import argparse
import json
import math
import re
from statistics import fmean
from pathlib import Path

from experiments import entropy, figures, lora
from experiments.followup import PACKAGES, source_sha
from experiments.report import pair
from tools.publish_results import REFERENCE_SHA, REPORTS, deliver
from tools.review import write_review


def number(x, *, zero=False):
    if (
        type(x) not in (int, float)
        or not math.isfinite(x)
        or x < 0
        or (not zero and x == 0)
    ):
        raise ValueError("Invalid measurement")
    return x


def match(text, pattern):
    if not isinstance(text, str) or not re.fullmatch(pattern, text):
        raise ValueError("Malformed metadata")
    return text


def paired(before, after, n):
    for scores in (before, after):
        if (
            not isinstance(scores, list)
            or len(scores) != n
            or not set(scores) <= {"hit", "miss", "missing"}
        ):
            raise ValueError("Incomplete paired outcomes")
    return dict(
        n=n,
        before_correct=before.count("hit"),
        after_correct=after.count("hit"),
        before_unparsed=before.count("missing"),
        after_unparsed=after.count("missing"),
        **pair([s == "hit" for s in before], [s == "hit" for s in after]),
    )


def training(record):
    initial, trained, reloaded = [
        match(record[key + "_sha256"], r"[0-9a-f]{64}")
        for key in ("initial", "trained", "reloaded")
    ]
    base, adapter = record["base_parameters"], record["trainable_parameters"]
    if (
        type(base) is not int
        or not 20_000_000_000 < base < 22_000_000_000
        or type(adapter) is not int
        or not 0 < adapter < base
        or initial == trained
        or trained != reloaded
    ):
        raise ValueError("Unverified base or adapter update")
    steps = record["steps"]
    if len(steps) != lora.TRAIN // lora.ACCUM:
        raise ValueError("Incomplete training")
    for i, step in enumerate(steps, 1):
        if step["step"] != i:
            raise ValueError("Unexpected optimizer step")
        number(step["loss"], zero=True)
        number(step["gradient_norm"])
    return dict(
        model="openai/gpt-oss-20b",
        revision=lora.REVISION,
        base_parameters=base,
        trainable_parameters=adapter,
        method="BF16 attention LoRA",
        targets=lora.TARGETS,
        rank=lora.RANK,
        alpha=2 * lora.RANK,
        learning_rate=lora.LR,
        seed=lora.SEED,
        dataset="openai/grade-school-math",
        data_revision=lora.DATA_REVISION,
        reference_sha256=REFERENCE_SHA,
        train_rows=lora.TRAIN,
        gradient_accumulation=lora.ACCUM,
        optimizer_steps=len(steps),
        windows=[
            dict(
                end=i,
                loss=fmean(s["loss"] for s in steps[i - 4 : i]),
                gradient_norm=fmean(s["gradient_norm"] for s in steps[i - 4 : i]),
            )
            for i in range(4, len(steps) + 1, 4)
        ],
        first_loss=steps[0]["loss"],
        last_loss=steps[-1]["loss"],
        initial_sha256=initial,
        reloaded_sha256=reloaded,
        reload_verified=True,
        train_peak_bytes=number(record["train_peak_bytes"]),
        decode="greedy, final channel, no tools",
        max_new_tokens=lora.NEW_TOKENS,
        evaluation={
            k: paired(record["before"][k], record["after"][k], n)
            for k, n in (("gsm8k", lora.TEST), ("reference", 10))
        },
    )


def benchmark(record):
    error = number(record["max_abs_error_bits"], zero=True)
    # Each of five terms is bounded by 1/(e ln(2)).
    if error > entropy.ATOL + entropy.RTOL * 5 / (math.e * math.log(2)):
        raise ValueError("Entropy error exceeds tolerance")
    result = {
        "scope": "synthetic resident GPU tensors",
        "shape": entropy.SHAPE,
        "dtype": "float32",
        "max_abs_error_bits": error,
    }
    for key in ("torch_ms", "triton_ms"):
        p50, p95 = record[key]
        if number(p50) > number(p95):
            raise ValueError("Timing quantiles out of order")
        result[key] = dict(p50=p50, p95=p95)
    result["median_speedup"] = result["torch_ms"]["p50"] / result["triton_ms"]["p50"]
    return result


def adapter_report(data):
    lines = [
        "# GPT-OSS-20B | Short-answer adaptation",
        "",
        f"Training used {data['train_rows']} GSM8K examples. The base has {data['base_parameters']:,} parameters. "
        f"Only the {data['trainable_parameters']:,} attention adapter parameters were trainable.",
        "",
        "![Training loss and gradient norm averaged over four updates](training.svg)",
        "",
        f"The first four updates averaged {data['windows'][0]['loss']:.4f} loss and the last four averaged "
        f"{data['windows'][-1]['loss']:.4f}. The adapter changed and its saved parameters matched after reload.",
        "",
        "## Held-out answers",
        "",
        "![Answer coverage and correctness on two evaluation sets](transfer.svg)",
        "",
        "| Set | N | Base correct | LoRA correct | Base unparsed | LoRA unparsed | Gained | Lost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("gsm8k", "GSM8K"), ("reference", "AIMO3")):
        item = data["evaluation"][key]
        lines.append(
            f"| {label} | {item['n']} | {item['before_correct']} | {item['after_correct']} | "
            f"{item['before_unparsed']} | {item['after_unparsed']} | {item['wins']} | {item['losses']} |"
        )
    lines.extend(
        [
            "",
            "Both conditions use a final-channel prefix and greedy decoding with a 256-token cap. "
            "The ten AIMO3 questions are a separate transfer check. Neither set measures leaderboard accuracy.",
            "",
        ]
    )
    return "\n".join(lines).encode()


def kernel_report(data):
    torch, triton = data["torch_ms"], data["triton_ms"]
    lines = [
        "# GPU entropy reduction",
        "",
        "![Median and p95 latency for synthetic FP32 tensors](latency.svg)",
        "",
        "| Implementation | p50 (µs) | p95 (µs) |",
        "| --- | ---: | ---: |",
        f"| PyTorch | {torch['p50'] * 1000:.5g} | {torch['p95'] * 1000:.5g} |",
        f"| Triton | {triton['p50'] * 1000:.5g} | {triton['p95'] * 1000:.5g} |",
        "",
        f"The ratio of PyTorch to Triton median latency was {data['median_speedup']:.4g}×. "
        f"The largest absolute difference from the solver on the parity cases was {data['max_abs_error_bits']:.4g} bits.",
        "",
        "The timer covers the reduction on resident tensors. Serving also requires generation, parsing and data movement. "
        "Those costs are outside this measurement.",
        "",
    ]
    return "\n".join(lines).encode()


def artifacts(study, record):
    sha = source_sha(study)
    if sha != record["source_sha256"]:
        raise ValueError("Different study code")
    version = r"[0-9][A-Za-z0-9.+_-]{0,45}"
    report = dict(
        source_sha256=sha,
        gpu=match(record["gpu"], r"NVIDIA [A-Za-z0-9 ._-]{2,60}"),
        cuda=match(record["cuda"], version),
        python=match(record["python"], version),
        packages={p: match(record["packages"][p], version) for p in PACKAGES[study]},
        wall_s=number(record["wall_s"]),
    )
    report.update({"lora": training, "entropy": benchmark}[study](record))
    name = REPORTS[study][0][0]
    output = {name: (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()}
    if study == "lora":
        output.update(
            {
                "results/lora.md": adapter_report(report),
                "results/training.svg": figures.training(report),
                "results/transfer.svg": figures.transfer(report),
            }
        )
    else:
        output.update(
            {
                "results/entropy.md": kernel_report(report),
                "results/latency.svg": figures.latency(report),
            }
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("lora", "entropy"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/report"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    data = json.loads((args.folder / "run.json").read_text(encoding="utf-8"))
    outputs = artifacts(args.study, data)
    write_review(args.study, outputs, args.out)
    deliver(args.study, outputs, args.out, args.push)
