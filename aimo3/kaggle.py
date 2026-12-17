"""Kaggle input discovery, offline environment setup and contest callbacks."""

import csv
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .config import Settings
from .runtime import start_solver

COMPETITION = "ai-mathematical-olympiad-progress-prize-3"


def resolve_input(root: Path, suffix: str) -> Path:
    direct = root / suffix
    if direct.exists():
        return direct
    found = list(root.glob("**/" + suffix))
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected one input ending in {suffix}, found {len(found)}"
        )
    return found[0]


def prepare_environment():
    """Run only in a fresh disposable Kaggle notebook after attaching all inputs."""
    root = Path("/kaggle/input")
    if not root.is_dir() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("This entry point requires a Kaggle notebook")
    contest = resolve_input(root, COMPETITION)
    weights = resolve_input(root, "gpt-oss-120b/transformers/default/1")
    archive = resolve_input(root, "aimo-3-utils/wheels.tar.gz")
    if not (weights / "config.json").is_file():
        raise FileNotFoundError("The selected model directory has no config.json")

    Path("/kaggle/tmp").mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.mkdtemp(prefix="aimo3-", dir="/kaggle/tmp"))
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(cache, filter="data")
    wheels = cache / "wheels"
    encodings = cache / "tiktoken_encodings"
    if not wheels.is_dir() or not (encodings / "o200k_base.tiktoken").is_file():
        raise RuntimeError(
            "Expected an offline wheel directory and tokenizer encodings"
        )

    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_NO_TF": "1",
            "TRANSFORMERS_NO_FLAX": "1",
            "USE_TF": "0",
            "USE_FLAX": "0",
            "TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas",
            "TIKTOKEN_ENCODINGS_BASE": str(encodings),
            "HF_HUB_OFFLINE": "1",
        }
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheels),
            "vllm==0.11.2",
            "openai_harmony==0.0.8",
        ],
        check=True,
    )
    sys.path.insert(0, str(contest))
    return weights, contest


def reference_report(solver, path: Path):
    """Evaluate labeled reference rows without exporting their text or solutions."""
    rows = correct = fallback = failures = 0
    start = time.monotonic()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            decision = solver.solve(row["problem"])
            rows += 1
            correct += int(decision.answer == int(row["answer"]))
            fallback += int(decision.fallback)
            failures += sum(bool(a.failure) for a in decision.completed)
    if not rows:
        raise ValueError("No reference problems found")
    return {
        "problems": rows,
        "correct": correct,
        "fallbacks": fallback,
        "failed_attempts": failures,
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }


def predict_one(solver, id_, question):
    import polars as pl

    decision = solver.solve(question.item())
    if decision.fallback:
        reasons = sorted({a.failure or "no_answer" for a in decision.completed})
        print("Fallback to zero:", reasons)
    return pl.DataFrame({"id": [id_.item()], "answer": [decision.answer]})


def run_kaggle(mode="gateway"):
    """Use the official server on a competition rerun regardless of the interactive mode."""
    if mode not in ("gateway", "reference"):
        raise ValueError("Choose gateway or reference")
    weights, contest = prepare_environment()
    from kaggle_evaluation.aimo_3_inference_server import AIMO3InferenceServer

    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    with ExitStack() as stack:
        active = None

        def get_solver():
            nonlocal active
            if active is None:
                active = stack.enter_context(start_solver(weights, Settings()))
            return active

        def predict(id_, question, answer=None):
            return predict_one(get_solver(), id_, question)

        if rerun:
            AIMO3InferenceServer(predict).serve()
        elif mode == "reference":
            print(reference_report(get_solver(), contest / "reference.csv"))
        else:
            AIMO3InferenceServer(predict).run_local_gateway(
                (str(contest / "test.csv"),)
            )
