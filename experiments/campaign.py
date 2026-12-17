"""Run labeled comparisons on a provisioned single-GPU Linux host."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from aimo3.config import Settings
from aimo3.runtime import start_solver
from .dataset import read_labeled
from .measure import save_trial
from .variants import make_solver, resolve_plan

LIVE = ("S0", "S1", "S2", "S4", "S5", "S6")
REPLAYS = {"S3": "S2"}
REFERENCE_SEED = 42
HF_MODEL = "openai/gpt-oss-120b"
HF_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
HF_ID = f"{HF_MODEL}@{HF_REVISION}"
COMPETITION_ID = "gpt-oss-120b/default/1"


def schedule():
    return [(code, REFERENCE_SEED) for code in LIVE]


def packages():
    found = {"python": platform.python_version()}
    for name in (
        "vllm",
        "torch",
        "openai-harmony",
        "openai",
        "transformers",
        "jupyter-client",
    ):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def model_signature(weights):
    """Identify checkpoint config and shard inventory without publishing local paths."""
    config = weights / "config.json"
    shards = sorted(weights.rglob("*.safetensors"))
    if not config.is_file() or not shards:
        raise FileNotFoundError("Expected config.json and local safetensors shards")
    config_data = json.loads(config.read_text(encoding="utf-8"))
    if (
        config_data.get("model_type") != "gpt_oss"
        or sum(s.stat().st_size for s in shards) < 50_000_000_000
    ):
        raise ValueError(
            "Expected the GPT-OSS-120B checkpoint, check the input version"
        )
    digest = hashlib.sha256(config.read_bytes())
    for shard in shards:
        digest.update(str(shard.relative_to(weights).as_posix()).encode())
        digest.update(str(shard.stat().st_size).encode())
    return digest.hexdigest()


def trial_path(folder, stage, seed):
    return folder / f"{stage}-{seed}.jsonl"


def read_trial(path):
    with path.open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream if line.strip()]
    if len(items) < 3 or not items[-1].get("complete"):
        raise ValueError(f"Incomplete trial {path.name}")
    manifest = items[0]["manifest"]
    rows = items[1:-1]
    if [r["row"] for r in rows] != list(range(1, manifest["n"] + 1)):
        raise ValueError(f"Unexpected row sequence in {path.name}")
    if not any(a["tokens"] > 0 for row in rows for a in row["attempts"]):
        raise ValueError(
            f"No model tokens in {path.name}. Check the runtime before resuming."
        )
    if any(
        a["answer"] is not None and a["entropy"] is None
        for row in rows
        for a in row["attempts"]
    ):
        raise ValueError(f"Missing log probabilities in {path.name}")
    return manifest, rows, items[-1]["device_peak_mib"]


def run_trials(
    weights, csv_path, output, plan, jobs, revision, model_id=COMPETITION_ID
):
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
        raise RuntimeError("Experiments are restricted to labeled data")
    rows, data_signature = read_labeled(csv_path)
    resolved = resolve_plan(plan)
    output.mkdir(parents=True, exist_ok=True)
    common = {
        "schema": 1,
        "n": len(rows),
        "dataset_sha256": data_signature,
        "model": model_id,
        "model_config_and_sizes": model_signature(weights),
        "packages": packages(),
        "runner_sha256": revision,
    }
    pending = {}
    for stage, seed in jobs:
        variant = resolved[stage]
        manifest = dict(common, stage=stage, seed=seed, variant=asdict(variant))
        path = trial_path(output, stage, seed)
        if path.exists():
            prior, _, _ = read_trial(path)
            if prior != manifest:
                raise ValueError(
                    f"Different run at {path.name}. Use a separate output path."
                )
            print("Verified existing", path.name)
        else:
            pending.setdefault(seed, {})[stage] = manifest

    for seed, remaining in pending.items():
        # Match the server seed as well as the individual completion seeds.
        with start_solver(weights, Settings(seed=seed)) as runtime:
            for stage, manifest in remaining.items():
                cfg = resolved[stage]
                solver = make_solver(runtime, cfg, seed)
                target = trial_path(output, stage, seed)
                save_trial(solver, cfg, rows, manifest, target)
                read_trial(target)


def source_identity(root):
    inputs = [root / "configs/experiments.json"]
    inputs.extend(sorted((root / "aimo3").glob("*.py")))
    inputs.extend(
        root / "experiments" / f"{name}.py"
        for name in ("dataset", "variants", "measure", "campaign")
    )
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--encodings", type=Path, required=True)
    parser.add_argument(
        "--source", choices=("huggingface", "kaggle"), default="huggingface"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/reference"))
    parser.add_argument("--stages", nargs="+", help="Subset of stage names")
    parser.add_argument("--seed", type=int, default=REFERENCE_SEED)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "configs/experiments.json").read_text(encoding="utf-8"))
    schedule_rows = [(s, args.seed) for s in (args.stages or LIVE)]
    variants = resolve_plan(plan)
    if any(code not in variants or code not in LIVE for code, _ in schedule_rows):
        parser.error(
            "Choose a live stage. The report computes S3 from S2 automatically."
        )
    model_id = COMPETITION_ID
    if args.source == "huggingface":
        from tools.prepare_public import reference, verify_public

        reference(args.reference)
        verify_public(args.weights, args.encodings)
        model_id = HF_ID
    elif (args.weights / "openai-model.json").exists():
        parser.error("A public checkpoint cannot be labeled as a competition mount")
    for file in ("cl100k_base.tiktoken", "o200k_base.tiktoken"):
        if not (args.encodings / file).is_file():
            raise FileNotFoundError(file)
    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "TIKTOKEN_ENCODINGS_BASE": str(args.encodings.resolve()),
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "USE_TF": "0",
            "USE_FLAX": "0",
        }
    )
    if args.check:
        rows, data_id = read_labeled(args.reference)
        info = packages()
        print(
            json.dumps(
                {
                    "rows": len(rows),
                    "model": model_id,
                    "dataset_sha256": data_id,
                    "inventory": model_signature(args.weights),
                    "packages": info,
                    "jobs": schedule_rows,
                    "replays": {
                        stage: source
                        for stage, source in REPLAYS.items()
                        if (source, args.seed) in schedule_rows
                    },
                },
                indent=2,
            )
        )
        if None in info.values():
            raise SystemExit("Missing runtime packages")
        return
    run_trials(
        args.weights,
        args.reference,
        args.out,
        plan,
        schedule_rows,
        source_identity(root),
        model_id=model_id,
    )


if __name__ == "__main__":
    cli()
