"""Shared provenance for post-competition GPU experiments."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "lora": ("experiments/lora.py", "experiments/dataset.py"),
    "entropy": ("experiments/entropy.py", "experiments/entropy_kernel.py"),
}
PACKAGES = {
    "lora": ("torch", "transformers", "peft", "accelerate", "safetensors"),
    "entropy": ("torch", "triton"),
}


def source_sha(study):
    h = hashlib.sha256()
    for name in ("experiments/followup.py", "aimo3/selection.py", *MODULES[study]):
        h.update(name.encode() + b"\0")
        h.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def environment(study):
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("A CUDA device is required")
    packages = {p: importlib.metadata.version(p) for p in PACKAGES[study]}
    return {
        "source_sha256": source_sha(study),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": packages,
    }


def finish(folder, record):
    """Interruptions leave no completed run file."""
    path = folder / "run.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    print("Completed", path)
