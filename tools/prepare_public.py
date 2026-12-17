"""Stage public inputs for standalone runs. No competition account is used."""

import argparse
import json
import re
import urllib.request
from pathlib import Path

from experiments.campaign import HF_MODEL, HF_REVISION
from experiments.dataset import read_labeled
from experiments.lora import (
    DATA_FILES,
    DATA_REVISION,
    MODEL_FILES,
    REVISION,
    verify_files,
)
from tools.publish_results import REFERENCE_SHA

REFERENCE_URL = (
    "https://raw.githubusercontent.com/abonvalle/AIMO3-Kaggle/main/data/reference.csv"
)
ENCODINGS = {
    "cl100k_base.tiktoken": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base.tiktoken": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}
MANIFEST = "openai-model.json"
SHARD = re.compile(r"model-[0-9]+-of-[0-9]+\.safetensors")
METADATA = {name for name in MODEL_FILES if not SHARD.fullmatch(name)}


def get_file(url, path, verify):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read(32 * 1024 * 1024)
        temp.write_bytes(content)
        verify(temp)
        temp.replace(path)
    else:
        verify(path)


def reference(path):
    rows, sha = read_labeled(path)
    if len(rows) != 10 or sha != REFERENCE_SHA:
        raise ValueError("Reference data differ from the pinned ten questions")


def verify_public(weights, encodings):
    manifest = json.loads((weights / MANIFEST).read_text(encoding="utf-8"))
    pins = manifest["files"]
    if manifest["model"] != HF_MODEL or manifest["revision"] != HF_REVISION:
        raise ValueError("Unexpected public model revision")
    index = json.loads(
        (weights / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    shards = set(index["weight_map"].values())
    if (
        not shards
        or not all(SHARD.fullmatch(name) for name in shards)
        or set(pins) != shards | METADATA
        or {p.relative_to(weights).as_posix() for p in weights.rglob("*.safetensors")}
        != shards
    ):
        raise ValueError("Inconsistent checkpoint inventory")
    verify_files(weights, pins)
    verify_files(encodings, ENCODINGS)


def snapshot(repo, revision, folder, pins):
    from huggingface_hub import snapshot_download

    if not all((folder / name).is_file() for name in pins):
        snapshot_download(
            repo,
            revision=revision,
            token=False,
            allow_patterns=sorted(pins),
            local_dir=folder,
            max_workers=4,
        )


def prepare_reference(dest):
    from huggingface_hub import HfApi

    weights, encodings = dest / "gpt-oss-120b", dest / "encodings"
    info = HfApi().model_info(
        HF_MODEL, revision=HF_REVISION, files_metadata=True, token=False
    )
    if info.sha != HF_REVISION:
        raise ValueError("The model hub returned a different revision")
    pins = {
        f.rfilename: f.lfs.sha256 if f.lfs is not None else f.blob_id
        for f in info.siblings
        if f.rfilename in METADATA or SHARD.fullmatch(f.rfilename)
    }
    if not METADATA.issubset(pins) or not pins.keys() - METADATA:
        raise ValueError("Missing Hugging Face checkpoint files")
    snapshot(HF_MODEL, HF_REVISION, weights, pins)
    for name, digest in ENCODINGS.items():
        get_file(
            "https://openaipublic.blob.core.windows.net/encodings/" + name,
            encodings / name,
            lambda f, d=digest: verify_files(f.parent, {f.name: d}),
        )
    manifest = dict(model=HF_MODEL, revision=HF_REVISION, files=pins)
    (weights / MANIFEST).write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    verify_public(weights, encodings)


def prepare_lora(dest):
    folder = dest / "gpt-oss-20b"
    snapshot("openai/gpt-oss-20b", REVISION, folder, MODEL_FILES)
    verify_files(folder, MODEL_FILES)
    url = f"https://raw.githubusercontent.com/openai/grade-school-math/{DATA_REVISION}/grade_school_math/data/"
    for name, digest in DATA_FILES.items():
        get_file(
            url + name,
            dest / "gsm8k" / name,
            lambda f, d=digest: verify_files(f.parent, {f.name: d}),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("model", "reference", "lora"))
    parser.add_argument("--dest", type=Path, default=Path("data/public"))
    args = parser.parse_args(argv)
    if args.study != "model":
        get_file(REFERENCE_URL, args.dest / "reference.csv", reference)
    if args.study in ("model", "reference"):
        prepare_reference(args.dest)
    else:
        prepare_lora(args.dest)
    print("Verified", args.study, args.dest)


if __name__ == "__main__":
    main()
