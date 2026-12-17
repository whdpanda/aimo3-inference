"""Publish only derived reference aggregates from a clean checkout."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from experiments.campaign import (
    COMPETITION_ID,
    HF_ID,
    REFERENCE_SEED,
    REPLAYS,
    schedule,
)
from experiments.report import ROOT, compile_results, files
from tools.review import write_review

REPO = "whdpanda/aimo3-inference"
ALLOWED = (
    "results/reference.json",
    "results/reference.md",
    "results/outcomes.svg",
    "results/paired.svg",
    "results/runtime.svg",
)
REPORTS = {
    "reference": (ALLOWED, "Report paired GPT-OSS-120B reference measurements"),
    "lora": (
        (
            "results/lora.json",
            "results/lora.md",
            "results/training.svg",
            "results/transfer.svg",
        ),
        "Report GPT-OSS-20B adapter measurements",
    ),
    "entropy": (
        ("results/entropy.json", "results/entropy.md", "results/latency.svg"),
        "Report top-five entropy GPU measurements",
    ),
}
REFERENCE_SHA = "775ca45953577c97de374dd5bf02cd7cec178e60fd8fba0542965c709a9e281f"
ORIGINS = {
    f"https://github.com/{REPO}.git",
    f"https://github.com/{REPO}",
    f"git@github.com:{REPO}.git",
    f"ssh://git@github.com/{REPO}.git",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never"),
    ).strip()


def artifacts(data):
    info = data["inputs"]
    if info["dataset_sha256"] != REFERENCE_SHA or info["n"] != 10:
        raise ValueError(
            "Publication requires the pinned ten-row reference set in its original order"
        )
    if info["model"] not in (COMPETITION_ID, HF_ID) or not re.fullmatch(
        "[a-f0-9]{64}", info["model_config_and_sizes"]
    ):
        raise ValueError("Unexpected model identity")
    expected = {
        "python",
        "vllm",
        "torch",
        "openai-harmony",
        "openai",
        "transformers",
        "jupyter-client",
    }
    if set(info["packages"]) != expected or not all(
        isinstance(v, str) and re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{0,45}", v)
        for v in info["packages"].values()
    ):
        raise ValueError("Missing or invalid package versions")
    expected_runs = {f"{stage}-{seed}" for stage, seed in schedule()}
    expected_runs.update(f"{stage}-{REFERENCE_SEED}" for stage in REPLAYS)
    if set(data["runs"]) != expected_runs or any(
        r["n"] != 10 for r in data["runs"].values()
    ):
        raise ValueError("Incomplete evaluation grid")
    if any(
        r["device_peak_mib"] is None
        for r in data["runs"].values()
        if r["source"] == "measured"
    ):
        raise ValueError("No device telemetry for at least one measured run")
    return {"results/" + name: blob for name, blob in files(data).items()}


def verify_checkout():
    if git("branch", "--show-current") != "main" or git("status", "--porcelain"):
        raise RuntimeError("A clean main checkout is required")
    for flags in ((), ("--push",)):
        if git("remote", "get-url", *flags, "--all", "origin") not in ORIGINS:
            raise RuntimeError("Wrong origin")
    git("fetch", "--no-tags", "origin", "refs/heads/main")
    if git("rev-parse", "FETCH_HEAD") != git("rev-parse", "HEAD"):
        raise RuntimeError(
            "Remote main differs. Revalidate on the current main branch."
        )


def verify_remote(commit, outputs):
    git("fetch", "--no-tags", "origin", "refs/heads/main")
    if git("rev-parse", "FETCH_HEAD") != commit:
        raise RuntimeError(
            "Remote main moved. Verify the current report before retrying."
        )
    for name, payload in outputs.items():
        actual = subprocess.check_output(["git", "show", commit + ":" + name], cwd=ROOT)
        if actual != payload:
            raise RuntimeError(f"Published bytes differ for {name}")
    print(f"Verified https://github.com/{REPO}/commit/{commit}")
    return commit


def publish(outputs, study="reference"):
    allowed, message = REPORTS[study]
    if set(outputs) != set(allowed):
        raise ValueError("Unexpected publication files")
    verify_checkout()
    for name in allowed:
        path = ROOT / name
        if (
            path.is_symlink()
            or path.parent.is_symlink()
            or path.resolve().parent != ROOT / "results"
        ):
            raise ValueError("Invalid report destination")
    (ROOT / "results").mkdir(exist_ok=True)
    for name in allowed:
        (ROOT / name).write_bytes(outputs[name])
    git("add", "--", *allowed)
    changes = set(git("diff", "--cached", "--name-only").splitlines())
    if not changes:
        return verify_remote(git("rev-parse", "HEAD"), outputs)
    if not changes.issubset(allowed):
        raise RuntimeError("Unexpected staged changes")
    git("diff", "--cached", "--check")
    for name in allowed:
        raw = subprocess.check_output(["git", "show", ":" + name], cwd=ROOT)
        if raw != outputs[name]:
            raise RuntimeError("Staged report changed during validation")
    git("commit", "-m", message, "--", *allowed)
    commit = git("rev-parse", "HEAD")
    if not set(
        git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines()
    ).issubset(allowed):
        raise RuntimeError("Unexpected files in result commit")
    git("push", "origin", "HEAD:refs/heads/main")
    if git("ls-remote", "origin", "refs/heads/main").split()[0] != commit:
        raise RuntimeError("Cannot verify the published commit")
    return verify_remote(commit, outputs)


def deliver(study, outputs, dest, push):
    if set(outputs) != set(REPORTS[study][0]):
        raise ValueError("Incomplete report bundle")
    dest.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name, payload in outputs.items():
        target = dest / Path(name).name
        if target.is_symlink():
            raise ValueError("Unexpected symlink in report directory")
        target.write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
        print(name, hashes[name])
    if push:
        commit = publish(outputs, study)
        proof = ROOT / "build" / "receipts"
        proof.mkdir(exist_ok=True, parents=True)
        receipt = dict(repo=REPO, branch="main", commit=commit, sha256=hashes)
        (proof / f"{study}-{commit}.json").write_bytes(
            (json.dumps(receipt, indent=2) + "\n").encode()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/report"))
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    cases = {}
    output = artifacts(compile_results(args.folder, cases=cases))
    write_review("reference", output, args.out, cases)
    deliver("reference", output, args.out, args.push)
