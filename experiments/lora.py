"""Attention LoRA on GPT-OSS-20B. Keep weights and per-example outcomes private."""

import argparse
import hashlib
import json
import math
import re
import time
import unicodedata
from pathlib import Path

from aimo3.selection import extract_answer
from experiments.dataset import read_labeled
from experiments.followup import environment, finish
from tools.publish_results import REFERENCE_SHA

REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
DATA_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
# Git blob IDs for plain files, SHA-256 for LFS payloads.
MODEL_FILES = {
    "chat_template.jinja": "dc7bb11927d29f653ba2740f2db2c688fd77592f",
    "config.json": "8fb5a4a03376ab5a12afd94b4ed93da61edf5b1c",
    "generation_config.json": "86f91466555bd40e3de0b1edee3d5d82f4ccdbfe",
    "model-00000-of-00002.safetensors": "16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427",
    "model-00001-of-00002.safetensors": "4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea",
    "model-00002-of-00002.safetensors": "a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303",
    "model.safetensors.index.json": "ae08521471ab125be4af84d0e51ecfc245830119",
    "special_tokens_map.json": "73bd12e55e2004cdfff088f85092b39dba2ccdd0",
    "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
    "tokenizer_config.json": "c021cddb0a9dd35b1bf83a9f145be2d9b3757891",
}
DATA_FILES = {
    "test.jsonl": "e4c2ff4942b9a78bd74f04141224c11e28d12dc9",
    "train.jsonl": "7d97154b91aef28d01c3301741c81ce90039a4b1",
}
TRAIN = 256
TEST = 64
ACCUM = 8
MAX_TOKENS = 1024
NEW_TOKENS = 256
LR = 1e-4
RANK = 16
SEED = 42
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
PROMPT = r"Give a short calculation. End with the integer in \boxed{}."


def verify_files(folder, expected):
    for name, digest in expected.items():
        path = folder / name
        if len(digest) == 40:
            h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        else:
            h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"File content differs from pinned version: {name}")


def question_key(question):
    text = unicodedata.normalize("NFKC", question).casefold()
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def select(lines, excluded, count):
    """Use predetermined hash order. Protect all eligible test rows before training."""
    rows = {}
    for line in lines:
        row = json.loads(line)
        problem = row["question"].strip()
        key = question_key(problem)
        work, sep, answer = row["answer"].rpartition("####")
        digits = answer.strip().replace(",", "")
        if not sep or not re.fullmatch(r"[0-9]{1,5}", digits) or key in excluded:
            continue
        work = re.sub(r"<<[^>]*>>", "", work).strip()
        if problem and work:
            rows.setdefault(key, dict(problem=problem, answer=int(digits), work=work))
    if len(rows) < count:
        raise ValueError("Insufficient eligible examples")
    excluded.update(rows)
    return [rows[k] for k in sorted(rows)[:count]]


def inputs(data, reference):
    verify_files(data, DATA_FILES)
    ref, sha = read_labeled(reference)
    if sha != REFERENCE_SHA:
        raise ValueError("Unexpected AIMO3 reference set")
    excluded = {question_key(row["problem"]) for row in ref}
    with (data / "test.jsonl").open(encoding="utf-8") as f:
        test = select(f, excluded, TEST)
    with (data / "train.jsonl").open(encoding="utf-8") as f:
        train = select(f, excluded, TRAIN)
    return train, {"gsm8k": test, "reference": ref}


def prefix(tokenizer, row):
    chat = [{"role": "user", "content": row["problem"] + "\n\n" + PROMPT}]
    text = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    # Fix the template date so the paired prompts are identical across runs.
    text = re.sub(
        r"(?m)^Current date: \d{4}-\d{2}-\d{2}$",
        "Current date: 2026-12-16",
        text,
        count=1,
    )
    if not text.endswith("<|start|>assistant"):
        raise ValueError("Unexpected Harmony generation prefix")
    return tokenizer.encode(
        text + "<|channel|>final<|message|>", add_special_tokens=False
    )


def training_pair(tokenizer, row):
    prompt = prefix(tokenizer, row)
    answer = row["work"] + "\n" + rf"\boxed{{{row['answer']}}}<|return|>"
    target = tokenizer.encode(answer, add_special_tokens=False)
    if not target or len(prompt) + len(target) > MAX_TOKENS:
        raise ValueError("Unexpected training sequence length, no silent truncation")
    return prompt + target, [-100] * len(prompt) + target


def evaluate(model, tokenizer, splits):
    import torch

    model.eval()
    scores = {}
    with torch.inference_mode():
        for name, rows in splits.items():
            scores[name] = []
            for start in range(0, len(rows), 4):
                batch = rows[start : start + 4]
                prompts = [prefix(tokenizer, r) for r in batch]
                packed = tokenizer.pad(
                    {"input_ids": prompts}, padding=True, return_tensors="pt"
                )
                tokens = packed["input_ids"].to("cuda")
                out = model.generate(
                    input_ids=tokens,
                    attention_mask=packed["attention_mask"].to("cuda"),
                    use_cache=True,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row, ids in zip(batch, out[:, tokens.shape[1] :], strict=True):
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    guess = extract_answer(text)
                    scores[name].append(
                        "missing"
                        if guess is None
                        else "hit"
                        if guess == row["answer"]
                        else "miss"
                    )
    return scores


def adapter_hash(model):
    from peft import get_peft_model_state_dict

    h = hashlib.sha256()
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if not state or any("lora_" not in key for key in state):
        raise ValueError("Expected only LoRA weights")
    for key, weight in sorted(state.items()):
        h.update(key.encode() + b"\0")
        value = weight.detach().float().cpu().contiguous()
        if not value.isfinite().all():
            raise ValueError("Nonfinite adapter")
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def fit(model, pairs, params, log):
    import torch

    model.train()
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    history = []
    if len(pairs) != TRAIN or TRAIN % ACCUM:
        raise ValueError("Incomplete batch")
    for start in range(0, TRAIN, ACCUM):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for tokens, labels in pairs[start : start + ACCUM]:
            loss = (
                model(
                    input_ids=torch.tensor([tokens], device="cuda"),
                    labels=torch.tensor([labels], device="cuda"),
                    use_cache=False,
                ).loss
                / ACCUM
            )
            total += loss.item()
            if not math.isfinite(total):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True
        ).item()
        if norm <= 0:
            raise FloatingPointError("No gradient")
        optimizer.step()
        step = dict(step=len(history) + 1, loss=total, gradient_norm=norm)
        history.append(step)
        print(json.dumps(step, allow_nan=False), file=log, flush=True)
    optimizer.zero_grad(set_to_none=True)
    return history


def run(args, train, splits):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config, set_seed

    record = environment("lora")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support required")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pairs = [training_pair(tokenizer, r) for r in train]
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0},
        quantization_config=Mxfp4Config(dequantize=True),
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    size = sum(p.numel() for p in base.parameters())
    if (
        base.config.model_type != "gpt_oss"
        or not 20_000_000_000 < size < 22_000_000_000
    ):
        raise ValueError("Unexpected base architecture or parameter count")
    record.update(base_parameters=size, before=evaluate(base, tokenizer, splits))
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    cfg = LoraConfig(
        r=RANK,
        lora_alpha=2 * RANK,
        lora_dropout=0.0,
        target_modules=list(TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if len(trainable) != 2 * len(TARGETS) * base.config.num_hidden_layers or any(
        "lora_" not in k for k in trainable
    ):
        raise ValueError("Unexpected trainable tensors")
    record["trainable_parameters"] = sum(p.numel() for p in trainable.values())
    record["initial_sha256"] = adapter_hash(model)
    torch.cuda.reset_peak_memory_stats()
    with (args.out / "steps.jsonl").open("x", encoding="utf-8") as log:
        record["steps"] = fit(model, pairs, list(trainable.values()), log)
    record["train_peak_bytes"] = torch.cuda.max_memory_allocated()
    record["trained_sha256"] = adapter_hash(model)
    if record["initial_sha256"] == record["trained_sha256"]:
        raise RuntimeError("Adapter did not change")
    path = args.out / "adapter"
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    base = model.unload()
    base.gradient_checkpointing_disable()
    reloaded = PeftModel.from_pretrained(base, path, local_files_only=True)
    record["reloaded_sha256"] = adapter_hash(reloaded)
    if record["trained_sha256"] != record["reloaded_sha256"]:
        raise RuntimeError("Saved adapter did not round-trip")
    record["after"] = evaluate(reloaded, tokenizer, splits)
    record["wall_s"] = time.monotonic() - start
    finish(args.out, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    train, splits = inputs(args.data, args.reference)
    verify_files(args.model, MODEL_FILES)
    if args.check:
        print(
            "Verified model and datasets",
            len(train),
            {k: len(v) for k, v in splits.items()},
        )
    else:
        run(args, train, splits)


if __name__ == "__main__":
    main()
