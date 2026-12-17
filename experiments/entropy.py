"""Measure batched top-five entropy with the same missing-position policy as voting."""

import argparse
import math
import os
import time
from pathlib import Path

from aimo3.selection import Attempt, TokenEntropy, choose
from experiments.followup import environment, finish

SHAPE = (8, 4096, 5)
ATOL = 1e-6
RTOL = 1e-5


def eager(logp, present):
    import torch

    x = torch.where(present[:, :, None] & torch.isfinite(logp), logp, 0.0)
    bits = -(x * x.exp()).sum(dim=(1, 2)) / math.log(2)
    count = present.sum(dim=1)
    return torch.where(count > 0, bits / count.clamp_min(1), math.inf)


def sample(device, length):
    import torch

    rng = torch.Generator(device=device).manual_seed(42)
    logits = torch.randn((8, length, 16), generator=rng, device=device)
    x = logits.log_softmax(-1).topk(5).values.contiguous()
    present = torch.ones((8, length), dtype=torch.bool, device=device)
    present[0] = False
    present[1, 1:] = False
    present[2, ::3] = False
    x[3, :, 3:] = -math.inf
    x[4, 0] = x.new_tensor([math.nan, -math.inf, math.inf, -0.8, -1.2])
    x[5, 0] = -math.inf
    return x, present


def oracle(logp, present):
    answers = []
    for seq, valid in zip(logp.tolist(), present.tolist(), strict=True):
        tracker = TokenEntropy()
        tracker.add(
            dict(enumerate(row)) if flag else {}
            for row, flag in zip(seq, valid, strict=True)
        )
        answers.append(tracker.mean)
    return answers


def winner(means):
    labels = (None, 1, 2, 1, 2, 3, 3, 1)
    return choose(
        [
            Attempt(i + 1, answer, entropy)
            for i, (answer, entropy) in enumerate(zip(labels, means, strict=True))
        ]
    ).answer


def check(impl, device):
    import torch

    max_error = 0.0
    for length in (1, 257, SHAPE[1]):
        x, mask = sample(device, length)
        ref = oracle(x, mask)
        expected = x.new_tensor(ref)
        baseline, actual = eager(x, mask), impl(x, mask)
        for out in (baseline, actual):
            torch.testing.assert_close(out, expected, atol=ATOL, rtol=RTOL)
            if winner(out.tolist()) != winner(ref):
                raise ValueError("Numerical differences changed the fixture vote")
        torch.testing.assert_close(actual, baseline, atol=ATOL, rtol=RTOL)
        finite = expected.isfinite()
        error = (actual[finite] - expected[finite]).abs().max().item()
        max_error = max(error, max_error)
    return max_error


def run(out):
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Benchmarking requires compiled CUDA kernels")
    import torch
    from triton.testing import do_bench
    from experiments.entropy_kernel import entropy_bits

    record = environment("entropy")
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    record["max_abs_error_bits"] = check(entropy_bits, "cuda")
    x, mask = sample("cuda", SHAPE[1])
    # Dense benchmark. The parity cases above cover padding and nonfinite values.
    mask.fill_(True)
    torch.testing.assert_close(
        entropy_bits(x, mask), eager(x, mask), atol=ATOL, rtol=RTOL
    )
    for name, impl in (("torch_ms", eager), ("triton_ms", entropy_bits)):
        impl(x, mask)
        torch.cuda.synchronize()
        record[name] = do_bench(
            lambda: impl(x, mask), warmup=100, rep=500, quantiles=[0.5, 0.95]
        )
    record["wall_s"] = time.monotonic() - start
    finish(out, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
