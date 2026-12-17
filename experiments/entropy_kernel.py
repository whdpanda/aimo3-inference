"""CUDA implementation of the solver's top-five entropy statistic."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(LogP, Present, Sums, Counts, T, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    # Map eight lanes to each token, with three lanes left inactive.
    lane = tl.arange(0, TILE * 8)
    token = tile * TILE + lane // 8
    rank = lane % 8
    pos = row * T + token
    present = tl.load(Present + pos, mask=token < T, other=0).to(tl.int1)
    x = tl.load(LogP + pos * 5 + rank, mask=present & (rank < 5), other=0.0)
    x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
    total = tl.sum(-x * tl.exp(x), axis=0)
    count = tl.sum((present & (rank == 0)).to(tl.int32), axis=0)
    dst = row * tl.num_programs(1) + tile
    tl.store(Sums + dst, total)
    tl.store(Counts + dst, count)


@triton.jit
def _finish(Sums, Counts, Out, N, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    src = row * N + i
    total = tl.sum(tl.load(Sums + src, mask=i < N, other=0.0), axis=0)
    count = tl.sum(tl.load(Counts + src, mask=i < N, other=0), axis=0)
    bits = total * 1.4426950408889634 / tl.maximum(count, 1)
    tl.store(Out + row, tl.where(count > 0, bits, float("inf")))


def entropy_bits(logp, present):
    """Inputs are contiguous CUDA tensors [B,T,5] and [B,T] on one device."""
    if (
        logp.ndim != 3
        or logp.shape[-1] != 5
        or present.shape != logp.shape[:2]
        or logp.dtype != torch.float32
        or present.dtype != torch.bool
        or not logp.is_cuda
        or present.device != logp.device
        or not logp.is_contiguous()
        or not present.is_contiguous()
    ):
        raise ValueError("Expected contiguous CUDA fp32 [B,T,5] and bool [B,T]")
    b, t, _ = logp.shape
    if b == 0 or t == 0:
        return logp.new_full((b,), float("inf"))
    tile = 128
    n = triton.cdiv(t, tile)
    with torch.cuda.device(logp.device):
        sums = logp.new_empty((b, n))
        counts = torch.empty_like(sums, dtype=torch.int32)
        result = logp.new_empty(b)
        _partials[(b, n)](logp, present, sums, counts, t, TILE=tile)
        _finish[(b,)](sums, counts, result, n, WIDTH=triton.next_power_of_2(n))
    return result
