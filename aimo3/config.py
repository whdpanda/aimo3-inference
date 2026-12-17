"""Shared settings for inference, sampling, and time allocation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_name: str = "gpt-oss"
    context: int = 65_536
    min_free_tokens: int = 512
    kv_cache: str = "fp8_e4m3"
    memory_fraction: float = 0.96
    max_sequences: int = 256
    stream_interval: int = 200
    lookback_chunks: int = 32
    seed: int = 42
    temperature: float = 1.0
    min_p: float = 0.02
    logprobs: int = 5
    max_turns: int = 128
    attempts: int = 8
    stop_votes: int = 4
    kernels: int = 16
    python_seconds: float = 6
    acquire_seconds: float = 3
    request_seconds: float = 960
    startup_seconds: int = 180
    session_seconds: int = 17_400
    min_seconds: int = 300
    max_seconds: int = 900
    problems: int = 50

    def __post_init__(self):
        if not 1 <= self.stop_votes <= self.attempts <= self.kernels:
            raise ValueError("Require 1 <= stop_votes <= attempts <= kernels")
        if not 0 < self.min_seconds <= self.max_seconds:
            raise ValueError("Invalid time bounds")
        if not 0 < self.min_free_tokens < self.context:
            raise ValueError("Invalid context reserve")

    def budget(self, remaining: int, elapsed: float) -> float:
        """Reserve the minimum per later question, including the current one in remaining."""
        spare = (
            self.session_seconds - elapsed - self.min_seconds * max(remaining - 1, 0)
        )
        return max(self.min_seconds, min(self.max_seconds, spare))

    def attempt_seed(self, index: int) -> int:
        return (self.seed + index) ** 2
