"""Answer extraction and inverse-entropy voting. Pure Python, no model required."""

import math
import re
from collections import Counter
from dataclasses import dataclass

# Prefer the last boxed integer. A plain-language answer is a fallback.
_BOX = re.compile(r"\\boxed\s*[{]\s*([\d,]+)\s*[}]", re.ASCII)
_PLAIN = re.compile(r"final\s+answer\s+is\s*([\d,]+)", re.I | re.ASCII)


def extract_answer(text: str) -> int | None:
    for pattern in (_BOX, _PLAIN):
        hits = pattern.findall(text)
        if hits:
            digits = hits[-1].replace(",", "").lstrip("0")
            if len(digits) <= 5 and hits[-1].strip(","):
                return int(digits or "0")
    return None


@dataclass
class TokenEntropy:
    """Running mean of the entropy contributions of the returned top-k tokens."""

    total_bits: float = 0.0
    positions: int = 0

    def add(self, rows) -> None:
        for row in rows or ():
            if not isinstance(row, dict) or not row:
                continue
            # Log probabilities are in nats. The missing tail is left out.
            self.total_bits -= math.fsum(
                lp * math.exp(lp) for lp in row.values() if math.isfinite(lp)
            ) / math.log(2)
            self.positions += 1

    @property
    def mean(self) -> float:
        return self.total_bits / self.positions if self.positions else math.inf


@dataclass(frozen=True)
class Attempt:
    number: int
    answer: int | None
    entropy: float = math.inf
    tokens: int = 0
    calls: int = 0
    errors: int = 0
    failure: str = ""


@dataclass(frozen=True)
class Decision:
    answer: int
    completed: tuple[Attempt, ...]
    scores: dict[int, float]
    early_stop: bool

    @property
    def fallback(self) -> bool:
        return not self.scores


def choose(records: list[Attempt], early_stop: bool = False) -> Decision:
    """Break equal weights by completion order. Zero can also be a real answer."""
    scores = {}
    for record in records:
        if record.answer is None:
            continue
        weight = 1 / max(record.entropy, 1e-9)
        scores[record.answer] = scores.get(record.answer, 0.0) + weight
    answer = max(scores, key=scores.get, default=0)
    return Decision(answer, tuple(records), scores, early_stop)


def reached_quorum(records: list[Attempt], threshold: int) -> bool:
    counts = Counter(r.answer for r in records if r.answer is not None)
    return max(counts.values(), default=0) >= threshold
