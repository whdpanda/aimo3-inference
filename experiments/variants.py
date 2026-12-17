"""Resolve one-factor comparisons without changing the submission defaults."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace

from aimo3.config import Settings
from aimo3.generation import Generate, HarmonyChat
from aimo3.selection import Decision, choose, reached_quorum
from aimo3.solver import Solver

SHORT_PROMPT = (
    r"Solve the problem. Put the final integer between 0 and 99999 in \boxed{}."
)


@dataclass(frozen=True)
class Variant:
    tools: bool
    samples: int
    vote: str
    quorum: int | None
    adaptive: bool
    prompt: str
    temperature: float

    def __post_init__(self):
        if type(self.tools) is not bool or type(self.adaptive) is not bool:
            raise ValueError("Boolean flags required")
        if self.vote not in {"majority", "entropy"} or self.prompt not in {
            "short",
            "full",
        }:
            raise ValueError("Unknown vote or prompt")
        if not self.tools and self.prompt == "full":
            raise ValueError("The full prompt references the Python tool")
        if type(self.samples) is not int or not 1 <= self.samples <= Settings().kernels:
            raise ValueError("Invalid sample count")
        if self.quorum is not None and (
            type(self.quorum) is not int or not 1 <= self.quorum <= self.samples
        ):
            raise ValueError("Quorum outside the sample budget")
        if not 0 <= self.temperature <= 2:
            raise ValueError("Invalid sampling temperature")

    def settings(self, seed=42):
        defaults = Settings()
        # A threshold of N cannot truncate a batch of N trajectories.
        return replace(
            defaults,
            seed=seed,
            attempts=self.samples,
            stop_votes=self.quorum or self.samples,
            temperature=self.temperature,
            max_seconds=defaults.max_seconds if self.adaptive else defaults.min_seconds,
        )


def resolve_plan(definitions):
    resolved = {}
    for label, item in definitions.items():
        parent, changes = item["parent"], item["set"]
        if parent is None:
            if resolved:
                raise ValueError("Only the initial condition may have no parent")
            resolved[label] = Variant(**changes)
            continue
        if parent not in resolved or len(changes) != 1:
            raise ValueError(f"{label} needs a known parent and one changed factor")
        current = replace(resolved[parent], **changes)
        if current == resolved[parent]:
            raise ValueError(f"No change in {label}")
        resolved[label] = current
    return resolved


def decide(records, vote, quorum=None):
    """Re-score in observed completion order, optionally truncating the prefix."""
    if vote not in ("majority", "entropy"):
        raise ValueError(vote)
    prefix = []
    stop = False
    for record in records:
        prefix.append(record)
        if quorum is not None and reached_quorum(prefix, quorum):
            stop = True
            break
    if vote == "entropy":
        return choose(prefix, stop)
    counts = Counter(a.answer for a in prefix if a.answer is not None)
    return Decision(
        max(counts, key=counts.get, default=0), tuple(prefix), dict(counts), stop
    )


class ShortChat(HarmonyChat):
    def __init__(self, original, tools):
        self.h, self.codec, self.stops = original.h, original.codec, original.stops
        self.tools = tools

    def start(self, problem):
        h = self.h
        system = h.SystemContent.new().with_model_identity(SHORT_PROMPT)
        system = system.with_reasoning_effort(reasoning_effort=h.ReasoningEffort.HIGH)
        if self.tools:
            system = system.with_tools(
                h.ToolNamespaceConfig(
                    name="python",
                    description="Stateful Python. Use print() to return values.",
                    tools=[],
                )
            )
        return h.Conversation.from_messages(
            [
                h.Message.from_role_and_content(h.Role.SYSTEM, system),
                h.Message.from_role_and_content(h.Role.USER, problem),
            ]
        )


class NoTools:
    def borrow(self):
        return nullcontext(self)

    def evaluate(self, code):
        raise RuntimeError("Python disabled in this condition")


def make_solver(runtime, variant, seed):
    """Reuse model and kernel pools while resetting the per-run time budget."""
    cfg = variant.settings(seed)
    base = runtime.attempt
    chat = (
        base.chat if variant.prompt == "full" else ShortChat(base.chat, variant.tools)
    )
    pool = base.workers if variant.tools else NoTools()
    return Solver(Generate(cfg, chat, base.client, pool), cfg)


def changed_factors(a, b):
    x, y = asdict(a), asdict(b)
    return [key for key in x if x[key] != y[key]]
