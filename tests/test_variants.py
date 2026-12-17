import json
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

from aimo3.config import Settings
from aimo3.selection import Attempt, choose
from experiments.variants import (
    NoTools,
    changed_factors,
    decide,
    make_solver,
    resolve_plan,
)

ROOT = Path(__file__).resolve().parents[1]


class Variants(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((ROOT / "configs/experiments.json").read_text())
        self.plan = resolve_plan(self.raw)

    def test_stages_form_a_continuous_chain(self):
        stages = [f"S{i}" for i in range(7)]
        self.assertEqual(list(self.plan), stages)
        self.assertEqual([v["parent"] for v in self.raw.values()], [None, *stages[:-1]])
        self.assertEqual(self.raw["S2"]["set"], {"samples": 8})
        self.assertEqual(self.plan["S2"].vote, "majority")
        self.assertEqual(self.raw["S3"]["set"], {"vote": "entropy"})

    def test_change_one_factor(self):
        for label, item in list(self.raw.items())[1:]:
            factors = changed_factors(self.plan[item["parent"]], self.plan[label])
            self.assertEqual(factors, list(item["set"]))
        self.raw["S1"]["set"]["samples"] = 2
        with self.assertRaises(ValueError):
            resolve_plan(self.raw)

    def test_submission_parity(self):
        final = self.plan["S6"]
        self.assertEqual(final.settings(), Settings())
        self.assertEqual(
            (final.tools, final.prompt, final.vote), (True, "full", "entropy")
        )
        original = Obj(chat=object(), client=object(), workers=object())
        result = make_solver(Obj(attempt=original), final, 42)
        self.assertIs(result.attempt.chat, original.chat)
        self.assertIs(result.attempt.workers, original.workers)
        self.assertEqual(result.remaining, 50)

    def test_no_tools_enforced(self):
        chat = Obj(h=None, codec=None, stops=[])
        base = Obj(chat=chat, workers=object(), client=None)
        solver = make_solver(Obj(attempt=base), self.plan["S0"], 42)
        self.assertIsInstance(solver.attempt.workers, NoTools)
        with self.assertRaises(RuntimeError):
            solver.attempt.workers.evaluate("ignored")
        self.assertEqual(solver.settings.attempts, 1)
        self.assertEqual(solver.settings.budget(50, 0), 300)

    def test_rescore_identical_traces(self):
        records = [Attempt(3, 4, 1), Attempt(2, 4, 1), Attempt(1, 9, 0.1)]
        self.assertEqual(decide(records, "majority").answer, 4)
        self.assertEqual(decide(records, "entropy"), choose(records))
        self.assertEqual(decide(records, "entropy").answer, 9)
        truncated = decide(records, "entropy", 2)
        self.assertEqual((truncated.answer, len(truncated.completed)), (4, 2))
        self.assertTrue(truncated.early_stop)

    def test_invalid_and_ties(self):
        records = [Attempt(2, None), Attempt(3, 0, 1), Attempt(1, 3, 1)]
        for vote in ("majority", "entropy"):
            self.assertTrue(decide(records[:1], vote).fallback)
            self.assertFalse(decide(records, vote).fallback)
            self.assertEqual(decide(records, vote).answer, 0)
