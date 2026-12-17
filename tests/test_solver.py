import math
import unittest

from aimo3.config import Settings
from aimo3.selection import (
    Attempt,
    TokenEntropy,
    choose,
    extract_answer,
    reached_quorum,
)
from aimo3.solver import Solver


class Answers(unittest.TestCase):
    def test_bounded_integer(self):
        for text, answer in [
            (r"\boxed{0}", 0),
            (r"\boxed{1} then \boxed { 99,999 }", 99999),
            (r"\boxed{2} but final answer is 3", 2),
            ("Final Answer IS 0042", 42),
            (r"\boxed{100000}", None),
            (r"\boxed{-1}", None),
            (r"\boxed{2/3}", None),
            ("maybe 12", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(extract_answer(text), answer)

    def test_top_k_tail_is_not_renormalized(self):
        h = TokenEntropy()
        self.assertTrue(math.isinf(h.mean))
        h.add([None, {}, {"x": math.log(0.5), "y": math.log(0.5)}])
        h.add([{"z": math.log(0.25), "never": -math.inf}])
        self.assertAlmostEqual(h.mean, 0.75)
        self.assertEqual(h.positions, 2)

    def test_weighted_winner_can_differ_from_quorum(self):
        runs = [Attempt(1, 3, 0.1)] + [Attempt(i, 7, 1) for i in range(2, 6)]
        self.assertTrue(reached_quorum(runs, 4))
        self.assertEqual(choose(runs).answer, 3)

    def test_fallback_is_distinct_from_zero(self):
        self.assertTrue(choose([Attempt(1, None)]).fallback)
        self.assertFalse(choose([Attempt(1, 0, 0)]).fallback)
        self.assertFalse(reached_quorum([Attempt(i, None) for i in range(5)], 4))

    def test_tie_uses_completion_order(self):
        self.assertEqual(choose([Attempt(2, 8, 0.5), Attempt(1, 7, 0.5)]).answer, 8)

    def test_time_and_seed(self):
        cfg = Settings()
        self.assertEqual(cfg.budget(50, 0), 900)
        self.assertEqual(cfg.budget(50, 2100), 600)
        self.assertEqual(cfg.budget(50, 3000), 300)
        self.assertEqual(cfg.attempt_seed(7), 2401)

    def test_parallel_quorum_and_cancel(self):
        def answer(problem, index, cutoff, cancel):
            if index >= 4:
                cancel.wait(2)
            return Attempt(index + 1, 23, 0.5)

        solver = Solver(answer, Settings())
        result = solver.solve("synthetic")
        self.assertTrue(result.early_stop)
        self.assertEqual((result.answer, len(result.completed)), (23, 4))
        self.assertEqual(solver.remaining, 49)

    def test_failed_attempts_are_counted(self):
        def broken(*args):
            raise TimeoutError()

        result = Solver(broken, Settings(attempts=2, stop_votes=2)).solve("synthetic")
        self.assertTrue(result.fallback)
        self.assertEqual([a.failure for a in result.completed], ["TimeoutError"] * 2)
