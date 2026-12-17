import math
import unittest
from unittest.mock import Mock

from experiments.entropy import oracle, winner


class Entropy(unittest.TestCase):
    def test_missing_position_and_nonfinite_values(self):
        values, mask = Mock(), Mock()
        tail = [-math.inf, math.nan, math.inf]
        valid = [math.log(0.5), math.log(0.25), *tail]
        missing = [-math.inf] * 5
        values.tolist.return_value = [[valid, missing]] * 3
        mask.tolist.return_value = [[False, False], [True, False], [True, True]]
        self.assertEqual(oracle(values, mask), [math.inf, 1.0, 0.5])

    def test_weights_use_grouped_attempts(self):
        self.assertEqual(winner([math.inf] + [1.0] * 7), 1)
        self.assertEqual(winner([math.inf, 1, 0.1, 1, 1, 1, 1, 1]), 2)
