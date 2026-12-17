import os
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aimo3.kaggle import predict_one, reference_report, resolve_input, run_kaggle
from aimo3.selection import Attempt, choose


class Adapter(unittest.TestCase):
    def test_input_discovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expanded = root / "models" / "example" / "model" / "v1"
            expanded.mkdir(parents=True)
            self.assertEqual(resolve_input(root, "model/v1"), expanded)
            with self.assertRaises(FileNotFoundError):
                resolve_input(root, "missing")

    def test_reference_counts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.csv"
            path.write_text("id,problem,answer\nx,one,1\ny,two,2\n", encoding="utf-8")
            solver = Mock()
            solver.solve.side_effect = [
                choose([Attempt(1, 1, 0.1)]),
                choose([Attempt(1, None, failure="empty_generation")]),
            ]
            report = reference_report(solver, path)
            self.assertEqual(report["problems"], 2)
            self.assertEqual(report["correct"], 1)
            self.assertEqual(report["fallbacks"], 1)
            self.assertEqual(report["failed_attempts"], 1)

    def test_prediction_contract(self):
        solver = Mock()
        solver.solve.return_value = choose([Attempt(1, 42, 0.5)])
        polars = SimpleNamespace(DataFrame=lambda d: d)
        with patch.dict(sys.modules, {"polars": polars}):
            result = predict_one(
                solver, Mock(item=lambda: "abc"), Mock(item=lambda: "q")
            )
        self.assertEqual(result, {"id": ["abc"], "answer": [42]})
        solver.solve.assert_called_once_with("q")

    def test_rerun_precedes_reference_mode(self):
        server = Mock()
        name = "kaggle_evaluation.aimo_3_inference_server"
        fake = SimpleNamespace(AIMO3InferenceServer=server)
        with (
            patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "1"}),
            patch.dict(sys.modules, {name: fake}),
            patch(
                "aimo3.kaggle.prepare_environment",
                return_value=(Path("weights"), Path("data")),
            ),
            patch("aimo3.kaggle.start_solver", return_value=nullcontext()) as start,
        ):
            run_kaggle("reference")
        server.return_value.serve.assert_called_once_with()
        server.return_value.run_local_gateway.assert_not_called()
        start.assert_not_called()

    def test_invalid_mode_rejected_before_environment_setup(self):
        with patch("aimo3.kaggle.prepare_environment") as setup:
            with self.assertRaisesRegex(ValueError, "gateway or reference"):
                run_kaggle("unknown")
        setup.assert_not_called()
