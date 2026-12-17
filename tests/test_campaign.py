import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from aimo3.selection import Attempt, choose
from experiments.campaign import REPLAYS, cli, read_trial, run_trials, schedule
from experiments.measure import observe
from experiments.variants import resolve_plan

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))


class Campaign(unittest.TestCase):
    def setUp(self):
        self.variant = resolve_plan(PLAN)["S6"]
        self.solver = Mock()

    def test_zero_answer_and_fallback(self):
        self.solver.solve.return_value = choose(
            [Attempt(1, None, failure="turn_limit")]
        )
        row = observe(self.solver, {"problem": "hidden", "answer": 0}, 1, self.variant)
        self.assertFalse(row["correct"])
        self.assertTrue(row["gateway_match"])
        self.assertIsNone(row["attempts"][0]["entropy"])
        self.solver.solve.assert_called_once_with("hidden")
        self.assertNotIn("hidden", json.dumps(row, allow_nan=False))

    def test_resume_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors").touch()
            data = root / "reference.csv"
            data.write_text("id,problem,answer\nx,hidden,86543\n")
            self.solver.solve.return_value = choose([Attempt(1, 86543, 1.0, tokens=25)])
            args = (root, data, root, PLAN, [("S0", 42)], "rev")
            with (
                patch("experiments.campaign.model_signature", return_value="mock"),
                patch(
                    "experiments.campaign.start_solver", return_value=nullcontext(None)
                ) as start,
                patch("experiments.campaign.make_solver", return_value=self.solver),
                patch(
                    "experiments.measure.DeviceMemory",
                    return_value=nullcontext(Mock(peak=None)),
                ),
            ):
                run_trials(*args)
                run_trials(*args)
                self.assertEqual(start.call_count, 1)
                output = root / "S0-42.jsonl"
                text = output.read_text()
                self.assertNotIn("hidden", text)
                self.assertNotIn("86543", text)
                self.assertTrue(read_trial(output)[1][0]["correct"])
                data.write_text("id,problem,answer\nx,different,86543\n")
                with self.assertRaises(ValueError):
                    run_trials(*args)
                output.write_text("{}\n")
                with self.assertRaises(ValueError):
                    read_trial(output)

    def test_no_test_rerun(self):
        with patch.dict(os.environ, KAGGLE_IS_COMPETITION_RERUN="1"):
            with self.assertRaises(RuntimeError):
                run_trials(None, None, None, None, None, None)

    def test_budgeted_schedule(self):
        self.assertEqual(REPLAYS, {"S3": "S2"})
        self.assertEqual(
            schedule(), [(s, 42) for s in ("S0", "S1", "S2", "S4", "S5", "S6")]
        )

    def test_cli_rejects_replay_and_unknown_stages_before_loading_weights(self):
        args = ["campaign", "--reference", "csv", "--weights", "w", "--encodings", "e"]
        for stage in ("S3", "unknown"):
            with (
                self.subTest(stage=stage),
                patch("sys.argv", [*args, "--stages", stage]),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as failure,
            ):
                cli()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("S3 from S2", err.getvalue())
