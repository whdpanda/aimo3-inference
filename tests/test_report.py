import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from aimo3.selection import Attempt
from experiments.campaign import schedule, source_identity, trial_path
from experiments.report import (
    ORIGINAL_RUNNER,
    ROOT,
    compile_results,
    export_results,
    pair,
    replay,
    summarize,
)
from experiments.variants import resolve_plan
from tools.publish_results import (
    ALLOWED,
    REFERENCE_SHA,
    artifacts,
    publish,
    verify_checkout,
)


def fixture(index=1):
    attempts = []
    for i in range(8):
        hit = i >= 4
        attempts.append(
            dict(
                asdict(Attempt(i + 1, 2 if hit else 1, 0.4 if hit else 1, tokens=25)),
                hit=hit,
            )
        )
    return dict(
        row=index,
        attempts=attempts,
        correct=False,
        fallback=False,
        gateway_match=False,
        early_stop=False,
        wall_s=0.25,
    )


def write_grid(folder, version, labels):
    plan = resolve_plan(json.loads((ROOT / "configs/experiments.json").read_text()))
    for (stage, seed), label in zip(schedule(), labels, strict=True):
        cfg = plan[stage]
        meta = dict(
            schema=1,
            n=1,
            stage=label,
            seed=seed,
            variant=asdict(cfg),
            runner_sha256=version,
            model="gpt-oss-120b/default/1",
            dataset_sha256="fixture",
            packages={},
            model_config_and_sizes="0" * 64,
        )
        one = fixture()
        one["attempts"] = one["attempts"][: cfg.quorum or cfg.samples]
        one["correct"] = one["gateway_match"] = (
            replay(one, cfg.vote, cfg.quorum)["outcome"] == "correct"
        )
        path = trial_path(folder, label, seed)
        lines = [
            {"manifest": meta},
            one,
            {"complete": True, "device_peak_mib": 1},
        ]
        path.write_text("\n".join(json.dumps(line) for line in lines))


class Reporting(unittest.TestCase):
    def test_deadline_is_not_a_quorum(self):
        cfg = resolve_plan(json.loads((ROOT / "configs/experiments.json").read_text()))[
            "S5"
        ]
        short = fixture()
        short["early_stop"] = True
        short["attempts"] = short["attempts"][:3]
        self.assertEqual(summarize([short], cfg, True)[0]["early_stops"], 0)
        short["attempts"] = fixture()["attempts"][:4]
        self.assertEqual(summarize([short], cfg, True)[0]["early_stops"], 1)

    def test_replay_and_losses(self):
        sample = fixture()
        self.assertEqual(replay(sample, "majority")["outcome"], "selection_miss")
        self.assertEqual(replay(sample, "entropy")["outcome"], "correct")
        self.assertEqual(replay(sample, "entropy", 4)["outcome"], "generation_miss")
        self.assertEqual(
            pair([True, False], [False, True]), {"wins": 1, "losses": 1, "unchanged": 0}
        )
        sample["attempts"][3]["hit"] = True
        with self.assertRaises(ValueError):
            replay(sample, "entropy")

    def test_original_traces_keep_their_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            legacy = ["S0", "S1", "S3", "S5", "S6", "S7"]
            write_grid(folder, ORIGINAL_RUNNER, legacy)
            before = {p: p.read_bytes() for p in folder.iterdir()}
            rows = {}
            data = compile_results(folder, cases=rows)
            self.assertEqual(data["runner_sha256"], ORIGINAL_RUNNER)
            self.assertEqual(list(rows), [f"S{i}" for i in range(7)])
            self.assertEqual(data["runs"]["S2-42"]["source"], "measured")
            self.assertEqual(data["runs"]["S3-42"]["source"], "replay S2")
            self.assertEqual(data["paired"]["S2 to S3 (42)"]["wins"], 1)
            self.assertEqual(before, {p: p.read_bytes() for p in folder.iterdir()})
            path = folder / "S3-42.jsonl"
            path.write_text(
                path.read_text().replace(ORIGINAL_RUNNER, source_identity(ROOT))
            )
            with self.assertRaisesRegex(ValueError, "Different runner revision"):
                compile_results(folder)

    def test_complete_grid_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_grid(
                folder, source_identity(ROOT), [stage for stage, _ in schedule()]
            )
            data = export_results(folder, folder / "report")
            for name in ("reference.md", "reference.json"):
                self.assertNotIn(b"\r", (folder / "report" / name).read_bytes())
            self.assertEqual(len(data["runs"]), 7)
            self.assertEqual(len(data["paired"]), 6)
            self.assertEqual(data["paired"]["S2 to S3 (42)"]["wins"], 1)
            self.assertIsNone(data["runs"]["S3-42"]["wall_s"])
            self.assertEqual(data["runs"]["S5-42"]["used"], 4)
            self.assertEqual(data["runs"]["S3-42"]["source"], "replay S2")
            self.assertIn("S1 to S2 (42)", data["paired"])
            with self.assertRaises(ValueError):
                artifacts(data)
            path = folder / "S6-42.jsonl"
            path.write_text(path.read_text().replace("fixture", "other"))
            with self.assertRaises(ValueError):
                compile_results(folder)

    def test_publication_boundaries(self):
        with self.assertRaises(ValueError):
            publish({"private.jsonl": b"no"})
        with patch("tools.publish_results.git", side_effect=["main", "", "other/repo"]):
            with self.assertRaises(RuntimeError):
                verify_checkout()
        info = dict(
            model="gpt-oss-120b/default/1",
            dataset_sha256=REFERENCE_SHA,
            n=10,
            model_config_and_sizes="a" * 64,
            packages=dict.fromkeys(
                (
                    "python",
                    "vllm",
                    "torch",
                    "openai-harmony",
                    "openai",
                    "transformers",
                    "jupyter-client",
                ),
                "1.0",
            ),
        )
        with self.assertRaises(ValueError):
            artifacts({"inputs": info, "runs": {}, "paired": {}})
        self.assertEqual(
            set(ALLOWED),
            {
                "results/reference.json",
                "results/reference.md",
                "results/outcomes.svg",
                "results/paired.svg",
                "results/runtime.svg",
            },
        )
        info["packages"]["torch"] = "private/path"
        with self.assertRaises(ValueError):
            artifacts({"inputs": info, "runs": {}, "paired": {}})
