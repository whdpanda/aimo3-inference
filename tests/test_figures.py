import json
import re
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from experiments.figures import pilot
from experiments.findings import tradeoff
from experiments.report import ROOT, files, render
from tools.review import write_review


class Figures(unittest.TestCase):
    def test_reference_entry_points(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        fragments = re.findall(r"results/reference\.md#([a-z-]+)", readme)
        self.assertEqual(len(fragments), 6)
        initial = render()
        self.assertIn("only completed measurement", initial)
        self.assertNotIn("![", initial)
        self.assertIn("../aimo3/solver.py", initial)
        current = (ROOT / "results/reference.md").read_text(encoding="utf-8")
        for fragment in fragments:
            for version in (initial, current):
                self.assertIn(
                    "## " + fragment.replace("-", " "), version.replace(",", "").lower()
                )

    def test_cost_language_preserves_regressions(self):
        base = {"correct": 6, "wall_s": 100}
        self.assertIn("drop", tradeoff(base, {"correct": 5, "wall_s": 80}))
        self.assertIn("more time", tradeoff(base, {"correct": 6, "wall_s": 120}))
        self.assertIn("10.0 seconds", tradeoff(base, {"correct": 8, "wall_s": 120}))

    def test_pilot_tracks_the_measured_report(self):
        data = json.loads((ROOT / "results/pilot.json").read_bytes())
        chart = (ROOT / "results/pilot.svg").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(chart, pilot(data))
        ElementTree.fromstring(chart)

    def test_private_cases_never_enter_the_public_bundle(self):
        stages = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
        result = dict(
            n=10,
            correct=5,
            generation_miss=2,
            selection_miss=1,
            fallback=2,
            used=30,
            tokens=40,
            calls=1,
            errors=0,
            wall_s=60,
            median_s=6,
            device_peak_mib=1,
            source="measured",
            early_stops=0,
        )
        runs = {f"{s}-42": dict(result) for s in stages}
        runs["S3-42"].update(
            source="replay S2",
            wall_s=None,
            median_s=None,
            device_peak_mib=None,
            early_stops=None,
        )
        paired = {
            f"{a} to {b} (42)": dict(wins=0, losses=0, unchanged=10)
            for a, b in zip(stages, stages[1:])
        }
        data = dict(inputs={"n": 10}, runs=runs, paired=paired)
        cases = {
            k: ["correct"] * 5
            + ["generation_miss"] * 2
            + ["selection_miss"]
            + ["fallback"] * 2
            for k in stages
        }
        bundle = {"results/" + name: raw for name, raw in files(data).items()}
        measured = bundle["results/reference.md"].decode()
        self.assertNotIn("only completed measurement", measured)
        self.assertEqual(measured.count("gained,"), 6)
        self.assertIn("No problem changed correctness.", measured)
        self.assertIn("../aimo3/selection.py", measured)
        for key, payload in bundle.items():
            self.assertNotIn("行号".encode(), payload)
            if key.endswith(".svg"):
                ElementTree.fromstring(payload)
                self.assertIn(Path(key).name, bundle["results/reference.md"].decode())
        timing = bundle["results/runtime.svg"].decode()
        self.assertEqual(re.findall(r">(S[0-9]+)<", timing), stages)
        self.assertIn("Replay of S2 candidates", timing)
        self.assertEqual(timing.count(">1.00<"), 6)
        self.assertEqual(timing.count(">—<"), 1)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report"
            write_review("reference", bundle, dest, cases)
            note = (dest.parent / "review" / "reference.md").read_text(encoding="utf-8")
            self.assertIn("../report/paired.svg", note)
            self.assertIn("| 10 | 空", note)
        runs["S3-42"].update(selection_miss=0, fallback=3)
        with self.assertRaisesRegex(ValueError, "Replay changed candidate coverage"):
            files(data)
