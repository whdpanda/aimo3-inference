"""Check the public reports using only the committed aggregates."""

import json
import re
import unittest
from pathlib import Path

from experiments import figures
from experiments.campaign import REFERENCE_SEED
from experiments.followup import source_sha
from experiments.report import ROOT
from tools.publish_results import REFERENCE_SHA, artifacts
from tools.publish_study import adapter_report, benchmark, kernel_report

RESULTS = ROOT / "results"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_bytes())


class PublishedResults(unittest.TestCase):
    def check_file(self, name, expected):
        with self.subTest(name=name):
            actual = (RESULTS / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(actual, expected)

    def test_reference(self):
        data = load("reference")
        for name, payload in artifacts(data).items():
            self.check_file(Path(name).name, payload)
        runs = data["runs"]
        live = runs[f"S2-{REFERENCE_SEED}"]
        replay = runs[f"S3-{REFERENCE_SEED}"]
        self.assertIsNone(replay["wall_s"])
        for field in ("used", "tokens", "calls", "errors", "failures"):
            self.assertEqual(live[field], replay[field])
        pilot = load("pilot")
        self.assertEqual(pilot["run"]["dataset_sha256"], REFERENCE_SHA)
        self.check_file("pilot.svg", figures.pilot(pilot))

    def test_readme_stage_table(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        table = {}
        for line in text.splitlines():
            if match := re.match(r"^\| \[?(S\d+)\b", line):
                table[match[1]] = [s.strip() for s in line.split("|")[-3:-1]]
        expected = {}
        for stage, row in figures.stages(load("reference")):
            seconds = row["wall_s"]
            time = "Replay" if seconds is None else f"{seconds / 60:.2f}"
            expected[stage] = [f"{row['correct']}/{row['n']}", time]
        self.assertEqual(table, expected)

    def test_lora(self):
        data = load("lora")
        self.assertEqual(data["source_sha256"], source_sha("lora"))
        self.assertEqual(data["reference_sha256"], REFERENCE_SHA)
        self.assertTrue(data["reload_verified"])
        self.assertNotEqual(data["initial_sha256"], data["reloaded_sha256"])
        self.assertEqual(data["windows"][-1]["end"], data["optimizer_steps"])
        for row in data["evaluation"].values():
            self.assertEqual(
                row["wins"] - row["losses"],
                row["after_correct"] - row["before_correct"],
            )
            self.assertEqual(row["wins"] + row["losses"] + row["unchanged"], row["n"])
        self.check_file("lora.md", adapter_report(data))
        self.check_file("training.svg", figures.training(data))
        self.check_file("transfer.svg", figures.transfer(data))

    def test_entropy(self):
        data = load("entropy")
        self.assertEqual(data["source_sha256"], source_sha("entropy"))
        timings = {
            key: [data[key]["p50"], data[key]["p95"]]
            for key in ("torch_ms", "triton_ms")
        }
        values = benchmark(dict(timings, max_abs_error_bits=data["max_abs_error_bits"]))
        for name, value in values.items():
            self.assertEqual(data[name], list(value) if name == "shape" else value)
        self.check_file("entropy.md", kernel_report(data))
        self.check_file("latency.svg", figures.latency(data))

    def test_local_links(self):
        pages = [ROOT / "README.md", *ROOT.glob("docs/*.md"), *RESULTS.glob("*.md")]
        for page in pages:
            for target in re.findall(
                r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")
            ):
                if "://" in target:
                    continue
                with self.subTest(page=page.name, target=target):
                    name, _, anchor = target.partition("#")
                    path = (page.parent / name).resolve() if name else page
                    self.assertTrue(path.is_relative_to(ROOT))
                    self.assertTrue(
                        path.is_dir() if name.endswith("/") else path.is_file()
                    )
                    if anchor:
                        headings = re.findall(
                            r"^#+ (.*)$", path.read_text(encoding="utf-8"), re.MULTILINE
                        )
                        slugs = {
                            re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                            for h in headings
                        }
                        self.assertIn(anchor, slugs)
