import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.dataset import read_labeled
from experiments.pilot import screen
from experiments.pilot_report import summarize_pilot


class DatasetTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "reference.csv"

    def write(self, rows):
        self.path.write_text("id,problem,answer\n" + rows, encoding="utf-8")

    def test_reject_invalid_rows(self):
        for bad in ("", "a,p,100000\n", "a,p,-1\n", "x,p,2\nx,p,3\n", "x,,0\n"):
            self.write(bad)
            with self.assertRaises(ValueError):
                read_labeled(self.path)

    def test_order_changes_hash(self):
        self.write("a,one,1\nb,two,2\n")
        _, first = read_labeled(self.path)
        self.write("b,two,2\na,one,1\n")
        self.assertNotEqual(first, read_labeled(self.path)[1])

    def test_pilot_pairs_and_redaction(self):
        seen = []

        def fake(port, route, body=None):
            if route == "version":
                return {"version": "mock"}
            if route == "tags":
                return {"models": [{"name": "qwen3:8b", "digest": "mock"}]}
            self.assertEqual(
                set(body), {"prompt", "model", "think", "stream", "system", "options"}
            )
            seen.append((body["prompt"], body["system"]))
            return {
                "response": r"\boxed{42}",
                "eval_count": 4,
                "prompt_eval_count": 10,
                "done_reason": "stop",
            }

        self.write("x,privateA,42\ny,privateB,2\n")
        out = self.path.with_suffix(".jsonl")
        with patch("experiments.pilot.request_local", side_effect=fake):
            screen(self.path, out, 1111)
            with self.assertRaises(FileExistsError):
                screen(self.path, out, 1111)
        text = out.read_text(encoding="utf-8")
        self.assertNotIn("private", text)
        summary = summarize_pilot(out)
        self.assertEqual(summary["conditions"]["concise"]["correct"], 1)
        self.assertEqual(summary["concise_vs_standard"]["valid"]["unchanged"], 2)
        out.write_text("\n".join(text.splitlines()[:-1]), encoding="utf-8")
        with self.assertRaises(ValueError):
            summarize_pilot(out)
        rows = [json.loads(line) for line in text.splitlines()[1:]]
        self.assertEqual([r["correct"] for r in rows], [True, True, False, False])
        self.assertEqual(
            [x[0] for x in seen], ["privateA", "privateA", "privateB", "privateB"]
        )
        self.assertEqual(seen[0][1], seen[3][1])
        self.assertEqual(seen[1][1], seen[2][1])
        self.assertNotEqual(seen[0][1], seen[1][1])
