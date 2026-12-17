import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from aimo3.__main__ import main
from aimo3.config import Settings
from aimo3.selection import Attempt
from aimo3.solver import Solver
from tools import prepare_public


class CommandLine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "input.jsonl"
        self.verify = self.enterContext(patch("aimo3.__main__.verify_public"))
        self.start = self.enterContext(patch("aimo3.__main__.start_solver"))
        self.enterContext(patch.dict(os.environ))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))

    def test_download_for_inference_skips_labeled_data(self):
        with (
            patch.object(prepare_public, "get_file") as download,
            patch.object(prepare_public, "prepare_reference") as model,
        ):
            prepare_public.main(["model", "--dest", str(self.path.parent)])
            download.assert_not_called()
            model.assert_called_once_with(self.path.parent)

    def test_check_validates_without_running_a_server(self):
        base = self.path.parent
        main(["--check", "--data-dir", str(base)])
        self.verify.assert_called_once_with(base / "gpt-oss-120b", base / "encodings")
        self.start.assert_not_called()

    def test_batch_shares_solver_and_distinguishes_zero_from_fallback(self):
        def attempt(question, index, cutoff, cancel):
            answer = 0 if question == "Compute 1 minus 1." else None
            return Attempt(index + 1, answer, 1.0)

        solver = Solver(attempt, Settings())
        self.start.return_value = nullcontext(solver)
        self.path.write_text(
            '{"id":"a","problem":"Compute 1 minus 1."}\n'
            '{"id":"b","problem":"No answer available."}\n',
            encoding="utf-8",
        )
        main(["--jsonl", str(self.path)])
        self.start.assert_called_once()
        self.assertEqual(solver.remaining, 48)
        first, second = map(json.loads, self.output.getvalue().splitlines())
        self.assertEqual(
            first, dict(id="a", answer=0, fallback=False, attempts=4, early_stop=True)
        )
        self.assertEqual(
            second, dict(id="b", answer=0, fallback=True, attempts=8, early_stop=False)
        )

    def test_single_problem_from_argument_or_stdin(self):
        for args in ([], ["--problem", "Question"]):
            with self.subTest(args=args), patch("sys.stdin", StringIO("Question\n")):
                solver = Solver(
                    lambda q, i, *_: Attempt(i + 1, len(q), 1.0), Settings()
                )
                self.start.return_value = nullcontext(solver)
                main(args)
                result = json.loads(self.output.getvalue().splitlines()[-1])
                self.assertEqual(result["answer"], 8)
                self.assertNotIn("Question", self.output.getvalue())

    def test_invalid_inputs_fail_before_loading_the_model(self):
        row = '{"id":"a","problem":"q"}\n'
        for bad in (
            "",
            "undefined",
            '{"id":"a","problem":"q","answer":42}',
            row + row,
            '{"id":"a","problem":" "}',
            "".join(json.dumps(dict(id=str(i), problem="q")) + "\n" for i in range(51)),
        ):
            self.path.write_text(bad, encoding="utf-8")
            with self.subTest(length=len(bad)), self.assertRaises(SystemExit):
                main(["--jsonl", str(self.path)])
        self.verify.assert_not_called()
        self.start.assert_not_called()
