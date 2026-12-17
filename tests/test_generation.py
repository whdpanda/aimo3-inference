import math
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

from aimo3.config import Settings
from aimo3.generation import Generate
from aimo3.runtime import server_command


class Stream(list):
    closed = False

    def close(self):
        self.closed = True


def piece(text):
    logprobs = Obj(top_logprobs=[{"x": math.log(0.5), "y": math.log(0.5)}])
    return Obj(choices=[Obj(text=text, token_ids=[10], logprobs=logprobs)])


class Generation(unittest.TestCase):
    def setUp(self):
        self.chat = Mock(stops=[100])
        self.chat.encode.return_value = [1, 2, 3]
        self.client, self.pool, self.worker = Mock(), Mock(), Mock()
        self.pool.borrow.return_value = nullcontext(self.worker)
        self.generate = Generate(Settings(), self.chat, self.client, self.pool)

    def run_case(self):
        return self.generate("synthetic", 2, time.monotonic() + 60, threading.Event())

    def test_tool_and_streaming_box(self):
        call = Stream([piece("python")])
        final = Stream([piece(r"\box"), piece("ed{"), piece("42}")])
        self.client.completions.create.side_effect = [call, final]
        self.chat.receive.return_value = ("python", "print(6*7)")
        self.worker.evaluate.return_value = ("42", False)
        a = self.run_case()
        self.assertEqual((a.answer, a.tokens, a.calls, a.errors), (42, 4, 1, 0))
        self.assertAlmostEqual(a.entropy, 1)
        self.worker.evaluate.assert_called_once_with("print(6*7)")
        self.chat.respond.assert_called_once_with(self.chat.start.return_value, "42")
        self.assertTrue(call.closed and final.closed)
        self.assertEqual(self.client.completions.create.call_args.kwargs["seed"], 1936)

    def test_text_fallback_after_tool_error(self):
        self.client.completions.create.side_effect = [
            Stream([piece("bad")]),
            Stream([piece("end")]),
        ]
        self.chat.receive.side_effect = [
            ("python", "1/0"),
            ("final", "Final answer is 9"),
        ]
        self.worker.evaluate.return_value = ("ZeroDivisionError", True)
        a = self.run_case()
        self.assertEqual((a.answer, a.calls, a.errors), (9, 1, 1))

    def test_stop_before_network(self):
        stop = threading.Event()
        stop.set()
        a = self.generate("", 0, time.monotonic() + 1, stop)
        self.assertIsNone(a.answer)
        self.pool.borrow.assert_not_called()
        self.client.completions.create.assert_not_called()

    def test_context_reserve(self):
        self.chat.encode.return_value = [0] * 65_500
        self.assertEqual(self.run_case().failure, "context_limit")
        self.client.completions.create.assert_not_called()

    def test_vllm_flags(self):
        cmd = server_command(Path("model"), Settings(), 8123)
        for key, value in [
            ("--host", "127.0.0.1"),
            ("--port", "8123"),
            ("--kv-cache-dtype", "fp8_e4m3"),
            ("--max-model-len", "65536"),
        ]:
            self.assertEqual(cmd[cmd.index(key) + 1], value)
