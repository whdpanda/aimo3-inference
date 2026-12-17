import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments import lora


def example(text, value):
    return json.dumps({"question": text, "answer": f"a=<<2+3=5>>5\n#### {value}"})


class Selection(unittest.TestCase):
    def test_holdout_and_order(self):
        held = {lora.question_key("Question 1")}
        rows = [example("QUESTION   1", 1), example("Two", 2), example("Three", 3)]
        test = lora.select(rows, held, 1)
        self.assertNotEqual(test[0]["answer"], 1)
        self.assertEqual(len(held), 3)
        self.assertEqual(
            lora.select(rows + [example("four", 4)], held, 1)[0]["answer"], 4
        )
        self.assertEqual(
            lora.select(rows, set(), 2), lora.select(reversed(rows), set(), 2)
        )

    def test_integer_filter_and_duplicates(self):
        lines = [
            example("x", -2),
            example("y", "1,000"),
            example("z", 100000),
            example("Ｙ", "1,000"),
        ]
        self.assertEqual(
            lora.select(lines, set(), 1),
            [{"problem": "y", "answer": 1000, "work": "a=5"}],
        )
        with self.assertRaises(ValueError):
            lora.select(lines, set(), 2)

    def test_training_mask(self):
        class Tokens:
            def apply_chat_template(self, chat, **kwargs):
                return (
                    "Current date: 2030-01-01\n"
                    + chat[0]["content"]
                    + "<|start|>assistant"
                )

            def encode(self, text, **kwargs):
                return list(map(ord, text))

        row = {"problem": "Problem", "work": "2+3=5", "answer": 5}
        tokens, labels = lora.training_pair(Tokens(), row)
        prompt = lora.prefix(Tokens(), row)
        self.assertEqual(labels[: len(prompt)], [-100] * len(prompt))
        self.assertEqual(labels[len(prompt) :], tokens[len(prompt) :])
        self.assertNotIn("2030-01-01", "".join(map(chr, prompt)))
        self.assertTrue("".join(map(chr, tokens)).endswith(r"\boxed{5}<|return|>"))

    def test_git_blob_and_lfs_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = b"abc\n"
            (root / "plain").write_bytes(raw)
            (root / "weight").write_bytes(raw)
            pins = {
                "plain": hashlib.sha1(b"blob 4\0" + raw).hexdigest(),
                "weight": hashlib.sha256(raw).hexdigest(),
            }
            lora.verify_files(root, pins)
            (root / "weight").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                lora.verify_files(root, pins)
