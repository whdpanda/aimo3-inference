import json
import unittest
from xml.etree import ElementTree

from experiments.followup import PACKAGES, source_sha
from tools.publish_results import REPORTS
from tools.publish_study import artifacts


def fixture(study):
    return dict(
        source_sha256=source_sha(study),
        gpu="NVIDIA Test",
        python="3.12",
        cuda="12.8",
        packages=dict.fromkeys(PACKAGES[study], "1.0"),
        wall_s=1.2,
        private="never copy",
    )


class Aggregate(unittest.TestCase):
    def check_report(self, study, record):
        bundle = artifacts(study, record)
        self.assertEqual(set(bundle), set(REPORTS[study][0]))
        self.assertNotIn(b"never copy", b"".join(bundle.values()))
        for name, data in bundle.items():
            if name.endswith(".svg"):
                ElementTree.fromstring(data)
                self.assertIn(
                    name.split("/")[-1], bundle[f"results/{study}.md"].decode()
                )
        return bundle[f"results/{study}.json"]

    def test_gpu_quantiles_and_slowdown(self):
        record = fixture("entropy")
        record.update(max_abs_error_bits=1e-7, torch_ms=[1, 3], triton_ms=[2, 4])
        raw = self.check_report("entropy", record)
        self.assertNotIn(b"never copy", raw)
        self.assertEqual(json.loads(raw)["median_speedup"], 0.5)
        record["triton_ms"] = [1, 0.5]
        with self.assertRaises(ValueError):
            artifacts("entropy", record)
        record["triton_ms"] = [1, 2]
        record["max_abs_error_bits"] = 0.1
        with self.assertRaises(ValueError):
            artifacts("entropy", record)

    def test_adapter_update_and_pairing(self):
        record = fixture("lora")
        record.update(
            initial_sha256="a" * 64,
            trained_sha256="b" * 64,
            reloaded_sha256="b" * 64,
            base_parameters=21_000_000_000,
            trainable_parameters=7_962_624,
            train_peak_bytes=1,
            steps=[dict(step=i, loss=1.0, gradient_norm=0.1) for i in range(1, 33)],
            before={"gsm8k": ["hit"] * 64, "reference": ["missing"] * 10},
            after={"gsm8k": ["miss"] * 64, "reference": ["hit"] * 10},
        )
        raw = self.check_report("lora", record)
        self.assertEqual(
            [v["end"] for v in json.loads(raw)["windows"]], list(range(4, 33, 4))
        )
        self.assertNotIn(b"never copy", raw)
        self.assertNotIn(b'"steps"', raw)
        summary = json.loads(raw)["evaluation"]
        self.assertEqual(summary["gsm8k"]["losses"], 64)
        self.assertEqual(summary["reference"]["wins"], 10)
        for field, value in (
            ("initial_sha256", "b" * 64),
            ("reloaded_sha256", "c" * 64),
            ("steps", record["steps"][:-1]),
            ("source_sha256", "d" * 64),
            ("gpu", "/private/output"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                artifacts("lora", dict(record, **{field: value}))
