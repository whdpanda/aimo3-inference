import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.campaign import HF_MODEL, HF_REVISION
from tools import prepare_public as inputs


class PublicInputs(unittest.TestCase):
    def test_complete_revision_and_shard_checks(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(inputs, "ENCODINGS", {}),
        ):
            path = Path(tmp)
            shard = "model-00000-of-00001.safetensors"
            for name in inputs.METADATA | {shard}:
                (path / name).write_bytes(b"test")
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": shard}})
            )
            files = {
                name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                for name in inputs.METADATA | {shard}
            }
            doc = dict(model=HF_MODEL, revision=HF_REVISION, files=files)

            def store():
                (path / inputs.MANIFEST).write_text(json.dumps(doc))

            store()
            inputs.verify_public(path, path)
            doc["revision"] = "wrong"
            store()
            with self.assertRaisesRegex(ValueError, "revision"):
                inputs.verify_public(path, path)
            doc["revision"] = HF_REVISION
            store()
            (path / shard).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "content"):
                inputs.verify_public(path, path)
            (path / "extra.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                inputs.verify_public(path, path)

    def test_bad_csv_cannot_replace_valid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.csv"
            path.write_text("id,problem,answer\nabc,not a reference row,1\n")
            with self.assertRaises(ValueError):
                inputs.get_file("unused", path, inputs.reference)
