"""Exercise staging and commits in a disposable repository with simulated transport."""

import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools import publish_results as delivery


@unittest.skipUnless(shutil.which("git"), "requires git")
class LocalDelivery(unittest.TestCase):
    def test_repeat_publish_is_idempotent(self):
        with (
            tempfile.TemporaryDirectory(dir=Path.cwd()) as temp,
            redirect_stdout(StringIO()),
        ):
            root = Path(temp).resolve()
            work = root / "work"
            work.mkdir()

            def run(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=work, text=True
                ).strip()

            run("init", "-b", "main")
            run("config", "user.name", "Local test")
            run("config", "user.email", "test@example.invalid")
            run("config", "commit.gpgSign", "false")
            run("config", "core.autocrlf", "false")
            (work / ".gitignore").write_text("build/\n")
            run("add", ".gitignore")
            run("commit", "--allow-empty", "-m", "start")
            origin = run("rev-parse", "HEAD")
            real_git = delivery.git

            def transport(*args):
                nonlocal origin
                if args[0] == "remote":
                    return f"https://github.com/{delivery.REPO}.git"
                if args[0] == "fetch":
                    return ""
                if args == ("rev-parse", "FETCH_HEAD"):
                    return origin
                if args[0] == "push":
                    self.assertEqual(args, ("push", "origin", "HEAD:refs/heads/main"))
                    self.assertEqual(run("rev-parse", "HEAD^"), origin)
                    origin = run("rev-parse", "HEAD")
                    return ""
                if args[0] == "ls-remote":
                    return origin + "\trefs/heads/main"
                return real_git(*args)

            with (
                patch.object(delivery, "ROOT", work),
                patch.object(delivery, "git", side_effect=transport),
            ):
                payload = {key: b"{}\n" for key in delivery.ALLOWED}
                delivery.publish(payload)
                delivery.publish(payload)
                self.assertEqual(run("rev-list", "--count", "HEAD"), "2")
                self.assertEqual(
                    set(run("ls-tree", "--name-only", "-r", "HEAD").splitlines()),
                    set(payload) | {".gitignore"},
                )
                for study in ("lora", "entropy"):
                    with self.assertRaises(ValueError):
                        delivery.publish(payload, study)
                    report = {p: b"{}\n" for p in delivery.REPORTS[study][0]}
                    with self.assertRaises(ValueError):
                        delivery.publish({f"results/{study}.json": b"{}\n"}, study)
                    delivery.deliver(study, report, root / "report", True)
                    delivery.deliver(study, report, root / "report", True)
                    receipt = work / "build" / "receipts" / f"{study}-{origin}.json"
                    self.assertEqual(
                        set(json.loads(receipt.read_bytes())["sha256"]), set(report)
                    )
                    self.assertEqual(
                        set(run("diff", "--name-only", "HEAD^", "HEAD").splitlines()),
                        set(report),
                    )
                    with self.assertRaisesRegex(RuntimeError, "Published bytes differ"):
                        delivery.verify_remote(
                            origin, {f"results/{study}.json": b"changed"}
                        )
                self.assertEqual(run("rev-list", "--count", "HEAD"), "4")
                (work / "unexpected").write_text("local change")
                with self.assertRaises(RuntimeError):
                    delivery.publish(payload)
