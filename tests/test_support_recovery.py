import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ssl_levjepa.support_recovery import complete_chunk, read_timeout_log, recover, reset_auto_managed_engine
from ssl_levjepa.experiment import checksum


class RecoveryTests(unittest.TestCase):
    def test_engine_metadata_can_reset_but_rule_changes_cannot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "private_runtime"
            (runtime / "config").mkdir(parents=True)
            original = {"activeTrackerSource": "00000000-0000-0000-0000-000000000001",
                        "teams": ["A", "B"], "rules": {"maxRobots": 6}}
            baseline = root / "baseline.yaml"
            baseline.write_text(json.dumps(original))
            current = dict(original, activeTrackerSource="00000000-0000-0000-0000-000000000002", teams=["B", "A"])
            path = runtime / "config/engine.yaml"
            path.write_text(json.dumps(current))
            before = checksum(path)
            report = reset_auto_managed_engine(runtime, baseline, checksum(baseline), "initial")
            self.assertTrue(report["reset"])
            self.assertEqual(checksum(path), checksum(baseline))
            self.assertEqual(checksum(root / report["archive"]), before)
            current["rules"] = {"maxRobots": 7}
            path.write_text(json.dumps(current))
            with self.assertRaisesRegex(ValueError, "beyond auto-managed"):
                reset_auto_managed_engine(runtime, baseline, checksum(baseline), "changed_rules")
            self.assertEqual(json.loads(path.read_text())["rules"]["maxRobots"], 7)

    def test_only_five_complete_unique_trials_are_retained_without_rerunning(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "layout_000123.jsonl"
            self.assertFalse(complete_chunk(path, 123))
            rows = [{"layout_id": 123, "replicate": k} for k in range(5)]
            path.write_text("\n".join(map(json.dumps, rows)) + "\n")
            self.assertTrue(complete_chunk(path, 123))
            path.write_text("\n".join(map(json.dumps, rows[:3])) + '\n{"layout_id":123,')
            self.assertFalse(complete_chunk(path, 123))
            path.write_text("\n".join(map(json.dumps, rows[:3] + [rows[0]])) + "\n")
            with self.assertRaises(ValueError):
                complete_chunk(path, 123)
            path.write_text(json.dumps({"layout_id": 456, "replicate": 0}) + "\n")
            with self.assertRaises(ValueError):
                complete_chunk(path, 123)

    def test_arbitrary_failures_cannot_trigger_automatic_recovery(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "capture"
            run.mkdir()
            (run / "runtime.json").write_text(json.dumps({"status": "failed"}))
            (run / "protocol.json").write_text("{}")
            log = run.parent / "capture.log"
            log.write_text("Scientific gate failed\n", encoding="utf-16")
            self.assertIn("Scientific", read_timeout_log(log))
            with self.assertRaisesRegex(ValueError, "verified timeout"):
                recover(run)
            self.assertFalse((run / "recovery.lock").exists())
