import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ssl_levjepa.entity_campaign import passed_test_count, seed_gate
from ssl_levjepa.experiment import checksum, snapshot_sources


class EntityCampaignTest(unittest.TestCase):
    def test_source_snapshot_preserves_bytes_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "module.py"
            source.write_bytes(b"# exact archived bytes\r\nvalue = 1\r\n")
            snapshot = root / "source"
            hashes = snapshot_sources(snapshot, [source])
            self.assertEqual(hashes[source.name], checksum(source))
            source.write_text("value = 2\n")
            self.assertNotEqual(checksum(source), checksum(snapshot / source.name))
            self.assertEqual(checksum(snapshot / source.name), hashes[source.name])
            with self.assertRaises(FileExistsError):
                snapshot_sources(snapshot, [source])

    def test_campaign_rejects_incomplete_or_failed_test_logs(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "unit_tests.log"
            for contents in (None, "test_a ... ok\n", "Ran 76 tests in 2.1s\n\nFAILED (failures=1)\n",
                             "Ran 0 tests in 0.0s\n\nOK\n"):
                if contents is not None:
                    log.write_text(contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    passed_test_count(log)
            log.write_text("test_a ... ok\n\nRan 77 tests in 2.1s\n\nOK\n", encoding="utf-8-sig")
            self.assertEqual(passed_test_count(log), 77)
            log.write_text("Ran 77 tests in 2.1s\n\nOK\n", encoding="utf-16")
            self.assertEqual(passed_test_count(log), 77)

    def test_gate_requires_both_tactical_improvements_and_full_probes(self):
        metrics = {"seed": 11, "context_ball_latent": {"min_dim_std": .81, "effective_rank": 82, "width": 100},
                   "forecast_ball_1s_rmse_m": .85, "diagnostic_shard_limit": None,
                   "frozen_probes": {"entity": {"shot": {"log_loss": .15}, "lane_rmse_m": .2},
                                     "kinematic": {"shot": {"log_loss": .16}, "lane_rmse_m": .3}}}
        self.assertTrue(seed_gate(metrics)["pass"])
        metrics["frozen_probes"]["entity"]["lane_rmse_m"] = .3
        self.assertFalse(seed_gate(metrics)["checks"]["lane_rmse_improved"])
        metrics["context_ball_latent"]["effective_rank"] = 80
        metrics["context_ball_latent"]["min_dim_std"] = .8
        self.assertFalse(seed_gate(metrics)["checks"]["effective_rank_fraction"])
        self.assertFalse(seed_gate(metrics)["checks"]["minimum_dim_std"])
        metrics["diagnostic_shard_limit"] = 1
        self.assertFalse(seed_gate(metrics)["checks"]["full_probe"])
