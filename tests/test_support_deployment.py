import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from ssl_levjepa.experiment import checksum
from ssl_levjepa.support_deployment import load_policy_export, policy_choice
from ssl_levjepa.support_corpus import pack_layout


class DeploymentTests(unittest.TestCase):
    def test_float32_policy_gate_respects_risk_and_native_ties(self):
        values = np.full((5, 8), .5, dtype=np.float32)
        legal = [True] * 5
        gate = {"native_only": False, "minimum_gain": .02, "maximum_extra_risk": .01}
        self.assertEqual(policy_choice(values, legal, gate), 0)
        values[2, 1] = .9
        self.assertEqual(policy_choice(values, legal, gate), 2)
        values[2, 2] = .7
        self.assertEqual(policy_choice(values, legal, gate), 0)
        values[2, 2] = .5
        legal[2] = False
        self.assertEqual(policy_choice(values, legal, gate), 0)

    def test_training_provenance_and_development_boundaries_are_enforced(self):
        with TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "support.onnx").write_bytes(b"artifact contract fixture")
            metadata = {"model_sha256": checksum(bundle / "support.onnx"), "stage2_trained": False, "arm": "raw_state", "seed": 11,
                        "inputs": {"history": {"shape": [1, 16, 13, 24]}}, "actual_output_shape": [1, 5, 8],
                        "reference_split": "development", "candidate_gate": None}
            path = bundle / "export.json"
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "trained checkpoint"):
                load_policy_export(bundle, [697])
            self.assertEqual(load_policy_export(bundle, [697], tooling=True)["kind"], "untrained_interface_check")
            with self.assertRaisesRegex(ValueError, "development layouts"):
                load_policy_export(bundle, [120000], tooling=True)
            metadata.update(stage2_trained=True, reference_split="val", stage2_checkpoint_sha256="a" * 64,
                            training_protocol_sha256="b" * 64, validation_metrics_sha256="c" * 64,
                            candidate_gate={"native_only": True, "minimum_gain": None, "maximum_extra_risk": None})
            path.write_text(json.dumps(metadata))
            self.assertEqual(load_policy_export(bundle, [120000])["gate"]["minimum_gain"], 0.)
            (bundle / "support.onnx").write_bytes(b"changed artifact")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_policy_export(bundle, [120000])

    def test_live_actions_cannot_enter_the_scheduled_counterfactual_corpus(self):
        rows = [{"replicate": i, "support_controller": "learned_policy"} for i in range(5)]
        with self.assertRaisesRegex(ValueError, "Live policy decisions"):
            pack_layout(rows)
