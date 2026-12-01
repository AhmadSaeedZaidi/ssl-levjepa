"""Validate policy artifacts before enabling native tactical control."""
import json
import math
from pathlib import Path
import re
import numpy as np

from .experiment import checksum
from .support_campaign import SPLITS


def policy_choice(predictions, legal, gate):
    """Float32 counterpart of the Java gate for auditing recorded decisions."""
    values, legal = np.asarray(predictions, dtype=np.float32), np.asarray(legal, dtype=bool)
    if values.shape != (5, 8) or legal.shape != (5,) or not legal[0] or not np.isfinite(values).all():
        raise ValueError("Invalid recorded candidate predictions or legal slate")
    if np.any((values[:, :6] < 0) | (values[:, :6] > 1)):
        raise ValueError("Invalid recorded outcome probabilities")
    if gate["native_only"]:
        return 0
    scores = (values[:, 1] + np.float32(.5) * values[:, 5] - np.float32(.35) * values[:, 2]
              + np.float32(.1) * np.clip(values[:, 7], -1., 1.))
    chosen = int(np.where(legal, scores, -np.inf).argmax())
    gain, risk = scores[chosen] - scores[0], values[chosen, 2] - values[0, 2]
    return chosen if gain >= np.float32(gate["minimum_gain"]) and risk <= np.float32(gate["maximum_extra_risk"]) else 0


def load_policy_export(bundle, layouts, *, tooling=False):
    bundle = Path(bundle)
    metadata_path, model = bundle / "export.json", bundle / "support.onnx"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("arm") not in {"raw_state", "random_encoder", "pretrained"} or metadata.get("seed") not in {11, 29, 47}:
        raise ValueError("Unknown policy arm or training seed")
    if checksum(model) != metadata["model_sha256"]:
        raise ValueError("Policy export model checksum differs")
    shape = metadata["inputs"]["history"]["shape"]
    if (len(shape) != 4 or shape[:2] != [1, 16] or shape[-1] != 24 or not 3 <= shape[2] <= 23
            or metadata["actual_output_shape"] != [1, 5, 8]):
        raise ValueError("Policy export differs from the native feature contract")
    if tooling:
        if metadata["stage2_trained"] or not layouts or any(layout < 0 or layout >= min(r[0] for r in SPLITS.values()) for layout in layouts):
            raise ValueError("Untrained interface checks require explicitly identified development layouts")
        gate = {"native_only": False, "minimum_gain": 0., "maximum_extra_risk": 1.}
    else:
        if (metadata["stage2_trained"] is not True or metadata["reference_split"] != "val"
                or not all(re.fullmatch(r"[0-9a-f]{64}", metadata.get(key) or "") for key in
                           ("stage2_checkpoint_sha256", "training_protocol_sha256", "validation_metrics_sha256"))):
            raise ValueError("A live research policy requires a trained checkpoint and validation-selected export")
        if metadata["arm"] == "pretrained" and not re.fullmatch(r"[0-9a-f]{64}", metadata.get("stage1_checkpoint_sha256") or ""):
            raise ValueError("Pretrained policy is missing its Stage-1 checkpoint provenance")
        gate = metadata["candidate_gate"]
    if not isinstance(gate, dict) or type(gate.get("native_only")) is not bool:
        raise ValueError("Missing validation-selected policy gate")
    normalized = {"native_only": gate["native_only"],
                  "minimum_gain": 0. if gate["native_only"] else gate.get("minimum_gain"),
                  "maximum_extra_risk": 0. if gate["native_only"] else gate.get("maximum_extra_risk")}
    gain, risk = normalized["minimum_gain"], normalized["maximum_extra_risk"]
    if (not isinstance(gain, (int, float)) or not isinstance(risk, (int, float))
            or not math.isfinite(gain) or gain < 0 or not math.isfinite(risk) or not -1 <= risk <= 1):
        raise ValueError("Invalid validation-selected gain/risk thresholds")
    return {"kind": "untrained_interface_check" if tooling else "validation_selected_policy",
            "arm": metadata["arm"], "seed": metadata["seed"],
            "export_manifest_sha256": checksum(metadata_path), "model_sha256": metadata["model_sha256"],
            "stage2_checkpoint_sha256": metadata.get("stage2_checkpoint_sha256"), "gate": normalized,
            "stage1_checkpoint_sha256": metadata.get("stage1_checkpoint_sha256"),
            "training_protocol_sha256": metadata.get("training_protocol_sha256"),
            "validation_metrics_sha256": metadata.get("validation_metrics_sha256"),
            "model": str(model.resolve()), "entity_slots": shape[2]}
