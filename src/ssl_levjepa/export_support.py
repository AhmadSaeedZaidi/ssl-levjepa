"""Export and measure five-candidate tactical inference against native ONNX Runtime."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .entity_data import MAX_ENTITIES
from .experiment import checksum, write_json
from .native_onnx import NativeSession, export_opset17
from .support_corpus import verify
from .support_learning import CounterfactualJEPA, HEAD_FIELDS, outcome_values
from .ac_ejepa import ARCHITECTURE_PRESETS, checkpoint_architecture
from .train_support import ARMS, batches, load_scorer


INPUTS = ("history", "valid", "opponent", "actions", "controlled")
OUTPUT = "outcomes"
FIXTURE_DTYPES = (">f4", "u1", "u1", ">f4", ">i8")


class SupportInference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.scorer = model.scorer if isinstance(model, CounterfactualJEPA) else model

    def forward(self, history, valid, opponent, actions, controlled):
        result = self.scorer(history, valid, opponent, actions, controlled)
        logits = result[1] if isinstance(result, tuple) else result
        return outcome_values(logits)


@torch.inference_mode()
def write_replay_fixture(path, model, examples):
    """Store real inputs and PyTorch reference outputs for the Java bridge regression."""
    with path.open("xb") as output:
        output.write(struct.pack(">ii", examples[0][1].shape[1], len(examples)))
        for row in examples:
            for tensor, dtype in zip(row, FIXTURE_DTYPES, strict=True):
                output.write(tensor.numpy().astype(dtype).tobytes())
            output.write(model(*row).numpy().astype(">f4").tobytes())


def export_and_benchmark(model, examples, output, calls=200, intra_threads=1):
    model = SupportInference(model).eval()
    if not examples or calls < 1:
        raise ValueError("A nonempty set of representative examples and timed calls is required")
    target = output / "support.onnx"
    expected = export_opset17(model, examples[0], target, INPUTS, (OUTPUT,))
    input_rows = [dict(zip(INPUTS, (value.numpy() for value in row), strict=True)) for row in examples]
    delays, errors = [], []
    with torch.inference_mode(), NativeSession(target, intra_threads=intra_threads) as session:
        for index, (tensors, numpy_row) in enumerate(zip(examples, input_rows, strict=True)):
            reference = expected if index == 0 else model(*tensors).numpy()
            actual = session.run(numpy_row, [OUTPUT])[0]
            np.testing.assert_allclose(reference, actual, rtol=2e-4, atol=1e-5)
            errors.append(float(np.max(np.abs(reference - actual))))
        for repeat in range(20):
            session.run(input_rows[repeat % len(input_rows)], [OUTPUT])
        for repeat in range(calls):
            started = perf_counter_ns()
            session.run(input_rows[repeat % len(input_rows)], [OUTPUT])
            delays.append((perf_counter_ns() - started) / 1e6)
        runtime_sha = checksum(session.runtime_path)
    spec = {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in input_rows[0].items()}
    return {"model_sha256": checksum(target), "ort_dll_sha256": runtime_sha, "onnx_opset": 17,
            "inputs": spec, "output_fields": HEAD_FIELDS, "actual_output_shape": list(expected.shape),
            "reference_examples": len(errors), "max_abs_pytorch_ort_error": max(errors), "calls": calls,
            "ort_intra_threads": intra_threads,
            "runtime_ms_p50_p95_p99": np.quantile(delays, [.5, .95, .99]).tolist(),
            "runtime_ms_max": max(delays), "calls_at_least_5_ms": sum(delay >= 5 for delay in delays)}


def run(data, output, arm, *, training=None, calls=200, entity_slots=MAX_ENTITIES, intra_threads=1, preset="base"):
    if not 3 <= entity_slots <= MAX_ENTITIES:
        raise ValueError("Invalid exported entity capacity")
    torch.set_num_threads(1)
    split = "development" if training is None else "val"
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["development_only"] != (training is None):
        raise ValueError("Random exports use development data and trained exports use their validation corpus")
    report = verify(data, split_allowlist=(split,))
    shards = [shard for shard in manifest["shards"] if shard["split"] == split][:1]
    if not report["splits"].get(split, {}).get("retained"):
        raise ValueError("A verified export comparison split is required")
    gate, trained_hash = None, None
    run_protocol = {}
    seed = 11
    if training is not None:
        run_protocol = json.loads((training / "protocol.json").read_text())
        validation = json.loads((training / "validation.json").read_text())
        if (run_protocol["arm"] != arm or run_protocol["corpus_manifest_sha256"] != checksum(manifest_path)
                or validation["selection_split"] != "val" or run_protocol.get("smoke_only")):
            raise ValueError("Training arm, qualification or validation provenance does not match export")
        checkpoint = training / "best.pt"
        trained_hash = checksum(checkpoint)
        if trained_hash != validation["checkpoint_sha256"]:
            raise ValueError("Stage-2 checkpoint does not match the selected validation result")
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        seed, gate = run_protocol["seed"], validation["gate"]
        if saved["seed"] != seed or saved["arm"] != arm:
            raise ValueError("Checkpoint belongs to a different registered arm or seed")
    torch.manual_seed(seed)
    build_arm = "random_encoder" if arm == "pretrained" else arm
    architecture = checkpoint_architecture(saved) if training is not None else ARCHITECTURE_PRESETS[preset]
    model = load_scorer(build_arm, seed, architecture=architecture)
    if training is not None:
        model.load_state_dict(saved["model"], strict=True)
    validation_inputs = []
    with torch.inference_mode():
        inference = SupportInference(model).eval()
        for _, (inputs, *_) in zip(range(3), batches(data, shards, 1, torch.device("cpu"))):
            history, valid, opponent, actions, controlled = inputs
            if valid[:, entity_slots:].any() or (controlled >= entity_slots).any():
                raise ValueError("Requested export capacity would discard a present or controlled entity")
            trimmed = history[:, :, :entity_slots], valid[:, :entity_slots], opponent[:, :entity_slots], actions, controlled
            torch.testing.assert_close(inference(*trimmed), inference(*inputs), atol=1e-5, rtol=2e-4)
            validation_inputs.append(trimmed)
    output.mkdir(parents=True, exist_ok=False)
    result = export_and_benchmark(model, validation_inputs, output, calls, intra_threads)
    fixture = output / "replay.bin"
    write_replay_fixture(fixture, inference, validation_inputs)
    result.update(arm=arm, seed=seed, architecture=architecture if arm != "raw_state" else None, stage2_checkpoint_sha256=trained_hash,
                  stage1_checkpoint_sha256=run_protocol.get("stage1_sha256"),
                  training_protocol_sha256=checksum(training / "protocol.json") if training is not None else None,
                  validation_metrics_sha256=checksum(training / "validation.json") if training is not None else None,
                  candidate_gate=gate, reference_split=split, source_manifest_sha256=checksum(manifest_path),
                  replay_sha256=checksum(fixture),
                  stage2_trained=training is not None,
                  latency_scope="Native ORT calls and tensor marshaling outside Sumatra")
    write_json(output / "export.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--entity-slots", type=int, default=MAX_ENTITIES)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--preset", choices=ARCHITECTURE_PRESETS, default="base", help="Architecture for untrained exports")
    args = parser.parse_args()
    if args.arm == "pretrained" and args.training is None:
        parser.error("The pretrained arm requires the selected Stage-2 training run")
    print(run(args.data, args.output, args.arm, training=args.training, calls=args.calls,
              entity_slots=args.entity_slots, intra_threads=args.intra_threads, preset=args.preset))
