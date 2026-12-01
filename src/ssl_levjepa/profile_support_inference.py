"""Profile an exact encoder/action-head factorization on recorded development inputs.

This does not install a live cache or change deadline accounting. The split
end-to-end measurement includes both native sessions and all tensor marshaling.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .experiment import checksum, write_json
from .export_support import INPUTS, SupportInference
from .native_onnx import NativeSession, export_opset17
from .support_learning import outcome_values
from .train_support import load_scorer


class ContextGraph(nn.Module):
    def __init__(self, scorer):
        super().__init__()
        self.encoder = scorer.encoder

    def forward(self, history, valid):
        return self.encoder(history, valid)[0]


class ActionGraph(nn.Module):
    def __init__(self, scorer):
        super().__init__()
        self.scorer = scorer

    def forward(self, entities, valid, opponent, actions, controlled):
        return outcome_values(self.scorer.predict_encoded(entities, valid, opponent, actions, controlled)[1])


def read_examples(path):
    raw = memoryview(path.read_bytes())
    entities, count = struct.unpack_from(">ii", raw)
    if not 3 <= entities <= 23 or not 1 <= count <= 1000:
        raise ValueError("Invalid recorded fixture header")
    offset, examples = 8, []
    specifications = ((">f4", (1, 16, entities, 24)), ("u1", (1, entities)),
                      ("u1", (1, entities)), (">f4", (1, 5, 8)), (">i8", (1, 5)), (">f4", (1, 5, 8)))
    for _ in range(count):
        values = []
        for dtype, shape in specifications:
            length = int(np.prod(shape))
            array = np.frombuffer(raw, dtype=dtype, count=length, offset=offset)
            offset += length * np.dtype(dtype).itemsize
            native = np.dtype(dtype).newbyteorder("=") if dtype != "u1" else np.dtype("bool")
            array = array.astype(native).reshape(shape)
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite fixture")
            values.append(torch.from_numpy(array))
        examples.append((tuple(values[:-1]), values[-1].numpy()))
    if offset != len(raw):
        raise ValueError("Unexpected fixture bytes")
    return examples


def summary(delays):
    return {"p50_p95_p99_ms": np.quantile(delays, [.5, .95, .99]).tolist(),
            "max_ms": max(delays), "calls_at_least_5_ms": sum(t >= 5 for t in delays), "calls": len(delays)}


@torch.inference_mode()
def profile(reference, output, calls=500, threads=2):
    if calls < 200 or threads < 1:
        raise ValueError("Use at least 200 calls and a positive thread count")
    manifest = json.loads((reference / "export.json").read_text())
    if manifest["stage2_trained"] or manifest["arm"] != "random_encoder":
        raise ValueError("This development profiler requires the recorded random-encoder tooling control")
    if checksum(reference / "replay.bin") != manifest["replay_sha256"] or checksum(reference / "support.onnx") != manifest["model_sha256"]:
        raise ValueError("Reference export changed")
    torch.set_num_threads(1)
    torch.manual_seed(manifest["seed"])
    model = load_scorer("random_encoder", manifest["seed"]).eval()
    scorer = model.scorer
    full, context, action = SupportInference(model).eval(), ContextGraph(scorer).eval(), ActionGraph(scorer).eval()
    examples = read_examples(reference / "replay.bin")
    # Compare against references recorded before factorizing the model code.
    for inputs, expected in examples:
        np.testing.assert_allclose(full(*inputs).numpy(), expected, rtol=2e-4, atol=1e-5)
    output.mkdir(parents=True, exist_ok=False)
    first = examples[0][0]
    encoded = context(*first[:2])
    export_opset17(full, first, output / "full.onnx", INPUTS, ("outcomes",))
    export_opset17(context, first[:2], output / "context.onnx", ("history", "valid"), ("entities",))
    export_opset17(action, (encoded, *first[1:]), output / "action.onnx", ("entities", *INPUTS[1:]), ("outcomes",))
    input_rows = [dict(zip(INPUTS, (t.numpy() for t in inputs), strict=True)) for inputs, _ in examples]
    delays = {"full": [], "optimized_full": [], "context": [], "action": [], "split_end_to_end": []}
    max_error = 0.
    with NativeSession(reference / "support.onnx", intra_threads=threads) as original, \
         NativeSession(output / "full.onnx", intra_threads=threads) as optimized, \
         NativeSession(output / "context.onnx", intra_threads=threads) as encoder, \
         NativeSession(output / "action.onnx", intra_threads=threads) as head:
        def combined(row, measure):
            start = perf_counter_ns()
            z = encoder.run({"history": row["history"], "valid": row["valid"]}, ["entities"])[0]
            middle = perf_counter_ns()
            value = head.run({"entities": z, **{k: row[k] for k in INPUTS[1:]}}, ["outcomes"])[0]
            stop = perf_counter_ns()
            if measure:
                delays["context"].append((middle - start) / 1e6)
                delays["action"].append((stop - middle) / 1e6)
                delays["split_end_to_end"].append((stop - start) / 1e6)
            return value

        for row, (_, expected) in zip(input_rows, examples, strict=True):
            actual = combined(row, False)
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5)
            np.testing.assert_allclose(optimized.run(row, ["outcomes"])[0], expected, rtol=2e-4, atol=1e-5)
            max_error = max(max_error, float(np.abs(actual - expected).max()))
        for i in range(40):
            row = input_rows[i % len(input_rows)]
            original.run(row, ["outcomes"])
            optimized.run(row, ["outcomes"])
            combined(row, False)
        for i in range(calls):
            row = input_rows[i % len(input_rows)]
            # Rotate all three orders so one graph is not always warmed by another.
            operations = ("full", "optimized_full", "split")
            for offset in range(3):
                name = operations[(i + offset) % 3]
                if name == "split":
                    combined(row, True)
                else:
                    start = perf_counter_ns()
                    (original if name == "full" else optimized).run(row, ["outcomes"])
                    delays[name].append((perf_counter_ns() - start) / 1e6)
        runtime_sha = checksum(original.runtime_path)
    with (output / "timings.npz").open("xb") as stream:
        np.savez(stream, **delays)
    result = {"scope": "Development random weights and recorded native inputs. Outside Sumatra; no live deadline claim.",
              "reference": str(reference.resolve()), "reference_manifest_sha256": checksum(reference / "export.json"),
              "context_sha256": checksum(output / "context.onnx"), "action_sha256": checksum(output / "action.onnx"),
              "optimized_full_sha256": checksum(output / "full.onnx"),
              "runtime_sha256": runtime_sha, "intra_threads": threads, "max_reference_abs_error": max_error,
              "timing_order": "Rotating original-full, optimized-full and split graphs; all orders equally represented when calls is divisible by three.",
              "timings": {key: summary(values) for key, values in delays.items()},
              "cache_limitations": "Action-only latency excludes context encoding. Any future cache must verify history timestamps, masks, roster and model identity and report encoder cost separately."}
    write_json(output / "profile.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference-export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calls", type=int, default=500)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(profile(args.reference_export, args.output, args.calls, args.threads), indent=2))
