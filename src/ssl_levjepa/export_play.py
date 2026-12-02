"""Export and validate the portable, two-output ONNX play-selector graph."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .experiment import checksum, write_json
from .native_onnx import NativeSession, export_opset17
from .play_data import source_episodes, transitions
from .play_learning import PlayValue


INPUTS = ("history", "valid", "legal_plays")
OUTPUTS = ("q_values", "next_latent")
OUTPUT_SHAPES = ((1, 6), (1, 6, 96))


@torch.inference_mode()
def export(model, examples, output, calls=400):
    if not examples or calls < 1:
        raise ValueError("ONNX qualification requires representative inputs and timed calls")
    output.mkdir(parents=True, exist_ok=False)
    target = output / "play_selector.onnx"
    model.eval().cpu()
    export_opset17(model, examples[0], target, INPUTS, OUTPUTS)
    samples = [dict(zip(INPUTS, (value.numpy() for value in example), strict=True)) for example in examples]
    timings, errors = [], {name: 0. for name in OUTPUTS}
    with NativeSession(target, intra_threads=1) as session:
        for example, packed in zip(examples, samples, strict=True):
            actual = session.run(packed, OUTPUTS)
            expected = model(*example)
            for name, shape, output_array, reference in zip(OUTPUTS, OUTPUT_SHAPES, actual, expected, strict=True):
                reference = reference.numpy()
                if (output_array.shape != shape or reference.shape != shape
                        or output_array.dtype != np.float32 or reference.dtype != np.float32
                        or not np.isfinite(output_array).all() or not np.isfinite(reference).all()):
                    raise ValueError(f"Play export output {name} violates the FP32 shape or finiteness contract")
                errors[name] = max(errors[name], float(np.max(np.abs(output_array - reference))))
        for repeat in range(100):
            session.run(samples[repeat % len(samples)], ["q_values"])
        for repeat in range(calls):
            started = perf_counter_ns()
            session.run(samples[repeat % len(samples)], ["q_values"])
            timings.append((perf_counter_ns() - started) / 1e6)
        runtime_hash = checksum(session.runtime_path)
    result = {"model_sha256": checksum(target), "ort_dll_sha256": runtime_hash, "onnx_opset": 17,
              "inputs": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in samples[0].items()},
              "max_abs_pytorch_ort_error": errors, "parity_pass": max(errors.values()) < 1e-5,
              "calls": calls, "examples": len(examples), "ort_threads": 1,
              "standalone_q_ms_p50_p95_p99": np.quantile(timings, [.5, .95, .99]).tolist()}
    write_json(output / "export.json", result)
    return result


def examples_from(sources):
    examples = []
    for source in sources:
        episode = next(source_episodes(source))
        data, _ = transitions(episode)
        for index in sorted({0, len(data["action"]) // 2, len(data["action"]) - 1}):
            examples.append(tuple(torch.from_numpy(data[key][index:index + 1]) for key in ("history", "valid", "legal")))
    return examples


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    model = PlayValue(raw=saved is not None and saved["arm"] == "raw_state")
    if saved is not None:
        model.load_state_dict(saved["online"], strict=True)
    result = export(model, examples_from(args.sources), args.output)
    print(result)
    raise SystemExit(0 if result["parity_pass"] else 1)


if __name__ == "__main__":
    main()
