"""Small CPU ONNX Runtime C-API adapter for the Windows-provided runtime.

Uses the stable OrtApi prefix from API 17, without Python/JNI bindings. ABI
signatures: https://onnxruntime.ai/docs/api/c/onnxruntime__c__api_8h_source.html
This adapter intentionally supports dense float32, int64 and boolean tensors.
"""
from argparse import ArgumentParser
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .experiment import checksum, write_json


CALL = getattr(ct, "WINFUNCTYPE", ct.CFUNCTYPE)
PTR = ct.c_void_p
PPTR = ct.POINTER(PTR)
DTYPES = {np.dtype("float32"): 1, np.dtype("int64"): 7, np.dtype("bool"): 9}


def validated_array(value):
    array = np.ascontiguousarray(value)
    if array.dtype not in DTYPES or not array.size or not np.isfinite(array).all():
        raise ValueError("ORT inputs require nonempty finite float32, int64 or bool arrays")
    return array


class _ApiBase(ct.Structure):
    _fields_ = [("get_api", CALL(PTR, ct.c_uint32)), ("version", CALL(ct.c_char_p))]


class NativeSession:
    """Own a single-threaded CPU session; calls are synchronous and not deadline-cancellable."""

    def __init__(self, model, runtime=None, *, intra_threads=1):
        if os.name != "nt":
            raise RuntimeError("The Windows C-API adapter requires Windows; use the standard ORT binding elsewhere")
        if intra_threads < 1:
            raise ValueError("An explicit positive ORT intra-op thread count is required")
        self.runtime_path = Path(runtime or Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/onnxruntime.dll").resolve()
        self.dll = ct.WinDLL(str(self.runtime_path))
        self.dll.OrtGetApiBase.restype = ct.POINTER(_ApiBase)
        base = self.dll.OrtGetApiBase().contents
        self.version = base.version().decode()
        api = base.get_api(17)
        if not api:
            raise RuntimeError("The installed runtime does not support OrtApi 17")
        self.table = ct.cast(api, ct.POINTER(PTR))
        # Offsets are the public append-only OrtApi ABI, not runtime-specific exports.
        self.error_message = self._bind(2, ct.c_char_p, PTR)
        self.create_env = self._bind(3, PTR, ct.c_int, ct.c_char_p, PPTR)
        self.disable_telemetry = self._bind(6, PTR, PTR)
        self.create_session = self._bind(7, PTR, PTR, ct.c_wchar_p, PTR, PPTR)
        self.run_session = self._bind(9, PTR, PTR, PTR, ct.POINTER(ct.c_char_p), PPTR, ct.c_size_t,
                                      ct.POINTER(ct.c_char_p), ct.c_size_t, PPTR)
        self.create_options = self._bind(10, PTR, PPTR)
        self.optimization = self._bind(23, PTR, PTR, ct.c_int)
        self.intra_threads = self._bind(24, PTR, PTR, ct.c_int)
        self.inter_threads = self._bind(25, PTR, PTR, ct.c_int)
        self.create_tensor = self._bind(49, PTR, PTR, PTR, ct.c_size_t, ct.POINTER(ct.c_int64), ct.c_size_t, ct.c_int, PPTR)
        self.tensor_data = self._bind(51, PTR, PTR, PPTR)
        self.element_type = self._bind(60, PTR, PTR, ct.POINTER(ct.c_int))
        self.dimension_count = self._bind(61, PTR, PTR, ct.POINTER(ct.c_size_t))
        self.dimensions = self._bind(62, PTR, PTR, ct.POINTER(ct.c_int64), ct.c_size_t)
        self.tensor_shape = self._bind(65, PTR, PTR, PPTR)
        self.create_memory = self._bind(69, PTR, ct.c_int, ct.c_int, PPTR)
        self.release_env = self._bind(92, None, PTR)
        self.release_status = self._bind(93, None, PTR)
        self.release_memory = self._bind(94, None, PTR)
        self.release_session = self._bind(95, None, PTR)
        self.release_value = self._bind(96, None, PTR)
        self.release_shape = self._bind(99, None, PTR)
        self.release_options = self._bind(100, None, PTR)
        self.env, self.options, self.memory, self.session = (PTR() for _ in range(4))
        try:
            self._check(self.create_env(3, b"ssl-tactical-cpu", ct.byref(self.env)))
            self._check(self.disable_telemetry(self.env))
            self._check(self.create_options(ct.byref(self.options)))
            self._check(self.optimization(self.options, 99))
            self._check(self.intra_threads(self.options, intra_threads))
            self._check(self.inter_threads(self.options, 1))
            self._check(self.create_memory(1, 0, ct.byref(self.memory)))
            self._check(self.create_session(self.env, str(Path(model).resolve()), self.options, ct.byref(self.session)))
        except BaseException:
            self.close()
            raise

    def _bind(self, index, result, *arguments):
        return CALL(result, *arguments)(self.table[index])

    def _check(self, status):
        if status:
            message = self.error_message(status).decode(errors="replace")
            self.release_status(status)
            raise RuntimeError("ONNX Runtime: " + message)

    def _array(self, value):
        shape_info = PTR()
        self._check(self.tensor_shape(value, ct.byref(shape_info)))
        try:
            rank, element = ct.c_size_t(), ct.c_int()
            self._check(self.dimension_count(shape_info, ct.byref(rank)))
            shape = (ct.c_int64 * rank.value)()
            self._check(self.dimensions(shape_info, shape, rank))
            self._check(self.element_type(shape_info, ct.byref(element)))
            dtype = next((kind for kind, code in DTYPES.items() if code == element.value), None)
            if dtype is None:
                raise TypeError(f"Unsupported ORT output element type {element.value}")
            data = PTR()
            self._check(self.tensor_data(value, ct.byref(data)))
            scalar = np.ctypeslib.as_ctypes_type(dtype)
            result = np.ctypeslib.as_array(ct.cast(data, ct.POINTER(scalar)), shape=(int(np.prod(shape)),))
            return result.reshape(tuple(shape)).copy()
        finally:
            self.release_shape(shape_info)

    def run(self, inputs, output_names):
        if not self.session:
            raise RuntimeError("ORT session is closed")
        arrays = [validated_array(value) for value in inputs.values()]
        values = []
        outputs = (PTR * len(output_names))()
        try:
            for array in arrays:
                value = PTR()
                shape = (ct.c_int64 * array.ndim)(*array.shape)
                self._check(self.create_tensor(self.memory, array.ctypes.data, array.nbytes, shape,
                                               array.ndim, DTYPES[array.dtype], ct.byref(value)))
                values.append(value)
            names = (ct.c_char_p * len(inputs))(*(name.encode() for name in inputs))
            tensors = (PTR * len(values))(*values)
            targets = (ct.c_char_p * len(output_names))(*(name.encode() for name in output_names))
            self._check(self.run_session(self.session, None, names, tensors, len(values), targets, len(targets), outputs))
            result = [self._array(value) for value in outputs]
            if any(not np.isfinite(array).all() for array in result):
                raise ValueError("Nonfinite ONNX output")
            return result
        finally:
            for value in [*values, *outputs]:
                if value:
                    self.release_value(value)

    def close(self):
        for attribute, release in [("session", self.release_session), ("memory", self.release_memory),
                                    ("options", self.release_options), ("env", self.release_env)]:
            value = getattr(self, attribute)
            if value:
                release(value)
                setattr(self, attribute, PTR())

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def export_opset17(model, examples, path, input_names, output_names, dynamic_axes=None):
    """Serialize builtin ops for the pinned ORT runtime without optional ONNX packages."""
    from importlib import import_module

    import torch
    from torch.onnx import utils
    # The public exporter registers these lazily. Initialize them before invoking its graph pass directly.
    symbolic_package = utils._model_to_graph.__module__.rsplit(".", 1)[0]
    for version in range(11, 18):
        import_module(f"{symbolic_package}.symbolic_opset{version}")
    GLOBALS = utils.GLOBALS
    axes = dynamic_axes or {}
    previous = GLOBALS.export_onnx_opset_version
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        GLOBALS.export_onnx_opset_version = 17
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            graph, parameters, expected = utils._model_to_graph(model, examples, input_names=list(input_names),
                                                                output_names=list(output_names), dynamic_axes=axes)
            proto, external, _, _ = graph._export_onnx(parameters, 17, axes, False, torch.onnx.OperatorExportTypes.ONNX,
                                                       True, False, {}, True, "", {})
            if external:
                raise RuntimeError("Export unexpectedly requires external weights")
            with Path(path).open("xb") as file:
                file.write(proto)
        if isinstance(expected, (tuple, list)):
            return tuple(tensor.detach().cpu().numpy() for tensor in expected)
        return expected.detach().cpu().numpy()
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
        GLOBALS.export_onnx_opset_version = previous


def export_dummy(path):
    import torch
    torch.manual_seed(11)
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3)).eval()
    example = torch.arange(5 * 64, dtype=torch.float32).reshape(5, 64) / 100
    axes = {"candidates": {0: "K"}, "outcomes": {0: "K"}}
    expected = export_opset17(model, (example,), path, ("candidates",), ("outcomes",), axes)
    return example.numpy(), expected


def benchmark(output, starts=200):
    output.mkdir(parents=True, exist_ok=False)
    model = output / "dummy.onnx"
    example, expected = export_dummy(model)
    latencies = []
    with NativeSession(model) as session:
        actual = session.run({"candidates": example}, ["outcomes"])[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        for _ in range(20):
            session.run({"candidates": example}, ["outcomes"])
        for _ in range(starts):
            start = perf_counter_ns()
            session.run({"candidates": example}, ["outcomes"])
            latencies.append((perf_counter_ns() - start) / 1e6)
        result = {"runtime": str(session.runtime_path), "version": session.version,
                  "runtime_sha256": checksum(session.runtime_path), "model_sha256": checksum(model),
                  "batched_candidates": 5, "calls": starts, "latency_ms_p50_p95_p99": np.quantile(latencies, [.5, .95, .99]).tolist(),
                  "over_5ms": sum(value >= 5 for value in latencies), "max_absolute_error": float(np.max(np.abs(actual-expected))),
                  "scope": "Isolated CPU dummy forward, includes tensor wrapping/copying; excludes simulator, feature extraction and IPC",
                  "live_start_gate_measured": False}
    write_json(output / "latencies_ms.json", latencies)
    write_json(output / "result.json", result)
    return result


def audit_live(run):
    """Use scheduled starts as the denominator and retain missing and failed scores."""
    protocol = json.loads((run / "protocol.json").read_text())
    runtime = json.loads((run / "runtime.json").read_text())
    if not protocol.get("dummy_onnx") or runtime["status"] != "completed":
        raise ValueError("Expected a completed live ONNX probe")
    expected = {(layout, arm) for layout in protocol["layout_ids"]
                for arm in range(protocol["replicates"])}
    seen = set()
    status = Counter()
    latencies = []
    start_results = []
    with (run / "states.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["layout_id"], row["replicate"])
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate scheduled start {key}")
            seen.add(key)
            events = [e for e in row["support_events"] if e["event"].startswith("onnx_shadow")]
            if len(events) > 1:
                raise ValueError(f"Duplicate ONNX scoring events for {key}")
            latency = None
            if not events:
                result = "missing"
            elif events[0]["event"] == "onnx_shadow_error":
                result = "error"
            else:
                event = events[0]
                latency = float(event["latency_ms"])
                if (event["timestamp_ns"] != row["intervention_state"]["timestamp_ns"]
                        or event["candidates"] != 5 or event["controls_action"]
                        or not np.isfinite(latency) or latency < 0
                        or np.asarray(event["predictions"]).shape != (5, 3)
                        or not np.isfinite(event["predictions"]).all()
                        or event["deadline_exceeded"] != (latency >= 5)):
                    raise ValueError(f"Invalid shadow telemetry for {key}")
                latencies.append(latency)
                result = "deadline_exceeded" if latency >= 5 else "within_deadline"
            status[result] += 1
            start_results.append({"layout_id": key[0], "replicate": key[1],
                                  "family": row["source_family"], "status": result, "latency_ms": latency})
    if seen != expected:
        raise ValueError("Live probe is missing scheduled rows")
    percentiles = np.quantile(latencies, [.5, .95, .99]).tolist() if latencies else None
    summary = {"scheduled_starts": len(expected), "statuses": dict(status),
               "latency_ms_p50_p95_p99": percentiles,
               "max_latency_ms": max(latencies, default=None),
               "shadow_latency_thresholds_met": len(expected) >= 200 and status["within_deadline"] == len(expected)
               and percentiles is not None and percentiles[-1] < 2.,
               "scope": "Live Java feature computation and batched ORT for five shadow candidates. "
                        "Includes scoring on supports with illegal options. Dummy outputs do not control execution.",
               "model_sha256": protocol["dummy_onnx"]["sha256"], "runtime": runtime,
               "starts": start_results}
    write_json(run / "onnx_latency.json", summary)
    return {k: v for k, v in summary.items() if k != "starts"}


def audit_full_shadow(run, *, capture_runtime=None):
    protocol = json.loads((run / "protocol.json").read_text())
    runtime = capture_runtime if capture_runtime is not None else json.loads((run / "runtime.json").read_text())
    if not protocol.get("full_onnx") or runtime["status"] != "completed":
        raise ValueError("A completed full-ONNX shadow run is required")
    bounded = protocol.get("deadline_shadow", False)
    prepared = protocol.get("prepare_history_before_trigger", False)
    controlled = protocol.get("live_policy") is not None
    event_prefix = "learned_support_decision" if controlled else "onnx_deadline_shadow" if bounded else "onnx_full_shadow"
    time_fields = ("latency_ms",) if bounded else ("latency_ms", "packing_ms", "inference_ms")
    base = {(layout, arm) for layout in protocol["layout_ids"] for arm in range(protocol["replicates"])}
    seen, results = set(), []
    warmups = []
    with (run / "states.jsonl").open() as stream:
        for row in map(json.loads, stream):
            key = row["layout_id"], row["replicate"]
            if key in seen or key not in base or row["status"] != "completed":
                raise ValueError(f"Unexpected full shadow row {key}")
            seen.add(key)
            if controlled and row.get("support_controller") != "learned_policy":
                raise ValueError("Live policy capture has the wrong controller identity")
            if "pre_match_decision_warmup" in row:
                warm = row["pre_match_decision_warmup"]
                wall = float(warm["wall_ms"])
                if (not protocol.get("warm_decision_path_during_halt", False)
                        or warm["phase"] != "HALT_before_referee_release" or warm["controls_action"] is not False
                        or warm["calls"] != 100 or sum(warm["status_counts"].values()) != 100
                        or not np.isfinite(wall) or wall < 0
                        or warm["history_last_ns"] > row["trigger"]["timestamp_ns"] - 10_000_000):
                    raise ValueError("Invalid pre-match warm-up evidence")
                warmups.append({"layout_id": key[0], "replicate": key[1], **warm})
            eligible = any(event["event"] == "support_assignment" for event in row["support_events"])
            events = [event for event in row["support_events"] if event["event"].startswith(event_prefix)]
            if len(events) != int(eligible):
                raise ValueError(f"Full shadow telemetry does not match eligibility at {key}")
            result = {"layout_id": key[0], "replicate": key[1], "eligible": eligible}
            if events:
                event = events[0]
                if event["timestamp_ns"] != row["intervention_state"]["timestamp_ns"]:
                    raise ValueError(f"Full shadow event missed the action tick at {key}")
                if event["event"] == event_prefix + "_error":
                    result["status"], result["message"] = "error", event["message"]
                elif bounded:
                    latency = float(event["latency_ms"])
                    status = event["status"].lower()
                    choice = event["choice"]
                    on_time = status in {"override", "native_score"}
                    if (event["event"] != event_prefix or event["controls_action"] is not controlled or not np.isfinite(latency) or latency < 0
                            or not 0 <= choice < 5 or (choice > 0) != (status == "override")
                            or status not in {"override", "native_score", "native_only", "deadline", "worker_busy",
                                             "invalid_prediction", "inference_error", "interrupted"}
                            or on_time != ("predictions" in event) or (on_time and latency >= 5.)):
                        raise ValueError(f"Invalid deadline shadow outcome at {key}")
                    if on_time:
                        scores = np.asarray(event["predictions"], dtype=np.float32)
                        if scores.shape != (5, 8) or not np.isfinite(scores).all():
                            raise ValueError(f"Invalid timely predictions at {key}")
                    result.update(status=status, latency_ms=latency)
                    result["selected_choice" if controlled else "hypothetical_choice"] = choice
                    if "candidate_ms" in event or "packing_ms" in event:
                        candidate, packing = (float(event[field]) for field in ("candidate_ms", "packing_ms"))
                        if (not np.isfinite([candidate, packing]).all() or min(candidate, packing) < 0
                                or candidate + packing > latency + 1e-6):
                            raise ValueError(f"Invalid pre-inference timing at {key}")
                        result.update(candidate_ms=candidate, packing_ms=packing,
                                      worker_and_gate_ms=max(0., latency - candidate - packing))
                else:
                    times = {field: float(event[field]) for field in time_fields}
                    scores = np.asarray(event["predictions"], dtype=np.float32)
                    if (event["event"] != "onnx_full_shadow" or event["controls_action"] or scores.shape != (5, 8)
                            or not np.isfinite(scores).all() or not np.isfinite(list(times.values())).all()
                            or min(times.values()) < 0 or abs(times["latency_ms"] - times["packing_ms"] - times["inference_ms"]) > 1e-6
                            or event["deadline_exceeded"] != (times["latency_ms"] >= 5.)):
                        raise ValueError(f"Invalid full shadow output at {key}")
                    result.update(times, status="deadline_exceeded" if event["deadline_exceeded"] else "within_deadline")
                if prepared and result["status"] != "error":
                    preparation = float(event["preparation_ms"])
                    if not np.isfinite(preparation) or preparation < 0:
                        raise ValueError(f"Invalid pre-decision history timing at {key}")
                    result["preparation_ms"] = preparation
                if controlled:
                    from .support_campaign import ACTIONS
                    from .support_deployment import policy_choice
                    assignments = [item for item in row["support_events"] if item["event"] == "support_assignment"]
                    selected = result.get("selected_choice", 0)
                    if len(assignments) != 1 or assignments[0]["action"] != ACTIONS[selected] or assignments[0]["timestamp_ns"] != row["intervention_state"]["timestamp_ns"]:
                        raise ValueError("Applied support assignment differs from the bounded policy decision")
                    if "predictions" in event:
                        slates = [item for item in row["support_events"] if item["event"] == "support_candidates"]
                        if len(slates) != 1 or selected != policy_choice(event["predictions"], slates[0]["legal"], protocol["live_policy"]["gate"]):
                            raise ValueError("Live selection differs from the saved predictions and policy gate")
                    result["waypoint_applied"] = any(item["event"] == "waypoint_applied" for item in row["support_events"])
                    result["safety_aborted"] = any(item["event"] == "safety_abort" for item in row["support_events"])
                    actual = selected
                    if protocol.get("execution_contract") == "support-execution-v1":
                        executions = [item for item in row["support_events"] if item["event"] == "support_execution"]
                        if len(executions) != 1:
                            raise ValueError("Missing unique final support execution decision")
                        execution = executions[0]
                        elapsed = float(execution["latency_ms"])
                        actual, reason = execution["choice"], execution["reason"]
                        if (type(actual) is not int or not 0 <= actual < 5 or execution["controls_action"] is not True
                                or execution["timestamp_ns"] != row["intervention_state"]["timestamp_ns"]
                                or not np.isfinite(elapsed) or elapsed < result.get("latency_ms", 0.) - 1e-6
                                or reason not in {"native", "override", "safety", "deadline"}
                                or (actual != 0 and (actual != selected or elapsed >= 5. or reason != "override"))
                                or (reason == "override" and actual == 0)
                                or (reason == "native" and (selected != 0 or elapsed >= 5.))
                                or (reason == "safety" and (not result["safety_aborted"] or elapsed >= 5.))
                                or (reason == "deadline" and (actual != 0 or elapsed < 5.))):
                            raise ValueError("Invalid final bounded support execution")
                        result["inference_status"] = result["status"]
                        if "latency_ms" in result:
                            result["inference_latency_ms"] = result["latency_ms"]
                            result["post_inference_ms"] = max(0., elapsed - result["latency_ms"])
                        result.update(executed_choice=actual, execution_reason=reason, latency_ms=elapsed)
                        if reason == "deadline":
                            result["status"] = "deadline"
                        elif reason == "safety":
                            result["status"] = "safety_fallback"
                    for waypoint in (item for item in row["support_events"] if item["event"] == "waypoint_applied"):
                        delta = waypoint["timestamp_ns"] - row["intervention_state"]["timestamp_ns"]
                        if not 0 <= delta < 800_000_000:
                            raise ValueError("Live waypoint executed outside the bounded support intervention")
                    if ((actual == 0 and result["waypoint_applied"]) or
                            (actual != 0 and not result["waypoint_applied"] and
                             (protocol.get("execution_contract") == "support-execution-v1" or not result["safety_aborted"]))):
                        raise ValueError("Policy selection has no corresponding native/safe waypoint execution")
            else:
                result["status"] = "ineligible"
            results.append(result)
    if seen != base:
        raise ValueError("Full shadow run is missing scheduled starts")
    if protocol.get("warm_decision_path_during_halt", False):
        expected = (len(base) if protocol.get("fresh_process_per_action", False) else
                    len(protocol["layout_ids"]) if protocol.get("fresh_process_per_layout", False) else 1)
        if len(warmups) != expected:
            raise ValueError("Missing pre-match warm-up evidence")
    measured = [row for row in results if "latency_ms" in row]
    if prepared:
        time_fields = (*time_fields, "preparation_ms")
    if bounded and any("candidate_ms" in row for row in measured):
        if not all("candidate_ms" in row for row in measured if not controlled or row.get("inference_status") != "error"):
            raise ValueError("Mixed timing schemas within a deadline shadow run")
        time_fields = (*time_fields, "candidate_ms", "packing_ms", "worker_and_gate_ms")
    if controlled and any("post_inference_ms" in row for row in measured):
        time_fields = (*time_fields, "post_inference_ms")
    values = {field: [row[field] for row in measured if field in row] for field in time_fields}
    percentiles = {field: np.quantile(samples, [.5, .95, .99]).tolist()
                   for field, samples in values.items() if samples} if measured else None
    report = {"scheduled_starts": len(base), "status_counts": dict(Counter(row["status"] for row in results)),
              "p50_p95_p99": percentiles, "model": protocol["full_onnx"], "runtime": runtime,
              "timing_sample_counts": {field: len(samples) for field, samples in values.items()},
              "deadline_shadow": bounded,
              "prepare_history_before_trigger": prepared,
              "warm_deadline_worker": protocol.get("warm_deadline_worker", False),
              "warm_decision_path_during_halt": protocol.get("warm_decision_path_during_halt", False),
              "pre_match_warmups": warmups,
              "live_policy": protocol.get("live_policy"),
              "scope": "Bounded live policy decisions with native waypoint execution." if controlled else
                       "Full ONNX shadow at eligible Sumatra decisions. Predictions do not choose actions.", "starts": results}
    write_json(run / "full_onnx_latency.json", report)
    return {key: value for key, value in report.items() if key != "starts"}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--audit-live", type=Path)
    mode.add_argument("--audit-full-shadow", type=Path)
    parser.add_argument("--starts", type=int, default=200)
    args = parser.parse_args()
    if args.starts < 1:
        parser.error("A positive call count is required")
    if args.audit_full_shadow:
        print(audit_full_shadow(args.audit_full_shadow))
    else:
        print(audit_live(args.audit_live) if args.audit_live else benchmark(args.output, args.starts))


if __name__ == "__main__":
    main()
