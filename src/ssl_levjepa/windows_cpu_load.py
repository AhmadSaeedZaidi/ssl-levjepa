"""Measure host CPU load outside the owned qualification processes."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from time import monotonic, sleep

import numpy as np


SAMPLES_BEFORE_CAPTURE = 15
MEDIAN_LIMIT_PERCENT = 5.
P95_LIMIT_PERCENT = 10.
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def load_summary(samples):
    values = np.asarray(samples, dtype=float)
    if not len(values):
        return {"samples": 0, "pass": False}
    p50, p95 = np.quantile(values, [.5, .95]).tolist()
    return {"samples": len(values), "percent_p50_p95": [p50, p95],
            "pass": len(values) >= SAMPLES_BEFORE_CAPTURE and p50 <= MEDIAN_LIMIT_PERCENT and p95 <= P95_LIMIT_PERCENT}


@contextmanager
def sample_background(*pids):
    if os.name != "nt":
        raise ValueError("Issue #21 CPU isolation measurement requires the Windows simulator host")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    time_pointer = ctypes.POINTER(wintypes.FILETIME)
    kernel.GetSystemTimes.argtypes = [time_pointer] * 3
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [time_pointer] * 4
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handles = []

    def counter(value):
        return (value.dwHighDateTime << 32) + value.dwLowDateTime

    def counters(fn, count, *args):
        values = [wintypes.FILETIME() for _ in range(count)]
        if not fn(*args, *(ctypes.byref(value) for value in values)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [counter(value) for value in values]

    def snapshot():
        idle, kernel_time, user = counters(kernel.GetSystemTimes, 3)
        owned = sum(sum(counters(kernel.GetProcessTimes, 4, handle)[2:]) for handle in handles)
        return kernel_time + user, idle, owned

    try:
        for pid in (os.getpid(), *pids):
            handle = kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
        previous = snapshot()

        def percent():
            nonlocal previous
            current = snapshot()
            total, idle, owned = (end - start for end, start in zip(current, previous, strict=True))
            previous = current
            return 100 * max(0., total - idle - owned) / total if total else 0.

        yield percent
    finally:
        for handle in handles:
            kernel.CloseHandle(handle)


def idle_preflight(wait_seconds=0):
    """Wait for a qualifying window and return its samples and preceding summaries."""
    deadline = monotonic() + wait_seconds
    prior = []
    with sample_background() as percent:
        while True:
            samples = []
            for _ in range(SAMPLES_BEFORE_CAPTURE):
                sleep(1)
                samples.append(percent())
            observed = load_summary(samples)
            if observed["pass"] or monotonic() >= deadline:
                return samples, prior
            prior.append(observed)
