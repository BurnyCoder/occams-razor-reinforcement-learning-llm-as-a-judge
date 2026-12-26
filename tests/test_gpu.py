"""Check hardware guard behavior with a slow driver and no model execution."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from threading import Event
from unittest.mock import Mock

import pytest

from occam_rl import gpu


def test_slow_driver_check_cannot_commit_before_low_memory(monkeypatch):
    """A pending sample can invalidate the batch that is about to be saved."""
    pending, finish, checking = Event(), Event(), Event()
    calls = []

    def query(command, *, timeout, text):
        calls.append(timeout)
        if len(calls) == 1:
            return "GPU, 8000, 4000, driver"
        pending.set()
        assert finish.wait(5)
        return "GPU, 8000, 749, driver"

    def checkpoint(monitor):
        checking.set()
        monitor.check()

    monkeypatch.setattr(subprocess, "check_output", query)
    monkeypatch.setattr(gpu, "use_stream", lambda: False)
    log = Mock()
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="749 MiB"):
        with gpu.MemoryMonitor(750, log, "evaluation") as monitor:
            assert pending.wait(5)
            saved = pool.submit(checkpoint, monitor)
            try:
                assert checking.wait(5) and not saved.done()
            finally:
                finish.set()
            with pytest.raises(RuntimeError, match="749 MiB"):
                saved.result(timeout=5)
    assert calls[1] == 600
    assert log.emit.call_args.kwargs["minimum_free_mib"] == 749
    assert log.emit.call_args.kwargs["longest_query_seconds"] >= 0


def test_telemetry_failure_remains_fatal(monkeypatch):
    """A timeout must fail even when the previous result showed enough memory."""
    query = Mock(side_effect=["GPU, 8000, 4000, driver", subprocess.TimeoutExpired("nvidia-smi", 180)])
    monkeypatch.setattr(subprocess, "check_output", query)
    monkeypatch.setattr(gpu, "use_stream", lambda: False)
    log = Mock()
    with pytest.raises(RuntimeError, match="timed out"):
        with gpu.MemoryMonitor(750, log, "evaluation") as monitor:
            monitor.worker.join(timeout=3)
            monitor.check()
    assert "timed out" in log.emit.call_args.kwargs["sampling_error"]


@pytest.mark.parametrize("data, message", [(b"", "closed"), (b"N/A\n", "reading"), (b"1820", "reading")])
def test_stream_rejects_missing_or_incomplete_readings(monkeypatch, data, message):
    """A closed pipe or a partial line cannot certify the memory requirement."""
    monkeypatch.setattr(gpu.select, "select", lambda *args: ([True], [], []))
    with pytest.raises(RuntimeError, match=message):
        gpu.read_free(BytesIO(data))


def test_stream_deadline_and_good_reading(monkeypatch):
    def poll(streams, writers, errors, timeout):
        assert timeout == 600
        return [], [], []

    monkeypatch.setattr(gpu.select, "select", poll)
    with pytest.raises(TimeoutError):
        gpu.read_free(BytesIO())
    monkeypatch.setattr(gpu.select, "select", lambda *args: ([True], [], []))
    assert gpu.read_free(BytesIO(b"4096\n")) == 4096


def test_one_stream_per_monitor_and_failure_on_late_low_reading(monkeypatch):
    """The batch cannot pass the memory guard while a query is in flight."""
    pending, finish, closed, checking = Event(), Event(), Event(), Event()
    calls = []

    @contextmanager
    def process(command, **kwargs):
        calls.append(command)
        child = Mock()
        try:
            yield child
        finally:
            child.terminate.assert_called_once()
            closed.set()

    def read(stream):
        pending.set()
        assert finish.wait(5)
        return 749

    def checkpoint(monitor):
        checking.set()
        monitor.check()

    monkeypatch.setattr(gpu, "gpu_info", lambda: {"free_mib": 4000})
    monkeypatch.setattr(gpu, "use_stream", lambda: True)
    monkeypatch.setattr(gpu, "read_free", read)
    monkeypatch.setattr(subprocess, "Popen", process)
    log = Mock()
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="749 MiB"):
        with gpu.MemoryMonitor(750, log, "evaluation") as monitor:
            assert pending.wait(5)
            saved = pool.submit(checkpoint, monitor)
            try:
                assert checking.wait(5) and not saved.done()
            finally:
                finish.set()
            with pytest.raises(RuntimeError, match="749 MiB"):
                saved.result(timeout=5)
    assert len(calls) == 1 and "--loop-ms=250" in calls[0]
    assert closed.is_set() and log.emit.call_args.kwargs["minimum_free_mib"] == 749


def test_training_and_nested_judging_share_one_stream_but_have_local_minima(monkeypatch):
    """A distinct judge request must not open another driver client or inherit old lows."""
    starts, sample, free = [], Event(), [3000]
    initial = Mock(return_value={"free_mib": 4000})

    def read():
        value = free[0]
        sample.set()
        return value

    @contextmanager
    def reader():
        starts.append(True)
        yield read, 0.002

    def observe(value):
        free[0] = value
        sample.clear()
        assert sample.wait(3)

    monkeypatch.setattr(gpu, "gpu_info", initial)
    monkeypatch.setattr(gpu, "use_stream", lambda: True)
    monkeypatch.setattr(gpu, "memory_reader", reader)
    log = Mock()
    with gpu.MemoryMonitor(750, log, "training") as outer:
        observe(3000)
        with gpu.MemoryMonitor(750, log, "judge_load"):
            observe(1000)
        observe(2800)
        outer.check()
        with gpu.MemoryMonitor(750, log, "judge"):
            observe(2100)
        with pytest.raises(RuntimeError, match="2100 MiB"):
            with gpu.MemoryMonitor(2200, log, "stricter"):
                observe(2100)
    assert len(starts) == initial.call_count == 1
    windows = {c.kwargs["label"]: c.kwargs for c in log.emit.call_args_list}
    assert windows["training"]["minimum_free_mib"] == windows["judge_load"]["minimum_free_mib"] == 1000
    assert windows["judge"]["minimum_free_mib"] == 2100
    assert windows["judge"]["samples"] > 0 and windows["judge"]["backend"] == "shared"
    assert not outer.worker.is_alive()
    with gpu.MemoryMonitor(750, log, "next"):
        observe(1500)
    assert len(starts) == initial.call_count == 2


def test_shared_driver_error_invalidates_both_scopes(monkeypatch):
    """A missing reading must never become a valid per-request measurement."""
    fail = Event()

    def read():
        if fail.is_set():
            raise TimeoutError("driver stalled")
        return 3000

    @contextmanager
    def reader():
        yield read, 0.002

    monkeypatch.setattr(gpu, "gpu_info", lambda: {"free_mib": 4000})
    monkeypatch.setattr(gpu, "use_stream", lambda: True)
    monkeypatch.setattr(gpu, "memory_reader", reader)
    log = Mock()
    with pytest.raises(RuntimeError, match="training.*driver stalled"):
        with gpu.MemoryMonitor(750, log, "training") as outer:
            with pytest.raises(RuntimeError, match="judge.*driver stalled"):
                with gpu.MemoryMonitor(750, log, "judge"):
                    fail.set()
                    outer.worker.join(timeout=3)
    assert [c.kwargs["sampling_error"] for c in log.emit.call_args_list] == ["driver stalled"]*2
