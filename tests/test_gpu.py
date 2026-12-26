"""Check hardware guard behavior with a slow driver and no model execution."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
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
    assert calls[1] == 180
    assert log.emit.call_args.kwargs["minimum_free_mib"] == 749
    assert log.emit.call_args.kwargs["longest_query_seconds"] >= 0


def test_telemetry_failure_remains_fatal(monkeypatch):
    """A timeout must fail even when the previous result showed enough memory."""
    query = Mock(side_effect=["GPU, 8000, 4000, driver", subprocess.TimeoutExpired("nvidia-smi", 180)])
    monkeypatch.setattr(subprocess, "check_output", query)
    log = Mock()
    with pytest.raises(RuntimeError, match="timed out"):
        with gpu.MemoryMonitor(750, log, "evaluation") as monitor:
            monitor.worker.join(timeout=3)
            monitor.check()
    assert "timed out" in log.emit.call_args.kwargs["sampling_error"]
