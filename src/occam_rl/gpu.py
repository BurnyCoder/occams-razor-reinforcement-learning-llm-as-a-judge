"""Measure system-wide free VRAM, including other Windows/WSL applications."""

import subprocess
import threading
import time

# We observed nvidia-smi sampling gaps over a minute on WSL during generation.
# Wait for the reading, never suppress TimeoutExpired or a low-memory result.
# https://docs.python.org/3.12/library/subprocess.html#subprocess.check_output
QUERY_TIMEOUT = 180


def gpu_info(timeout: int = 10) -> dict:
    """nvidia-smi includes memory used by applications outside this Python process."""
    row = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                                   "--format=csv,noheader,nounits", "-i", "0"], text=True, timeout=timeout).strip()
    name, total, free, driver = [part.strip() for part in row.split(",")]
    return {"name": name, "total_mib": int(total), "free_mib": int(free), "driver": driver}


class MemoryMonitor:
    """Background samples supplement allocator peaks; sampling cannot prove zero transient peaks."""

    def __init__(self, headroom: int, log, label: str):
        self.headroom, self.log, self.label = headroom, log, label
        self.minimum, self.samples, self.error = float("inf"), 0, None
        self.stop = threading.Event()
        self.pending = threading.Lock()
        self.longest_query_seconds = 0.0

    def _sample(self):
        """Record a low-water mark without writing thousands of duplicate samples."""
        while not self.stop.is_set():
            with self.pending:
                start = time.monotonic()
                try:
                    self.minimum = min(self.minimum, gpu_info(QUERY_TIMEOUT)["free_mib"])
                    self.samples += 1
                except Exception as exc:
                    self.error = str(exc)
                    return
                finally:
                    self.longest_query_seconds = max(self.longest_query_seconds, time.monotonic()-start)
            self.stop.wait(0.25)

    def __enter__(self):
        self.minimum = gpu_info()["free_mib"]
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        # A timed join alone does not guarantee completion.
        # https://docs.python.org/3.12/library/threading.html#threading.Thread.join
        self.worker.join(timeout=QUERY_TIMEOUT+5)
        if self.worker.is_alive():
            self.error = "GPU sampling thread did not finish"
        self.log.emit("gpu_peak", label=self.label, minimum_free_mib=self.minimum,
                      longest_query_seconds=self.longest_query_seconds,
                      samples=self.samples, required_free_mib=self.headroom, sampling_error=self.error)
        if kind is None:
            self.check()

    def check(self):
        """Fail explicitly when fit is unverified or measured headroom is insufficient."""
        # Wait for the current reading before allowing a batch to be committed.
        if not self.error:
            if not self.pending.acquire(timeout=QUERY_TIMEOUT+5):
                self.error = "GPU memory sample did not return"
            else:
                self.pending.release()
        if self.error or self.minimum < self.headroom:
            raise RuntimeError(f"GPU fit failed for {self.label}: free minimum {self.minimum} MiB; {self.error or ''}")
