"""Measure system-wide free VRAM, including other Windows/WSL applications."""

import platform
import select
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager

# A WSL driver query exceeded three minutes during sampled evaluation.
# This deadline concerns telemetry only. A timeout still invalidates the batch.
# https://docs.python.org/3.12/library/subprocess.html#subprocess.check_output
QUERY_TIMEOUT = 600


def gpu_info(timeout: int = 10) -> dict:
    """nvidia-smi includes memory used by applications outside this Python process."""
    row = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                                   "--format=csv,noheader,nounits", "-i", "0"], text=True, timeout=timeout).strip()
    name, total, free, driver = [part.strip() for part in row.split(",")]
    return {"name": name, "total_mib": int(total), "free_mib": int(free), "driver": driver}


def use_stream():
    """Keep the original single-query backend on other platforms."""
    return "microsoft" in platform.release().lower() and shutil.which("stdbuf") is not None


def read_free(stream):
    """Require a complete integer MiB line from the unbuffered Linux pipe."""
    # https://docs.python.org/3.12/library/select.html#select.select
    if not select.select([stream], [], [], QUERY_TIMEOUT)[0]:
        raise TimeoutError(f"GPU memory stream timed out after {QUERY_TIMEOUT} seconds")
    line = stream.readline(32)
    if not line:
        raise RuntimeError("GPU memory stream closed")
    if not line.endswith(b"\n") or not line[:-1].isdigit():
        raise RuntimeError("Invalid GPU memory reading")
    return int(line)


@contextmanager
def memory_reader():
    """On WSL reuse a single NVIDIA process with the same device, field and units."""
    if not use_stream():
        yield lambda: gpu_info(QUERY_TIMEOUT)["free_mib"], 0.25
        return
    # https://docs.nvidia.com/deploy/nvidia-smi/index.html (loop-ms)
    # https://www.gnu.org/software/coreutils/manual/html_node/stdbuf-invocation.html
    command = ["stdbuf", "-oL", "nvidia-smi", "--query-gpu=memory.free",
               "--format=csv,noheader,nounits", "-i", "0", "--loop-ms=250"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=0) as process:
        try:
            # The driver spaces observations. Yield the lock briefly between lines.
            yield lambda: read_free(process.stdout), 0.001
        finally:
            process.terminate()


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
        try:
            with memory_reader() as (read, delay):
                while not self.stop.is_set():
                    with self.pending:
                        start = time.monotonic()
                        try:
                            self.minimum = min(self.minimum, read())
                            self.samples += 1
                        except Exception as exc:
                            # Publish failure before releasing a waiting batch check.
                            self.error = str(exc)
                            return
                        finally:
                            self.longest_query_seconds = max(self.longest_query_seconds, time.monotonic()-start)
                    self.stop.wait(delay)
        except Exception as exc:
            self.error = str(exc)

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
                      backend="loop" if use_stream() else "single", timeout_seconds=QUERY_TIMEOUT,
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
