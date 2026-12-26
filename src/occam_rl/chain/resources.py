"""Summarize UTC nvidia-smi snapshots without estimating energy or process-specific utilization.

The utilization reading refers to the driver's own short sampling window.
https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization
"""

import csv
import math
import statistics
from datetime import datetime, timezone


def device_samples(path, phases):
    """Align the device log with real phase timestamps, keeping the longest sampling gap."""
    header = ["timestamp", "utilization.gpu [%]", "memory.used [MiB]", "memory.free [MiB]",
              "power.draw [W]", "temperature.gpu"]
    samples = []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        if next(rows, []) != header:
            raise ValueError("Unexpected device log format")
        for stamp, busy, used, free, power, temp in rows:
            when = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
            if (not 0 <= int(busy) <= 100 or min(int(used), int(free)) < 0
                    or not math.isfinite(float(power)) or float(power) < 0):
                raise ValueError(f"Invalid device reading at {stamp}")
            samples.append((when, int(busy), int(used), float(power), int(temp)))
    for phase in phases:
        start, end = (datetime.fromisoformat(phase[k]) for k in ("started", "finished"))
        matched = sorted(s for s in samples if start <= s[0] < end)
        if not matched:
            continue
        times, busy, used, watts, temperature = zip(*matched)
        gaps = [(b-a).total_seconds() for a, b in zip([start, *times], [*times, end])]
        phase["device"] = dict(n=len(times), utilization=statistics.mean(busy),
                               peak_used_mib=max(used), mean_watts=statistics.mean(watts),
                               max_c=max(temperature), max_gap_seconds=max(gaps))
