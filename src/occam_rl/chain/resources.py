"""Summarize UTC nvidia-smi snapshots without estimating energy or process-specific utilization.

The utilization reading refers to the driver's own short sampling window.
https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization
"""

import csv
import math
import statistics
from collections import Counter
from datetime import datetime, timezone


def phase_totals(rows, plan):
    """Summarize finished model calls once, even when a phase resumed or was retried."""
    expected = {(phase, arm) for phase, arms in plan.items() for arm in arms}
    complete = [r for r in rows if not r.get("failed")]
    keys = {(r["phase"], r["arm"]) for r in complete}
    if not keys <= expected or len(keys) != len(complete):
        raise ValueError("Unexpected or repeated completed model phase")
    done, total = len(keys), len(expected)
    status = (f"{done}/{total} model phases complete ({done/total:.0%}), {total-done} remaining. "
              "Training and each evaluation count separately. Durations vary.")
    if not complete:
        return dict(status=status, compute="")
    # One CPU hour is one core occupied for an hour. CPU time can exceed elapsed time.
    # https://docs.python.org/3/library/resource.html#resource.getrusage
    seconds = sum(r["seconds"] for r in complete)
    cpu = sum(r["cpu_seconds"] for r in complete)
    ram = max(r["peak_process_mib"] for r in complete)
    compute = (f"Successful attempts recorded {seconds/3600:.2f} hours on the monotonic clock and "
               f"{cpu/3600:.2f} CPU hours over the process lifetimes (about {cpu/seconds:.2f} cores). "
               f"Peak process RAM was {ram/1024:.2f} GiB. Totals exclude interrupted attempts, "
               "including work reused on retry, and the unfinished run.")
    # A short evaluation with few observations should contribute fewer samples than a long run.
    devices = [r["device"] for r in complete if r.get("device")]
    if devices:
        # An unsupported utilization query can still return valid memory measurements.
        readings = [(d.get("utilization_n", d["n"]), d["utilization"]) for d in devices]
        valid = sum(n for n, _ in readings)
        total = sum(d["n"] for d in devices)
        mean = (f"{sum(n*value for n, value in readings if n)/valid:.1f}%" if valid else "unavailable")
        used = max(d["peak_used_mib"] for d in devices)
        compute += (f" Across {len(devices)}/{done} phases with device samples, mean reported GPU utilization was "
                    f"{mean} ({valid}/{total} readings available) and peak observed VRAM was {used/1024:.2f} GiB. "
                    "WSL telemetry has limited support. Readings include other applications and may miss peaks.")
    return dict(status=status, compute=compute)


def compact_evaluation(events):
    """Keep enough evidence for retry accounting without duplicating whole panels."""
    counts = Counter(e["task_id"] for e in events if e["event"] == "evaluation")
    compact = []
    for e in events:
        if e["event"] in {"phase_start", "llm_prompt", "panel_finished", "gpu_peak", "phase_complete"}:
            compact.append(e)
        elif e["event"] == "phase_failed":
            compact.append({k: v for k, v in e.items() if k != "traceback"})
        elif e["event"] == "evaluation" and counts[e["task_id"]] > 1:
            fields = ("time", "event", "task_id", "git_commit", "completion_ids")
            compact.append({k: e[k] for k in fields if k in e})
    return compact


def phase_resources(arm, phase, events, training_free=None):
    """Keep process measurements and device windows specific to each attempt.

    The process writes monotonic duration and getrusage only at phase_complete.
    Preserve failed attempts without imputing their missing CPU or RAM values.
    https://docs.python.org/3/library/time.html#time.monotonic
    """
    starts = [i for i, e in enumerate(events) if e["event"] == "phase_start"]
    if (not starts or starts[0] or events[-1]["event"] != "phase_complete"
            or events[-1]["phase"] != phase):
        raise ValueError(f"Incomplete phase log for {arm}")
    records, issued = [], {}
    for start, stop in zip(starts, starts[1:] + [len(events)], strict=True):
        attempt = events[start:stop]
        end = attempt[-1]
        peaks = [e for e in attempt if e["event"] == "gpu_peak"]
        row = dict(arm=arm, phase=phase, started=events[start]["time"], finished=end["time"])
        if stop == len(events):
            row.update(seconds=end["seconds"], peak_process_mib=end["peak_process_mib"],
                       cpu_seconds=end["cpu_seconds"], minimum_free_mib=training_free if phase == "train"
                       else min(e["minimum_free_mib"] for e in peaks))
        else:
            elapsed = datetime.fromisoformat(row["finished"]) - datetime.fromisoformat(row["started"])
            row.update(failed=True, elapsed_utc=elapsed.total_seconds(),
                       minimum_free_mib=min((e["minimum_free_mib"] for e in peaks), default=None),
                       sampling_error=any(e.get("sampling_error") for e in peaks))
        if len(starts) > 1:
            # Report every reissued answer. The saved batch, never its score,
            # determines which generation goes into the benchmark denominator.
            row.update(attempt=len(records)+1, reissued=0, changed=0)
            for e in attempt:
                if e["event"] == "evaluation":
                    key = e["task_id"]
                    if key in issued:
                        row["reissued"] += 1
                        row["changed"] += issued[key] != e["completion_ids"]
                    issued[key] = e["completion_ids"]
        records.append(row)
    return records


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
            # Only the literal WSL driver error observed in the CSV is missing data.
            # https://docs.nvidia.com/cuda/wsl-user-guide/#features-not-yet-supported
            utilization = None if busy == "[Unknown Error]" else int(busy)
            if ((utilization is not None and not 0 <= utilization <= 100) or min(int(used), int(free)) < 0
                    or not math.isfinite(float(power)) or float(power) < 0):
                raise ValueError(f"Invalid device reading at {stamp}")
            samples.append((when, utilization, int(used), float(power), int(temp)))
    for phase in phases:
        start, end = (datetime.fromisoformat(phase[k]) for k in ("started", "finished"))
        matched = sorted((s for s in samples if start <= s[0] < end), key=lambda s: s[0])
        if not matched:
            continue
        times, busy, used, watts, temperature = zip(*matched)
        observed = [value for value in busy if value is not None]
        gaps = [(b-a).total_seconds() for a, b in zip([start, *times], [*times, end])]
        phase["device"] = dict(n=len(times), utilization_n=len(observed),
                               utilization=statistics.mean(observed) if observed else None,
                               peak_used_mib=max(used), mean_watts=statistics.mean(watts),
                               max_c=max(temperature), max_gap_seconds=max(gaps))
