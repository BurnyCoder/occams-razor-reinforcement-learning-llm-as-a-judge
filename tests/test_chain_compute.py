"""Check device sampling windows against known, deliberately uneven UTC observations."""

import pytest

from occam_rl.chain.resources import compact_evaluation, device_samples, phase_resources


HEADER = "timestamp, utilization.gpu [%], memory.used [MiB], memory.free [MiB], power.draw [W], temperature.gpu\n"


def test_closed_open_utc_intervals_and_gaps(tmp_path):
    log = tmp_path / "device.csv"
    log.write_text(HEADER + "2026/12/26 00:59:55.900, 98, 7900, 100, 84.8, 77\n"
                   "2026/12/26 01:00:00.000, 10, 2000, 6000, 20.0, 47\n"
                   "2026/12/26 01:00:05.000, 30, 4000, 4000, 32.5, 53\n"
                   "2026/12/26 01:00:20.000, 90, 7000, 1000, 67.1, 69\n")
    phases = [dict(started="2026-12-26T02:00:00+01:00", finished="2026-12-26T01:00:20Z"),
              dict(started="2026-12-26T01:00:25Z", finished="2026-12-26T01:00:35Z")]
    device_samples(log, phases)
    sample = phases[0]["device"]
    assert sample["n"] == 2 and sample["utilization"] == 20
    assert sample["peak_used_mib"] == 4000 and sample["max_gap_seconds"] == 15
    assert sample["max_c"] == 53 and sample["mean_watts"] == 26.25
    assert "device" not in phases[1]


@pytest.mark.parametrize("line", ["2026/12/26 01:00:05.000, 30, 4000, 4000, 32.5,",
                                  "2026/12/26 01:00:05.000, 110, 4000, 4000, 32.5, 53"])
def test_reject_incomplete_or_impossible_readings(tmp_path, line):
    log = tmp_path / "device.csv"
    log.write_text(HEADER + line + "\n")
    with pytest.raises(ValueError):
        device_samples(log, [])


def test_retried_evaluation_separates_attempts_and_idle_time(tmp_path):
    """Keep aborted work, repeated generations and successful timing distinct."""
    def event(kind, offset, **fields):
        return dict(event=kind, time=f"2026-12-26T01:00:{offset:02d}Z", **fields)

    events = [event("phase_start", 0), event("evaluation", 3, task_id="a", completion_ids=[1]),
              event("evaluation", 4, task_id="b", completion_ids=[2]),
              event("gpu_peak", 5, minimum_free_mib=4100, sampling_error="timeout"),
              event("phase_failed", 6), event("phase_start", 20),
              event("evaluation", 22, task_id="a", completion_ids=[1]),
              event("evaluation", 23, task_id="b", completion_ids=[3]),
              event("gpu_peak", 24, minimum_free_mib=4200, sampling_error=None),
              event("phase_complete", 25, phase="evaluate", seconds=4.8, cpu_seconds=3, peak_process_mib=99)]
    compact = compact_evaluation(events)
    assert compact == events
    failed, resumed = phase_resources("token", "evaluate", compact)
    assert failed["failed"] and failed["elapsed_utc"] == 6 and "cpu_seconds" not in failed
    assert failed["minimum_free_mib"] == 4100 and failed["sampling_error"]
    assert resumed["started"] == events[5]["time"] and resumed["minimum_free_mib"] == 4200
    assert resumed["seconds"] == 4.8 and resumed["reissued"] == 2 and resumed["changed"] == 1
    log = tmp_path / "device.csv"
    log.write_text(HEADER + "2026/12/26 01:00:04.000, 10, 2000, 6000, 20.0, 47\n"
                   "2026/12/26 01:00:10.000, 90, 7000, 1000, 67.1, 69\n"
                   "2026/12/26 01:00:22.000, 30, 4000, 4000, 32.5, 53\n")
    device_samples(log, [failed, resumed])
    assert failed["device"]["utilization"] == 10 and resumed["device"]["utilization"] == 30
    with pytest.raises(ValueError, match="Incomplete phase"):
        phase_resources("token", "evaluate", events[:-1])


def test_compact_log_keeps_repeated_token_ids_and_omits_tracebacks():
    single = dict(event="evaluation", task_id="a", completion_ids=[9])
    repeated = dict(event="evaluation", task_id="b", completion_ids=[1, 2])
    aborted = dict(event="phase_failed", time="2026-12-26T01:00:06Z", traceback="local path")
    compact = compact_evaluation([single, repeated, aborted, repeated])
    assert compact == [repeated, dict(event="phase_failed", time=aborted["time"]), repeated]
