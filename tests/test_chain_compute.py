"""Check device sampling windows against known, deliberately uneven UTC observations."""

import pytest

from occam_rl.chain.resources import compact_evaluation, device_samples, phase_resources, phase_totals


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
                                  "2026/12/26 01:00:05.000, typo, 4000, 4000, 32.5, 53",
                                  "2026/12/26 01:00:05.000, [Unknown Error], -1, 4000, 32.5, 53",
                                  "2026/12/26 01:00:05.000, 110, 4000, 4000, 32.5, 53"])
def test_reject_incomplete_or_impossible_readings(tmp_path, line):
    log = tmp_path / "device.csv"
    log.write_text(HEADER + line + "\n")
    with pytest.raises(ValueError):
        device_samples(log, [])


def test_missing_wsl_utilization_never_counts_as_idle_or_discards_vram(tmp_path):
    """Keep unknown driver results in the CSV and leave their utilization unestimated."""
    log = tmp_path / "device.csv"
    raw = HEADER + ("2026/12/26 01:00:00.000, [Unknown Error], 4000, 4000, 11, 42\n"
                    "2026/12/26 01:00:05.000, 20, 2000, 6000, 15, 43\n"
                    "2026/12/26 01:00:10.000, 80, 2000, 6000, 17, 44\n"
                    "2026/12/26 01:00:15.000, [Unknown Error], 3000, 5000, 13, 45\n")
    log.write_text(raw)
    phases = [dict(started=f"2026-12-26T01:00:{a:02d}Z", finished=f"2026-12-26T01:00:{b:02d}Z",
                   phase="sample", arm=arm, seconds=b-a, cpu_seconds=1, peak_process_mib=256)
              for a, b, arm in [(0, 10, "a"), (10, 15, "b"), (15, 20, "c")]]
    device_samples(log, phases)
    first, _, last = [p["device"] for p in phases]
    assert first["n"] == 2 and first["utilization_n"] == 1 and first["utilization"] == 20
    assert first["peak_used_mib"] == 4000 and first["mean_watts"] == 13
    assert last["utilization_n"] == 0 and last["utilization"] is None
    plan = {"sample": {"a", "b", "c"}}
    compute = phase_totals(phases, plan)["compute"]
    assert "50.0%" in compute and "2/4" in compute
    assert "unavailable" in phase_totals(phases[-1:], plan)["compute"]
    assert log.read_text() == raw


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


def test_published_progress_counts_unique_finished_phases_and_preserves_partial_coverage():
    """Interrupted work and gaps in device coverage must not inflate completed compute."""
    plan = {"train": {"a"}, "sample": {"a", "b"}}
    train = dict(phase="train", arm="a", seconds=2700, cpu_seconds=1800, peak_process_mib=8192,
                 device=dict(peak_used_mib=3072, n=4, utilization=20))
    failed = dict(phase="sample", arm="a", failed=True, elapsed_utc=900,
                  device=dict(peak_used_mib=4096, n=1, utilization=80))
    evaluation = dict(phase="sample", arm="a", seconds=900, cpu_seconds=900, peak_process_mib=2048)
    result = phase_totals([train, failed, evaluation], plan)
    assert "2/3" in result["status"] and "1 remaining" in result["status"]
    assert "1.00 hours on the monotonic clock" in result["compute"] and "0.75 CPU hours" in result["compute"]
    assert "8.00 GiB" in result["compute"] and "3.00 GiB" in result["compute"]
    assert "1/2" in result["compute"] and "20.0%" in result["compute"]
    assert not phase_totals([], plan)["compute"]
    assert "GPU" not in phase_totals([evaluation], plan)["compute"]
    evaluation["device"] = dict(peak_used_mib=1024, n=1, utilization=70)
    assert "30.0%" in phase_totals([train, evaluation], plan)["compute"]
    with pytest.raises(ValueError):
        phase_totals([train, train], plan)
    with pytest.raises(ValueError):
        phase_totals([dict(train, arm="b")], plan)
