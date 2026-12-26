"""Check device sampling windows against known, deliberately uneven UTC observations."""

import pytest

from occam_rl.chain.resources import device_samples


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
