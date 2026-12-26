"""Published updates use saved work, never temporary scores or duplicated attempts."""

import pytest

from occam_rl.chain.progress import milestone, schedule, status
from occam_rl.chain.report import ALL_NAMES, NAMES


def test_registered_order_and_whole_schedule():
    plan = list(schedule(NAMES))
    assert len(plan) == len(set(plan)) == 44
    assert plan[:4] == [("train", "pilot"), ("train", "occam"),
                        ("evaluate", "occam"), ("evaluate", "prompt_ordinary")]
    assert plan[28:34] == [("sample", name) for name in
                           ("occam", "prompt_ordinary", "accuracy", "steps")] + [
                               ("train", "long_occam"), ("long", "long_occam")]
    assert plan[-2:] == [("train", "long_steps"), ("long", "long_steps")]


def test_saved_progress_excludes_provisional_answers_and_refreshes_when_finished():
    phases = list(schedule(NAMES))
    prior = [dict(phase=p, arm=a, finished="2026-12-26T01:00:00Z") for p, a in phases]
    saved = [dict(task_id=f"chain/sampled/{i:04d}", time="2026-12-26T02:03:04Z", correct=1,
                  trace="hidden", target="hidden") for i in range(8)]
    note = milestone("sample", "prompt_ordinary", saved, 2048)
    assert "correct" not in note and "hidden" not in str(note)
    failed = dict(prior[29], failed=True)
    progress = status(phases, ALL_NAMES, prior[:29]+[failed], [note])
    assert "8/2048" in progress["next"] and "Unchanged" in progress["next"]
    assert "02:03" in progress["next"] and "1/4" in progress["stages"]
    assert "8/2048" not in status(phases, ALL_NAMES, prior[:30], [note])["next"]
    assert "Correctness" in status(phases, ALL_NAMES, prior[:30], [note])["next"]
    assert "complete" in status(phases, ALL_NAMES, prior, [note])["next"]
    with pytest.raises(ValueError):
        milestone("sample", "occam", saved[::-1], 2048)


def test_training_progress_counts_completed_updates_only():
    rows = [dict(step=i, time="2026-12-26T02:03:04Z") for i in (1, 2)]
    stamp = milestone("train", "long_occam", rows, 64)
    assert stamp["count"] == 2 and stamp["total"] == 64
    with pytest.raises(ValueError):
        milestone("train", "long_occam", rows+rows, 64)
