"""Small saved-event fixtures for the post hoc blank-line comparison."""

import json

import pytest

from occam_rl.chain.judge_review import collect, markdown


def archive(root, name, arm, variants, *, pilot=False):
    """Create one training group with one decision per distinct trace."""
    path = root / name
    path.mkdir()
    status = dict(complete=True, pilot=pilot, arm=arm, seed=7, steps=1)
    (path / "status.json").write_text(json.dumps(status))
    rows, calls = [], {}
    for sample, (gap, valid) in enumerate(variants):
        trace = "$11 + 12 = 23$" + gap + "<answer>23</answer>"
        judgment = {"adequate": True} if valid else None
        fields = dict(task_id="chain/train/fixture")
        calls[trace] = (dict(event="judgment", judgment=judgment, **fields) if valid else
                        dict(event="judge_invalid", error="EOF while parsing a string",
                             raw='{"rationale":"unfinished', **fields))
        rows.append(dict(event="rollout", trace=trace, judged=True, judgment=judgment,
                         correct=1, proof=1, step=0, sample=sample, arm=arm, seed=7,
                         tokens=9, reward=1.2 if valid else 1.0, **fields))
    log = path / "events.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in [*calls.values(), *rows]))
    return log


def test_cached_reuse_and_nested_matching(tmp_path):
    """Only one failed call underlies the three samples without the bonus."""
    archive(tmp_path, "occam", "occam", [("\n\n", True)] + [("\n", False)] * 3)
    archive(tmp_path, "token", "token", [("\n", False)])
    archive(tmp_path, "pilot", "occam", [("\n", True)], pilot=True)
    data = collect(tmp_path)
    assert (data["calls"], data["invalid"], data["judged_samples"]) == (3, 2, 5)
    assert (data["pairs"], data["discordant"]) == (1, 1)
    assert data["strata"]["group"] == {"pairs": 1, "discordant": 1}
    assert data["example"]["advantages"] == pytest.approx([0.15, -0.05, -0.05, -0.05])
    assert "chain/train/fixture" in markdown(data)


def test_only_the_blank_line_before_the_tag_may_differ(tmp_path):
    """A space is a different edit. Across-arm contrasts are separate."""
    archive(tmp_path, "occam", "occam", [("\n", True), (" \n\n", False)])
    assert collect(tmp_path)["pairs"] == 0
    archive(tmp_path, "formal", "formal", [("\n\n", False)])
    data = collect(tmp_path)
    assert data["pairs"] == 1
    assert data["strata"]["between_arms"] == {"pairs": 1, "discordant": 1}
    assert data["example"] is None


def test_same_arm_different_runs_and_conflicting_repeats(tmp_path):
    """Resist counting repeated rows as extra pairs or picking a convenient verdict."""
    archive(tmp_path, "a", "occam", [("\n", True)])
    archive(tmp_path, "b", "occam", [("\n\n", False)])
    assert collect(tmp_path)["strata"]["within_arm"] == {"pairs": 1, "discordant": 1}
    archive(tmp_path, "c", "occam", [("\n", False)])
    with pytest.raises(ValueError, match="validity"):
        collect(tmp_path)


def test_missing_call_fails_closed(tmp_path):
    """A missing decision must not turn into evidence of an invalid response."""
    path = archive(tmp_path, "a", "occam", [("\n", False)])
    path.write_text(path.read_text().split("\n", 1)[1])
    with pytest.raises(ValueError, match="call"):
        collect(tmp_path)
