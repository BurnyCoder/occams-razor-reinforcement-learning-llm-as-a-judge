"""Qualification must belong to the actual model, prompt, and locked audit in use."""

import pytest

from occam_rl import training
from occam_rl.io import digest
from occam_rl.prompts import JUDGE


def test_another_models_qualification_cannot_authorize_training(monkeypatch):
    """A valid old judge must not silently authorize a newly selected judge."""
    previous = dict(role="qwen", passed=True, model="old-judge", revision="old-revision",
                    prompt_hash=digest(JUDGE), audit_hash=digest({"audit": "fixture"}))
    monkeypatch.setattr(training, "read_json", lambda path: previous)
    monkeypatch.setattr("occam_rl.models.revision", lambda name: "old-revision")
    with pytest.raises(RuntimeError, match="not qualified"):
        training.require_qualification("qwen", {"judge": "new-judge"})


@pytest.fixture
def failed(monkeypatch):
    """A complete locked panel with an invalid comparison and a missed omission."""
    audit = {"pairs": [{}], "omissions": [{}]}
    judgment = dict(adequate=True, assumptions=4, concepts=4, steps=4, clarity=4,
                    missing=[], rationale="Sufficient")
    failed = dict(role="qwen", model="judge", revision="revision", prompt_hash=digest(JUDGE),
                  audit_hash=digest(audit), passed=False, pair_count=1, omission_count=1,
                  wins=0, rejected=0, invalid=1, rows=[
                      dict(id="audit/pair/0", better=judgment, worse=None),
                      dict(id="audit/omission/0", judgment=judgment)])
    monkeypatch.setattr(training, "read_json", lambda path: audit if path.name == "judge-audit.json" else failed)
    monkeypatch.setattr("occam_rl.models.revision", lambda name: "revision")
    return failed


def test_explicit_training_override_retains_failed_audit_and_identity_checks(failed):
    """User-authorized noisy training cannot authorize a different or unaudited judge."""
    cfg = {"judge": "judge"}
    with pytest.raises(RuntimeError):
        training.require_qualification("qwen", cfg)
    assert training.require_qualification("qwen", cfg, allow_unqualified=True) is failed
    failed["role"] = "gemma"
    with pytest.raises(RuntimeError):
        training.require_qualification("gemma", cfg, allow_unqualified=True)
    failed["role"] = "qwen"
    failed["prompt_hash"] = "stale"
    with pytest.raises(RuntimeError):
        training.require_qualification("qwen", cfg, allow_unqualified=True)


@pytest.mark.parametrize("change", ["role", "duplicate", "omitted", "reordered", "passed", "wins", "judgment"])
def test_waiver_cannot_mask_inconsistent_qualification(failed, change):
    """Check identity, exact panel membership and raw verdicts before considering a waiver."""
    if change == "role":
        failed["role"] = "gemma"
    elif change == "duplicate":
        failed["rows"][1]["id"] = failed["rows"][0]["id"]
    elif change == "omitted":
        failed["rows"].pop()
    elif change == "reordered":
        failed["rows"].reverse()
    elif change == "judgment":
        failed["rows"][0]["better"]["assumptions"] = 5
    else:
        failed[change] = True if change == "passed" else 1
    with pytest.raises(RuntimeError, match="not qualified"):
        training.require_qualification("qwen", {"judge": "judge"}, allow_unqualified=True)


def test_complete_consistent_pass_needs_no_override(failed):
    """Both thresholds must be met by the actual judgments."""
    pair, omission = failed["rows"]
    pair["worse"] = dict(pair["better"], clarity=2)
    omission["judgment"] = dict(pair["better"], adequate=False, missing=["explanation"])
    failed.update(wins=1, rejected=1, invalid=0, passed=True)
    assert training.require_qualification("qwen", {"judge": "judge"}) is failed
