"""CPU-only checks for the MBPP split review. Never execute benchmark code."""

import json

import pytest

from occam_rl import oracle_review as review


def test_subsequence_uses_order_sign_and_strictness():
    """A subsequence can skip elements. Equal values distinguish the two conventions."""
    assert review.maximum([3, 100, 4, 5, 150, 6]) == (45000, (3, 100, 150))
    assert review.maximum([-4, -2, 3])[0] == 24
    assert review.maximum([9, 2, 3])[0] == 9
    assert review.maximum([-3])[0] == -3
    assert review.maximum([3, 3])[0] == 3
    assert review.maximum([3, 3], strict=False)[0] == 9


def test_structural_match_keeps_operations_and_constants():
    """The AST comparison should survive a renamed function and argument only."""
    key = review.structure("def f(x): return x + 3")
    assert key == review.structure("def g(y):\n    return y + 3  # identical")
    assert key != review.structure("def f(x): return x - 3")
    assert key != review.structure("def f(x): return x + 2")


def test_case_alignment_and_witness():
    """A shifted or missing expected value must never shorten the denominator."""
    task = dict(inputs=[[[3, 9, 1, 10]], [[3, 3]]], expected=[90, 3])
    evidence = review.check_cases(task)
    assert evidence["strict_exceeds"] == 1
    assert evidence["weak_exceeds"] == 2
    assert evidence["cases"][0]["witness"] == [3, 9, 10]
    with pytest.raises(ValueError):
        review.check_cases(dict(task, expected=[90]))


def test_recorded_exposure_needs_a_log(tmp_path):
    """No recorded data and a recorded zero are different states."""
    path = tmp_path / "events.jsonl"
    assert review.pilot_exposure(path, {"mbpp/608"}) is None
    records = [{"event": "rollout", "task_id": "mbpp/782"}] * 2
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    assert review.pilot_exposure(path, {"mbpp/608"})["matched_rollouts"] == 0
    assert review.pilot_exposure(path, {"mbpp/782"})["matched_rollouts"] == 2


def test_frozen_sources_are_required(tmp_path, monkeypatch):
    """Only identify a worked example when the prompt and hashed inputs support it."""
    monkeypatch.setattr(review, "ROOT", tmp_path)
    monkeypatch.setattr(review, "runs_dir", lambda: tmp_path / "runs")
    data = tmp_path / "data"
    data.mkdir()
    files = {}
    for split, source, index in (("train", "google-research-datasets/mbpp", 0),
                                  ("test", "evalplus/mbppplus-v0.2.0", 1)):
        rows = [dict(id=pair[index], source=source, reference="def f(x): return x")
                for pair in review.PAIRS]
        if split == "test":
            rows.append(dict(id="Mbpp/468", source=source, inputs=[[[3, 1, 4]]], expected=[4],
                             question="assert max_product([3, 1, 4]) == 4"))
        path = data / f"{split}.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        files[path.name] = {"sha256": review.file_hash(path)}
    manifest = tmp_path / "manifests/data.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
    output = review.markdown(review.collect(data))
    assert "1/1" in output and "[3, 4]" in output and "could not be verified" in output
    (data / "test.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified"):
        review.collect(data)
