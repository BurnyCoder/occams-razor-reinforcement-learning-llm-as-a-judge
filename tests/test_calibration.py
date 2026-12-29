"""Use small recorded generations to test the calibration contract without a model."""

import json
from types import SimpleNamespace

import pytest

from occam_rl import evaluation, protocol
from occam_rl.io import digest, read_json, write_json


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    """Replace only the external publication and evaluator checks."""
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(evaluation, "require_first_occam", lambda: None)
    monkeypatch.setattr(evaluation, "require_data_manifest", lambda path: None)
    identity = dict(base="a" * 40, evaluator="b" * 64, adapter=None, waiver=False, decoding="original")
    monkeypatch.setattr(protocol, "evaluation_protocol", lambda *args: identity)
    cfg = {"max_completion_tokens": 10, "calibration_per_domain": 2}
    tasks = [dict(id=f"{d}/{i}", domain=d, family="family", source="source", split="calibration")
             for d in ("math", "physics", "code") for i in range(2)]
    data = {"files": {"calibration.jsonl": dict(count=len(tasks), sha256="d" * 64)}, "tasks": tasks}
    write_json(tmp_path / "manifests/data.json", data)
    commit = "e" * 40
    directory = tmp_path / "prompt_ordinary-seed17/eval-calibration"
    manifest = protocol.evaluation_manifest(cfg, commit, "prompt_ordinary", 17, "calibration", None,
                                            [t["id"] for t in tasks], tmp_path, tmp_path)
    write_json(directory / "manifest.json", manifest)
    rows = [dict(event="generation", task_id=t["id"], domain=t["domain"], source="source", family="family",
                 git_commit=commit, arm="prompt_ordinary", seed=17, manifest_hash=digest(manifest),
                 trace="plain" if t["domain"] == "code" or i % 2 else "$1+2$",
                 tokens=3+i%2, completion_ids=[42] * (3+i%2), formal_length=0 if t["domain"] == "code" or i%2 else 3)
            for i, t in enumerate(tasks)]
    def save():
        (directory / "generations.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    save()
    events = []
    log = SimpleNamespace(emit=lambda event, **values: events.append((event, values)))
    return SimpleNamespace(rows=rows, cfg=cfg, save=save, log=log, events=events, root=tmp_path,
                           manifest=manifest, directory=directory, path=tmp_path / "manifests/normalizers.json")


def test_positive_medians_fallback_and_freeze(calibration):
    c = calibration
    evaluation.calibrate(c.cfg, c.log)
    frozen = read_json(c.path)
    assert frozen["math"] == {"token": 3.5, "formal": 3}
    assert frozen["code"]["formal"] == 1
    assert c.events[-1][1]["fallback"] == ["code.formal"]
    assert protocol.require_normalizers(c.cfg, c.root, c.root) == frozen
    evaluation.calibrate(c.cfg, c.log)
    # Even edits preserving the medians change the calibration identity.
    c.rows[0]["trace"] = "$3+4$"
    c.save()
    with pytest.raises(ValueError, match="drift"):
        evaluation.calibrate(c.cfg, c.log)
    with pytest.raises(ValueError, match="drift"):
        protocol.require_normalizers(c.cfg, c.root, c.root)
    assert read_json(c.path) == frozen


@pytest.mark.parametrize("change", ["duplicate", "missing", "unknown", "domain", "source", "family", "seed",
                                    "arm", "git_commit", "manifest_hash", "event", "formal_length", "tokens",
                                    "completion_ids", "negative_id", "bool_length"])
def test_reject_invalid_generation(calibration, change):
    c = calibration
    if change == "duplicate":
        c.rows.append(c.rows[0])
    elif change == "missing":
        c.rows.pop()
    elif change == "unknown":
        c.rows[0]["task_id"] = "held-out"
    elif change == "negative_id":
        c.rows[0]["completion_ids"][0] = -1
    elif change == "bool_length":
        c.rows[1]["formal_length"] = False
    else:
        c.rows[0][change] = 9 if change in ("formal_length", "tokens", "seed") else "wrong"
    c.save()
    with pytest.raises(ValueError):
        evaluation.calibrate(c.cfg, c.log)
    assert not c.path.exists()


@pytest.mark.parametrize("field", ["provenance", "config_hash", "split", "arm", "limit_per_domain", "data"])
def test_internally_consistent_wrong_manifest_is_rejected(calibration, field):
    c = calibration
    c.manifest[field] = "wrong"
    write_json(c.directory / "manifest.json", c.manifest)
    for row in c.rows:
        row["manifest_hash"] = digest(c.manifest)
    c.save()
    with pytest.raises(ValueError):
        evaluation.calibrate(c.cfg, c.log)
