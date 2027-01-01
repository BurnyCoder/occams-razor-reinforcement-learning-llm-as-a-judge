"""Model-free checks for training identity and the initial KL reference."""

from types import SimpleNamespace

import pytest

from occam_rl import training
from occam_rl.io import digest, write_json


@pytest.mark.parametrize("scorer", [{}, {"scorer": "previous"}])
def test_changed_verifier_blocks_public_resume(tmp_path, monkeypatch, scorer):
    """Keep archived score rules reproducible even when all other run settings match."""
    config = {"policy": "fixture"}
    judge = {"passed": True}
    old = dict(config=config, arm="occam", seed=17, pilot=True, data="input",
               revisions={}, normalizers={}, judge=judge, **scorer)
    write_json(tmp_path / "occam-seed17-pilot/run.json", {"fingerprint": digest(old)})
    for name in ("require_hf_publication", "require_data_manifest", "load_tasks"):
        monkeypatch.setattr(training, name, lambda *_: None)
    monkeypatch.setattr(training, "require_qualification", lambda *a, **k: judge)
    monkeypatch.setattr(training, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(training, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(training, "scoring_identity", lambda: "current")
    monkeypatch.setattr(training, "load_policy", lambda *a: pytest.fail("unexpected model load"))
    write_json(tmp_path / "manifests/preflight.json", dict(passed=True, config_hash=digest(config)))
    write_json(tmp_path / "manifests/data.json", {"files": {"train.jsonl": "input"}})
    write_json(tmp_path / "manifests/revisions.json", {})
    write_json(tmp_path / "manifests/judge-qwen.json", judge)
    with pytest.raises(RuntimeError, match="unchanged scientific configuration"):
        training.train(config, None, "revision", "occam", 17, pilot=True, resume=True)


def test_initial_adapter_is_a_no_op_against_the_disabled_adapter_reference():
    """Unsloth removes the upstream reference-copy branch for this trainer."""
    weight = SimpleNamespace(requires_grad=True, count_nonzero=lambda: 0)
    params = {"q.lora_B.default.weight": weight}
    model = SimpleNamespace(named_parameters=params.items, peft_config={"default": object()})
    training.check_initial_adapter(model)
    model.peft_config["ref"] = object()
    with pytest.raises(RuntimeError, match="reference"):
        training.check_initial_adapter(model)
    del model.peft_config["ref"]
    weight.count_nonzero = lambda: 1
    with pytest.raises(RuntimeError, match="reference"):
        training.check_initial_adapter(model)
    params.clear()
    with pytest.raises(RuntimeError, match="reference"):
        training.check_initial_adapter(model)


def test_initial_kl_includes_pending_values_without_changing_trainer_logs():
    """Unsloth may delay materializing metrics until the next logging event."""
    kl = [0.0]
    pending = [([], 123), (kl, 0.0), (kl, 0.0), (kl, 0.0)]
    trainer = SimpleNamespace(_metrics={"train": {"kl": kl}}, _unsloth_pending_metrics=pending)
    training.check_initial_kl(trainer, 4, SimpleNamespace(emit=lambda *a, **k: None))
    assert kl == [0.0] and len(pending) == 4
    pending[-1] = (kl, 0.00001)
    with pytest.raises(RuntimeError, match="initial KL"):
        training.check_initial_kl(trainer, 4, SimpleNamespace(emit=lambda *a, **k: None))


@pytest.mark.parametrize("values", [[], [0.0], [1e-5, -1e-5], [0.0, float("nan")]])
def test_missing_or_inconsistent_initial_kl_stops_before_update(values):
    """Never infer agreement from absent data or cancellation across rows."""
    trainer = SimpleNamespace(_metrics={"train": {"kl": values}})
    with pytest.raises(RuntimeError, match="initial KL"):
        training.check_initial_kl(trainer, 2, SimpleNamespace(emit=lambda *a, **k: None))
