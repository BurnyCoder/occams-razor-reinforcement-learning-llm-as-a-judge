"""Verify adapter and first-update checks with tiny synthetic files and no model."""

import hashlib
import json
import struct

import pytest

from occam_rl.chain.initial_review import collect, markdown


def adapter(tmp_path, b=0.0):
    """Two single-element factors with a standard little-endian Safetensors header."""
    header = {f"model.layers.0.mlp.up_proj.lora_{name}.default.weight":
              dict(dtype="F32", shape=[1, 1], data_offsets=[offset, offset + 4])
              for name, offset in (("A", 0), ("B", 4))}
    raw = json.dumps(header).encode()
    initial = tmp_path / "initial.safetensors"
    initial.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<ff", 0.25, b))
    return initial


def training(path, initial, *, draw=5, rewards=(1.0, 1.0), pilot=False):
    """Keep arbitrary response IDs and positive diagnostics independent of initialization."""
    path.mkdir()
    status = dict(seed=17, pilot=pilot, complete=True, arm=path.name,
                  initialization=hashlib.sha256(initial.read_bytes()).hexdigest())
    (path / "status.json").write_text(json.dumps(status))
    events = [dict(event="llm_output", role="policy", prompt_ids=[1], completion_ids=[draw + i])
              for i in range(len(rewards))]
    events += [dict(event="rollout", task_id="train/a", sample=i, step=0, reward=r)
               for i, r in enumerate(rewards)]
    events.append(dict(event="training_metrics", step=1, kl=0.00002, grad_norm=0.001))
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_zero_factor_and_identical_draws(tmp_path):
    """Verify that the sample count and injected adapter terms come from the files."""
    initial = adapter(tmp_path)
    training(tmp_path / "occam", initial)
    training(tmp_path / "accuracy", initial, rewards=(1.2, 1.2))
    training(tmp_path / "pilot", initial, draw=9, pilot=True)
    data = collect(tmp_path, initial)
    assert data["adapter"]["zero_b"] == data["adapter"]["b_count"] == 1
    assert data["adapter"]["parameters"] == 2
    assert set(data["runs"]) == {"occam", "accuracy"}
    assert data["uniform_positive"] == 2
    assert "FP32" in markdown(data)


def test_missing_and_nonzero_adapter_are_explicit(tmp_path):
    """A missing or nonzero B matrix must never imply an identity check passed."""
    initial = adapter(tmp_path, b=1.0)
    training(tmp_path / "occam", initial, rewards=(0.0, 1.0))
    data = collect(tmp_path, initial)
    assert data["adapter"]["zero_b"] == data["uniform_positive"] == 0
    assert "cannot assume" in markdown(data)
    initial.unlink()
    assert collect(tmp_path)["adapter"] is None
    assert "unavailable" in markdown(collect(tmp_path, initial))


def test_mismatched_adapter_and_draws_fail_closed(tmp_path):
    """Do not compare different first draws or assume that a same-named file matches."""
    initial = adapter(tmp_path)
    training(tmp_path / "occam", initial)
    original = initial.read_bytes()
    initial.write_bytes(original + b"bad")
    with pytest.raises(ValueError, match="hash"):
        collect(tmp_path, initial)
    initial.write_bytes(original)
    training(tmp_path / "accuracy", initial, draw=7)
    with pytest.raises(ValueError, match="token"):
        collect(tmp_path, initial)
