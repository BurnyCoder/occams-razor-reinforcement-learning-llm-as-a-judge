"""Verify the relationship between generated tokens, judged traces and recorded outcomes."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from occam_rl.chain.data import make_task, normalizers
from occam_rl.chain.evidence import changed_tensors, check_decoding, check_judges
from occam_rl.prompts import judge_messages


def test_changed_tensors_ignore_peft_namespace_but_reject_wrong_structure(tmp_path):
    a, b = tmp_path / "initial", tmp_path / "final"
    x = np.array([0., 1.], dtype=np.float32)
    save_file({"layer.default.weight": x}, a)
    save_file({"layer.weight": x}, b)
    assert changed_tensors(a, b) == (0, 1)
    save_file({"layer.weight": -x}, b)
    assert changed_tensors(a, b) == (1, 1)
    for bad in [x[:1], x.astype(np.float64), x * np.nan]:
        save_file({"layer.weight": bad}, b)
        with pytest.raises(ValueError):
            changed_tensors(a, b)


def test_decoding_requires_intact_prompt_and_output_and_both_stops():
    class Tokens:
        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return "".join(map(chr, ids))

        def token_to_id(self, token):
            return {"<|im_end|>": 1, "<|endoftext|>": 2}[token]

    text = "<|im_start|>user\n23 + 15<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    messages = [dict(role="user", content="23 + 15")]
    row = dict(prompt_ids=list(map(ord, text)), trace="38\1", completion_ids=[51, 56, 1], tokens=3)
    check_decoding(Tokens(), messages, row, [1, 2])
    for edit in [dict(trace="39\1"), dict(prompt_ids=row["prompt_ids"][1:]), dict(tokens=2)]:
        with pytest.raises(ValueError):
            check_decoding(Tokens(), messages, row | edit, [1, 2])
    with pytest.raises(ValueError):
        check_decoding(Tokens(), messages, row, [1])


def test_invalid_judge_is_replayed_once_per_identical_candidate():
    task = make_task("train", 0, "22 - 39 + 14 - 11", "-14")
    candidate = dict(task_id=task.id, trace="trace", judged=True, judgment=None)
    prompts = [dict(messages=judge_messages(task, "trace"))]
    outputs = [dict(trace="broken")]
    decisions = [dict(event="judge_invalid", task_id=task.id, raw="broken")]
    tasks = {task.id: task}
    check_judges(tasks, [candidate, candidate], prompts, outputs, decisions)
    for row in [candidate | {"trace": "other"}, candidate | {"judgment": {"adequate": True}}]:
        with pytest.raises(ValueError):
            check_judges(tasks, [candidate, row], prompts, outputs, decisions)
    with pytest.raises(ValueError):
        check_judges(tasks, [candidate], prompts, outputs, [])


def test_calibration_uses_positive_lengths_and_preserves_input_identity():
    rows = [dict(tokens=40, formal_length=0), dict(tokens=50, formal_length=10)]
    scales = normalizers({}, rows)
    assert scales["formal"] == 10 and scales["token"] == 45 and scales["positive_formal"] == 1
    assert normalizers({}, rows[:1])["formal"] == 1
    assert normalizers({}, rows[::-1]) != scales
