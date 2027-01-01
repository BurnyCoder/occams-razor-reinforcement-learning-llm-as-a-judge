"""Use synthetic paired rows to distinguish submission failures from wrong totals."""

import pytest

from occam_rl.record_checks import partition, strict_grade


def test_arithmetic_and_format_are_distinct():
    """Only one terminal answer earns credit, even when a loose integer is right."""
    row = dict(question="19 - 45 + 17", target="-9", stop="eos")
    assert strict_grade(row | {"trace": "<answer>−9</answer><|im_end|>"}) == (1, 1)
    assert strict_grade(row | {"trace": "<answer>9</answer>"}) == (1, 0)
    assert strict_grade(row | {"trace": "$-9$"}) == (0, 0)
    assert strict_grade(row | {"trace": "<answer>-9</answer>" * 2}) == (0, 0)
    assert strict_grade(row | {"trace": "<answer>-9</answer>", "stop": "context"}) == (0, 0)


def test_wrong_answers_offset_a_submission_gain():
    """Count all paired questions, including ties with distinct failure modes."""
    a = [(1, 1), (1, 0), (1, 0), (1, 1)]
    b = [(0, 0), (0, 0), (1, 1), (1, 1)]
    parts = partition(a, b, 2)
    assert [parts[k]["count"] for k in ("submitted", "wrong", "correct")] == [2, 2, 0]
    assert parts["correct"]["se"] == pytest.approx(.5)
    with pytest.raises(ValueError):
        partition(a, b[:-1], 2)
    with pytest.raises(ValueError):
        partition(a, b, 3)
