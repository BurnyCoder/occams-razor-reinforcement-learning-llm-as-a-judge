"""Post hoc error labels describe written work, independently of training."""

import pytest

from occam_rl.chain.errors import failure_type


def answer(lines, final, **fields):
    return dict(question="14 - 31 + 88 - 56", correct=False, submitted=True,
                trace=lines + f"\n<answer>{final}</answer><|im_end|>", **fields)


@pytest.mark.parametrize("lines,total,expected", [
    ("$14 - 31 = -17$\n$-17 + 88 = 70$\n$70 - 56 = 14$", 14, "arithmetic"),
    ("14 - 31 = -17\n-17 - 88 = -105\n-105 - 56 = -161", -161, "flipped"),
    ("14 + 31 = 45\n45 + 88 = 133\n133 - 56 = 77", 77, "flipped"),
    ("14 - 31 = -17\n-17 - 56 = -73", -73, "omitted"),
    ("14 - 31 = -17\n-17 + 88 = 71", 71, "omitted"),
    # A wrong equality combined with a sign change is outside the simple categories.
    ("14 - 31 = -17\n-17 - 88 = -100\n-100 - 56 = -156", -156, "other"),
    ("14 - 31 = -17\n-17 - 56 = -73", 99, "other"),
    ("14 - 31 = -17\n17 - 56 = -39", -39, "other"),
    ("14 - 31 = -17\n-17 + 88 = 71\n71 - 56 = 15", 13, "other"),
    ("14 - 31 = -17\n-17 - 56 = -73\nextra prose", -73, "other"),
])
def test_classification_requires_connected_equations_and_the_same_final_submission(lines, total, expected):
    assert failure_type(answer(lines, total)) == expected


def test_do_not_regrade_or_double_count_existing_diagnostic():
    row = answer("", 0, continued=True)
    assert failure_type(row) == "continued"
    assert failure_type(row | {"correct": True}) is None
    assert failure_type(row | {"submitted": False}) == "missing"
