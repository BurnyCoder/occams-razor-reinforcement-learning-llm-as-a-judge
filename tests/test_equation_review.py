"""Distinguish a constructed false equality from a format the diagnostic cannot parse."""

import pytest

from occam_rl.chain.equation_review import inspect_lines, collect, markdown
from occam_rl.io import ROOT


REFERENCE = "51 - 11 = 40\n40 + 37 = 77\n77 + 14 = 91"


@pytest.mark.parametrize("first, expected", [
    ("$51 - 11 = 40$", "matched"),
    ("$1 + 51 - 11 = 40$", "false"),
    ("$51 - 11 = 40 + 1$", "false"),
    ("$51 - 11 = 40 + 0$", "unsupported"),
    ("First, subtract: $51 - 11 = 40$", "unsupported"),
    ("$51 - 11 = 40 / 2$", "unsupported"),
    ("$5 1 - 11 = 40$", "unsupported"),
])
def test_full_equation_must_match(first, expected):
    """Only complete and unambiguous integer arithmetic can establish a false equation."""
    trace = first + "\n$40 + 37 = 77$\n$77 + 14 = 91$\n<answer>91</answer>"
    assert inspect_lines(trace, REFERENCE) == expected


def test_saved_inventory_excludes_the_synthetic_example():
    """Every credited response belongs to exactly one category in its own split."""
    result = collect(ROOT / "results/chain")
    assert result["example"]["diagnostic"] == "false"
    assert set(result["splits"]) == {"training", "calibration", "test", "transfer", "sampled"}
    for row in result["splits"].values():
        assert row["matched"] + row["false"] + row["unsupported"] == row["proof"] <= row["n"]
        assert len(row["exceptions"]) == row["false"] + row["unsupported"]
    text = markdown(result)
    assert "synthetic" in text.lower()
    for row in result["splits"].values():
        assert all(item["task_id"] in text for item in row["exceptions"])
