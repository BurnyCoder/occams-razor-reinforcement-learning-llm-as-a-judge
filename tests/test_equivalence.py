"""Check the alternative notation analysis without fitting or invoking a model."""

import pytest

from occam_rl.chain.equivalence import collect, markdown, reduction_layout
from occam_rl.io import ROOT


QUESTION = "33 - 75 + 11 - 35"
ONE = "$33 - 75 + 11 - 35 = -42 + 11 - 35 = -31 - 35 = -66$"
MANY = "$33 - 75 + 11 - 35$\n$= -42 + 11 - 35$\n$= -31 - 35$\n$= -66$"
ANSWER = "\n<answer>-66</answer><|im_end|>"


def test_only_exact_substitutions_with_the_right_answer_qualify():
    """Even a correct final tag cannot rescue a skipped or erroneous intermediate."""
    assert reduction_layout(QUESTION, ONE + ANSWER, "eos") == "single_line"
    assert reduction_layout(QUESTION, MANY + ANSWER, "eos") == "multiple_lines"
    assert reduction_layout(QUESTION, MANY + ANSWER, "context") is None
    for bad in (ONE.replace("-42", "42"), MANY.replace("$= -31 - 35$\n", ""),
                ONE.replace("-42 + 11 - 35", "-42 - 35 + 11"), ONE + "$2=3$", ""):
        assert reduction_layout(QUESTION, bad + ANSWER, "eos") is None
    for bad in ("", ANSWER.replace("-66", "66"), ANSWER + ANSWER):
        assert reduction_layout(QUESTION, ONE + bad, "eos") is None


def test_four_paired_panels_and_example_come_from_saved_draws():
    """Check that the difference of paired wins and losses equals the change in totals."""
    data = collect(ROOT / "results/chain")
    arms = data["arms"]
    assert set(arms) == {"occam", "accuracy", "prompt_ordinary", "steps"}
    for arm, row in arms.items():
        assert row["original"] + len(set(row["added_ids"])) == row["expanded"] <= row["correct"]
        assert row["single_line"] + row["multiple_lines"] == len(row["added_ids"])
        if arm != "occam":
            for key in ("original", "expanded"):
                pair = row[key + "_pair"]
                assert pair["batches"] * data["batch_size"] == data["n"]
                assert pair["wins"] - pair["losses"] == arms["occam"][key] - row[key]
                assert pair["difference"] == pytest.approx((pair["wins"] - pair["losses"]) / data["n"])
    assert data["example"]["task_id"] in arms["accuracy"]["added_ids"]
    assert data["example"]["task_id"] in markdown(data)
