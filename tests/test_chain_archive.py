"""Independent fixtures for the saved-record audit. No models or trainer imports."""

import runpy
from pathlib import Path

import numpy as np
import pytest


audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_chain_archive.py"))


def test_equations_and_answer_are_distinct():
    """Only the conjunction earns credit for a correct answer with all steps."""
    task = dict(answer="-2", reference="11 - 13 = -2")
    grade = audit["grade"]
    text = "$11 - 13 = -2$"
    assert grade(task, text, "eos") == (False, False, True, True)
    tagged = "<answer>-2</answer>"
    assert grade(task, text + tagged, "eos") == (True, True, True, True)
    assert grade(task, text * 2 + tagged, "eos") == (True, True, False, True)
    assert grade(task, text + tagged * 2, "eos") == (False, False, True, True)
    assert grade(task, text + tagged, "context") == (False, False, False, True)
    assert not grade(task, "$11 - 13 = -2.5$" + tagged, "eos")[2]


def test_sparse_pairs_and_batches():
    """All four discordances in one direction give two tails of 1/16 each."""
    assert audit["exact"](0, 4) == 0.125
    assert audit["exact"](0, 0) == 1
    assert audit["exact"](3, 3) == 1
    assert audit["batch"](np.repeat([-1, 1], 8))["se"] == pytest.approx(1)
    assert audit["batch"](np.zeros(16))["degenerate"]
