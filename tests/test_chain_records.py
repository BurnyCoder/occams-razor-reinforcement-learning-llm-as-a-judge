"""Post hoc cross-check of frozen arithmetic evidence without importing the scorer.

This audits the actual records. Alternate mathematically correct presentations
may fall outside both the benchmark format and this independent implementation.
"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "manifests/chain"
RESULTS = ROOT / "results/chain"
PANELS = ("test", "transfer", "sampled", "long_test")
STOPS = {"<|im_end|>": 248046, "<|endoftext|>": 248044}


def records(path):
    """Read each line independently to expose missing or duplicate rows."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def arithmetic(task):
    """Check all prefix sums directly, independently of adjacent recurrence.

    https://docs.python.org/3.12/library/functions.html#sum
    """
    expression = task["question"].replace(" ", "")
    terms = re.findall(r"[+-]?[0-9]+", expression)
    assert "".join(terms) == expression
    values = list(map(int, terms))
    totals = [sum(values[:i+1]) for i in range(len(values))]
    assert str(totals[-1]) == task["answer"]
    expected = [f"{totals[i-1]}{terms[i]}={totals[i]}" for i in range(1, len(terms))]
    assert expected == task["reference"].replace(" ", "").splitlines()
    return tuple(sorted(values))


def test_frozen_expressions_have_no_reordered_duplicates():
    """Retain signs and multiplicity, discarding the order of the terms."""
    signatures, identifiers = {}, set()
    for split in (*PANELS, "pilot", "train", "calibration", "long_train"):
        for task in records(SPLITS / f"{split}.jsonl"):
            signature = arithmetic(task)
            assert task["split"] == split and task["id"] not in identifiers
            assert signature not in signatures, (signatures.get(signature), task["id"])
            signatures[signature] = task["id"]
            identifiers.add(task["id"])
    print(f"Checked {len(identifiers)} IDs, prefix sums and signed multisets")


def test_terminal_answer_and_equations_are_separate():
    """Make sure the second implementation can catch a false equality."""
    task = dict(answer="30", reference="42 - 12 = 30")
    stop = "<|im_end|>"
    tag = "<answer>30</answer>"
    assert verdict(task, "$42 - 12 = 31$" + tag + stop) == (True, True, False)
    assert verdict(task, "$42 - 12 = 30$" + tag + stop) == (True, True, True)
    assert verdict(task, "$42 - 12 = 30$" + tag + tag + stop) == (False, False, True)
    assert verdict(task, "$42 - 12 = 30$" + tag) == (False, False, False)
