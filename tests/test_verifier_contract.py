"""CPU counterexamples for prospective scoring, independent of stored predictions."""

import pytest

from occam_rl.schema import Task
from occam_rl.scoring import UG
from occam_rl.verify import verify


@pytest.mark.parametrize("number", [141, 296, 447])
def test_programming_overlap_blocks_prospective_scoring(number):
    """The original test inputs stay intact while related training tasks are reviewed."""
    from occam_rl.scoring import MBPP
    task = Task(id=f"Mbpp/{number}", domain="code", source=MBPP, family="fixture",
                split="test", question="", reference="")
    with pytest.raises(RuntimeError, match="Unresolved scientific reference"):
        verify(task, "<code>pass</code>")


@pytest.mark.parametrize("submitted", ["1,2", "1,,2", "12,", "1.2e0,1"])
def test_commas_cannot_join_separate_digits(submitted):
    """Malformed decimal, list and exponent syntax must not earn credit for 12."""
    task = Task(id="fixture", domain="math", family="math", split="dev",
                question="Six plus six?", answer="12", reference="6+6=12")
    assert not verify(task, f"<answer>{submitted}</answer>").correct
    assert verify(task, "<answer>1,200/100</answer>").correct


@pytest.mark.parametrize("submitted, accepted", [
    ("0.335 m/s", True), ("32.5 cm/s", True),
    ("0.335000000000000001 m/s", False), ("0.324999999999999999 m/s", False),
])
def test_half_increment_is_inclusive(submitted, accepted):
    """M1621 in configs/physics-review.psv has a 0.01 m/s reporting increment."""
    task = Task(id="ugphysics/ClassicalMechanics/1621", domain="physics", source=UG,
                family="fixture", split="test", question="", answer="33/100", reference="")
    assert verify(task, f"<answer>{submitted}</answer>").correct is accepted


def test_nonzero_field_does_not_underflow_to_exact_zero():
    """E27 has a zero reference and zero absolute tolerance in V/m."""
    task = Task(id="ugphysics/ClassicalElectromagnetism/27", domain="physics", source=UG,
                family="fixture", split="test", question="", answer="0", reference="")
    assert verify(task, "<answer>0 V/m</answer>").correct
    assert not verify(task, "<answer>1e-400 V/m</answer>").correct
