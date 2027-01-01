"""Prospective regression checks for the separate, exact-arithmetic comparison."""

import pytest

from occam_rl.chain.data import make_task, messages, score, settings
from occam_rl.chain.analysis import compare, optimization
from occam_rl.chain.runtime import completion
from occam_rl.chain.study import check_receipt


@pytest.fixture
def expression():
    return make_task("test", 0, "22 - 39 + 14 - 11", "-14")


def test_independent_oracle_and_prompt_separation(expression):
    with pytest.raises(ValueError):
        make_task("test", 0, "22 - 39 + 14 - 11", "-13")
    for arm in ("occam", "accuracy", "prompt_ordinary", "prompt_concise", "prompt_occam"):
        prompt = messages(expression, arm)
        assert expression.reference not in str(prompt)
        assert prompt[1]["content"] == expression.question
    assert messages(expression, "accuracy") == messages(expression, "prompt_ordinary")
    assert settings()["policy_thinking"] is False


def test_steps_and_final_answer_are_separate(expression):
    work = "$22 - 39 = -17$\n$-17 + 14 = -3$\n$-3 - 11 = -14$\n"
    answer = "<answer>-14</answer><|im_end|>"
    assert score(expression, work + answer, "eos")["proof"]
    for trace in [answer, work.replace("-17", "-16") + answer, work + "2+2=5\n" + answer]:
        graded = score(expression, trace, "eos")
        assert graded["correct"] and not graded["proof"]
    for trace in [answer + answer, answer + "x", "<answer>-1,4</answer>", "<answer>-14.1</answer>"]:
        assert not score(expression, trace, "eos")["correct"]
    assert not score(expression, work + answer, "context")["correct"]
    assert not score(expression, work.replace("-17 +", "17 +") + answer, "eos")["proof"]
    assert score(expression, "The result is -14.", "eos")["last_integer"]


def test_repetition_is_only_diagnostic():
    repeated = list(range(16)) * 5
    ids, stop, loop = completion(repeated + [100, 101, 101], [100, 101])
    assert ids == repeated + [100] and stop == "eos" and loop
    assert completion([1, 2, 3], [100, 101]) == ([1, 2, 3], "context", False)


@pytest.mark.parametrize("extra", ["1 + {}","{} + 1","2 * {}","{} / 3","- ({})"])
def test_new_step_rule_consumes_the_entire_equation(expression, extra):
    """A correct arithmetic substring can be part of a false equation."""
    from occam_rl.chain.data import EQUATION_RULE
    valid = "$22 - 39 = -17$\n$-17 + 14 = -3$\n$-3 - 11 = -14$\n<answer>-14</answer>"
    bad = valid.replace("22 - 39 = -17", extra.format("22 - 39 = -17"))
    assert score(expression, valid, "eos", rule=EQUATION_RULE)["proof"]
    from occam_rl.chain.data import complete_equations
    raw = valid.split("<answer>")[0].strip() + "<|im_end|>"
    assert complete_equations(expression.question, raw, "eos", rule=EQUATION_RULE)
    assert score(expression, valid.replace("$", ""), "eos", rule=EQUATION_RULE)["proof"]
    assert score(expression, bad, "eos")["proof"]  # Frozen historical behavior.
    fixed = score(expression, bad, "eos", rule=EQUATION_RULE)
    assert fixed["correct"] and not fixed["proof"]
    with pytest.raises(ValueError, match="equation rule"):
        score(expression, valid, "eos", rule="unknown")


def test_signal_requires_coincident_gradient_and_parameters():
    groups = [{"step": 0, "reward_spread": .5}, {"step": 1, "reward_spread": 0}]
    logs = [{"step": 1, "grad_norm": 0}, {"step": 2, "grad_norm": 1}]
    assert not optimization(groups, logs, 8)
    logs[0]["grad_norm"] = .1
    assert optimization(groups, logs, 8)
    assert not optimization(groups, logs, 0)
    logs[0]["grad_norm"] = float("nan")
    assert not optimization(groups, logs, 8)


def test_exact_paired_inference():
    wins = [{"task_id": str(i), "correct": 1} for i in range(6)]
    losses = [r | {"correct": 0} for r in reversed(wins)]
    effect = compare(wins, losses)
    assert effect["wins"] == 6 and effect["losses"] == 0
    assert effect["p"] == pytest.approx(2/64) and effect["degenerate"]
    assert compare(wins, wins)["p"] == 1
    for bad in ([], losses[:-1], losses + losses, losses[1:] + losses[1:2]):
        with pytest.raises(ValueError):
            compare(wins, bad)


def test_first_occam_publication_is_specific_to_study():
    record = dict(arm="occam", seed=17, pilot=False, complete=True, hf_commit="a"*40,
                  adapter_hash="b"*64, study="chain", config_hash="cfg")
    check_receipt(record, "occam", "cfg")
    for change in (dict(study="multitask"), dict(seed=29), dict(pilot=True),
                   dict(complete=False), dict(config_hash="other"), dict(hf_commit="")):
        with pytest.raises(RuntimeError):
            check_receipt(record | change, "occam", "cfg")
