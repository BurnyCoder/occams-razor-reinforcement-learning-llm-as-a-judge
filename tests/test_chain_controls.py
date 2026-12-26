"""Preserve original tests while varying seed and the source of the step bonus."""

import pytest

from occam_rl.chain.design import EXTRA, assignment, chain_reward, label_for, needs_judge
from occam_rl.chain.study import check_receipt, directory
from occam_rl.chain.report import PRIMARY, secondary_arms, matched_training, seed_table_data


def test_separate_run_names_and_release_gate():
    assert assignment("pilot") == ("occam", 17)
    assert assignment("prompt_ordinary") == ("prompt_ordinary", 17)
    assert directory("pilot").name == "chain-pilot-seed17"
    assert directory("occam_29").name == "chain-occam-seed29"
    assert directory("prompt_concise").name == "chain-prompt-concise-seed17"
    assert len(EXTRA) == 7
    assert len({directory(k) for k in (*PRIMARY, *EXTRA)}) == len(PRIMARY)+len(EXTRA)
    for label in EXTRA:
        assert label_for(*assignment(label)) == label
    with pytest.raises(ValueError):
        assignment("token_43")
    record = dict(study="chain", arm="occam_29", seed=29, pilot=False, complete=True,
                  config_hash="cfg", hf_commit="f"*40, adapter_hash="1"*64)
    check_receipt(record, "occam_29", "cfg")
    with pytest.raises(RuntimeError):
        check_receipt(record | {"seed":17}, "occam_29", "cfg")


def test_exact_step_bonus_has_no_judge_dependency():
    assert not needs_judge("steps") and not needs_judge("accuracy") and needs_judge("occam")
    for correct, proof, expected in [(0, 0, 0.), (1, 0, 1.), (1, 1, 1.2)]:
        grade = dict(correct=correct, proof=proof)
        assert chain_reward(grade, None, "steps", 42, 16, {}, .2) == expected
        assert chain_reward(grade, None, "accuracy", 42, 16, {}, .2) == correct
        assert chain_reward(grade, None, "occam", 42, 16, {}, .2) == correct
    with pytest.raises(ValueError):
        chain_reward(dict(correct=0, proof=1), None, "steps", 1, 1, {}, .2)


def test_matching_is_within_seed_and_holm_family_is_unchanged():
    assert set(secondary_arms()) == {"prompt_concise", "prompt_occam", "accuracy",
                                     "token", "formal", "shuffled"}
    def run(init, task):
        return dict(status={"initialization":init}, groups=[{"task_id":task}])
    rows = dict(occam=run("a", "1"), accuracy=run("a", "1"),
                occam_29=run("b", "2"), steps_29=run("b", "2"))
    matched_training(rows)
    with pytest.raises(ValueError):
        matched_training(rows | dict(steps_29=run("a", "2")))
    with pytest.raises(ValueError):
        matched_training(rows | dict(steps_29=run("b", "3")))


def test_seed_rows_do_not_pool_repeated_questions():
    def row(k):
        return dict(correct=k, proof=k, n=5)
    scores = dict(occam=row(4), accuracy=row(3), prompt_ordinary=row(2), steps=row(4),
                  occam_29=row(3), steps_29=row(5))
    data = seed_table_data({"test":scores, "transfer":scores})
    assert data["17"]["steps"]["test"] == 0
    assert data["17"]["accuracy"]["test"] == pytest.approx(.2)
    assert data["29"]["steps"]["test"] == pytest.approx(-.4)
    assert data["29"]["prompt_ordinary"]["test"] == pytest.approx(.2)
    assert "accuracy" not in data["29"] and "43" not in data


def test_seed_disagreements_match_order_and_control_without_extra_p_values():
    from occam_rl.chain.report import extra_pairs

    def answers(outcomes):
        return [dict(task_id=str(i), trace=str(value), correct=int(value == 1),
                     submitted=value is not None, last_integer=int(value != 0))
                for i, value in enumerate(outcomes)]
    data = dict(occam=answers([1, 0, 1]), prompt_ordinary=answers([1, 1, 1]),
                steps=answers([0, 1, 0]), accuracy=answers([0, 1, 0]),
                occam_29=answers([None, 1, 1]), accuracy_29=answers([1, 0, 1]))
    pairs = extra_pairs(data)
    assert set(pairs["occam"]) == {"steps"}
    assert set(pairs["occam_29"]) == {"prompt_ordinary", "accuracy_29"}
    assert "occam_43" not in pairs
    pair = pairs["occam_29"]["accuracy_29"]
    assert set(pair) == {"wins", "losses", "difference", "discordant"}
    assert pair["wins"] == pair["losses"] == 1 and pair["difference"] == 0
    assert pair["discordant"]["wins_wrong"] == 1
    assert pair["discordant"]["losses_missing"] == pair["discordant"]["losses_loose"] == 1
    assert pairs["occam"]["steps"]["difference"] == pytest.approx(1/3)
    with pytest.raises(ValueError, match="Mismatched item order"):
        extra_pairs(data | {"accuracy_29": data["accuracy_29"][::-1]})


def test_training_pair_does_not_attribute_divergence_to_later_reward_changes():
    from occam_rl.chain.analysis import trajectory

    left = [dict(step=i//2, sample=i%2, task_id=str(i//2), trace=str(i), reward=r)
            for i, r in enumerate([1.2, 1.2, 0., 1.2, 1., 1.2])]
    right = [row | dict(reward=min(1., row["reward"])) for row in left]
    same = trajectory(left, right, 2)
    assert same["same"] == 6 and same["first_output"] is None
    assert same["first_advantage"] == 2
    right[2] = right[2] | dict(trace="different")
    result = trajectory(left, right, 2)
    assert result["first_output"] == 2 and result["same"] == 5
    assert result["first_advantage"] is None
    for bad in (right[:-1], list(reversed(right)), [right[0] | dict(task_id="other"), *right[1:]]):
        with pytest.raises(ValueError):
            trajectory(left, bad, 2)


def test_replaying_step_credit_distinguishes_invalid_output_from_valid_rating():
    from occam_rl.chain.analysis import step_counterfactual

    failed = dict(correct=0, proof=0, judged=False, judgment=None, reward=0.)
    invalid = dict(correct=1, proof=1, judged=True, judgment=None, reward=1.)
    highest = dict(correct=1, proof=1, judged=True, judgment={"adequate":True}, reward=1.2)
    lower = highest | dict(reward=1.1)
    denied = invalid | dict(judgment={"adequate":False})
    # In the last group the same amount is withheld for two different reasons.
    pairs = [invalid, invalid, failed, highest, failed, invalid, highest, lower,
             highest, denied, invalid, lower, invalid, denied]
    result = step_counterfactual(pairs, 2, .2)
    assert result == dict(groups=7, changed=4, invalid_only=1, valid_only=2, mixed=1,
                          invalid=5, denied=2, discounted=2)
    with pytest.raises(ValueError):
        step_counterfactual(pairs[:-1], 2, .2)
    with pytest.raises(ValueError):
        step_counterfactual([highest, invalid | dict(reward=1.2)], 2, .2)


def test_length_check_detects_omitted_dollars_without_regrading():
    from occam_rl.chain.analysis import length_check
    from occam_rl.chain.data import make_task
    from occam_rl.rewards import formal_length

    task = make_task("train", 0, "33 - 91 - 24 + 59", "-23")
    marked = "\n".join(f"${eq}$" for eq in task.reference.splitlines())
    def row(trace, value):
        return dict(proof=True, trace=trace, task_id=task.id, reward=value,
                    formal_length=formal_length(trace), tokens=len(trace))
    samples = [row(marked, 1.1), row(task.reference, 1.2), row(marked+" ", 1.1),row(marked, 1.)]
    result = length_check(samples, {task.id:task}, 4)
    assert result == dict(verified=4, shorter=1, paid_shorter=1, varied_tokens=1, varied_symbols=1)
