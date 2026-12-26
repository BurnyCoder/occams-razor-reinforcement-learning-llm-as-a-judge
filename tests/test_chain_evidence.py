"""Independently replay reward gates and confirm the registered per-question comparisons."""

from copy import deepcopy

import pytest

from occam_rl.chain.validation import check_group, check_response
from occam_rl.chain.data import make_task, score, settings
from occam_rl.rewards import formal_length


def test_replay_checks_intermediate_work_reward_and_identity():
    cfg = settings()
    task = make_task("train", 1, "22 - 39 + 14 - 11", "-14")
    work = "$22 - 39 = -17$\n$-17 + 14 = -3$\n$-3 - 11 = -14$\n"
    answer = "<answer>-14</answer><|im_end|>"
    judge = dict(adequate=True, assumptions=4, concepts=4, steps=4, clarity=4,
                 missing=[], rationale="All three equations are correct.")
    rows = []
    for i, trace in enumerate([work + answer, answer, "no", "no"]):
        grade = score(task, trace, "eos")
        rows.append(dict(step=0, arm="occam", seed=17, task_id=task.id, question=task.question,
                         target=task.answer, sample=i, trace=trace, stop="eos", tokens=30,
                         formal_length=formal_length(trace), reward=[1.2, 1., 0., 0.][i],
                         judged=i == 0, judgment=judge if i == 0 else None, shuffled_from=None, **grade))
    group = dict(step=0, task_id=task.id, accuracy=.5, reward=.55, reward_spread=1.2,
                 bonus_spread=.2, unique=3, correct_spread=True)
    check_group(task, "occam", rows, group, cfg, {})
    for mutation in [dict(reward=1.1), dict(sample=3), dict(question="unrelated"),
                     dict(judgment=None), dict(judged=False), dict(formal_length=0)]:
        corrupt = deepcopy(rows)
        corrupt[0].update(mutation)
        with pytest.raises(ValueError):
            check_group(task, "occam", corrupt, group, cfg, {})
    with pytest.raises(ValueError):
        check_group(task, "occam", rows, group | {"reward_spread": 0.}, cfg, {})


def test_published_completions_preserve_first_eos_and_context():
    row = dict(prompt_ids=[1, 2], completion_ids=[21, 22, 99], tokens=3,
               repeated=False, stop="eos")
    check_response(row, [99], 2, 6)
    check_response(row | {"stop": "context", "completion_ids": [21, 22, 23]}, [99], 2, 5)
    for mutation in [dict(stop="context"), dict(tokens=6), dict(repeated=True),
                     dict(completion_ids=[99, 22, 99]), dict(completion_ids=[21, 22, 23])]:
        with pytest.raises(ValueError):
            check_response(row | mutation, [99], 2, 6)

def test_a_gate_difference_does_not_imply_a_nontrivial_shuffle():
    from occam_rl.chain.validation import bonus_sources
    judge = dict(adequate=True, assumptions=4, concepts=4, steps=4, clarity=4,
                 missing=[], rationale="Sufficient.")
    rows = [dict(arm="shuffled", sample=i, correct=1, judged=i < 2,
                 judgment=judge if i < 2 else None, shuffled_from=1-i if i < 2 else None,
                 reward=1.2 if i < 2 else 1.) for i in range(4)]
    assert bonus_sources(rows, 4) == dict(eligibility=1, among_eligible=0,
                                         nontrivial_shuffle=0, changed_scores=0)
    rows[0].update(judgment=judge | {"steps":2})
    rows[1].update(reward=1.175)
    assert bonus_sources(rows, 4) == dict(eligibility=1, among_eligible=1,
                                         nontrivial_shuffle=1, changed_scores=2)


def test_live_stream_respects_individual_stop_events():
    from occam_rl.chain.live import current_outputs
    prompt = {"event": "llm_prompt", "role": "policy", "eos_token_ids": [99]}
    rows = [prompt, dict(event="batch_tokens", ids=[99, 2], text=["end", "a"]),
            dict(event="batch_tokens", ids=[0, 3], text=["pad", "b"])]
    assert current_outputs(rows) == ["end", "ab"]
    rows.append(dict(event="llm_output", role="policy", index=1, trace="exact"))
    assert current_outputs(rows) == ["end", "exact"]
    rows.extend([dict(event="llm_prompt", role="judge"),
                 dict(event="llm_stream", role="judge", text="evidence")])
    assert current_outputs(rows) == ["evidence"]
    assert current_outputs([]) == []


def test_live_evaluation_shows_current_split_without_reissued_duplicates():
    from occam_rl.chain.live import running

    def row(split, q, correct, **extra):
        return dict(event="evaluation", split=split, task_id=q, correct=correct, proof=correct,
                    stop="eos", **extra)
    state = running([row("calibration", "a", 0), row("test", "b", 1), row("test", "c", 1),
                     row("test", "b", 0)])
    assert state["split"] == "test" and state["correct"] == 1 and state["n"] == 2
    assert state["curve"] == [{"step":1, "accuracy":0}, {"step":2, "accuracy":.5}]
    assert state["equations"] is None
    long = running([row("long_test", "d", 0, equations=1)])
    assert long["equations"] == 1 and long["correct"] == 0


def test_live_training_preserves_uniform_groups_and_task_identity():
    from occam_rl.chain.live import running

    rows = [dict(event="rollout", task_id="a", correct=1, proof=1, stop="eos", sample=k) for k in range(4)]
    rows.extend([dict(event="group", step=0, accuracy=1, reward=1.2, reward_spread=0),
                 dict(event="training_metrics", step=1, loss=1e-9, grad_norm=.05),
                 dict(event="training_metrics", step=1, train_runtime=42)])
    state = running(rows)
    assert state["n"] == 4 and state["correct"] == 4 and state["variable"] == 0
    assert state["curve"] == [dict(step=0, accuracy=1, reward=1.2)]
    assert state["updates"] == [dict(step=1, loss=1e-9, grad_norm=.05)]
    assert running([])["n"] == 0


def test_paired_examples_distinguish_arithmetic_and_submission():
    from occam_rl.chain.analysis import disagreements

    def answer(i, correct, submitted, last_integer):
        return dict(task_id=str(i), trace=str((i, correct, submitted, last_integer)),
                    correct=correct, submitted=submitted, last_integer=last_integer)

    good = [answer(i, 1, 1, 1) for i in range(5)]
    occam = good[:2] + [answer(2, 0, 0, 0), answer(3, 0, 1, 0), good[4]]
    other = [answer(0, 0, 1, 0), answer(1, 0, 0, 1)] + good[2:]
    result = disagreements(occam, other)
    assert result == dict(same_text=1, wins_wrong=1, wins_missing=1, wins_loose=1,
                          losses_wrong=1, losses_missing=1, losses_loose=0)
    with pytest.raises(ValueError):
        disagreements(occam, other[::-1])


def test_centered_bonus_can_cancel_rescale_or_separate_correct_answers():
    from occam_rl.chain.analysis import reward_diagnostics

    def group(accuracy, varies, ranks=False):
        return dict(accuracy=accuracy, bonus_spread=.2 if varies else 0., correct_spread=ranks)

    groups = [group(1., False), group(0., False), group(.75, True),
              group(.25, False), group(1., True, True), group(.5, True, True)]
    calls = [dict(event="judgment", simplicity=s, judgment=dict(adequate=ok))
             for s, ok in [(1., True), (.75, True), (1., False)]]
    audit = reward_diagnostics(groups, calls + [dict(event="judge_invalid")])
    assert audit == dict(all_correct=2, all_failed=1, rescaled=1, separated=2,
                         canceled=3, adequate_calls=2, maximal_calls=1)


def test_explanation_uses_first_within_group_contrast_between_correct_answers():
    from occam_rl.chain.analysis import first_bonus_pair
    a = dict(correct=1, reward=1., step=0)
    b = dict(correct=1, reward=1.2, step=1)
    c = dict(correct=1, reward=1., step=1)
    failed = dict(correct=0, reward=0., step=0)
    assert not first_bonus_pair([a, failed, b, b], 2)
    assert first_bonus_pair([a, failed, b, c], 2) == [b, c]
