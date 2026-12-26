"""Separate eight-term hypotheses, provenance and outcomes from earlier panels."""

import pytest

from occam_rl.chain.data import make_task, messages, score, settings, tasks_for
from occam_rl.chain.design import assignment, stream_for, training_split
from occam_rl.chain.longer import LONG, ORDER, SPECS, equation_effects
from occam_rl.chain.report import NAMES, matched_training, secondary_arms
from occam_rl.chain.study import directory


def test_equations_are_scored_independently_of_the_tag_but_require_normal_stop():
    problem = "15 - 38 + 11 - 26 + 74 + 18 - 24 - 17"
    task = make_task("long_test", 0, problem, "13")
    answer = "<answer>13</answer>"
    steps = task.reference
    for text, stop, equations, correct in (
        (steps + answer, "eos", 1, 1),
        (steps, "eos", 1, 0),
        (steps + "<answer>-13</answer>", "eos", 1, 0),
        (steps + answer, "context", 0, 0),
        (steps + "\n13 = 13\n" + answer, "eos", 0, 1),
        (steps.replace("-23", "-20") + answer, "eos", 0, 1),
        ("\n".join(reversed(steps.splitlines())) + answer, "eos", 0, 1),
        (answer, "eos", 0, 1),
    ):
        result = score(task, text, stop)
        assert (result["equations"], result["correct"], result["proof"]) == (
            equations, correct, equations * correct)
    original = make_task("test", 0, "20 + 30 - 17 - 20", "13")
    assert "equations" not in score(original, original.reference + answer, "eos")


def test_longer_runs_have_distinct_paths_and_a_common_ordinary_prompt():
    assert len(ORDER) == len(set(ORDER)) == 9
    assert not set(LONG).intersection(NAMES)
    assert len(secondary_arms()) == 6
    assert {stream_for(s) for s in ("test", "transfer", "calibration")} == {"evaluation"}
    assert stream_for("long_test") == "long" and stream_for("sampled") == "sampling"
    with pytest.raises(ValueError):
        stream_for("long_train")
    question = make_task("long_train", 1, "15 - 38 + 11 - 26 + 74 + 18 - 24 - 17", "13")
    for label, method in LONG.items():
        assert assignment(label) == (method, 17)
        assert training_split(label) == "long_train" and training_split(method) == "train"
        assert directory(label) != directory(method)
        assert messages(question, label) == messages(question, "prompt_ordinary")
    with pytest.raises(ValueError):
        assignment("long_token")


def test_longer_cohort_rejects_mismatched_training_order_and_initialization():
    def run(task, init="a"):
        return dict(status=dict(initialization=init), groups=[dict(task_id=task)])
    base = dict(occam=run("short"), long_occam=run("long"))
    matched_training(base | dict(long_accuracy=run("long")))
    for edited in (dict(long_accuracy=run("short")), dict(long_steps=run("long", "b")),
                   dict(long_occam=run("long", "b"))):
        with pytest.raises(ValueError):
            matched_training(base | edited)


def test_equation_comparison_uses_all_pairs_and_one_descriptive_p_value():
    def rows(values):
        return [dict(task_id=str(i), equations=x, correct=1) for i, x in enumerate(values)]
    data = dict(long_occam=rows([1, 0, 1]), prompt_ordinary=rows([0, 1, 0]), steps=rows([0, 0, 0]))
    effects = equation_effects(data)
    assert effects["prompt_ordinary"]["wins"] == 2 and effects["prompt_ordinary"]["losses"] == 1
    assert effects["prompt_ordinary"]["p"] == 1 and effects["steps"]["difference"] == pytest.approx(2/3)
    assert "p" not in effects["steps"]
    with pytest.raises(ValueError):
        equation_effects(data | dict(steps=rows([0, 1])))
    with pytest.raises(ValueError):
        equation_effects(data | dict(token=rows([0, 1, 1])))


def test_manifest_excludes_all_preceding_questions():
    cfg = settings()
    seen = {t.question for s in (*cfg["splits"], "sampled") for t in tasks_for(cfg, s)}
    for split, (_, size, terms) in SPECS.items():
        tasks = tasks_for(cfg, split)
        assert len(tasks) == size and all(len(t.question.split()) == 2*terms-1 for t in tasks)
        new = {t.question for t in tasks}
        assert len(new) == size and not new & seen
        seen.update(new)


def test_long_table_reports_all_three_endpoints_and_remaining_policies(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from occam_rl.chain.plots import longer_figure
    from occam_rl.chain.render import longer_results

    scores = dict(n=5, equations=4, correct=3, proof=2, submitted=4, last_integer=4, tokens=110,
                  exhausted=0, equation_ci=[.38, .96], ci=[.23, .88], proof_ci=[.12, .77])
    data = {"names": {k:k for k in ORDER}, "panels": {"long_test":{"long_occam":scores}},
            "comparisons":{"long_test":{}}}
    text = longer_results(data)
    assert all(f"{i}/5" in text for i in [2,3,4]) and text.count("Pending") == len(ORDER)-1
    assert longer_figure(plt, data, tmp_path).is_file()
    assert not plt.get_fignums()
