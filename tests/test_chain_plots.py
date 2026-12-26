"""Use paired toy outcomes to check example selection and readable figures."""

import pytest

from occam_rl.chain.plots import example_pairs, paired_figure, examples_figure


def pairs(values):
    def row(i, good):
        return dict(task_id=str(i), question=f"17 - 22 + 35 - {i}", target=str(30-i),
                    correct=int(good), proof=int(good), trace="$17 - 22 = -5$\n<answer>4</answer><|im_end|>")
    return {"occam": [row(i, a) for i, (a, b) in enumerate(values)],
            "prompt_ordinary": [row(i, b) for i, (a, b) in enumerate(values)]}


def test_examples_show_first_of_each_direction_and_never_invent_missing_outcomes():
    rows = pairs([(1, 1), (0, 1), (1, 0), (1, 0)])
    assert [a["task_id"] for a, _ in example_pairs(rows)] == ["1", "2"]
    assert len(example_pairs(pairs([(0, 1), (0, 1)]))) == 1
    assert example_pairs(pairs([(1, 1), (0, 0)]))[0][0]["task_id"] == "0"
    assert not example_pairs({"occam": []})
    rows["prompt_ordinary"][1]["task_id"] = "other"
    with pytest.raises(ValueError):
        example_pairs(rows)


def test_plots_allow_ties_and_single_comparison(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = pairs([(1, 1)])
    paired = {"prompt_ordinary": dict(wins=0, losses=0, difference=0, ci=[0, 0], degenerate=True)}
    data = {"names": {"prompt_ordinary":"Unchanged"}, "examples":{"test":rows},
            "comparisons":{"test":paired, "transfer":paired}}
    for chart in (paired_figure, examples_figure):
        output = chart(plt, data, tmp_path)
        assert output.read_bytes().startswith(b"\x89PNG")
    assert not plt.get_fignums()


def test_comparison_chart_pairs_the_right_seed_and_metric_and_marks_pending(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from occam_rl.chain.graphics import matched_rows, matched_figure

    def row(correct, equations=None):
        return dict(n=8, correct=correct, equations=equations)
    test = dict(occam=row(5), prompt_ordinary=row(6), accuracy=row(3), steps=row(4),
                occam_29=row(2), accuracy_29=row(7))
    data = {"panels":{"test":test, "transfer":{}, "sampled":{"occam":row(4)},
                      "long_test":{"long_occam":row(3, 5), "occam":row(6, 8),
                                   "accuracy":row(2, 1), "long_accuracy":row(7, 4)}}}
    rows = list(matched_rows(data))
    assert rows[0][1:] == (17, 8, [5, 6, 3, 4])
    assert rows[1][1:] == (29, 8, [2, 6, 7, None])
    assert rows[-2][1:] == (17, 8, [4, None, None, None])
    assert rows[-1][1:] == (17, 8, [5, None, 4, None])
    output = matched_figure(plt, data, tmp_path)
    assert output.read_bytes().startswith(b"\x89PNG") and not plt.get_fignums()
    test["accuracy_29"] = dict(n=4, correct=4)
    with pytest.raises(ValueError, match="denominator"):
        list(matched_rows(data))


def test_share_figures_preserve_order_and_missing_evaluations(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from occam_rl.chain.graphics import group_type, share_figures

    kinds = [dict(correct_spread=False,bonus_spread=0),dict(correct_spread=False,bonus_spread=.2),
             dict(correct_spread=True,bonus_spread=.2)]
    assert [group_type(g) for g in kinds] == [0,1,2]
    arms = ["occam","prompt_ordinary","accuracy"]
    score = {"n":10,"correct":8,"equations":7}
    pair = {"wins":2,"losses":1,"difference":.1,"p":1,"ci":[0,.3]}
    results = {a:score for a in arms}
    run = dict(status=dict(seed=17,steps=3,seconds=180), groups=kinds, among_eligible=0,
               step_replay=dict(changed=1,invalid_only=1,valid_only=0,mixed=0))
    data = {"training":{"occam":run}, "names":{a:a for a in [*arms,"steps","long_occam"]},
            "primary":["pilot",*arms], "draw_arms":["occam","steps"], "long_arms":["long_occam","occam"],
            "panels":{"test":results,"transfer":results,"sampled":{},"long_test":{"long_occam":score}},
            "comparisons":{"test":{"accuracy":pair | {"adjusted":1},"prompt_ordinary":pair}},
            "sensitivity":{}}
    files = share_figures(plt, data, tmp_path)
    with Image.open(files[0]) as social, Image.open(files[1]) as poster:
        assert social.size == (1600,900) and poster.size == (2400,3300)
    assert not plt.get_fignums()
