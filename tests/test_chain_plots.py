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
