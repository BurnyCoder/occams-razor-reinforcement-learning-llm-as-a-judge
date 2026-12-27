"""Verify that the first table compares like with like and never fills in missing data."""

from occam_rl.chain.overview import overview, highlights, follow_up
from occam_rl.chain.report import continued_after_total


def test_displayed_total_requires_exact_equations_and_never_replaces_strict_success():
    from occam_rl.chain.report import displayed_total_check
    from occam_rl.chain.sampling import FIRST_SEED
    text = "$21 - 38 = -17$\n$-17 + 12 = -5$\n\n$-5$<|im_end|>"
    rows = [dict(task_id=str(i), draw_seed=FIRST_SEED+i, stop="eos", correct=0,
                 question="21 - 38 + 12", trace=t) for i, t in enumerate((
                     text, text.replace("-17$", "-16$"), text.replace("$-5$", "$5$"),
                     "prefix\n"+text, text, "<answer>-5</answer>"))]
    rows[4]["stop"] = "context"
    rows[5]["correct"] = 1
    result = displayed_total_check({"occam": rows, "steps": [dict(r, trace="") for r in rows]}, 1)
    assert result["added_ids"] == {"occam": ["0"], "steps": []}
    assert result["counts"] == {"occam": 2, "steps": 1}
    assert result["paired"]["steps"]["wins"] == 1
    assert rows[0]["correct"] == 0


def test_post_hoc_equations_keep_missing_tags_without_changing_strict_grades():
    """Isolate a reporting error from arithmetic and preserve the original panel."""
    from occam_rl.chain.report import sampled_equations
    from occam_rl.chain.sampling import FIRST_SEED
    base = [dict(task_id=str(i), draw_seed=FIRST_SEED+i, correct=0, stop="eos",
                 question="21 - 38 + 12", trace="21 - 38 = -17\n-17 + 12 = -5") for i in range(2)]
    other = [dict(base[0], stop="context"), dict(base[1], trace=base[1]["trace"] + " = 5")]
    check = sampled_equations({"occam": base, "prompt_ordinary": other}, 1)
    assert check["counts"] == {"occam": 2, "prompt_ordinary": 0}
    assert check["paired"]["prompt_ordinary"]["wins"] == 2
    assert all(r["correct"] == 0 for r in base)


def test_additional_operation_requires_correct_work_then_wrong_submission():
    prefix = "$40 + 57 = 97$\n$97 - 72 = 25$\n$25 - 59 = -34$\n"
    extra = "$-34 + 40 = 6$\n"
    row = dict(question="40 + 57 - 72 - 59", target="-34", correct=0, submitted=1,
               trace=prefix + extra + "<answer>6</answer>")
    assert continued_after_total(row)
    assert not continued_after_total(dict(row, submitted=0))
    assert not continued_after_total(dict(row, correct=1))
    for bad in (prefix, prefix + "$40 + 57 = 97$\n", prefix.replace("25", "26") + extra,
                prefix + "$-340 + 40 = 6$\n", prefix + "$-34 + 40 = $\n"):
        assert not continued_after_total(dict(row, trace=bad + "<answer>6</answer>"))


def example():
    return {
        "names":{"occam":"Occam", "accuracy":"Correctness", "prompt_ordinary":"Unchanged",
                 "long_occam":"Occam (8 terms)", "steps":"Step bonus", "token":"Token length"},
        "primary":["pilot", "occam", "prompt_ordinary", "accuracy", "token"],
        "training":{"occam":{"status":{"seconds":120}}},
        "panels":{"test":{"occam":dict(n=5, correct=4), "prompt_ordinary":dict(n=5, correct=5)},
                  "transfer":{"occam":dict(n=4, correct=3)},
                  "sampled":{"occam":dict(n=6, correct=2)},
                  "long_test":{"long_occam":dict(n=3, correct=1, equations=2)}},
        "comparisons":{"test":{}, "long_test":{}, "sampled":{}}, "sensitivity":{},
        "draw_arms":["occam", "prompt_ordinary", "steps", "accuracy"],
        "long_arms":["long_occam","occam","accuracy","steps","prompt_ordinary"]}


def test_summary_identifies_missing_measurements_and_does_not_mix_endpoints():
    data = example()
    table = overview(data)
    assert "| Occam | 2.0 | 4/5 | 3/4 | 2/6 | Pending | Pending |" in table
    assert "| Unchanged | — | 5/5 | Pending | Pending | Pending | Pending |" in table
    assert "| Token length | Pending | Pending | Pending | — | — | — |" in table
    assert "| Occam (8 terms) | Pending | — | — | — | 1/3 | 2/3 |" in table
    assert "pilot" not in table.lower()


def test_summary_never_calls_an_advantage_over_a_trained_control_a_base_gain():
    data = example()
    test = data["comparisons"]["test"]
    test["accuracy"] = dict(difference=.2, adjusted=.032, wins=1, losses=0)
    test["prompt_ordinary"] = dict(difference=-.2, p=1, wins=0, losses=1)
    assert "unchanged model solved every" in highlights(data)
    assert "Correctness-only" in highlights(data)
    data["sensitivity"] = {"17":{"accuracy":{"test":.2}}, "29":{"accuracy":{"test":-.1}}}
    assert "1 of 2" in highlights(data)


def test_exploratory_interpretation_cannot_be_chosen_by_the_better_endpoint():
    data = example()
    assert not follow_up(data)
    data["comparisons"]["sampled"] = {"prompt_ordinary":{"difference":.03}}
    eight = data["comparisons"]["long_test"]
    eight["prompt_ordinary"] = dict(difference=-.04, ci=[-.08, -.01], p=.04)
    assert "+3.00" in follow_up(data) and "did not appear" in follow_up(data)
    eight["prompt_ordinary"] = dict(difference=.04, ci=[0, .08], p=.04)
    assert "uncertain" in follow_up(data)
    eight["prompt_ordinary"] = dict(difference=.04, ci=[.01, .08], p=.06)
    assert "uncertain" in follow_up(data)
    eight["prompt_ordinary"] = dict(difference=.04, ci=[.01, .08], p=.04)
    assert "exploratory" in follow_up(data)


def test_sampled_highlight_keeps_missing_answers_and_the_loose_check_next_to_strict_gain():
    data = example()
    data["panels"]["sampled"]["occam"].update(last_integer=2)
    data["panels"]["sampled"]["prompt_ordinary"] = dict(n=6, correct=1, last_integer=3)
    data["comparisons"]["sampled"]["prompt_ordinary"] = dict(
        difference=1/6, wins=2, losses=1, ci=[-.02, .35],
        discordant=dict(wins_missing=2, wins_loose=2))
    summary = follow_up(data)
    assert "+16.67" in summary and "-2.00 to +35.00" in summary
    assert "2 of 2" in summary and "valid submission" in summary
    assert "2/6 for Occam" in summary and "3/6 for unchanged" in summary
    assert "direction reverses" in summary
    data["panels"]["sampled"]["occam"]["last_integer"] = 3
    assert "direction reverses" not in follow_up(data)


def test_sampled_trained_controls_report_both_directions_and_omit_pending_pairs():
    """Keep wins from missing tags distinct from wins over a submitted wrong number."""
    data = example()
    effects = data["comparisons"]["sampled"]
    effects["prompt_ordinary"] = dict(difference=.1)
    effects["accuracy"] = dict(difference=.05, wins=3, losses=2,
                               discordant=dict(wins_wrong=2, losses_wrong=1))
    summary = follow_up(data)
    assert "correctness-only training" in summary and "2 of 3" in summary and "1 of 2" in summary
    assert "deterministic step" not in summary
    effects["steps"] = dict(difference=-.1, wins=0, losses=2,
                            discordant=dict(wins_wrong=0, losses_wrong=2))
    summary = follow_up(data)
    assert "deterministic step" in summary and "2 of 2" in summary and "0 of 0" not in summary
