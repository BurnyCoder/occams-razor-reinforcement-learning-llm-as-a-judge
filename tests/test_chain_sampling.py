"""Verify that the exploratory one-draw panel stays separate and paired by batch."""

import math
import pytest

from occam_rl.chain.data import settings, tasks_for
from occam_rl.chain.sampling import ARMS, draw_settings, paired_draws


def rows(scores, size=2):
    return [dict(task_id=str(i), correct=x, draw_seed=67000000+i//size) for i, x in enumerate(scores)]


def test_paired_standard_errors_use_equal_size_batches():
    # Differences are +1, +1, -1, -1. The two batch means are +1 and -1.
    left = rows([1, 1, 0, 0])
    right = rows([0, 0, 1, 1])
    effect = paired_draws(left, right, 2)
    assert effect["batches"] == 2 and effect["wins"] == effect["losses"] == 2
    assert effect["difference"] == pytest.approx(0)
    assert effect["se"] == pytest.approx(1) and effect["ci"] == pytest.approx([-1.96, 1.96])
    assert effect["se"] != pytest.approx(math.sqrt(1/3))
    assert paired_draws(left, left, 2)["degenerate"]
    assert "p" not in effect


def test_incomplete_pairs_changed_seeds_and_duplicate_inputs_cannot_be_pooled():
    left = rows([1, 0, 0, 0])
    for bad in [left[::-1], left[:-1], left[:3]+[left[0]],
                left[:-1]+[left[-1] | dict(draw_seed=1)], rows([1, 0, 0, 2])]:
        with pytest.raises(ValueError):
            paired_draws(left, bad, 2)
    with pytest.raises(ValueError):
        paired_draws(left[:-1], left[:-1], 2)
    with pytest.raises(ValueError):
        paired_draws(left*2, left*2, 2)


def test_draws_match_training_parameters_and_never_change_original_configuration():
    cfg = settings()
    assert ARMS == ("occam", "prompt_ordinary", "accuracy", "steps")
    assert "sampled" not in cfg["splits"]
    assert draw_settings(cfg, 0) == dict(draw_seed=67000000, temperature=1., top_p=.95, top_k=20)
    assert draw_settings(cfg, 8)["draw_seed"] == 67000001
    with pytest.raises(ValueError):
        draw_settings(cfg, 1)


def test_fresh_panel_is_frozen_and_disjoint():
    cfg = settings()
    other = {r.question for split in cfg["splits"] for r in tasks_for(cfg, split)}
    questions = [r.question for r in tasks_for(cfg, "sampled")]
    assert len(questions) == len(set(questions)) == 2048
    assert not other.intersection(questions)


def test_offline_panel_rejects_mislabeled_sampler_even_with_matching_hashes(tmp_path, monkeypatch):
    """A correct arithmetic verdict and file checksum alone do not identify a sampling policy."""
    from occam_rl.chain import report
    from occam_rl.chain.data import MANIFEST, make_task, messages, score
    from occam_rl.io import ROOT, digest, file_hash, read_json, write_json
    from occam_rl.rewards import formal_length

    cfg, arm = settings(), "prompt_ordinary"
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    tasks = [make_task("sampled", i, f"20 + 30 - 17 + {20+i}", str(53+i)) for i in range(8)]
    monkeypatch.setattr(report, "tasks_for", lambda cfg, split: tasks)
    path = tmp_path / arm
    path.mkdir()
    prompts = [messages(t, arm) for t in tasks]
    draw = draw_settings(cfg, 0)
    prompt = dict(event="llm_prompt", messages=prompts, sample=True, thinking=False,
                  width=2, prompt_ids=[[1, 2]]*8, eos_token_ids=[8, 9], **draw)
    out = []
    for t in tasks:
        trace = f"<answer>{t.answer}</answer>"
        out.append(dict(task_id=t.id, question=t.question, target=t.answer, split=t.split, arm=arm,
                        tokens=2, repeated=False, stop="eos", trace=trace, formal_length=formal_length(trace),
                        prompt_ids=[1, 2], completion_ids=[3, 8], **draw, **score(t, trace, "eos")))
    manifest = dict(arm=arm, seed=17, split="sampled", config_hash=digest(cfg), model=cfg["policy"],
                    data=file_hash(MANIFEST / "sampled.jsonl"), prompt_hash=digest(prompts),
                    first_draw=draw, rows_hash=digest(out), n=8,
                    revision=read_json(ROOT / "manifests/revisions.json")["revisions"][cfg["policy"]])
    write_json(path / "sampled.json", manifest)
    report.write_rows(path / "sampling.jsonl", [prompt])
    report.write_rows(path / "sampled.jsonl", out)
    assert report.panel(cfg, arm, "sampled") == out
    for edit in [dict(draw_seed=17), dict(sample=False), dict(top_k=1), dict(temperature=.8)]:
        report.write_rows(path / "sampling.jsonl", [prompt | edit])
        with pytest.raises(ValueError):
            report.panel(cfg, arm, "sampled")
