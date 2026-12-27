"""Reconcile committed Chain Sum training events without importing the training stack.

Run from the root with Python 3.12. The input is the compact Git archive. The
judge's semantic decisions and the recorded correctness flags are inputs here.
"""

import json
import math
import random
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/chain"
MANIFEST = ROOT / "manifests/chain"


def read(path):
    """Keep archived JSON immutable. Only the derived report goes to stdout."""
    return json.loads(path.read_bytes())


def score(judge):
    """Use the four equally weighted ordinal ratings in docs/rubric.md."""
    axes = [judge[k] for k in ("assumptions", "concepts", "steps", "clarity")]
    assert all(type(v) is int and 0 <= v <= 4 for v in axes)
    assert not (judge["adequate"] and judge["missing"])
    return sum(axes) / 16


def rewards(rows, method, seed, step, cfg, scales, counts):
    """Reconstruct terminal payoffs and the within-question permutation."""
    eligible = {}
    for i, row in enumerate(rows):
        assert (row["arm"], row["seed"], row["step"], row["sample"]) == (method, seed, step, i)
        assert row["proof"] <= row["correct"]
        assert row["judged"] == (row["proof"] and method not in {"accuracy", "steps"})
        judge = row["judgment"]
        if judge:
            assert row["judged"]
            rating = score(judge)
            if judge["adequate"]:
                eligible[i] = rating
        elif row["judged"]:
            counts["invalid_judged_samples"] += 1
    order = list(eligible)
    if method == "shuffled":
        random.Random(seed * 1000003 + step * 97).shuffle(order)
    sources = dict(zip(eligible, order, strict=True))
    changed = [i for i in eligible if eligible[i] != eligible[sources[i]]]
    counts["shuffle_changed_groups"] += bool(changed)
    # The judge is called once per unique trace within a group. Multiple accepted
    # copies of the same text offer no opportunity to rank different solutions.
    counts["multiple_accepted_samples"] += len(eligible) > 1
    counts["multiple_accepted_traces"] += len({rows[i]["trace"] for i in eligible}) > 1
    counts["different_eligible_ratings"] += len(set(eligible.values())) > 1
    values = []
    for i, row in enumerate(rows):
        assert row["shuffled_from"] == (sources.get(i) if method == "shuffled" else None)
        extra = row["proof"] if method == "steps" else 0
        if i in eligible:
            if method in {"formal", "token"}:
                length = row["tokens" if method == "token" else "formal_length"]
                extra = scales[method] / (scales[method] + length)
            else:
                extra = eligible[sources[i]]
        value = row["correct"] + cfg["bonus"] * extra
        assert math.isclose(value, row["reward"], abs_tol=1e-12, rel_tol=0)
        values.append(value)
    return values


def check_metrics(rows, values, metric, cfg):
    """Check an implication of the fixed-denominator loss using only logged means.

    TRL v1.15.0, _compute_loss, and the Unsloth implementation of dr_grpo:
    https://github.com/huggingface/trl/blob/v1.15.0/trl/trainer/grpo_trainer.py
    https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/rl_replacements.py
    """
    lengths = [row["tokens"] for row in rows]
    assert metric["learning_rate"] == cfg["learning_rate"]
    assert math.isfinite(metric["grad_norm"]) and metric["grad_norm"] >= 0
    assert math.isclose(metric["reward"], mean(values), abs_tol=1e-6)
    assert math.isclose(metric["reward_std"], stdev(values), abs_tol=1e-6)
    assert metric["completions/mean_length"] == mean(lengths)
    assert metric["clip_ratio/region_mean"] == 0
    # The KL metric averages per-response token means. Each response contributes
    # a nonnegative amount to loss, bounded using the shortest and longest lengths.
    kl = metric["kl"]
    assert math.isfinite(kl) and kl >= 0
    reward_term = mean((mean(values) - v) * n for v, n in zip(values, lengths, strict=True))
    residual = metric["loss"] * cfg["sequence_window"] - reward_term
    # Allow float32 centering and logged reductions, in per-token loss units.
    tolerance = 1e-6 * max(lengths)
    assert cfg["beta"] * kl * min(lengths) - tolerance <= residual <= (
        cfg["beta"] * kl * max(lengths) + tolerance
    ), (metric["step"], lengths, residual, kl)


def check_run(path):
    """Match zero-based reward groups to one-based optimizer metrics."""
    run, state = read(path / "run.json"), read(path / "status.json")
    cfg, method = run["config"], run["arm"]
    assert method in {"accuracy", "steps", "occam", "shuffled", "token", "formal"}
    assert run["scales"] == (read(MANIFEST / "normalizers.json") if method in {"token", "formal"} else {})
    assert cfg["sequence_window"] == cfg["max_completion_tokens"]
    assert state["complete"] and state["steps"] == state["target_steps"]
    events = [json.loads(line) for line in (path / "events.jsonl").read_bytes().splitlines()]
    groups = [e for e in events if e["event"] == "group"]
    samples = [e for e in events if e["event"] == "rollout"]
    updates = [e for e in events if e["event"] == "optimizer_step"]
    metrics = [e for e in events if e["event"] == "training_metrics" and "grad_norm" in e]
    size = cfg["group_size"]
    assert len(groups) == state["steps"] and len(samples) == size * len(groups)
    unique = {}
    for row in samples:
        if row["judged"]:
            key = row["step"], row["trace"]
            assert unique.setdefault(key, row["judgment"]) == row["judgment"]
    decisions = [e for e in events if e["event"] in {"judgment", "judge_invalid"}]
    for ((step, _), judge), event in zip(unique.items(), decisions, strict=True):
        assert groups[step]["task_id"] == event["task_id"]
        assert (event["event"] == "judge_invalid") == (judge is None)
        if judge:
            assert event["judgment"] == judge and score(judge) == event["simplicity"]
    counts = dict(groups=len(groups), judge_calls=len(decisions), invalid_calls=list(unique.values()).count(None),
                  invalid_judged_samples=0, multiple_accepted_samples=0, multiple_accepted_traces=0,
                  different_eligible_ratings=0, shuffle_changed_groups=0,
                  variable_reward_positive_gradient=0, constant_reward_positive_gradient=0,
                  constant_reward_positive_kl=0, gradient_norm_over_one=0)
    for step, (group, update, metric) in enumerate(zip(groups, updates, metrics, strict=True)):
        assert group["step"] == step and update["step"] == metric["step"] == step + 1
        rows = samples[step * size:(step + 1) * size]
        assert {r["task_id"] for r in rows} == {group["task_id"]}
        values = rewards(rows, method, run["seed"], step, cfg, run["scales"], counts)
        assert group["reward_spread"] == max(values) - min(values)
        assert math.isclose(group["reward"], mean(values), abs_tol=1e-12)
        check_metrics(rows, values, metric, cfg)
        variable = max(values) > min(values)
        counts["variable_reward_positive_gradient"] += variable and metric["grad_norm"] > 0
        counts["constant_reward_positive_gradient"] += not variable and metric["grad_norm"] > 0
        counts["constant_reward_positive_kl"] += not variable and metric["kl"] > 0
        counts["gradient_norm_over_one"] += metric["grad_norm"] > 1
    replay = read(path / "replay.json")
    assert replay["changed"] == state["changed_parameter_tensors"] > 0
    assert state["optimization"] == (counts["variable_reward_positive_gradient"] > 0)
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the archive check")
    paths = sorted(p.parent for p in ARCHIVE.glob("*/events.jsonl"))
    assert paths and set(paths) == {p.parent for p in ARCHIVE.glob("*/status.json")}
    runs = {path.name: check_run(path) for path in paths}
    print(json.dumps({"runs": runs}, indent=2))
