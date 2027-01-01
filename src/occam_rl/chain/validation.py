"""Recheck the Chain Sum reward and generation records before aggregating scores."""

import math
import random
import statistics

from ..rewards import formal_length
from ..schema import Judgment
from .data import score
from .runtime import completion
from .design import SEED, chain_reward, needs_judge


def check_response(row, eos, width, window):
    """Distinguish a generated stop from an incomplete output or extra padding."""
    ids = row["completion_ids"]
    parsed = completion(ids, eos)
    if (not eos or not ids or not 0 < len(row["prompt_ids"]) <= width
            or row["tokens"] != len(ids) or width + len(ids) > window
            or parsed != (ids, row["stop"], row["repeated"])
            or row["stop"] == "context" and width + len(ids) != window):
        raise ValueError("Invalid stop, padding, repetition or sequence length")


def check_group(task, arm, rows, group, cfg, scales, seed=SEED, *, rule=None):
    """Reconstruct every assigned reward from the saved evidence, including shuffles."""
    step = group["step"]
    if len(rows) != cfg["group_size"] or group["task_id"] != task.id:
        raise ValueError("Incomplete or mismatched reward group")
    judges = []
    for i, row in enumerate(rows):
        grade = score(task, row["trace"], row["stop"], rule=rule)
        expected = dict(step=step, sample=i, arm=arm, seed=seed, task_id=task.id,
                        question=task.question, target=task.answer, **grade,
                        formal_length=formal_length(row["trace"]),
                        judged=bool(grade["proof"] and needs_judge(arm)))
        if any(row[k] != v for k, v in expected.items()) or row["tokens"] < 1:
            raise ValueError(f"Inconsistent training sample for {task.id}")
        if not row["judged"] and row["judgment"] is not None:
            raise ValueError("Unexpected judgment on an ineligible answer")
        judges.append(Judgment.model_validate(row["judgment"]) if row["judgment"] is not None else None)

    eligible = [i for i, j in enumerate(judges) if j and j.adequate]
    sources = {}
    if arm == "shuffled":
        order = eligible.copy()
        random.Random(seed * 1000003 + step * 97).shuffle(order)
        sources = dict(zip(eligible, order, strict=True))
    values, bonuses = [], []
    for i, row in enumerate(rows):
        shuffled = judges[sources[i]].simplicity if i in sources else None
        value = chain_reward(row, judges[i], arm, row["tokens"], row["formal_length"],
                             scales, cfg["bonus"], shuffled)
        if row["shuffled_from"] != sources.get(i) or row["reward"] != value:
            raise ValueError(f"Unreproducible reward for {task.id}")
        values.append(value)
        bonuses.append(value - row["correct"])

    expected = dict(accuracy=statistics.mean(r["correct"] for r in rows),
                    reward=statistics.mean(values), unique=len({r["trace"] for r in rows}),
                    reward_spread=max(values)-min(values), bonus_spread=max(bonuses)-min(bonuses),
                    correct_spread=len({v for v in values if v >= 1}) > 1)
    if any(not math.isclose(group[k], v, rel_tol=0., abs_tol=1e-12) for k, v in expected.items()):
        raise ValueError(f"Unreproducible group summary for {task.id}")


def check_batch(prompt, outputs, tasks, arm, cfg, *, sample):
    """Audit the prompts actually sent, including left padding and shared EOS IDs."""
    from .data import messages
    if (prompt["sample"] != sample or prompt["thinking"] != cfg["policy_thinking"]
            or prompt["messages"] != [messages(task, arm) for task in tasks]
            or prompt["width"] != max(map(len, prompt["prompt_ids"]))
            or len(outputs) != len(tasks)):
        raise ValueError("Unexpected policy prompt, sampling mode or batch width")
    for p, row in zip(prompt["prompt_ids"], outputs, strict=True):
        if row["prompt_ids"] != p:
            raise ValueError("Output prompt IDs do not match the batch input")
        check_response(row, prompt["eos_token_ids"], prompt["width"], cfg["sequence_window"])


def bonus_sources(samples, size):
    """Distinguish a gate effect from a score contrast among eligible answers."""
    result = dict(eligibility=0, among_eligible=0, nontrivial_shuffle=0, changed_scores=0)
    for i in range(0, len(samples), size):
        rows = samples[i:i+size]
        eligible = {r["sample"]: Judgment.model_validate(r["judgment"]) for r in rows
                    if r["judged"] and r["judgment"] and r["judgment"]["adequate"]}
        count = sum(r["proof"] for r in rows) if rows[0]["arm"] == "steps" else len(eligible)
        result["eligibility"] += int(0 < count < sum(r["correct"] for r in rows))
        result["among_eligible"] += int(len({rows[k]["reward"] for k in eligible}) > 1)
        if rows[0]["arm"] == "shuffled":
            changed = sum(j.simplicity != eligible[rows[k]["shuffled_from"]].simplicity
                          for k, j in eligible.items())
            result["changed_scores"] += changed
            result["nontrivial_shuffle"] += int(changed > 0)
    return result
