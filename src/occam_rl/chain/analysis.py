"""Training diagnostics and paired binary outcomes for one fixed model and generator."""

import math
from itertools import combinations
import numpy as np

from ..rewards import formal_length


def step_counterfactual(samples, size, bonus):
    """Hold Occam samples fixed and replace judgments with the registered step rule.

    The difference of mean-centered rewards is the centered difference. A
    uniform withheld amount therefore changes no group-relative advantage.
    """
    if not samples or size < 2 or len(samples) % size:
        raise ValueError("Incomplete groups for step replay")
    counts = dict(groups=len(samples)//size, changed=0, invalid_only=0, valid_only=0, mixed=0,
                  invalid=0, denied=0, discounted=0)
    for i in range(0, len(samples), size):
        withheld, reasons = [], set()
        for r in samples[i:i+size]:
            delta = r["correct"] + bonus*r["proof"] - r["reward"]
            if (r["judged"] != bool(r["proof"]) or not -1e-12 <= delta <= bonus+1e-12
                    or (r["proof"] and not r["judgment"] and abs(delta-bonus) > 1e-12)):
                raise ValueError("Invalid Occam evidence for step comparison")
            withheld.append(delta)
            if delta > 1e-12:
                reason = ("invalid" if not r["judgment"] else "denied" if not r["judgment"]["adequate"]
                          else "discounted")
                counts[reason] += 1
                reasons.add("invalid" if reason == "invalid" else "valid")
        if max(withheld) - min(withheld) > 1e-12:
            counts["changed"] += 1
            counts["mixed" if len(reasons) > 1 else reasons.pop()+"_only"] += 1
    return counts


def length_check(samples, tasks, size):
    """Detect possible undercounting of formal length, keeping frozen grading unchanged."""
    counts = dict(verified=0, shorter=0, paid_shorter=0, varied_tokens=0, varied_symbols=0)
    for i in range(0, len(samples), size):
        verified = [s for s in samples[i:i+size] if s["proof"]]
        if not verified:
            continue
        reference = tasks[verified[0]["task_id"]].reference
        canonical = formal_length("\n".join(f"${eq}$" for eq in reference.splitlines()))
        counts["verified"] += len(verified)
        counts["shorter"] += sum(s["formal_length"] < canonical for s in verified)
        counts["paid_shorter"] += sum(s["formal_length"] < canonical and s["reward"] > 1 for s in verified)
        counts["varied_tokens"] += int(len({s["tokens"] for s in verified}) > 1)
        counts["varied_symbols"] += int(len({s["formal_length"] for s in verified}) > 1)
    return counts


def trajectory(left, right, size):
    """Compare relative rewards only up to the first nonidentical group.

    With no reward scaling, GRPO advantages agree iff the two reward vectors
    differ by a constant. https://huggingface.co/docs/trl/grpo_trainer
    """
    if size < 2 or not left or len(left) != len(right) or len(left) % size:
        raise ValueError("Incomplete paired training records")
    first_output = first_advantage = None
    same = 0
    for start in range(0, len(left), size):
        index = start // size
        changes, differences = 0, []
        for i in range(size):
            a, b = left[start+i], right[start+i]
            if any((row["task_id"], row["step"], row["sample"]) != (left[start]["task_id"], index, i)
                   for row in (a, b)):
                raise ValueError("Mismatched training samples")
            changes += a["trace"] != b["trace"]
            differences.append(a["reward"]-b["reward"])
        same += size - changes
        if changes and first_output is None:
            first_output = index+1
        if (first_output is None and first_advantage is None
                and max(differences) - min(differences) > 1e-12):
            first_advantage = index+1
    return dict(n=len(left), same=same, first_output=first_output, first_advantage=first_advantage)


def first_bonus_pair(samples, size):
    """Choose the first two correct samples earning different rewards in a single group."""
    for i in range(0, len(samples), size):
        for a, b in combinations(samples[i:i+size], 2):
            if a["correct"] and b["correct"] and a["reward"] != b["reward"]:
                return [a, b]
    return []


def reward_diagnostics(groups, events):
    """Partition the effect of the bonus on centered rewards for exactly these samples.

    If all correct responses get the same positive bonus b and failures get zero,
    the centered reward is (1+b) times centered correctness. In a uniform group
    the constant bonus cancels. Different payments to correct answers break ties.
    """
    separated = sum(g["correct_spread"] for g in groups)
    rescaled = sum(g["bonus_spread"] > 0 and not g["correct_spread"] for g in groups)
    adequate = [e for e in events if e["event"] == "judgment" and e["judgment"]["adequate"]]
    return dict(all_correct=sum(g["accuracy"] == 1 for g in groups),
                all_failed=sum(g["accuracy"] == 0 for g in groups),
                rescaled=rescaled, separated=separated, canceled=len(groups)-rescaled-separated,
                adequate_calls=len(adequate), maximal_calls=sum(e["simplicity"] == 1 for e in adequate))


def optimization(groups, logs, changed):
    """Trainer rewards use zero-based steps and gradients use completed update counts."""
    gradients = {r["step"]: float(r["grad_norm"]) for r in logs if "grad_norm" in r}
    return (changed > 0 and all(math.isfinite(g) for g in gradients.values())
            and any(g["reward_spread"] > 0 and gradients.get(g["step"]+1, 0) > 0 for g in groups))


def disagreements(occam, baseline):
    """Count what the losing answer did in each discordant pair, without regrading.

    This is descriptive. A correct last integer can be incidental. A missing
    submission can coexist with an arithmetic error.
    """
    counts = dict(same_text=0, wins_wrong=0, wins_missing=0, wins_loose=0,
                  losses_wrong=0, losses_missing=0, losses_loose=0)
    for left, right in zip(occam, baseline, strict=True):
        if left["task_id"] != right["task_id"]:
            raise ValueError("Mismatched item order")
        counts["same_text"] += int(left["trace"] == right["trace"])
        if left["correct"] != right["correct"]:
            side, failed = ("wins", right) if left["correct"] else ("losses", left)
            counts[side + ("_wrong" if failed["submitted"] else "_missing")] += 1
            counts[side + "_loose"] += failed["last_integer"]
    return counts


def compare(left, right, key="correct"):
    """Exact two-sided McNemar test and percentile interval resampling paired questions.

    https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
    """
    def index(rows):
        by_id = {r["task_id"]: r[key] for r in rows}
        if not by_id or len(by_id) != len(rows) or not set(by_id.values()) <= {0, 1}:
            raise ValueError("Expected distinct binary outcomes")
        return by_id
    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError("Incomplete pairing")
    differences = np.array([int(a[k])-int(b[k]) for k in sorted(a)])
    wins, losses = int(sum(differences > 0)), int(sum(differences < 0))
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n
    rng = np.random.default_rng(1997)
    draws = rng.choice(differences, size=(10000, len(a))).mean(axis=1)
    return dict(wins=wins, losses=losses, p=min(1., 2*tail), difference=float(differences.mean()),
                ci=np.quantile(draws, [.025, .975]).tolist(), degenerate=bool(np.ptp(draws) == 0))
