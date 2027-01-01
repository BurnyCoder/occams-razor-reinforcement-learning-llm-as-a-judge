"""Reconstruct the January checks from task bodies, trace text and training events.

Run after publication with python -m occam_rl.record_checks. No model or prior
review data are needed. Compare the independent results with public figures last.
"""

import ast
import math
import re
import statistics
from itertools import combinations

from .io import ROOT, config, data_dir, file_hash, read_json, read_jsonl, runs_dir, write_json

CHAIN = ROOT / "results/chain"
MANIFEST = ROOT / "manifests/chain"


def require(condition, label):
    """Keep provenance checks active even when Python runs with optimization."""
    if not condition:
        raise ValueError(f"Evidence mismatch: {label}")


def strict_grade(row):
    """Sum signed operands independently and require one final tagged integer."""
    terms = row["question"].split()
    answer = int(terms[0]) + sum(int(s + n) for s, n in zip(terms[1::2], terms[2::2], strict=True))
    require(str(answer) == row["target"], row["question"])
    text = row["trace"].strip().replace("−", "-")
    text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    left, tag, tail = text.rpartition("<answer>")
    value = tail.removesuffix("</answer>").strip()
    if (row["stop"] != "eos" or not tag or not tail.endswith("</answer>")
            or re.search(r"</?answer\b", left, re.I) or not re.fullmatch(r"[+-]?[0-9]+", value)):
        return 0, 0
    return 1, int(int(value) == answer)


def partition(left, right, size):
    """Use paired batch means as in amendment 007, including every question.

    The count identity holds pointwise. The marginal interval bounds cannot
    be subtracted because the components covary. https://arxiv.org/pdf/2411.00640
    """
    if size < 1 or len(left) % size or len(left) < 2 * size:
        raise ValueError("Incomplete batches")
    pairs = [(a - b, c - d) for (a, c), (b, d) in zip(left, right, strict=True)]
    result = {}
    for key, values in (("submitted", [s for s, c in pairs]), ("wrong", [s-c for s, c in pairs]),
                        ("correct", [c for s, c in pairs])):
        batches = [sum(values[i:i+size])/size for i in range(0, len(values), size)]
        mean = statistics.mean(batches)
        se = statistics.stdev(batches) / math.sqrt(len(batches))
        result[key] = dict(count=sum(values), difference=mean, se=se,
                           ci=[mean-1.96*se, mean+1.96*se], zero_spread=se == 0)
    return result


def original():
    """Check all split hashes and recount the pilot and final qualification from rows."""
    files = read_json(ROOT / "manifests/data.json")["files"]
    tasks = {}
    for name, spec in files.items():
        path = data_dir() / name
        rows = read_jsonl(path)
        require(file_hash(path) == spec["sha256"] and len(rows) == spec["count"], name)
        for line, row in enumerate(rows, 1):
            require(row["id"] not in tasks and row["split"] == path.stem, row["id"])
            tasks[row["id"]] = line, row
    pilot = runs_dir() / "occam-seed17-pilot"
    rolls = [r for r in read_jsonl(pilot / "events.jsonl") if r["event"] == "rollout"]
    require(rolls and all(r["task_id"] in tasks and not r["correct"] and not r["reward"]
                          and r["truncated"] and r["judgment"] is None for r in rolls), "pilot")
    judge = read_json(ROOT / "manifests/judge-qwen.json")
    pairs = [(r["better"], r["worse"]) for r in judge["rows"] if "better" in r]
    omissions = [r["judgment"] for r in judge["rows"] if "judgment" in r]
    axes = ("assumptions", "concepts", "steps", "clarity")
    wins = sum(1 for a, b in pairs if a and b and a["adequate"] and sum(a[k]-b[k] for k in axes) > 0)
    rejected = sum(1 for j in omissions if j and not j["adequate"])
    require([wins, rejected] == [judge["wins"], judge["rejected"]], "qualification")
    return dict(tasks=len(tasks), pilot=len(rolls), pairs=len(pairs), wins=wins, rejected=rejected,
                omissions=len(omissions), overlap=overlap(tasks))


def overlap(tasks):
    """Verify three post hoc witnesses without executing benchmark code.

    The training calls differ in signature or implementation. Adapt only a
    supplied length or exponent. Check the operation on every frozen test input.
    """
    cases = [
        ("mbpp/841", "Mbpp/296", "Inversions", lambda xs: sum(x > y for x, y in combinations(xs, 2)), len),
        ("mbpp/635", "Mbpp/141", "Ascending sort", sorted, None),
        ("mbpp/623", "Mbpp/447", "Elementwise cubes", lambda xs: [x**3 for x in xs], lambda xs: 3),
    ]
    result = []
    for train_id, test_id, name, operation, parameter in cases:
        i, train = tasks[train_id]
        j, test = tasks[test_id]
        require(train["split"] == "train" and test["split"] == "test", name)
        inputs = [(xs, y) for (xs,), y in zip(test["inputs"], test["expected"], strict=True)]
        require(inputs and all(operation(xs) == y for xs, y in inputs), name)
        common = []
        for assertion in train["tests"]:
            comparison = ast.parse(assertion).body[0].test
            require(isinstance(comparison.ops[0], ast.Eq), name)
            xs, *args = [ast.literal_eval(node) for node in comparison.left.args]
            if args != ([] if parameter is None else [parameter(xs)]):
                continue
            if (xs, ast.literal_eval(comparison.comparators[0])) in inputs:
                common.append(assertion)
        require(common, name)
        result.append(dict(operation=name, train=train_id, test=test_id, train_line=i, test_line=j,
                           shared=common, checked=len(inputs)))
    return result


def first_updates():
    """Distinguish reward variation, KL estimates and logged gradient norms."""
    runs = {}
    for path in sorted(CHAIN.glob("*/events.jsonl")):
        events = read_jsonl(path)
        samples = [e for e in events if e["event"] == "rollout"]
        metrics = next(e for e in events if e["event"] == "training_metrics")
        require(metrics["step"] == 1 and all(strict_grade(r) == (r["submitted"], r["correct"])
                                             for r in samples), path)
        first = [e for e in samples if e["step"] == 0]
        require(len(first) == 4, path)
        runs[path.parent.name] = dict(rollouts=len(samples), distinct_rewards=len({e["reward"] for e in first}),
                                     kl=metrics["kl"], grad_norm=metrics["grad_norm"])
    return runs


def panels():
    """Use frozen order, exact two-sided binomial tails and equal-sized batches."""
    counts, paired = {}, {}
    for split in ("calibration", "test", "transfer", "sampled"):
        tasks = read_jsonl(MANIFEST / f"{split}.jsonl")
        scores = {}
        for path in sorted(CHAIN.glob(f"*/{split}.jsonl")):
            arm = path.parent.name
            grades = scores[arm] = []
            for i, (t, r) in enumerate(zip(tasks, read_jsonl(path), strict=True)):
                require((t["id"], t["question"], t["answer"], arm, split) ==
                        (r["task_id"], r["question"], r["target"], r["arm"], r["split"]), path)
                if split == "sampled":
                    require(r["draw_seed"] == 67000000 + i//8, path)
                result = strict_grade(r)
                require(result == (r["submitted"], r["correct"]), r["task_id"])
                grades.append(result)
        counts[split] = {a: dict(n=len(g), submitted=sum(x for x, y in g), correct=sum(y for x, y in g))
                         for a, g in scores.items()}
        if split == "calibration":
            continue
        paired[split] = {}
        for arm, grades in scores.items():
            if arm == "occam":
                continue
            diffs = [a[1]-b[1] for a, b in zip(scores["occam"], grades, strict=True)]
            wins, losses = diffs.count(1), diffs.count(-1)
            pair = paired[split][arm] = dict(wins=wins, losses=losses)
            if split == "sampled":
                pair.update(partition(scores["occam"], grades, 8))
            elif split == "test" and arm in {"prompt_ordinary", "accuracy", "prompt_concise",
                                            "prompt_occam", "shuffled", "formal", "token"}:
                # Conditional exact McNemar test, including the no-discordance case.
                n = wins + losses
                pair["p"] = sum(math.comb(n, k) for k in range(n + 1)
                                if abs(n - 2*k) >= abs(wins-losses)) / 2**n
    # Never use the published aggregates to determine the raw scores or membership.
    published = read_json(CHAIN / "summary.json")
    for split, arms in counts.items():
        if split == "calibration":
            continue
        require(arms.keys() == published["panels"][split].keys(), split)
        for arm, values in arms.items():
            require(values.items() <= published["panels"][split][arm].items(), arm)
        for arm, summary in published["comparisons"][split].items():
            pair = paired[split][arm]
            for field in ("wins", "losses", "p"):
                if field in pair:
                    require(pair[field] == summary[field], (arm, field))
            if split == "sampled":
                require(pair["correct"]["ci"] == summary["ci"], arm)
    return dict(counts=counts, paired=paired)


def step_sensitivity():
    """Apply the proposed equation grammar to the same stopped historical texts."""
    from .chain.data import EQUATION_RULE, complete_equations
    result = {}
    for split in ("events", "calibration", "test", "transfer", "sampled"):
        counts = result[split] = dict(rows=0, old=0, new=0, lost=0, gained=0, proof_flips=0)
        for path in sorted(CHAIN.glob(f"*/{split}.jsonl")):
            for row in read_jsonl(path):
                if split == "events" and row["event"] != "rollout":
                    continue
                args = row["question"], row["trace"], row["stop"]
                old = complete_equations(*args)
                new = complete_equations(*args, rule=EQUATION_RULE)
                require(row["proof"] == (old and bool(row["correct"])), path)
                counts["rows"] += 1
                counts["old"] += old
                counts["new"] += new
                counts["lost"] += old and not new
                counts["gained"] += new and not old
                counts["proof_flips"] += int(old != new) * row["correct"]
    return result


def reconstruct():
    """Evaluate the frozen snapshot without using any previous review as an input."""
    evidence = dict(original=original(), training=first_updates(), equations=step_sensitivity(), **panels())
    write_json(ROOT / "results/record-checks.json", evidence)


def main():
    """Save machine-readable evidence for the dated review."""
    from .publication import assert_published
    config()
    assert_published()
    reconstruct()


if __name__ == "__main__":
    main()
