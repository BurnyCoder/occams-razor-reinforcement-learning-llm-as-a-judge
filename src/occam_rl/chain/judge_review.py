"""Compare saved training judgments on naturally occurring blank-line variants.

The training cache is local to one question group in chain/study.py. A repeated
sample changes the group mean, but it does not constitute a fresh judge call.
"""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..io import read_json, read_jsonl


def _calls(path, data):
    """Reconcile the first appearance of each judged trace with the call log."""
    events = read_jsonl(path)
    calls = [(i, e) for i, e in enumerate(events, 1) if e["event"] in {"judgment", "judge_invalid"}]
    groups, unique = defaultdict(list), {}
    for row in events:
        if row["event"] != "rollout":
            continue
        groups[row["step"]].append(row)
        if row["judged"]:
            data["judged_samples"] += 1
            key = row["step"], row["task_id"], row["trace"]
            if unique.setdefault(key, row)["judgment"] != row["judgment"]:
                raise ValueError(f"Inconsistent cached judgment in {path}")
    if not groups or len(calls) != len(unique):
        raise ValueError(f"Missing rollouts or incorrect judge call count in {path}")
    for (line, event), row in zip(calls, unique.values(), strict=True):
        invalid = event["event"] == "judge_invalid"
        if (row["task_id"] != event["task_id"] or event.get("judgment") != row["judgment"]
                or invalid != (row["judgment"] is None) or not row["proof"]):
            raise ValueError(f"Mismatched judge call at {path}:{line}")
        data["calls"] += 1
        data["invalid"] += invalid
        if invalid and "EOF while parsing a string" in event["error"]:
            data["unfinished"] += (event["raw"].startswith('{"rationale"')
                                   and '"adequate":' not in event["raw"])
        yield line, row, groups[row["step"]]


def _pair_key(row):
    """Ignore exactly one optional blank line preceding the unique answer tag."""
    before, tag, after = row["trace"].partition("<answer>")
    body = before.rstrip("\n")
    count = len(before) - len(body)
    if tag and count in (1, 2) and tag not in after:
        return (row["task_id"], body, after), count == 2
    return None


def collect(results: Path) -> dict:
    """Count each task and text pair once, preferring the closest observed match."""
    data = dict(calls=0, judged_samples=0, invalid=0, unfinished=0, pairs=0, discordant=0,
                only_blank_valid=0, only_plain_valid=0, example=None, mismatches=[],
                strata={k: dict(pairs=0, discordant=0) for k in ("group", "within_arm", "between_arms")})
    variants = defaultdict(lambda: {False: {}, True: {}})
    for status in sorted(results.glob("*/status.json")):
        run = read_json(status)
        if not run["complete"] or run["pilot"] or status.parent.name.startswith("long_"):
            continue
        for line, row, group in _calls(status.with_name("events.jsonl"), data):
            match = _pair_key(row)
            if match:
                key, blank = match
                location = status.parent.name, row["step"]
                variants[key][blank][location] = line, row, group

    for key, sides in variants.items():
        task = key[0]
        plain, blank = sides[False], sides[True]
        validity, arms = [], []
        for side in (plain, blank):
            states = {row["judgment"] is not None for _, row, _ in side.values()}
            if len(states) > 1:
                raise ValueError(f"Conflicting validity for an identical trace on {task}")
            validity.append(True in states)
            arms.append({row["arm"] for _, row, _ in side.values()})
        if not plain or not blank:
            continue
        common = plain.keys() & blank.keys()
        scope = "group" if common else "within_arm" if arms[0] & arms[1] else "between_arms"
        data["pairs"] += 1
        data["strata"][scope]["pairs"] += 1
        if validity[0] == validity[1]:
            continue
        data["discordant"] += 1
        data["strata"][scope]["discordant"] += 1
        data["only_blank_valid" if validity[1] else "only_plain_valid"] += 1
        data["mismatches"].append(dict(task=task, scope=scope, blank_valid=validity[1]))
        for location in sorted(common):
            # Keep all samples for centering, including repeated uses of a cached call.
            line, row, group = blank[location]
            if (data["example"] is None and row["arm"] == "occam"
                    and all(_pair_key(r) in ((key, True), (key, False)) and r["proof"] for r in group)):
                rewards = [r["reward"] for r in group]
                data["example"] = dict(task=task, run=location[0], step=location[1], seed=row["seed"],
                    line=min(line, plain[location][0]), tokens=[r["tokens"] for r in group],
                    blank=[_pair_key(r)[1] for r in group], rewards=rewards,
                    advantages=[round(v - mean(rewards), 12) for v in rewards])
    return data


def markdown(data: dict) -> str:
    """Report a post hoc comparison of recorded inputs, without claiming causality."""
    archive = "https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge"
    source = f"{archive}/blob/fd3919c19931a6700dd16429540007beaf4cf037"
    labels = {"group": "Same training group", "within_arm": "Same arm across runs",
              "between_arms": "Different arms only"}
    text = [
        "### Did a blank line coincide with a different training reward?",
        f"Across completed nonpilot Chain Sum runs, the [training cache]({source}/src/occam_rl/chain/study.py) "
        f"served {data['judged_samples']} judged samples from {data['calls']} calls. "
        f"Of {data['invalid']} invalid calls, {data['unfinished']} ended inside a JSON string "
        "after starting the rationale and before an adequacy field. A failed parse withheld the bonus.",
        "This post hoc check pairs the same task and exact text with and without a blank line before "
        f"the answer tag. Judge output validity differed in {data['discordant']}/{data['pairs']} distinct pairs. "
        f"Only the blank-line version parsed in {data['only_blank_valid']} of these pairs. The other version "
        f"alone parsed in {data['only_plain_valid']} of them. Each pair counts once at its closest match.",
        "| Closest match | Pairs | Different validity |\n|---|---:|---:|\n" + "\n".join(
            f"| {name} | {data['strata'][scope]['pairs']} | {data['strata'][scope]['discordant']} |"
            for scope, name in labels.items()),
    ]
    example = data["example"]
    if example:
        path = f"{source}/results/chain/{example['run']}/events.jsonl#L{example['line']}"
        tokens = ", ".join(map(str, example["tokens"]))
        rewards = ", ".join(f"{r:g}" for r in example["rewards"])
        advantages = ", ".join(f"{a:+g}" for a in example["advantages"])
        gaps = ", ".join("yes" if gap else "no" for gap in example["blank"])
        text.append(f"In [Occam seed {example['seed']}, {example['task']}]({path}), every sample had the same "
                    f"correct arithmetic and answer. In sampling order, the blank-line flags were {gaps}. "
                    f"Token counts were {tokens}. Rewards were {rewards}. "
                    f"[Subtracting the group mean](https://huggingface.co/docs/trl/grpo_trainer) "
                    f"gave advantages of {advantages}. This reward difference carried no distinction in arithmetic.")
    text.append("These variants occurred naturally. They show a risk of rewarding formatting through judge failures. "
                "They cannot establish deliberate gaming, a population failure rate or the effect of retraining. "
                "Test matched formatting variants in a fresh judge qualification before attributing gains to simplicity.")
    return "\n\n".join(text)
