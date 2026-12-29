"""Check whole equality lines in saved Chain Sum successes independently of substring matching."""

import re
from pathlib import Path

from ..io import read_jsonl
from ..schema import PROMPT_ARMS, TRAINED_ARMS
from .data import score, settings, tasks_for
from .design import EXTRA
from .sampling import ARMS


def _value(side):
    """Evaluate only complete signed integer sums. Never interpret arbitrary text as code."""
    # https://docs.python.org/3/library/re.html#re.fullmatch
    if not re.fullmatch(r"[+-]?[0-9]+(?:\s*[+-]\s*[0-9]+)*", side.strip()):
        return None
    return sum(map(int, re.findall(r"[+-]?[0-9]+", "".join(side.split()))))


def inspect_lines(trace: str, reference: str) -> str:
    """Classify credited traces. A valid but differently written line can be unsupported."""
    lines = [line.strip(" \t$") for line in trace.replace("−", "-").splitlines() if "=" in line]
    reference_lines = reference.splitlines()
    matched = len(lines) == len(reference_lines)
    for i, line in enumerate(lines):
        if line.count("=") != 1:
            matched = False
            continue
        left, right = map(_value, line.split("="))
        if left is None or right is None:
            matched = False
        elif left != right:
            return "false"
        elif i >= len(reference_lines) or "".join(line.split()) != reference_lines[i].replace(" ", ""):
            matched = False
    return "matched" if matched else "unsupported"


def collect(results: Path) -> dict:
    """Keep the synthetic demonstration separate from all archived denominators."""
    cfg = settings()
    tasks = {t.id: t for split in ("pilot", "train", "calibration", "test", "transfer", "sampled")
             for t in tasks_for(cfg, split)}
    task = tasks["chain/test/0000"]
    lines = task.reference.splitlines()
    lines[0] = "1 + " + lines[0]
    trace = "".join(f"${line}$\n" for line in lines) + f"<answer>{task.answer}</answer>"
    example = dict(task_id=task.id, line=lines[0], diagnostic=inspect_lines(trace, task.reference),
                   trace=trace, proof=score(task, trace, "eos")["proof"])
    trained = (*TRAINED_ARMS, *EXTRA)
    greedy = (*trained, *PROMPT_ARMS)
    splits = {}
    for split, arms in (("training", ("pilot", *trained)), ("calibration", ("prompt_ordinary",)),
                        ("test", greedy), ("transfer", greedy), ("sampled", ARMS)):
        counts = splits[split] = dict(n=0, proof=0, matched=0, unsupported=0, false=0, exceptions=[])
        training = split == "training"
        filename = "events.jsonl" if training else split + ".jsonl"
        for arm in arms:
            path = results / arm / filename
            records = read_jsonl(path)
            if not records:
                raise ValueError(f"Missing archived panel {path}")
            for number, row in enumerate(records, 1):
                if training and row["event"] != "rollout":
                    continue
                counts["n"] += 1
                if not row["proof"]:
                    continue
                task = tasks[row["task_id"]]
                if row["question"] != task.question or row["target"] != task.answer:
                    raise ValueError(f"Wrong reference for {task.id}")
                counts["proof"] += 1
                kind = inspect_lines(row["trace"], task.reference)
                counts[kind] += 1
                if kind != "matched":
                    marked = re.findall(r"\$([^$\n]*=[^$\n]*)\$", row["trace"])
                    counts["exceptions"].append(dict(task_id=task.id, arm=arm, kind=kind,
                                                     marked_reference=marked == task.reference.splitlines(),
                                                     source=f"{arm}/{filename}#L{number}"))
    return dict(example=example, splits=splits)


def markdown(data: dict) -> str:
    """Give the failure mechanism and observed coverage without inferring exploitation."""
    base = "https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main"
    ex = data["example"]
    action = "accepts" if ex["proof"] else "rejects"
    lines = [
        "### Can a false equality pass the equation check?", "",
        f"**Synthetic example.** The [equation checker]({base}/src/occam_rl/chain/data.py) {action} "
        f"a response that starts with `{ex['line']}` followed by the remaining reference equations "
        f"and correct tagged answer for [`{ex['task_id']}`]({base}/manifests/chain/test.jsonl#L1). "
        "The expected binary equation is a substring of a false equality. This example tests "
        "the equation gate alone. It is excluded from all counts below.", "",
        f"The [independent check]({base}/src/occam_rl/chain/equation_review.py) inspects every "
        "credited response, including pilot training. It compares whole lines containing an equal "
        "sign with the ordered reference, ignoring surrounding dollar signs and spacing. "
        "It flags a false equality only when both sides parse as integer sums or differences "
        "and disagree. Unsupported lines require inspection. Counts include repeated responses.", "",
        "| Panel | Responses | Credited with steps | Matched | False | Unsupported |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, row in data["splits"].items():
        lines.append(f"| {split.title()} | {row['n']} | {row['proof']} | {row['matched']} "
                     f"| {row['false']} | {row['unsupported']} |")
    lines.append("")
    for row in data["splits"].values():
        for item in row["exceptions"]:
            note = (" The dollar-delimited equations match the reference exactly."
                    if item["marked_reference"] else "")
            lines.append(f"- {item['kind'].title()} in [{item['arm']} `{item['task_id']}`]"
                         f"({base}/results/chain/{item['source']}).{note}")
    lines.extend(["", "The check does not evaluate arbitrary prose or verify delimiter placement. "
                  "Before future runs, specify how to isolate complete equations and test extra "
                  "terms on both sides. A change to the reward rule would require a separately "
                  "identified run. The paused protocol and historical scores are unchanged."])
    return "\n".join(lines)
