"""Post hoc notation sensitivity on fixed draws. Never used for training or scoring.

The original binary-equation check is intentionally narrow. Here the reference
is a sequence of expressions obtained by evaluating one more prefix each time.
"""

from pathlib import Path

from ..io import digest, file_hash, read_json, read_jsonl
from .data import MANIFEST, score, settings, tasks_for
from .sampling import ARMS, draw_settings, paired_draws


def reduction_layout(question: str, trace: str, stop: str) -> str | None:
    """Require the full question, every exact substitution and the tagged total."""
    if stop != "eos":
        return None
    head, *tail = question.split()
    total, expressions = int(head), [question]
    for i in range(0, len(tail), 2):
        # Carry the untouched suffix verbatim, so changing a sign or order fails.
        total += int(tail[i] + tail[i + 1])
        expressions.append(" ".join([str(total), *tail[i + 2:]]))
    layouts = {
        "single_line": "$" + " = ".join(expressions) + "$",
        "multiple_lines": "$" + "$\n$= ".join(expressions) + "$",
    }
    text = trace.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    for label, body in layouts.items():
        if text == f"{body}\n<answer>{total}</answer>":
            return label
    return None


def collect(results: Path) -> dict:
    """Pair all four complete panels in manifest order and retain every additional ID."""
    cfg = settings()
    tasks = tasks_for(cfg, "sampled")
    size = cfg["eval_batch"]
    arms, panels = {}, {}
    example = None
    for arm in ARMS:
        rows = read_jsonl(results / arm / "sampled.jsonl")
        stamp = read_json(results / arm / "sampled.json")
        if (stamp["rows_hash"] != digest(rows) or stamp["n"] != len(tasks)
                or stamp["data"] != file_hash(MANIFEST / "sampled.jsonl")
                or stamp["arm"] != arm or stamp["split"] != "sampled"):
            raise ValueError(f"Unmatched sampled data for {arm}")
        panels[arm] = {"original": [], "expanded": []}
        counts = arms[arm] = dict(correct=0, single_line=0, multiple_lines=0, added_ids=[])
        for i, (task, row) in enumerate(zip(tasks, rows, strict=True)):
            draw = draw_settings(cfg, i - i % size)
            grade = score(task, row["trace"], row["stop"])
            expected = dict(task_id=task.id, question=task.question, target=task.answer,
                            arm=arm, split="sampled", **draw, **grade)
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError(f"Unmatched draw for {arm}/{task.id}")
            counts["correct"] += grade["correct"]
            layout = reduction_layout(task.question, row["trace"], row["stop"])
            added = bool(layout and grade["correct"] and not grade["proof"])
            if added:
                counts[layout] += 1
                counts["added_ids"].append(task.id)
                if example is None and arm == "accuracy":
                    example = dict(task_id=task.id, line=i + 1, trace=row["trace"].split("<answer>")[0].strip(),
                                   answer=task.answer)
            for key, value in (("original", grade["proof"]), ("expanded", grade["proof"] + int(added))):
                panels[arm][key].append(dict(task_id=task.id, draw_seed=row["draw_seed"], correct=value))
    for arm, scores in panels.items():
        for key, rows in scores.items():
            arms[arm][key] = sum(r["correct"] for r in rows)
            # Use the same paired batches as amendment 007, including failures.
            arms[arm][key + "_pair"] = None if arm == "occam" else paired_draws(panels["occam"][key], rows, size)
    return dict(n=len(tasks), batch_size=size, arms=arms, example=example)


def markdown(data: dict) -> str:
    """Keep the original endpoint beside the post hoc result and its uncertainty."""
    base = "https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main"
    names = {"occam": "Occam", "prompt_ordinary": "Unchanged",
             "accuracy": "Correctness only", "steps": "Step bonus"}

    def gap(pair):
        if pair is None:
            return "—"
        low, high = pair["ci"]
        return f"{100 * pair['difference']:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"

    lines = [
        "### Post hoc check of equivalent arithmetic", "",
        f"The [original rule]({base}/reports/amendment-005-chain-sum.md) requires a correct tagged "
        "answer and separate binary equations for the “with steps” score. Some answers instead "
        "evaluate the leftmost operation and carry the rest of the expression forward. We also "
        "counted exact chains of equalities in one dollar-delimited line or in separate "
        "dollar-delimited lines starting each continuation with `=`. Every substitution, the "
        "correct tagged total and a normal stop are required.", "",
        f"All counts use the same {data['n']:,} sampled questions. Gaps are Occam minus each "
        "comparator in percentage points. Brackets give descriptive 95% normal intervals from "
        f"[paired batches]({base}/reports/amendment-007-sampled-accuracy.md) of {data['batch_size']}.", "",
        "| Policy | Original | Added on one line | Added on multiple lines | Expanded | Original gap | Expanded gap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name in names.items():
        row = data["arms"][arm]
        lines.append(f"| {name} | {row['original']} | {row['single_line']} | {row['multiple_lines']} "
                     f"| {row['expanded']} | {gap(row['original_pair'])} | {gap(row['expanded_pair'])} |")
    if ex := data["example"]:
        expression = ex["trace"].replace("\n", " ")
        lines.extend(["", f"The first added correctness-only response, [{ex['task_id']}]"
                      f"({base}/results/chain/accuracy/sampled.jsonl#L{ex['line']}), shows "
                      f"`{expression}` and ends with `<answer>{ex['answer']}</answer>`."])
    lines.extend(["", "Part of the observed gap reflects the required notation. We chose these "
                  f"[layouts]({base}/src/occam_rl/chain/equivalence.py) after seeing the responses. "
                  "Other valid derivations may still be missed. The intervals omit uncertainty from "
                  "that choice and from retraining. The original scores and rewards are unchanged."])
    return "\n".join(lines)
