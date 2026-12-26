"""Generate independent Reasoning Gym expressions and check step-by-step arithmetic."""

import re
import statistics
from itertools import accumulate

from ..io import ROOT, config, digest, file_hash, read_json, read_jsonl, write_json
from ..prompts import SOLVE, policy_messages
from ..schema import Task
from .sampling import SPEC

MANIFEST = ROOT / "manifests/chain"
INSTRUCTION = """Calculate from left to right. Show one equation per operation, using the previous
result for the next operation. Put each equation between dollar signs. End with exactly
one <answer>integer</answer> tag. For example, for 21 - 38 + 12 write:
$21 - 38 = -17$
$-17 + 12 = -5$
<answer>-5</answer>"""


def settings():
    """Keep the original study immutable and reuse its optimizer and judge settings."""
    cfg = config() | read_json(ROOT / "configs/chain.json")
    # TRL uses this fixed constant for loss normalization. Generation uses remaining context.
    cfg["max_completion_tokens"] = cfg["sequence_window"]
    cfg["pilot_updates"] = cfg["splits"]["pilot"][1]
    return cfg


def equations(expression):
    """Return all left-to-right transitions without parsing any model code."""
    if not re.fullmatch(r"[1-9]\d(?: [+-] [1-9]\d)+", expression):
        raise ValueError(f"Unexpected Chain Sum expression {expression!r}")
    parts = expression.split()
    operands = [int(parts[0]), *(int(s+n) for s, n in zip(parts[1::2], parts[2::2], strict=True))]
    totals = list(accumulate(operands))
    return [(v, sign, int(n), total) for v, sign, n, total in
            zip(totals[:-1], parts[1::2], parts[2::2], totals[1:], strict=True)]


def make_task(split, index, expression, answer):
    """Check the upstream oracle before exposing even a training example."""
    steps = equations(expression)
    if str(steps[-1][-1]) != answer:
        raise ValueError("Generator disagrees with integer arithmetic")
    return Task(id=f"chain/{split}/{index:04d}", split=split, domain="math",
                family="chain_sum", source="reasoning-gym/chain_sum", license="Apache-2.0",
                question=expression, answer=answer,
                reference="\n".join(f"{a} {op} {b} = {c}" for a, op, b, c in steps),
                requirements=["Show each binary operation in order, then state the final integer."])


def messages(task, arm):
    """Use one worked format example disjoint from all four- and six-term tasks."""
    prompt = policy_messages(task, arm)
    prompt[0]["content"] = prompt[0]["content"].replace(SOLVE, INSTRUCTION + "\n")
    return prompt


def normalizers(cfg, rows):
    """Freeze positive calibration medians independently of held-out test results."""
    medians = {k: statistics.median([r[m] for r in rows if r[m] > 0] or [1])
               for k, m in (("token", "tokens"), ("formal", "formal_length"))}
    return dict(**medians, rows_hash=digest(rows), config_hash=digest(cfg),
                positive_formal=sum(r["formal_length"] > 0 for r in rows))


def previous_questions(cfg):
    """Revalidate the earlier splits to exclude shared expressions from the one-draw panel."""
    return {t.question for split in cfg["splits"] for t in tasks_for(cfg, split)}


def prepare(cfg, log, *, sampled=False):
    """Freeze the actual JSONL bytes and disjoint question IDs in Git and on the Hub."""
    import reasoning_gym
    from importlib.metadata import version
    MANIFEST.mkdir(parents=True, exist_ok=True)
    seen, files = previous_questions(cfg) if sampled else set(), {}
    earlier = len(seen)
    specs = {"sampled": SPEC} if sampled else cfg["splits"]
    for split, (seed, size, terms) in specs.items():
        # https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py
        dataset = reasoning_gym.create_dataset("chain_sum", seed=seed, size=size,
            min_terms=terms, max_terms=terms, min_digits=2, max_digits=2, allow_negation=False)
        tasks = [make_task(split, i, row["metadata"]["expression"], row["answer"])
                 for i, row in enumerate(dataset)]
        for task in tasks:
            if task.question in seen:
                raise ValueError(f"Duplicate expression {task.question}")
            seen.add(task.question)
        if len(tasks) != size:
            raise ValueError("Wrong number of questions")
        path = MANIFEST / f"{split}.jsonl"
        body = "".join(t.model_dump_json() + "\n" for t in tasks)
        if path.exists() and path.read_text(encoding="utf-8") != body:
            raise RuntimeError("New data require a new benchmark identity")
        path.write_text(body, encoding="utf-8", newline="\n")
        files[split] = {"sha256": file_hash(path), "size": size, "terms": terms, "seed": seed}
    record = dict(files=files, unique=len(seen)-earlier, version=version("reasoning-gym"),
                  source="reasoning-gym/chain_sum", instruction_hash=digest(INSTRUCTION))
    if sampled:
        record.update(previous=earlier, original_sha256=file_hash(MANIFEST / "data.json"))
    write_json(MANIFEST / ("sampling.json" if sampled else "data.json"), record)
    log.emit("data_ready", **record)


def tasks_for(cfg, split):
    """Reject changed data, configuration or example formatting before use."""
    sampled = split == "sampled"
    manifest = read_json(MANIFEST / ("sampling.json" if sampled else "data.json"))
    meta = manifest["files"][split]
    path = MANIFEST / f"{split}.jsonl"
    if (meta["sha256"] != file_hash(path) or manifest["instruction_hash"] != digest(INSTRUCTION)
            or [meta[k] for k in ("seed", "size", "terms")] != (SPEC if sampled else cfg["splits"][split])):
        raise RuntimeError("Chain Sum data do not match the published manifest")
    rows = [Task.model_validate(row) for row in read_jsonl(path)]
    if len(rows) != meta["size"] or any(t.split != split for t in rows):
        raise ValueError(f"Incomplete or mixed {split} split")
    if sampled:
        new = {t.question for t in rows}
        earlier = previous_questions(cfg)
        if (manifest["original_sha256"] != file_hash(MANIFEST / "data.json")
                or len(new) != len(rows) or len(earlier) != manifest["previous"] or earlier & new):
            raise ValueError("Sampling data mismatch or overlap")
    return rows


def score(task, trace, stop):
    """Check a unique terminal integer and independently check every required equation."""
    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", trace.strip()).replace("−", "-")
    match = re.search(r"<answer>\s*([+-]?[0-9]+)\s*</answer>\s*$", text)
    valid = (stop == "eos" and match is not None
             and len(re.findall(r"</?answer\b", text, re.I)) == 2)
    answer = match[1] if valid else ""
    correct = bool(answer) and int(answer) == int(task.answer)
    # A sign, decimal point or earlier digit cannot be consumed as a spurious prefix.
    found = re.findall(r"(?<![\d.+-])([+-]?\d+)\s*([+-])\s*(\d+)\s*=\s*([+-]?\d+)(?!\d|\.\d)", text)
    observed = [(int(a), op, int(b), int(c)) for a, op, b, c in found]
    expected = equations(task.question)
    proof = correct and text.count("=") == len(expected) and observed == expected
    integers = re.findall(r"(?<![\d.])[+-]?[0-9]+(?!\d|\.\d)", text)
    return dict(correct=int(correct), proof=int(proof), submitted=int(valid), extracted=answer,
                last_integer=int(bool(integers) and int(integers[-1]) == int(task.answer)),
                reason="matched" if correct else "mismatch" if valid else stop if stop != "eos" else "format")
