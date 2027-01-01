"""Generate independent Reasoning Gym expressions and check step-by-step arithmetic."""

import re
import statistics
from itertools import accumulate

from ..io import ROOT, config, digest, file_hash, read_json, read_jsonl, write_json
from ..prompts import SOLVE, policy_messages
from ..schema import Task
from .longer import SPECS
from .sampling import SPEC

MANIFEST = ROOT / "manifests/chain"
EQUATION_RULE = "binary-lines-v2"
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
    """Use one worked three-term example disjoint from every scored task."""
    prompt = policy_messages(task, arm)
    prompt[0]["content"] = prompt[0]["content"].replace(SOLVE, INSTRUCTION + "\n")
    return prompt


def normalizers(cfg, rows):
    """Freeze positive calibration medians independently of held-out test results."""
    medians = {k: statistics.median([r[m] for r in rows if r[m] > 0] or [1])
               for k, m in (("token", "tokens"), ("formal", "formal_length"))}
    return dict(**medians, rows_hash=digest(rows), config_hash=digest(cfg),
                positive_formal=sum(r["formal_length"] > 0 for r in rows))


def previous_questions(cfg, *, include_sampled=False):
    """Revalidate all preceding splits before drawing or checking a new panel."""
    splits = [*cfg["splits"], *(["sampled"] if include_sampled else [])]
    return {t.question for split in splits for t in tasks_for(cfg, split)}


def manifest_path(split):
    """Keep immutable earlier manifests separate from both extensions."""
    name = "longer" if split in SPECS else "sampling" if split == "sampled" else "data"
    return MANIFEST / f"{name}.json"


def prepare(cfg, log, *, sampled=False, longer=False):
    """Freeze the actual JSONL bytes and disjoint question IDs in Git and on the Hub."""
    import reasoning_gym
    from importlib.metadata import version
    MANIFEST.mkdir(parents=True, exist_ok=True)
    if sampled and longer:
        raise ValueError("Publish one amendment at a time")
    seen = previous_questions(cfg, include_sampled=longer) if sampled or longer else set()
    files = {}
    earlier = len(seen)
    specs = SPECS if longer else {"sampled": SPEC} if sampled else cfg["splits"]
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
    if sampled or longer:
        record.update(previous=earlier, original_sha256=file_hash(MANIFEST / "data.json"))
    if longer:
        record.update(sampling_sha256=file_hash(MANIFEST / "sampling.json"))
    write_json(manifest_path(next(iter(specs))), record)
    log.emit("data_ready", **record)


def tasks_for(cfg, split):
    """Reject changed data, configuration or example formatting before use."""
    sampled, longer = split == "sampled", split in SPECS
    manifest = read_json(manifest_path(split))
    spec = SPECS[split] if longer else SPEC if sampled else cfg["splits"][split]
    meta = manifest["files"][split]
    path = MANIFEST / f"{split}.jsonl"
    if (meta["sha256"] != file_hash(path) or manifest["instruction_hash"] != digest(INSTRUCTION)
            or [meta[k] for k in ("seed", "size", "terms")] != spec):
        raise RuntimeError("Chain Sum data do not match the published manifest")
    rows = [Task.model_validate(row) for row in read_jsonl(path)]
    if len(rows) != meta["size"] or any(t.split != split for t in rows):
        raise ValueError(f"Incomplete or mixed {split} split")
    if sampled or longer:
        new = {t.question for t in rows}
        earlier = previous_questions(cfg, include_sampled=longer)
        if (manifest["original_sha256"] != file_hash(MANIFEST / "data.json")
                or len(new) != len(rows) or len(earlier) != manifest["previous"] or earlier & new):
            raise ValueError("New panel data mismatch or overlap")
        if longer and manifest["sampling_sha256"] != file_hash(MANIFEST / "sampling.json"):
            raise ValueError("Preceding sampled panel changed")
        if split == "long_test" and any(t.question in new for t in tasks_for(cfg, "long_train")):
            raise ValueError("Eight-term test overlaps training")
    return rows


def complete_equations(expression, text, stop, *, rule=None):
    """An absent version identifies the frozen substring scorer in archived records."""
    text = text.replace("−", "-")
    if rule == EQUATION_RULE:
        # Equation-only diagnostics also receive raw traces without an answer tag.
        text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text.strip())
        # Compare whole lines, never a suffix of a longer, false expression.
        # Plain lines and a single enclosing dollar pair are both accepted.
        # https://docs.python.org/3/library/re.html#re.fullmatch
        observed = []
        for line in text.split("<answer>", 1)[0].splitlines():
            if "=" not in line:
                continue
            line = line.strip()
            if line.startswith("$") and line.endswith("$"):
                line = line[1:-1]
            match = re.fullmatch(r"\s*([+-]?[0-9]+)\s*([+-])\s*([0-9]+)\s*=\s*([+-]?[0-9]+)\s*", line)
            if not match:
                return False
            a, op, b, result = match.groups()
            observed.append((int(a), op, int(b), int(result)))
        return stop == "eos" and text.count("=") == len(observed) and observed == equations(expression)
    if rule is not None:
        raise ValueError(f"Unknown equation rule {rule}")
    # A sign, decimal point or earlier digit cannot be consumed as a spurious prefix.
    found = re.findall(r"(?<![\d.+-])([+-]?\d+)\s*([+-])\s*(\d+)\s*=\s*([+-]?\d+)(?!\d|\.\d)", text)
    observed = [(int(a), op, int(b), int(c)) for a, op, b, c in found]
    expected = equations(expression)
    return stop == "eos" and text.count("=") == len(expected) and observed == expected


def score(task, trace, stop, *, rule=None):
    """Check a unique terminal integer and independently check every required equation."""
    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", trace.strip()).replace("−", "-")
    match = re.search(r"<answer>\s*([+-]?[0-9]+)\s*</answer>\s*$", text)
    valid = (stop == "eos" and match is not None
             and len(re.findall(r"</?answer\b", text, re.I)) == 2)
    answer = match[1] if valid else ""
    correct = bool(answer) and int(answer) == int(task.answer)
    complete = complete_equations(task.question, text, stop, rule=rule)
    proof = correct and complete
    integers = re.findall(r"(?<![\d.])[+-]?[0-9]+(?!\d|\.\d)", text)
    # Preserve the archived row schema and hashes on all earlier tasks.
    extra = dict(equations=int(complete)) if task.split == "long_test" else {}
    return dict(correct=int(correct), proof=int(proof), submitted=int(valid), extracted=answer,
                last_integer=int(bool(integers) and int(integers[-1]) == int(task.answer)),
                reason="matched" if correct else "mismatch" if valid else stop if stop != "eos" else "format",
                **extra)
