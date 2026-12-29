"""Check frozen MBPP tasks against their stated problems without executing any submission."""

import ast
from itertools import combinations, pairwise
from math import prod
from operator import le, lt
from pathlib import Path

from .io import ROOT, file_hash, read_json, read_jsonl, runs_dir

# These are manual comparisons of the two prompts and their references. They are
# examples of overlap, not an exhaustive semantic classifier or an exclusion list.
PAIRS = (
    ("mbpp/608", "Mbpp/67", "Bell number"),
    ("mbpp/725", "Mbpp/563", "Extract text between double quotes"),
    ("mbpp/658", "Mbpp/130", "Most frequent list element"),
    ("mbpp/673", "Mbpp/439", "Concatenate integer decimal representations"),
)


def structure(source: str) -> str:
    """Compare syntax, ignoring function names and positional parameter spelling.

    https://docs.python.org/3.12/library/ast.html#ast.dump
    This is a screen for similar code, not a proof of function equivalence.
    """
    tree = ast.parse(source)
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            fn.name = "function"
            names = {arg.arg: f"arg{i}" for i, arg in enumerate(fn.args.args)}
            for arg in fn.args.args:
                arg.arg = names[arg.arg]
            for node in ast.walk(fn):
                if isinstance(node, ast.Name):
                    node.id = names.get(node.id, node.id)
    return ast.dump(tree)


def maximum(values: list[int], strict: bool = True) -> tuple[int, tuple[int, ...]]:
    """Exhaust nonempty subsequences in input order, including negative values.

    https://docs.python.org/3.12/library/itertools.html#itertools.combinations
    The frozen inputs are small enough to avoid any recurrence or pruning.
    """
    ordered = lt if strict else le
    return max((prod(xs), xs) for size in range(1, len(values) + 1)
               for xs in combinations(values, size) if all(ordered(a, b) for a, b in pairwise(xs)))


def check_cases(task: dict) -> dict:
    """Keep all case positions, including agreements, and a constructive witness for each."""
    cases = []
    for i, ((values,), expected) in enumerate(zip(task["inputs"], task["expected"], strict=True)):
        best, witness = maximum(values)
        weak, _ = maximum(values, strict=False)
        cases.append(dict(index=i, expected=expected, strict=best, witness=list(witness), weak=weak))
    return dict(cases=cases, strict_exceeds=sum(c["strict"] > c["expected"] for c in cases),
                weak_exceeds=sum(c["weak"] > c["expected"] for c in cases))


def pilot_exposure(path: Path, train_ids: set[str]) -> dict | None:
    """Limit the exposure claim to rollout events in this particular pilot log."""
    ids = [row["task_id"] for row in read_jsonl(path) if row["event"] == "rollout"]
    if not ids:
        return None
    return dict(sha256=file_hash(path), rollouts=len(ids), distinct_tasks=sorted(set(ids)),
                matched_rollouts=sum(task_id in train_ids for task_id in ids))


def collect(data_dir: Path) -> dict:
    """Bind the manual findings to the exact archive used to identify them."""
    manifest = read_json(ROOT / "manifests/data.json")["files"]
    splits, files = {}, {}
    for split, source in (("train", "google-research-datasets/mbpp"), ("test", "evalplus/mbppplus-v0.2.0")):
        path = data_dir / f"{split}.jsonl"
        files[path.name] = file_hash(path)
        if files[path.name] != manifest[path.name]["sha256"]:
            raise ValueError(f"Unverified MBPP source: {path.name}")
        splits[split] = {r["id"]: (i, r) for i, r in enumerate(read_jsonl(path), 1) if r["source"] == source}
    pairs = []
    for a, b, operation in PAIRS:
        i, training = splits["train"][a]
        j, heldout = splits["test"][b]
        pairs.append(dict(train=a, test=b, train_line=i, test_line=j, operation=operation,
                          same_structure=structure(training["reference"]) == structure(heldout["reference"])))
    line, problem = splits["test"]["Mbpp/468"]
    # Bind the worked example in the prose to the first actual case.
    example = problem["inputs"][0][0]
    if f"assert max_product({example}) == {problem['expected'][0]}" not in problem["question"]:
        raise ValueError("Check the worked example in the MBPP+ prompt")
    log = Path("occam-seed17-pilot/events.jsonl")
    archive = data_dir.parent / "runs" / log
    pilot = pilot_exposure(archive if archive.exists() else runs_dir() / log, {p["train"] for p in pairs})
    return dict(files=files, public_train=len(splits["train"]), public_test=len(splits["test"]),
                pairs=pairs, pilot=pilot, product=dict(id=problem["id"], test_line=line,
                example=example, **check_cases(problem)))


def markdown(data: dict) -> str:
    """Separate prospective measurement risks from outcomes in the recorded pilot."""
    pairs, pilot, task = data["pairs"], data["pilot"], data["product"]
    first = task["cases"][0]
    exposure = ("Pilot exposure could not be verified." if pilot is None else
                f"Of {pilot['rollouts']} recorded pilot rollouts on {len(pilot['distinct_tasks'])} tasks, "
                f"{pilot['matched_rollouts']} used these training IDs.")
    table = "\n".join(f"| {r['train']} (line {r['train_line']}) | {r['test']} (line {r['test_line']}) | "
                      f"{r['operation']} | {'Yes' if r['same_structure'] else 'No'} |" for r in pairs)
    return f"""### Code task overlap and reference accuracy

Manual comparison found at least {len(pairs)} shared operations across {data['public_train']} frozen
[MBPP training tasks](https://huggingface.co/datasets/google-research-datasets/mbpp)
and {data['public_test']} [MBPP+ test tasks](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0).
The table gives lines in `train.jsonl` and `test.jsonl`. A matching syntax tree ignores function and positional parameter names.

| Train | Test | Shared operation | Matching syntax tree |
|---|---|---|---|
{table}

{exposure} Distinct task IDs and prompt hashes cannot establish semantic independence. These examples do not measure pretraining exposure or score inflation.

**{task['id']} (test line {task['test_line']})** asks for the maximum product of an increasing subsequence, with no length constraint.
Its example for `{task['example']}` expects {first['expected']}, yet `{first['witness']}` gives {first['strict']}.
A [subsequence](https://xlinux.nist.gov/dads/HTML/subsequence.html) can skip elements.
Exhaustive enumeration finds a nonempty, strictly increasing subsequence whose product exceeds the stored answer in
{task['strict_exceeds']}/{len(task['cases'])} cases. Allowing equal neighboring values raises that count to {task['weak_exceeds']}.
These are cases within one task. [EvalPlus checks](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/eval/__init__.py#L154-L201)
can reproduce a reference without establishing that it solves the stated problem.

Keep the frozen split intact. Resolve these overlaps and the conflicting reference in a prospective amendment before claiming independent held-out correctness.
"""
