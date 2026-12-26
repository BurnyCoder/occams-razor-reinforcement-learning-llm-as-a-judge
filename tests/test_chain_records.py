"""Post hoc cross-check of frozen arithmetic evidence without importing the scorer.

This audits the actual records. Alternate mathematically correct presentations
may fall outside both the benchmark format and this independent implementation.
"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "manifests/chain"
RESULTS = ROOT / "results/chain"
PANELS = ("test", "transfer", "sampled", "long_test")
STOPS = {"<|im_end|>": 248046, "<|endoftext|>": 248044}


def records(path):
    """Read each line independently to expose missing or duplicate rows."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def arithmetic(task):
    """Check all prefix sums directly, independently of adjacent recurrence.

    https://docs.python.org/3.12/library/functions.html#sum
    """
    expression = task["question"].replace(" ", "")
    terms = re.findall(r"[+-]?[0-9]+", expression)
    assert "".join(terms) == expression
    values = list(map(int, terms))
    totals = [sum(values[:i+1]) for i in range(len(values))]
    assert str(totals[-1]) == task["answer"]
    expected = [f"{totals[i-1]}{terms[i]}={totals[i]}" for i in range(1, len(terms))]
    assert expected == task["reference"].replace(" ", "").splitlines()
    return tuple(sorted(values))


def test_frozen_expressions_have_no_reordered_duplicates():
    """Retain signs and multiplicity, discarding the order of the terms."""
    signatures, identifiers = {}, set()
    for split in (*PANELS, "pilot", "train", "calibration", "long_train"):
        for task in records(SPLITS / f"{split}.jsonl"):
            signature = arithmetic(task)
            assert task["split"] == split and task["id"] not in identifiers
            assert signature not in signatures, (signatures.get(signature), task["id"])
            signatures[signature] = task["id"]
            identifiers.add(task["id"])
    print(f"Checked {len(identifiers)} IDs, prefix sums and signed multisets")


def test_terminal_answer_and_equations_are_separate():
    """Make sure the second implementation can catch a false equality."""
    task = dict(answer="30", reference="42 - 12 = 30")
    stop = "<|im_end|>"
    tag = "<answer>30</answer>"
    assert verdict(task, "$42 - 12 = 31$" + tag + stop) == (True, True, False)
    assert verdict(task, "$42 - 12 = 30$" + tag + stop) == (True, True, True)
    assert verdict(task, "$42 - 12 = 30$" + tag + tag + stop) == (False, False, True)
    assert verdict(task, "$42 - 12 = 30$" + tag) == (False, False, False)


def verdict(task, text):
    """Partition literal tags and reference equations, retaining line boundaries.

    https://docs.python.org/3.12/library/stdtypes.html#str.partition
    """
    stop = next((token for token in STOPS if text.endswith(token)), None)
    if not stop:
        return False, False, False
    text = text.removesuffix(stop).rstrip().replace("−", "-")
    prefix, opening, tail = text.partition("<answer>")
    answer = tail.removesuffix("</answer>").strip()
    submitted = bool(opening and tail.endswith("</answer>") and re.fullmatch(r"[+-]?[0-9]+", answer)
                     and "<answer" not in prefix.lower() and "</answer" not in prefix.lower())
    correct = submitted and int(answer) == int(task["answer"])
    remainder = text.replace(" ", "").replace("\t", "")
    equations = task["reference"].replace(" ", "").splitlines()
    complete = remainder.count("=") == len(equations)
    for equality in equations:
        before, found, remainder = remainder.partition(equality)
        if (not found or before.endswith(tuple("0123456789.+-")) or
                remainder.startswith(tuple("0123456789")) or re.match(r"\.\d", remainder)):
            complete = False
            break
    return submitted, correct, complete


def check_row(task, row):
    """Validate termination, exact numbers and the two step endpoints independently."""
    assert (row["question"], row["target"]) == (task["question"], task["answer"])
    stop = next((v for k, v in STOPS.items() if row["trace"].endswith(k)), None)
    assert row["stop"] == ("context" if stop is None else "eos")
    if "completion_ids" in row:
        ids = row["completion_ids"]
        assert row["tokens"] == len(ids) and len(ids) + len(row["prompt_ids"]) <= 3584
        assert not set(ids[:-1]).intersection(STOPS.values())
        assert ids[-1] == stop if stop is not None else ids[-1] not in STOPS.values()
    submitted, correct, complete = verdict(task, row["trace"])
    assert row["submitted"] == submitted and row["correct"] == correct
    assert row["proof"] == (correct and complete), (task["id"], row["trace"][:300])
    if task["split"] == "long_test":
        assert row["equations"] == complete


def test_committed_responses_and_totals():
    """Check all available panels in frozen order, then reconcile the published totals."""
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    total = contexts = 0
    for split in (*PANELS, "calibration", "train", "pilot", "long_train"):
        tasks = {r["id"]: r for r in records(SPLITS / f"{split}.jsonl")}
        training = split in {"train", "pilot", "long_train"}
        logs = list(RESULTS.glob("*/events.jsonl" if training else f"*/{split}.jsonl"))
        if split in PANELS:
            assert {p.parent.name for p in logs} == set(summary["panels"][split])
        for path in logs:
            arm = path.parent.name
            if training:
                pool = "long_train" if arm.startswith("long_") else "pilot" if arm == "pilot" else "train"
                if pool != split:
                    continue
            rows = [r for r in records(path) if not training or r["event"] == "rollout"]
            if not training:
                assert [r["task_id"] for r in rows] == list(tasks)
            for row in rows:
                check_row(tasks[row["task_id"]], row)
                total += 1
                contexts += row["stop"] == "context"
            if split != "calibration":
                stats = summary["training"][arm] if training else summary["panels"][split][arm]
                assert len(rows) == stats["n"]
                for key in ("correct", "submitted", "proof", "equations"):
                    if key in stats:
                        assert sum(r[key] for r in rows) == stats[key]
    print(f"Checked {total} responses with {contexts} context failures")


def test_published_pair_counts_from_sets_of_successful_task_ids():
    """Reconstruct discordances without relying on row positions or importing analysis."""
    data = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    for split in PANELS:
        rows = {arm: {r["task_id"]: r for r in records(RESULTS / arm / f"{split}.jsonl")}
                for arm in data["panels"][split]}
        key = "equations" if split == "long_test" else "correct"
        solved = {arm: {i for i, r in panel.items() if r[key]} for arm, panel in rows.items()}
        focal = "long_occam" if split == "long_test" else "occam"
        groups = [(focal, data["comparisons"][split]), *data["extra_pairs"].get(split, {}).items()]
        for ref, pairs in groups:
            for other, result in pairs.items():
                assert rows[ref].keys() == rows[other].keys()
                wins, losses = solved[ref] - solved[other], solved[other] - solved[ref]
                assert (result["wins"], result["losses"]) == (len(wins), len(losses))
                assert result["difference"] == (len(wins) - len(losses)) / len(rows[ref])
                if key == "correct":
                    d = result["discordant"]
                    for side, ids, loser in (("wins", wins, other), ("losses", losses, ref)):
                        wrong = sum(rows[loser][i]["submitted"] for i in ids)
                        assert d[side+"_wrong"] == wrong and d[side+"_missing"] == len(ids)-wrong
                        assert d[side+"_loose"] == sum(rows[loser][i]["last_integer"] for i in ids)
