"""Independent CPU reconstruction for the paused Chain Sum snapshot, amendments 005–008.

Run from the checkout with .venv/bin/python scripts/check_chain_archive.py.
Read only JSON records. Never import the training, grading or reporting code.
The report is a comparison target, never the source of a score.
"""

import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "manifests/chain"
RUNS = ROOT / "results/chain"
SECONDARY = ("prompt_concise", "prompt_occam", "accuracy", "token", "formal", "shuffled")
# Seed in millions, expressions, operands. See reports/amendment-00{5,7,8}*.
SPECS = {"pilot": (61, 8, 4), "train": (62, 256, 4), "calibration": (63, 32, 4),
         "test": (64, 256, 4), "transfer": (65, 64, 6), "sampled": (66, 2048, 4),
         "long_train": (68, 256, 8), "long_test": (69, 512, 8)}


def read(path):
    """Read one immutable record or a complete event stream."""
    text = path.read_text(encoding="utf-8")
    return list(map(json.loads, text.splitlines())) if path.suffix == ".jsonl" else json.loads(text)


def digest(value):
    """The project's canonical JSON representation, distinct from raw file hashes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def check(actual, expected, where):
    """Reject missing fields, wrong comparisons or disagreement beyond roundoff."""
    for key, value in expected.items():
        found = actual[key]
        if found == value:
            continue
        if isinstance(value, dict):
            check(found, value, f"{where}/{key}")
        elif isinstance(value, float) or (isinstance(value, list) and all(isinstance(v, float) for v in value)):
            np.testing.assert_allclose(found, value, rtol=0, atol=1e-12, err_msg=f"{where}/{key}")
        else:
            raise ValueError(f"{where}/{key}: found {found!r}, expected {value!r}")


def tasks():
    """Regenerate the expressions and arithmetic independently, including the paused pools.

    RNG order from https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py
    as shipped in https://pypi.org/project/reasoning-gym/0.1.25/ .
    """
    manifests = {}
    hashes = {"original_sha256": hashlib.sha256((DATA / "data.json").read_bytes()).hexdigest(),
              "sampling_sha256": hashlib.sha256((DATA / "sampling.json").read_bytes()).hexdigest()}
    for stem in ("data", "sampling", "longer"):
        manifest = read(DATA / f"{stem}.json")
        check(manifest, dict(version="0.1.25"), stem)
        if stem == "sampling":
            check(manifest, {"original_sha256": hashes["original_sha256"]}, stem)
        if stem == "longer":
            check(manifest, hashes, stem)
        manifests.update(manifest["files"])
    seen, pools = set(), {}
    for split, (base, count, terms) in SPECS.items():
        path = DATA / f"{split}.jsonl"
        seed = base * 1_000_000
        check(manifests[split], dict(seed=seed, terms=terms, size=count,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest()), split)
        rows = pools[split] = read(path)
        for i, task in zip(range(count), rows, strict=True):
            rng = random.Random(seed + i)
            rng.randint(terms, terms)  # Upstream samples both fixed ranges before operands.
            rng.randint(2, 2)
            total, *rest = [rng.randint(10, 99) for _ in range(terms)]
            question, lines = str(total), []
            for n in rest:
                op = rng.choice("+-")
                question += f" {op} {n}"
                result = total + n if op == "+" else total - n
                lines.append(f"{total} {op} {n} = {result}")
                total = result
            check(task, dict(id=f"chain/{split}/{i:04d}", split=split, question=question,
                  reference="\n".join(lines), answer=str(total)), task["id"])
            if question in seen:
                raise ValueError(f"Duplicate expression {question}")
            seen.add(question)
    return pools


def grade(task, text, stop):
    """Check equations around each equality, independent of the final submission."""
    text = text.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").replace("−", "-")
    prefix, _, suffix = text.rpartition("<answer>")
    answer = suffix.strip().removesuffix("</answer>").strip()
    valid = (stop == "eos" and suffix.strip().endswith("</answer>")
             and not re.search(r"</?answer\b", prefix, re.I)
             and re.fullmatch(r"[+-]?[0-9]+", answer) is not None)
    target = int(task["answer"])
    halves = text.split("=")
    expected = task["reference"].splitlines()
    complete = stop == "eos" and len(halves) == len(expected) + 1
    for i, line in enumerate(expected):
        if not complete:
            break
        left = re.search(r"(?<![+\-.\d])([+-]?\d+)\s*([-+])\s*(\d+)\s*$", halves[i])
        right = re.match(r"\s*([+-]?\d+)(?!\d|\.\d)", halves[i + 1])
        complete = bool(left and right and
                        f"{int(left[1])} {left[2]} {int(left[3])} = {int(right[1])}" == line)
    numbers = re.findall(r"(?<![\d.])[+-]?\d+(?!\d|\.\d)", text)
    return valid, valid and int(answer) == target, complete, bool(numbers and int(numbers[-1]) == target)


def verify(row, task):
    """Match every score and stored target to independently reproduced arithmetic."""
    valid, correct, steps, last = grade(task, row["trace"], row["stop"])
    check(row, dict(task_id=task["id"], target=task["answer"], question=task["question"],
                    submitted=valid, correct=correct, proof=correct and steps, last_integer=last),
          f"{row['arm']}/{task['id']}")
    return int(steps)


def exact(wins, losses):
    """Exact two-sided binomial test on discordant pairs, with registered p=1 for zero.

    https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
    """
    n = wins + losses
    return sum(math.comb(n, k) for k in range(n + 1)
               if abs(2*k - n) >= abs(wins - losses)) / 2**n


def batch(values):
    """Amendment 007 uses batch means with sample variance and a fixed 1.96 multiplier."""
    averages = values.reshape(-1, 8).mean(axis=1)
    se = float(averages.std(ddof=1) / math.sqrt(len(averages)))
    mean = float(averages.mean())
    return dict(batches=len(averages), se=se, ci=[mean - 1.96*se, mean + 1.96*se], degenerate=se == 0)


def wilson(values):
    """Solve the score-test quadratic. https://doi.org/10.1080/01621459.1927.10502953"""
    n, k = len(values), sum(map(int, values))
    z2 = statistics.NormalDist().inv_cdf(0.975)**2
    roots = np.roots([n + z2, -(2*k + z2), k*k/n])
    return dict(ci=sorted(roots.tolist()))


def compare(rows, left, right, split, infer=True):
    """Use task-paired differences in manifest order. No resampling for seed checks."""
    a, b = rows[left], rows[right]
    delta = np.array([x["correct"] - y["correct"] for x, y in zip(a, b, strict=True)])
    wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
    counts = dict(same_text=sum(x["trace"] == y["trace"] for x, y in zip(a, b)))
    for key, loser, diff in (("wins", b, 1), ("losses", a, -1)):
        misses = [item for item, d in zip(loser, delta) if d == diff]
        counts[key + "_missing"] = sum(not r["submitted"] for r in misses)
        counts[key + "_wrong"] = sum(r["submitted"] for r in misses)
        counts[key + "_loose"] = sum(r["last_integer"] for r in misses)
    stats = dict(wins=wins, losses=losses, difference=float(delta.mean()), discordant=counts)
    if not infer:
        return stats
    if split == "sampled":
        return stats | batch(delta)
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    indices = np.random.default_rng(1997).integers(len(delta), size=(10_000, len(delta)))
    draws = delta[indices].mean(axis=1)
    return stats | dict(ci=np.percentile(draws, [2.5, 97.5]).tolist(),
                        degenerate=bool(draws.min() == draws.max()), p=exact(wins, losses))


def training(pools):
    """Match within-seed task sequences and logged starting hashes, without loading weights."""
    starts, runs = {}, {}
    pilot = read(RUNS / "pilot/status.json")
    selected = max(n for n in (64, 128) if n * pilot["seconds"] / pilot["steps"] <= 7200)
    check(read(DATA / "budget.json"), dict(updates=selected, pilot=pilot), "budget")
    for path in sorted(RUNS.glob("*/events.jsonl")):
        arm = path.parent.name
        seed = int(arm.split("_")[1]) if "_" in arm else 17
        status = read(path.parent / "status.json")
        receipt = read(DATA / arm / "published.json")
        check(receipt, dict(arm=arm, seed=seed, complete=True, pilot=arm == "pilot",
                            adapter_hash=status["adapter_hash"]), arm)
        count = 8 if arm == "pilot" else selected
        check(status, dict(complete=True, seed=seed, steps=count), arm)
        tasks_by_id = {t["id"]: t for t in pools["pilot" if arm == "pilot" else "train"]}
        rows = [r for r in read(path) if r["event"] == "rollout"]
        order = [r["task_id"] for r in rows[::4]]
        if len(set(order)) != count or len(rows) != 4*count:
            raise ValueError(f"{arm}: wrong count or repeated training question")
        for i, row in enumerate(rows):
            check(row, dict(step=i//4, sample=i % 4, seed=seed), arm)
            verify(row, tasks_by_id[order[i//4]])
        runs[arm] = dict(seed=seed, n=len(rows), correct=sum(r["correct"] for r in rows),
                         proof=sum(r["proof"] for r in rows), order_sha256=digest(order),
                         initialization=status["initialization"])
        if arm != "pilot":
            identity = (order, status["initialization"])
            if starts.setdefault(seed, identity) != identity:
                raise ValueError(f"{arm}: unmatched start or order")
    return runs


def panel(arm, split, items):
    """Check all complete batches against their manifests, prompts, examples and score fields."""
    path = RUNS / arm
    rows = read(path / f"{split}.jsonl")
    sampled = split == "sampled"
    stream = "sampling" if sampled else "evaluation"
    prompts = {e["messages"][0][-1]["content"]: e for e in read(path / f"{stream}.jsonl")
               if e["event"] == "llm_prompt"}
    messages, equations = [], []
    for i, (row, task) in enumerate(zip(rows, items, strict=True)):
        where = f"{arm}/{task['id']}"
        prompt = prompts[items[i - i % 8]["question"]]
        message = prompt["messages"][i % 8]
        messages.append(message)
        check(message[-1], dict(role="user", content=task["question"]), where)
        check(prompt, dict(sample=sampled, thinking=False, width=max(map(len, prompt["prompt_ids"]))), where)
        check(row, dict(arm=arm, split=split, tokens=len(row["completion_ids"]),
                        prompt_ids=prompt["prompt_ids"][i % 8]), where)
        ids, eos = row["completion_ids"], set(prompt["eos_token_ids"])
        end = ids[-1] in eos
        used = prompt["width"] + len(ids)
        if eos.intersection(ids[:-1]) or used > 3584 or (not end and used != 3584):
            raise ValueError(f"{where}: stopping boundary or padding")
        check(row, dict(stop="eos" if end else "context"), where)
        if sampled:
            settings = dict(draw_seed=67_000_000 + i//8, temperature=1., top_k=20, top_p=.95)
            check(row, settings, where)
            check(prompt, settings, where)
        equations.append(verify(row, task))
    receipt = read(DATA / arm / "published.json")
    meta = read(path / f"{split}.json")
    revisions = read(DATA.parent / "revisions.json")["revisions"]
    check(meta, dict(arm=arm, split=split, rows_hash=digest(rows), n=len(items),
                     revision=revisions["Qwen/Qwen3.5-0.8B"],
                     data=hashlib.sha256((DATA / f"{split}.jsonl").read_bytes()).hexdigest(),
                     model=receipt.get("adapter_hash", "Qwen/Qwen3.5-0.8B"), seed=receipt["seed"],
                     config_hash=receipt["config_hash"], prompt_hash=digest(messages)), f"{arm}/{split}")
    counts = {k: sum(row[k] for row in rows) for k in ("submitted", "correct", "proof", "last_integer")}
    answers = np.array([row["correct"] for row in rows])
    summary = dict(n=len(items), exhausted=sum(r["stop"] != "eos" for r in rows),
                   tokens=statistics.mean(r["tokens"] for r in rows), **counts)
    summary.update(batch(answers) if sampled else wilson(answers))
    return rows, summary, sum(equations)


def displayed_total(rows, tasks):
    """Reconstruct the post hoc alternative independently from the verified reference lines."""
    added_ids, accepted = {}, {}
    for arm, items in rows.items():
        added_ids[arm], accepted[arm] = [], []
        for row, task in zip(items, tasks, strict=True):
            text = row["trace"].strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
            expected = ["$" + x + "$" for x in [*task["reference"].splitlines(), task["answer"]]]
            alternate = row["stop"] == "eos" and list(filter(None, map(str.strip, text.splitlines()))) == expected
            if alternate and not row["correct"]:
                added_ids[arm].append(task["id"])
            accepted[arm].append(int(alternate or row["correct"]))
    paired = {}
    for arm, values in accepted.items():
        if arm != "occam":
            diff = np.subtract(accepted["occam"], values)
            paired[arm] = dict(wins=int(sum(diff > 0)), losses=int(sum(diff < 0)),
                               difference=float(diff.mean()), **batch(diff))
    return dict(counts={a: sum(values) for a, values in accepted.items()}, paired=paired, added_ids=added_ids)


def audit():
    """Compare separately reconstructed answers, steps and estimates with both publications."""
    pools = tasks()
    runs = training(pools)
    panels, comparisons, extra, sensitivity, equations = {}, {}, {}, {}, {}
    # Check every display copy. Extra diagnostic labels may be attached by the UI.
    publications = {path.name: read(path) for path in (RUNS / "summary.json", ROOT / "site/chain.json")}
    fields = ("task_id", "question", "target", "trace", "correct", "proof", "submitted", "stop", "tokens")
    calibration, _, _ = panel("prompt_ordinary", "calibration", pools["calibration"])
    scales = {arm: statistics.median(r[field] for r in calibration if r[field] > 0)
              for arm, field in (("token", "tokens"), ("formal", "formal_length"))}
    check(read(DATA / "normalizers.json"), dict(**scales, rows_hash=digest(calibration)), "scales")
    sampled = ("occam", "prompt_ordinary", "accuracy", "steps")
    greedy = (*sampled, "token", "formal", "shuffled", "prompt_concise", "prompt_occam",
              *(f"{name}_{seed}" for seed in (29, 43) for name in ("occam", "accuracy", "steps")))
    if runs.keys() != ({"pilot", *greedy} - {"prompt_ordinary", "prompt_concise", "prompt_occam"}):
        raise ValueError("Unexpected training set for this paused archive")
    for split in ("test", "transfer", "sampled"):
        rows, panels[split], equations[split] = {}, {}, {}
        for arm in sampled if split == "sampled" else greedy:
            rows[arm], panels[split][arm], equations[split][arm] = panel(arm, split, pools[split])
            for name, published in publications.items():
                for example, row in zip(published["examples"][split][arm], rows[arm], strict=True):
                    check(example, {k: row[k] for k in fields}, f"{name}/{arm}/{row['task_id']}")
        if split == "sampled":
            displayed = displayed_total(rows, pools[split])
        controls = sampled[1:] if split == "sampled" else ("prompt_ordinary", *SECONDARY)
        paired = comparisons[split] = {arm: compare(rows, "occam", arm, split) for arm in controls}
        if split == "test":
            # Holm (1979), https://www.jstor.org/stable/4615733 . Only the registered family.
            adjusted = 0.
            for rank, arm in enumerate(sorted(SECONDARY, key=lambda a: paired[a]["p"])):
                adjusted = min(1., max(adjusted, (len(SECONDARY) - rank)*paired[arm]["p"]))
                paired[arm]["adjusted"] = adjusted
        if split != "sampled":
            extra[split] = {}
            for seed in (17, 29, 43):
                suffix = "" if seed == 17 else f"_{seed}"
                left = "occam" + suffix
                for name in ("prompt_ordinary", "accuracy", "steps"):
                    right = name if name == "prompt_ordinary" else name + suffix
                    outcome = compare(rows, left, right, split, infer=False)
                    sensitivity.setdefault(str(seed), {}).setdefault(name, {})[split] = outcome["difference"]
                    if seed != 17 or right not in paired:
                        extra[split].setdefault(left, {})[right] = outcome
    if list(RUNS.glob("*/long_test.jsonl")):
        raise ValueError("Later eight-term outcomes require extending this dated audit")
    report = dict(panels=panels, comparisons=comparisons, extra_pairs=extra, sensitivity=sensitivity,
                  post_hoc_displayed_total=displayed)
    for name, published in publications.items():
        check(published, report, name)
        check(published["training"], {a: {k: r[k] for k in ("n", "correct", "proof")}
                                     for a, r in runs.items()}, "training")
        if published["panels"]["long_test"] or published["comparisons"]["long_test"]:
            raise ValueError("Unfinished experiment has a published endpoint")
    return dict(expressions={k: len(v) for k, v in pools.items()}, training=runs,
                evaluation_rows=sum(v["n"] for p in panels.values() for v in p.values()),
                calibration_rows=len(calibration), calibration_scales=scales,
                training_rows=sum(r["n"] for r in runs.values()), **report,
                diagnostic_equations_regardless_of_final_answer=equations,
                diagnostic_scope="Post hoc checks on archived completions only. No eight-term endpoint.")


if __name__ == "__main__":
    result = audit()
    destination = ROOT / "results/audit/chain.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified {result['evaluation_rows']} evaluation, {result['calibration_rows']} calibration "
          f"and {result['training_rows']} training records against the paused archive.")
