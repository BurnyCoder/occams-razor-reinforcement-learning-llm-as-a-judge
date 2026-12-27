"""Reconstruct the original study checks from frozen files with Python's standard library.

Run with the path to the artifact snapshot containing frozen-data/ and operations/.
The local project layout data/ and runs/operations/ is also accepted. This script
imports no model, reward, grading, reporting or earlier review code.
"""
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
RATINGS = {"assumptions", "concepts", "steps", "clarity"}


def read(path):
    """Read UTF-8 data without treating embedded Unicode separators as line breaks."""
    return json.loads(path.read_bytes())


def lines(path):
    """Retain the archived order for matching each output to its prompt."""
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def digest(value):
    """Replicate the manifest serialization, including the quotes on JSON strings."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def check(condition, label):
    """Fail on disagreement even with Python optimization enabled."""
    if not condition:
        raise ValueError(f"Evidence mismatch: {label}")


def splits(folder):
    """Match every declared task and check exact normalized repeats across all splits."""
    manifest = read(ROOT / "manifests/data.json")
    declared = {r["id"]: r for r in manifest["tasks"]}
    tasks, hashes, counts = {}, set(), {}
    for file, spec in manifest["files"].items():
        path = folder / file
        rows = lines(path)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"], file)
        check(len(rows) == spec["count"], file)
        counts[path.stem] = Counter(t["source"] + "/" + t["domain"] for t in rows)
        for task in rows:
            key = task["id"]
            normalized = " ".join(re.sub("solve_[0-9]+", "solve", task["question"]).split()).lower()
            qhash = digest(normalized)
            check(qhash not in hashes and key not in tasks and task["split"] == path.stem, key)
            check(all(task.get(field, qhash) == value for field, value in declared[key].items()), key)
            tasks[key] = task
            hashes.add(qhash)
    check(len(tasks) == len(manifest["tasks"]), "frozen task population")
    families = {s: {t["family"] for t in tasks.values() if t["split"] == s} for s in counts}
    check(families["ood"].isdisjoint(families["train"]), "held-out family labels")
    return tasks, dict(counts=counts, unique_ids=len(tasks), unique_questions=len(hashes),
                       families={s: len(v) for s, v in families.items()})


def parse(trace):
    """Reconstruct the typed judgment from the raw completion after transport removal."""
    text = re.sub(r"<\|im_end\|>|<\|endoftext\|>|<\|end\|>|<end_of_turn>|<turn\|>", "", trace)
    try:
        row = json.loads(text)
    except ValueError:
        return None
    if not isinstance(row, dict) or set(row) != RATINGS | {"adequate", "missing", "rationale"}:
        return None
    if any(type(row[k]) is not int or not 0 <= row[k] <= 4 for k in RATINGS):
        return None
    if type(row["adequate"]) is not bool or not isinstance(row["rationale"], str):
        return None
    if not isinstance(row["missing"], list) or not all(isinstance(s, str) for s in row["missing"]):
        return None
    return None if row["adequate"] and row["missing"] else row


def check_wilson(bounds, k, n):
    """Wilson (1927), https://doi.org/10.1080/01621459.1927.10502953."""
    z = NormalDist().inv_cdf(.975)
    half = z * math.sqrt(k * (1 - k/n) + z*z/4)
    for sign, value in zip((-1, 1), bounds, strict=True):
        check(math.isclose(value, (k + z*z/2 + sign * half)/(n + z*z), abs_tol=1e-14), "Wilson interval")


def qualification(folder):
    """Include incomplete operations, but never combine them with completed retries."""
    attempts, completed = {}, {}
    records = {r["audit_hash"]: r for r in map(read, (ROOT / "results/judge-audits").glob("*.json"))}
    for path in sorted(folder.glob("*-qualify.jsonl")):
        events = lines(path)
        prompts = [e["messages"] for e in events if e["event"] == "llm_prompt"]
        outputs = [parse(e["trace"]) for e in events if e["event"] == "llm_output"]
        attempts[path.name] = {"prompts": len(prompts), "outputs": len(outputs), "end": events[-1]["event"]}
        for end in (e for e in events if e["event"] == "judge_audit_complete"):
            record = records[end["audit_hash"]]
            tests = read(ROOT / record.get("audit_file", "configs/judge-audit.json"))
            check(digest(tests) == record["audit_hash"], path.name)
            cases = [(p, p[k]) for p in tests["pairs"] for k in ("better", "worse")]
            cases += [(p, p["trace"]) for p in tests["omissions"]]
            for (case, candidate), messages in zip(cases, prompts, strict=True):
                check(digest(messages[0]["content"]) == record["prompt_hash"], path.name)
                payload = json.loads(messages[1]["content"])
                check((payload["problem"], payload["candidate_full_trace"], payload["reference"]) ==
                      (case["question"], candidate, case["reference"]), path.name)
            stored = [r[k] for r in record["rows"] for k in ("better", "worse", "judgment") if k in r]
            check(outputs == stored and len(outputs) == len(cases), path.name)
            n, m = len(tests["pairs"]), len(tests["omissions"])
            wins = sum(1 for a, b in zip(outputs[:2*n:2], outputs[1:2*n:2], strict=True)
                       if a and b and a["adequate"] and sum(a[k] - b[k] for k in RATINGS) > 0)
            rejected = sum(1 for r in outputs[2*n:] if r and not r["adequate"])
            check_wilson(record["dominance_ci95"], wins, n)
            check_wilson(record["omission_ci95"], rejected, m)
            values = dict(wins=wins, rejected=rejected, pair_count=n, omission_count=m,
                          invalid=outputs.count(None), passed=wins/n >= .8 and rejected/m >= .9)
            check(all(record[k] == end[k] == v for k, v in values.items()), path.name)
            completed[path.name] = values | {"preferred_shorter": sum(
                len(p["better"]) < len(p["worse"]) for p in tests["pairs"])}
    check(len(completed) == len(records), "qualification logs")
    return dict(attempts=attempts, completed=completed)


def pilot(tasks):
    """Verify truncation, syntax, reward and optimizer observations on recorded outputs."""
    events = lines(ROOT / "results/runtime/occam-pilot-thinking-events.jsonl")
    grouped = {kind: [e for e in events if e["event"] == kind]
               for kind in ("llm_prompt", "llm_output", "rollout", "optimizer_step", "training_metrics")}
    status = read(ROOT / "results/runtime/occam-pilot-thinking-status.json")
    cfg = read(ROOT / "configs/experiment.json")
    rows = grouped["rollout"]
    for prompt, output, r in zip(grouped["llm_prompt"], grouped["llm_output"], rows, strict=True):
        key = r["task_id"]
        check(prompt["messages"][-1]["content"] == tasks[key]["question"] and tasks[key]["split"] == "train", key)
        check(output["trace"] == r["trace"] and prompt["thinking"], key)
        check(len(output["completion_ids"]) == r["tokens"] == cfg["max_completion_tokens"], key)
        check(set(output["completion_ids"]).isdisjoint(prompt["eos_token_ids"]) and r["truncated"], key)
        tag = "code" if r["domain"] == "code" else "answer"
        regions = re.findall(f"<{tag}>(.*?)</{tag}>", r["trace"], re.S | re.I)
        if len(regions) == 1:
            check(tag == "answer" and not re.match(r"[+\-−]?(?:\d|\.\d)", regions[0].strip()), key)
        check(not r["correct"] and not r["verifier"]["correct"] and not r["judgment"] and r["reward"] == 0, key)
    steps = len(grouped["optimizer_step"])
    gradients = [e["grad_norm"] for e in grouped["training_metrics"] if "grad_norm" in e]
    check(status["pilot"] and status["steps"] == steps == len(gradients) and not any(gradients), "steps")
    check(Counter(r["step"] for r in rows) == dict.fromkeys(range(steps), cfg["group_size"]), "groups")
    return dict(rollouts=len(rows), groups=steps, tasks=len({r["task_id"] for r in rows}),
                by_domain=Counter(r["domain"] for r in rows), reasons=Counter(r["verifier"]["reason"] for r in rows),
                truncated=sum(r["truncated"] for r in rows), reward_sum=sum(r["reward"] for r in rows),
                grad_norms=gradients, changed_tensors_as_logged=status["changed_parameter_tensors"])


def physics(tasks):
    """Independent SI substitutions from the immutable tasks and their source solutions.

    Equations and missing premises are documented in the accompanying dated report.
    """
    with (ROOT / "configs/physics-review.psv").open(encoding="utf-8") as file:
        rulings = {r["key"]: r for r in csv.DictReader(file, delimiter="|")}
    ug = {("M" if "Mechanics" in key else "E") + key.split("/")[-1]: task
          for key, task in tasks.items() if task["source"] == "UGPhysics/ugphysics"}
    check(ug.keys() == rulings.keys(), "ruling coverage")
    blocked = sorted(k for k, r in rulings.items() if r["review"].startswith("!"))
    eps = 8.85e-12  # The source solutions use this rounded permittivity.
    values = {
        "E21": 4 * math.pi * eps * .01 * 100,
        "E63": (1.11e-11)**2 / (8 * math.pi * eps) * (1/.001 - 1/.01),
        "E93": .5 * 4 * math.pi * 1e-7 * 1000**2 * math.pi * .1**2 / 2 * 2000**2,
        "M1745": math.pi * 1000 * 9.8 * .5 * .001**4 / (8 * .001),
        "M2324": ((4.13e5 - 1.72e5)/15 - 930 * 9.8) * 930 * math.pi * .0127**4 / (8 * .148),
    }
    discrepancies = {}
    for key, value in values.items():
        label = float(Fraction(ug[key]["answer"]))
        tolerance = float(rulings[key]["rounding_increment"]) / 2
        check(key in blocked and abs(value - label) > tolerance, key)
        discrepancies[key] = dict(SI=value, label_SI=label, half_increment=tolerance, unit=rulings[key]["unit"])
    return dict(targets=len(ug), disputed=len(blocked), disputed_keys=blocked, substitutions=discrepancies,
                M2331_reynolds=2 * 920 * 1.5 / (math.pi * float(Fraction(ug["M2331"]["answer"])) * .19),
                M2611_peak_and_end_seconds=[.5/24, 1/24])


if __name__ == "__main__":
    archive = Path(sys.argv[1])
    tasks, summary = splits(archive / ("frozen-data" if (archive / "frozen-data").exists() else "data"))
    operations = archive / ("operations" if (archive / "operations").exists() else "runs/operations")
    result = dict(splits=summary, qualification=qualification(operations), pilot=pilot(tasks), physics=physics(tasks))
    out = ROOT / "results/audit/original.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
