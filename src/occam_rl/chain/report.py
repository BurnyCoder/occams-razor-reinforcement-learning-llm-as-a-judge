"""Reproduce every benchmark table from raw committed traces without running a model."""

import json
import shutil
import statistics

from ..io import ROOT, digest, file_hash, read_json, read_jsonl, write_json
from ..schema import PROMPT_ARMS
from ..statistics import holm, wilson
from .analysis import compare, optimization
from .data import MANIFEST, messages, tasks_for, score
from .study import directory

RESULTS = ROOT / "results/chain"
NAMES = {"pilot": "Pilot", "occam": "Occam", "prompt_ordinary": "Unchanged",
         "prompt_concise": "Concise", "prompt_occam": "Full rubric", "accuracy": "Correctness",
         "token": "Token length", "formal": "Formal length", "shuffled": "Shuffled"}


def write_rows(path, rows):
    """Keep compact derived logs in Git and full token streams in the Hub archive."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")


def collect(cfg, arm):
    """Export only completed, identity-checked phases, never live partial batches."""
    run, target = directory(arm), RESULTS / arm
    target.mkdir(parents=True, exist_ok=True)
    if arm not in PROMPT_ARMS:
        status = read_json(run / "status.json")
        identity = read_json(run / "run.json")
        if (not status["complete"] or status["fingerprint"] != identity["fingerprint"]
                or identity["config"] != cfg or status["study"] != "chain"):
            raise ValueError("Incomplete or mismatched run")
        for name in ("run.json", "status.json"):
            shutil.copyfile(run / name, target / name)
        events = read_jsonl(run / "events.jsonl")
        write_rows(target / "events.jsonl", [e for e in events if e["event"] not in
                   {"llm_stream", "batch_tokens", "gpu_peak", "llm_prompt", "llm_output"}])
    for path in run.glob("eval-*/complete.json"):
        split = path.parent.name.removeprefix("eval-")
        rows = [r for f in sorted(path.parent.glob("batch-*.json")) for r in read_json(f)]
        if digest(rows) != read_json(path)["rows_hash"]:
            raise ValueError("Evaluation changed after completion")
        write_rows(target / f"{split}.jsonl", rows)
        shutil.copyfile(path, target / f"{split}.json")


def panel(cfg, arm, split):
    """Check all identities, source expressions, oracle results and paired task IDs."""
    manifest = read_json(RESULTS / arm / f"{split}.json")
    rows = read_jsonl(RESULTS / arm / f"{split}.jsonl")
    tasks = tasks_for(cfg, split)
    weights = cfg["policy"] if arm in PROMPT_ARMS else read_json(RESULTS / arm / "status.json")["adapter_hash"]
    if (manifest["arm"] != arm or manifest["split"] != split or manifest["config_hash"] != digest(cfg)
            or manifest["model"] != weights or manifest["data"] != file_hash(MANIFEST / f"{split}.jsonl")
            or manifest["rows_hash"] != digest(rows) or manifest["n"] != len(tasks)
            or manifest["prompt_hash"] != digest([messages(t, arm) for t in tasks])
            or manifest["revision"] != read_json(ROOT / "manifests/revisions.json")["revisions"][cfg["policy"]]):
        raise ValueError("Panel provenance mismatch")
    for t, r in zip(tasks, rows, strict=True):
        grade = score(t, r["trace"], r["stop"])
        if ((r["task_id"], r["arm"], r["question"], r["target"], r["split"]) !=
                (t.id, arm, t.question, t.answer, split) or any(r[k] != v for k, v in grade.items())):
            raise ValueError(f"Unreproducible evaluation {arm}/{t.id}")
    return rows


def summarize_training(cfg, arm):
    """Recheck group structure and identify the first genuine training signal."""
    status = read_json(RESULTS / arm / "status.json")
    events = read_jsonl(RESULTS / arm / "events.jsonl")
    groups = [e for e in events if e["event"] == "group"]
    metrics = [e for e in events if e["event"] == "training_metrics" and "grad_norm" in e]
    samples = [e for e in events if e["event"] == "rollout"]
    steps = status["steps"]
    if ([e["step"] for e in groups] != list(range(steps)) or len(samples) != steps*cfg["group_size"]
            or [e["step"] for e in metrics] != list(range(1, steps+1))
            or optimization(groups, metrics, status["changed_parameter_tensors"]) != status["optimization"]):
        raise ValueError(f"Invalid training trajectory for {arm}")
    tasks = {t.id: t for t in tasks_for(cfg, "pilot" if arm == "pilot" else "train")}
    for row in samples:
        task = tasks[row["task_id"]]
        grade = score(task, row["trace"], row["stop"])
        if (row["task_id"] != groups[row["step"]]["task_id"] or any(row[k] != v for k, v in grade.items())
                or row["reward"] > row["correct"] and not row["proof"]):
            raise ValueError(f"Invalid grade for {task.id}")
    stats = dict(status=status, groups=groups, metrics=metrics, n=len(samples),
                 correct=sum(r["correct"] for r in samples), proof=sum(r["proof"] for r in samples),
                 judged=sum(r["judged"] for r in samples), invalid=sum(r["judged"] and not r["judgment"] for r in samples),
                 rewarded=sum(r["reward"] > 1 for r in samples), exhausted=sum(r["stop"] != "eos" for r in samples),
                 variable=sum(g["reward_spread"] > 0 for g in groups),
                 mixed=sum(0 < g["accuracy"] < 1 for g in groups),
                 bonus=sum(g["bonus_spread"] > 0 for g in groups),
                 among_correct=sum(g["correct_spread"] for g in groups),
                 positive=sum(m["grad_norm"] > 0 for m in metrics), example=samples[0])
    return stats


def snapshot(cfg):
    """Use complete panels only, with all missing comparisons explicitly pending."""
    data = {"names": NAMES, "training": {}, "panels": {}, "comparisons": {}, "examples": {}}
    for arm in NAMES:
        if (RESULTS / arm / "status.json").exists():
            data["training"][arm] = summarize_training(cfg, arm)
    if "occam" in data["training"]:
        base = data["training"]["occam"]
        for arm, run in data["training"].items():
            if arm == "pilot":
                continue
            if (run["status"]["initialization"] != base["status"]["initialization"] or
                    [g["task_id"] for g in run["groups"]] != [g["task_id"] for g in base["groups"]]):
                raise ValueError(f"Unmatched training initialization or question order in {arm}")
    for split in ("test", "transfer"):
        records, summaries, comparisons = {}, {}, {}
        for arm in NAMES:
            if not (RESULTS / arm / f"{split}.json").exists():
                continue
            rows = records[arm] = panel(cfg, arm, split)
            counts = {k: sum(r[k] for r in rows) for k in ("correct", "proof", "submitted", "last_integer", "repeated")}
            summaries[arm] = dict(n=len(rows), **counts, ci=wilson(counts["correct"], len(rows)),
                tokens=statistics.mean(r["tokens"] for r in rows), exhausted=sum(r["stop"] != "eos" for r in rows))
        if "occam" in records:
            comparisons = {a: compare(records["occam"], rows) for a, rows in records.items() if a != "occam"}
            secondary = [a for a in NAMES if a not in ("pilot", "occam", "prompt_ordinary")]
            if split == "test":
                for a, p in zip(secondary, holm([comparisons.get(a, {}).get("p", 1.) for a in secondary])):
                    if a in comparisons:
                        comparisons[a]["adjusted"] = p
        data["panels"][split], data["comparisons"][split] = summaries, comparisons
        data["examples"][split] = {a: [{k: r[k] for k in ("task_id", "question", "target", "trace",
            "correct", "proof", "stop", "tokens")} for r in rows] for a, rows in records.items()}
    return data


def report(cfg):
    """One reproducible pathway from published raw samples to every benchmark view."""
    from .render import render
    data = snapshot(cfg)
    write_json(RESULTS / "summary.json", data)
    write_json(ROOT / "site/chain.json", data)
    render(cfg, data)
