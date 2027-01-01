"""Reproduce every benchmark table from raw committed traces without running a model."""

import json
import re
import shutil
import statistics

from ..io import ROOT, digest, file_hash, read_json, read_jsonl, write_json
from ..schema import PROMPT_ARMS
from ..rewards import formal_length
from ..statistics import holm, wilson
from .analysis import compare, optimization, disagreements, reward_diagnostics, first_bonus_pair, trajectory
from .analysis import length_check, step_counterfactual
from .data import MANIFEST, complete_equations, equations, manifest_path, messages, normalizers, tasks_for, score
from .design import EXTRA, SEEDS, STREAMS, assignment, label_for, stream_for, training_split
from .longer import LONG, ORDER, equation_effects
from .progress import MILESTONES, schedule, status
from .errors import label_failures
from .resources import compact_evaluation, device_samples, phase_resources, phase_totals
from .sampling import ARMS, batch_interval, draw_settings, paired_draws
from .study import directory
from .validation import check_batch, check_group, bonus_sources

RESULTS = ROOT / "results/chain"
PRIMARY = {"pilot": "Pilot", "occam": "Occam", "prompt_ordinary": "Unchanged",
         "prompt_concise": "Concise", "prompt_occam": "Full rubric", "accuracy": "Correctness",
         "token": "Token length", "formal": "Formal length", "shuffled": "Shuffled"}
NAMES = PRIMARY | {"steps": "Step bonus"}
NAMES.update({k: f"{NAMES[arm]} {seed}" for k, (arm, seed) in EXTRA.items() if k != "steps"})
ALL_NAMES = NAMES | {label: f"{NAMES[arm]} (8 terms)" for label, arm in LONG.items()}


def secondary_arms():
    """Preserve the original six Holm tests when adding descriptive controls."""
    return [a for a in PRIMARY if a not in ("pilot", "occam", "prompt_ordinary")]


def matched_training(runs):
    """Verify matched starts and prompt order within each seed, never across seeds."""
    for label, run in runs.items():
        if label == "pilot":
            continue
        _, seed = assignment(label)
        initial = runs.get(label_for("occam", seed))
        base = runs.get("long_occam") if label in LONG else initial
        if (not base or not initial or run["status"]["initialization"] != initial["status"]["initialization"]
                or [g["task_id"] for g in run["groups"]] != [g["task_id"] for g in base["groups"]]):
            raise ValueError(f"Unmatched training initialization or question order in {label}")


def training_pairs(training, size):
    """Compare within a fixed training pool and seed, including both unjudged controls."""
    pairs, saved = [], {}

    def samples(arm):
        if arm not in saved:
            saved[arm] = [r for r in read_jsonl(RESULTS / arm / "events.jsonl") if r["event"] == "rollout"]
        return saved[arm]

    for label in training:
        method, seed = assignment(label)
        if method == "occam":
            continue
        for reference in (("occam", "accuracy") if method == "steps" else ("occam",)):
            main = "long_" + reference if label in LONG else label_for(reference, seed)
            if main not in training:
                continue
            effect = trajectory(samples(main), samples(label), size)
            grad = [training[k]["metrics"][0]["grad_norm"] for k in (main, label)]
            pairs.append(dict(left=main, right=label, initial_gradient=grad, **effect))
    return pairs


def seed_controls(seed):
    """Only the unchanged greedy comparator is shared across training seeds."""
    return {"prompt_ordinary": "prompt_ordinary",
            "accuracy": label_for("accuracy", seed), "steps": label_for("steps", seed)}


def extra_pairs(records):
    """Apply the amendment 006 error counts, without adding significance tests."""
    result = {}
    for seed in SEEDS:
        ref = label_for("occam", seed)
        if ref not in records:
            continue
        for key in seed_controls(seed).values():
            if key not in records or (ref in PRIMARY and key in PRIMARY):
                continue
            counts = disagreements(records[ref], records[key])
            wins = counts["wins_wrong"] + counts["wins_missing"]
            losses = counts["losses_wrong"] + counts["losses_missing"]
            result.setdefault(ref, {})[key] = dict(wins=wins, losses=losses,
                difference=(wins-losses)/len(records[ref]), discordant=counts)
    return result


def seed_table_data(panels):
    """Keep the original denominators, with the same unchanged-policy row per seed."""
    results = {}
    for seed in SEEDS:
        occam = label_for("occam", seed)
        if not all(occam in scores for scores in panels.values()):
            continue
        pairs = results[str(seed)] = {}
        for control, label in seed_controls(seed).items():
            if all(label in scores for scores in panels.values()):
                pairs[control] = {}
                for split, scores in panels.items():
                    base, other = scores[occam], scores[label]
                    if base["n"] != other["n"]:
                        raise ValueError("Unmatched test counts")
                    pairs[control][split] = (base["correct"] - other["correct"]) / base["n"]
    return results


def write_rows(path, rows):
    """Keep compact derived logs in Git and full token streams in the Hub archive."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")


def collect(cfg, arm):
    """Export only completed, identity-checked phases, never live partial batches."""
    from .evidence import replay
    run, target = directory(arm), RESULTS / arm
    verified = replay(cfg, arm)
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
        # Keep the actual batched tokens for stop-rule and reward replay. The full
        # per-token stream and judge prompts are preserved separately on the Hub.
        write_rows(target / "events.jsonl", [e for e in events if e["event"] not in
                   {"llm_stream", "batch_tokens", "gpu_peak"} and
                   (e["event"] not in {"llm_prompt", "llm_output"} or e["role"] == "policy")])
    for stream in STREAMS:
        name = f"{stream}.jsonl"
        if not (run / name).exists():
            continue
        events = read_jsonl(run / name)
        if not events or events[-1]["event"] != "phase_complete":
            raise ValueError("Evaluation process did not finish")
        write_rows(target / name, compact_evaluation(events))
    for path in run.glob("eval-*/complete.json"):
        split = path.parent.name.removeprefix("eval-")
        rows = [r for f in sorted(path.parent.glob("batch-*.json")) for r in read_json(f)]
        if digest(rows) != read_json(path)["rows_hash"]:
            raise ValueError("Evaluation changed after completion")
        write_rows(target / f"{split}.jsonl", rows)
        shutil.copyfile(path, target / f"{split}.json")
    write_json(target / "replay.json", verified)


def panel(cfg, arm, split):
    """Check all identities, source expressions, oracle results and paired task IDs."""
    sampled = split == "sampled"
    manifest = read_json(RESULTS / arm / f"{split}.json")
    rows = read_jsonl(RESULTS / arm / f"{split}.jsonl")
    tasks = tasks_for(cfg, split)
    if sampled and (arm not in ARMS or manifest["first_draw"] != draw_settings(cfg, 0)):
        raise ValueError("Unregistered sampled comparison or seed")
    if (split == "long_test" and arm not in ORDER) or (arm in LONG and split != "long_test"):
        raise ValueError("Unregistered eight-term evaluation")
    weights = cfg["policy"] if arm in PROMPT_ARMS else read_json(RESULTS / arm / "status.json")["adapter_hash"]
    if (manifest["arm"] != arm or manifest["split"] != split or manifest["config_hash"] != digest(cfg)
            or manifest["seed"] != assignment(arm)[1]
            or manifest["model"] != weights or manifest["data"] != file_hash(MANIFEST / f"{split}.jsonl")
            or manifest["rows_hash"] != digest(rows) or manifest["n"] != len(tasks)
            or manifest["prompt_hash"] != digest([messages(t, arm) for t in tasks])
            or manifest["revision"] != read_json(ROOT / "manifests/revisions.json")["revisions"][cfg["policy"]]):
        raise ValueError("Panel provenance mismatch")
    # Identify batches by the first expression so an interrupted evaluation can
    # reissue a batch without counting any question twice.
    log = stream_for(split) + ".jsonl"
    prompts = {e["messages"][0][-1]["content"]: e for e in read_jsonl(RESULTS / arm / log)
               if e["event"] == "llm_prompt"}
    size = cfg["eval_batch"]
    for i in range(0, len(rows), size):
        prompt = prompts[tasks[i].question]
        batch = rows[i:i+size]
        check_batch(prompt, batch, tasks[i:i+size], arm, cfg, sample=sampled)
        if sampled and any(row[k] != v for row in [prompt, *batch] for k, v in draw_settings(cfg, i).items()):
            raise ValueError("Wrong batch seed or sampler parameters")
    for t, r in zip(tasks, rows, strict=True):
        grade = score(t, r["trace"], r["stop"], rule=manifest.get("equation_rule"))
        if ((r["task_id"], r["arm"], r["question"], r["target"], r["split"]) !=
                (t.id, arm, t.question, t.answer, split) or r["formal_length"] != formal_length(r["trace"])
                or any(r[k] != v for k, v in grade.items())):
            raise ValueError(f"Unreproducible evaluation {arm}/{t.id}")
    return rows


def summarize_training(cfg, arm):
    """Recheck group structure and identify the first genuine training signal."""
    status = read_json(RESULTS / arm / "status.json")
    events = read_jsonl(RESULTS / arm / "events.jsonl")
    identity = read_json(RESULTS / arm / "run.json")
    pilot = arm == "pilot"
    actual, seed = assignment(arm)
    scales = read_json(MANIFEST / "normalizers.json") if actual in ("token", "formal") else {}
    window = cfg["pilot_updates"] if pilot else read_json(MANIFEST / "budget.json")["updates"]
    if (identity["fingerprint"] != digest({k:v for k,v in identity.items() if k not in ("fingerprint", "git_commit")})
            or status["fingerprint"] != identity["fingerprint"] or identity["config"] != cfg
            or identity["scales"] != scales or status["steps"] != window or not status["complete"]
            or status["arm"] != actual or status["pilot"] != pilot or status["seed"] != seed
            or identity["arm"] != actual or identity["seed"] != seed or identity["pilot"] != pilot
            or not events or events[-1]["event"] != "phase_complete"):
        raise ValueError(f"Unverified training identity for {arm}")
    groups = [e for e in events if e["event"] == "group"]
    metrics = [e for e in events if e["event"] == "training_metrics" and "grad_norm" in e]
    samples = [e for e in events if e["event"] == "rollout"]
    steps = status["steps"]
    if ([e["step"] for e in groups] != list(range(steps)) or len(samples) != steps*cfg["group_size"]
            or [e["step"] for e in metrics] != list(range(1, steps+1))
            or optimization(groups, metrics, status["changed_parameter_tensors"]) != status["optimization"]):
        raise ValueError(f"Invalid training trajectory for {arm}")
    split = training_split(arm)
    tasks = {t.id: t for t in tasks_for(cfg, split)}
    if (identity["data"] != read_json(manifest_path(split))["files"][split]
            or identity["prompts"] != digest([messages(t, actual) for t in tasks.values()])):
        raise ValueError(f"Unmatched training pool for {arm}")
    prompts = [e for e in events if e["event"] == "llm_prompt" and e["role"] == "policy"]
    outputs = [e for e in events if e["event"] == "llm_output" and e["role"] == "policy"]
    size = cfg["group_size"]
    if len(outputs) != len(samples) or len({g["task_id"] for g in groups}) != steps:
        raise ValueError(f"Unexpected training order or output count in {arm}")
    for group, prompt in zip(groups, prompts, strict=True):
        task = tasks[group["task_id"]]
        start = size*group["step"]
        rows, raw = samples[start:start+size], outputs[start:start+size]
        check_batch(prompt, raw, [task]*size, actual, cfg, sample=True)
        if any(s[k] != r[k] for s, r in zip(rows, raw, strict=True)
               for k in ("trace", "tokens", "repeated", "stop")):
            raise ValueError("Graded sample differs from generated text")
        check_group(task, actual, rows, group, cfg, scales, seed, rule=identity.get("equation_rule"))
    stats = dict(status=status, groups=groups, metrics=metrics, n=len(samples),
                 correct=sum(r["correct"] for r in samples), proof=sum(r["proof"] for r in samples),
                 judged=sum(r["judged"] for r in samples), invalid=sum(r["judged"] and not r["judgment"] for r in samples),
                 rewarded=sum(r["reward"] > 1 for r in samples), exhausted=sum(r["stop"] != "eos" for r in samples),
                 variable=sum(g["reward_spread"] > 0 for g in groups),
                 mixed=sum(0 < g["accuracy"] < 1 for g in groups),
                 bonus=sum(g["bonus_spread"] > 0 for g in groups),
                 among_correct=sum(g["correct_spread"] for g in groups),
                 positive=sum(m["grad_norm"] > 0 for m in metrics), example=samples[0],
                 submitted=sum(r["submitted"] for r in samples),
                 last_integer=sum(r["last_integer"] for r in samples),
                 wrong_vs_right=sum(0 < sum(r["correct"] for r in batch) < sum(r["submitted"] for r in batch)
                                    for batch in (samples[i:i+size] for i in range(0, len(samples), size))),
                 requests=sum(e["event"] in ("judgment", "judge_invalid") for e in events),
                 rejected=sum(e["event"] == "judge_invalid" for e in events),
                 effects=reward_diagnostics(groups, events),
                 pair=first_bonus_pair(samples, size),
                 lengths=length_check(samples, tasks, size),
                 **bonus_sources(samples, size))
    if actual == "occam":
        stats["step_replay"] = step_counterfactual(samples, size, cfg["bonus"])
    return stats


def continued_after_total(row):
    """Post hoc inspection only. Reference information never affects generation."""
    if row["correct"] or not row["submitted"]:
        return False
    expected = [f"${a} {op} {b} = {c}$" for a, op, b, c in equations(row["question"])]
    lines = row["trace"].splitlines()
    n = len(expected)
    if len(lines) <= n or lines[:n] != expected:
        return False
    extra = rf"\${int(row['target'])} [+-] [0-9]+ = [+-]?[0-9]+\$"
    return bool(re.fullmatch(extra, lines[n]))


def displayed_total_check(records, size):
    """Post hoc scoring sensitivity only. Never change the frozen grades or reward hook.

    Accept one additional literal form observed in the sampled traces. Reconstruct
    every equation and the last line from the question, ignoring only outer line
    whitespace, empty lines and a terminal stop marker.
    """
    added, by_arm = {}, {}
    for arm, rows in records.items():
        added[arm], by_arm[arm] = [], []
        for row in rows:
            correct = row["correct"]
            if not correct and row["stop"] == "eos":
                steps = equations(row["question"])
                expected = [f"${a} {op} {b} = {c}$" for a, op, b, c in steps]
                expected.append(f"${steps[-1][-1]}$")
                text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)$", "", row["trace"].strip())
                if [s.strip() for s in text.splitlines() if s.strip()] == expected:
                    added[arm].append(row["task_id"])
                    correct = 1
            by_arm[arm].append(dict(task_id=row["task_id"], draw_seed=row["draw_seed"], correct=correct))
    return dict(added_ids=added, counts={a: sum(r["correct"] for r in rows) for a, rows in by_arm.items()},
                paired={a: paired_draws(by_arm["occam"], rows, size)
                        for a, rows in by_arm.items() if a != "occam"})


def sampled_equations(records, size, *, rule=None):
    """Post hoc diagnostic only. Retain the same pairs and batch seeds as amendment 007."""
    by_arm = {arm: [dict(task_id=r["task_id"], draw_seed=r["draw_seed"],
                         correct=int(complete_equations(r["question"], r["trace"], r["stop"], rule=rule)))
                    for r in rows] for arm, rows in records.items()}
    return dict(counts={arm: sum(r["correct"] for r in rows) for arm, rows in by_arm.items()},
                paired={arm: paired_draws(by_arm["occam"], rows, size)
                        for arm, rows in by_arm.items() if arm != "occam"})


def snapshot(cfg):
    """Use complete panels only, with all missing comparisons explicitly pending."""
    data = {"names": ALL_NAMES, "training": {}, "panels": {}, "comparisons": {}, "examples": {},
            "resources": [], "primary": list(PRIMARY), "extra_pairs": {}}
    for arm in ALL_NAMES:
        if (RESULTS / arm / "status.json").exists():
            data["training"][arm] = summarize_training(cfg, arm)
        for phase, name in (("train", "events"), ("evaluate", "evaluation"), ("sample", "sampling"), ("long", "long")):
            path = RESULTS / arm / (name + ".jsonl")
            if not path.exists():
                continue
            free = data["training"][arm]["status"]["minimum_free_mib"] if phase == "train" else None
            data["resources"].extend(phase_resources(arm, phase, read_jsonl(path), free))
    if (RESULTS / "device.csv").exists():
        device_samples(RESULTS / "device.csv", data["resources"])
    phases = list(schedule(NAMES))
    plan = {}
    for phase, arm in phases:
        plan.setdefault(phase, []).append(arm)
    notes = [read_json(p) for p in MILESTONES.glob("*.json")]
    data["progress"] = phase_totals(data["resources"], plan) | status(phases, ALL_NAMES, data["resources"], notes)
    # The collapsed explorer header must distinguish a pause from an active run.
    if data["progress"].get("paused_at"):
        data["progress"]["status"] = "Paused · " + data["progress"]["status"]
    matched_training(data["training"])
    data["training_pairs"] = training_pairs(data["training"], cfg["group_size"])
    if (RESULTS / "prompt_ordinary" / "test.json").exists() or any(
            method in data["training"] for method in ("token", "formal")):
        rows = panel(cfg, "prompt_ordinary", "calibration")
        if normalizers(cfg, rows) != read_json(MANIFEST / "normalizers.json"):
            raise ValueError("Length scales disagree with ordinary-prompt calibration")
    for split in ("test", "transfer", "sampled", "long_test"):
        sampled, longer = split == "sampled", split == "long_test"
        records, summaries, comparisons = {}, {}, {}
        rules = set()
        for arm in ORDER if longer else NAMES:
            if not (RESULTS / arm / f"{split}.json").exists():
                continue
            rules.add(read_json(RESULTS / arm / f"{split}.json").get("equation_rule"))
            if len(rules) > 1:
                raise ValueError(f"Mixed equation rules on {split}")
            rows = records[arm] = panel(cfg, arm, split)
            counts = {k: sum(r[k] for r in rows) for k in ("correct", "proof", "submitted", "last_integer", "repeated")}
            interval = (batch_interval([r["correct"] for r in rows], cfg["eval_batch"]) if sampled
                        else dict(ci=wilson(counts["correct"], len(rows))))
            summaries[arm] = dict(n=len(rows), **counts, **interval,
                tokens=statistics.mean(r["tokens"] for r in rows), exhausted=sum(r["stop"] != "eos" for r in rows))
            if longer:
                complete = sum(r["equations"] for r in rows)
                summaries[arm].update(equations=complete, equation_ci=wilson(complete, len(rows)),
                                     proof_ci=wilson(counts["proof"], len(rows)))
        if longer:
            comparisons = equation_effects(records)
        elif "occam" in records:
            def effect(left, right):
                return paired_draws(left, right, cfg["eval_batch"]) if sampled else compare(left, right)
            comparisons = {a: dict(**effect(records["occam"], rows),
                                   discordant=disagreements(records["occam"], rows))
                           for a, rows in records.items() if a in (ARMS if sampled else PRIMARY) and a != "occam"}
            secondary = secondary_arms()
            if split == "test":
                for a, p in zip(secondary, holm([comparisons.get(a, {}).get("p", 1.) for a in secondary])):
                    if a in comparisons:
                        comparisons[a]["adjusted"] = p
        if split in ("test", "transfer"):
            data["extra_pairs"][split] = extra_pairs(records)
        data["panels"][split], data["comparisons"][split] = summaries, comparisons
        if sampled and "occam" in records:
            data["post_hoc_sampled_equations"] = sampled_equations(records, cfg["eval_batch"], rule=next(iter(rules)))
            data["post_hoc_displayed_total"] = displayed_total_check(records, cfg["eval_batch"])
        fields = ("task_id", "question", "target", "trace", "correct", "proof", "submitted", "stop", "tokens")
        if longer:
            fields += ("equations",)
        data["examples"][split] = {a: [{k: r[k] for k in fields} for r in rows] for a, rows in records.items()}
        # Annotate the display copies only, after computing the frozen estimates.
        for arm, examples in data["examples"][split].items():
            matches = [r for r in examples if continued_after_total(r)]
            for row in matches:
                row["continued"] = True
            summaries[arm]["continued"] = len(matches)
            summaries[arm]["failures"] = label_failures(examples)
    data["sensitivity"] = seed_table_data({s:data["panels"][s] for s in ("test", "transfer")})
    data["draw_arms"] = list(ARMS)
    data["long_arms"] = list(ORDER)
    return data


def report(cfg):
    """One reproducible pathway from published raw samples to every benchmark view."""
    from .render import render
    data = snapshot(cfg)
    write_json(RESULTS / "summary.json", data)
    write_json(ROOT / "site/chain.json", data)
    render(cfg, data)
