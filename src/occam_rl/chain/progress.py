"""Publish timestamped work counts while keeping partial answers out of the analysis."""

from datetime import datetime, timezone

from ..io import ROOT, file_hash, now, read_json, read_jsonl, write_json
from ..schema import PROMPT_ARMS
from .data import MANIFEST
from .longer import LONG, ORDER, SPECS
from .sampling import ARMS, SPEC
from .study import directory

MILESTONES = ROOT / "results/chain/milestones"
DESCRIPTIONS = {"train": "training", "evaluate": "greedy evaluation on four and six terms",
                "sample": "one sampled answer per question", "long": "eight-term evaluation"}


def schedule(initial):
    """Follow amendments 005–008, keeping both initial lengths in one invocation."""
    for arm in initial:
        if arm not in PROMPT_ARMS:
            yield "train", arm
        if arm != "pilot":
            yield "evaluate", arm
    for arm in ARMS:
        yield "sample", arm
    for arm in ORDER:
        if arm in LONG:
            yield "train", arm
        yield "long", arm


def milestone(phase, arm, rows, total):
    """Reject missing or duplicated records. Only return the count and its provenance."""
    if phase == "train":
        valid = all(r["step"] == i for i, r in enumerate(rows, 1))
    else:
        split = {"sample": "sampled", "long": "long_test"}[phase]
        valid = all(r["task_id"] == f"chain/{split}/{i:04d}" for i, r in enumerate(rows))
    if not valid or not 0 < len(rows) <= total:
        raise ValueError("Missing or repeated progress records")
    return dict(phase=phase, arm=arm, count=len(rows), total=total, time=rows[-1]["time"])


def pause_evidence(path, note):
    """Reference an existing checkpoint without loading a model or editing the run."""
    # Trainer needs the weights and optimization state at the same global step.
    # https://huggingface.co/docs/transformers/main_classes/trainer#transformers.Trainer.train
    step = note["count"]
    if note["phase"] != "train" or step >= note["total"]:
        raise ValueError("A pause requires an incomplete training run")
    checkpoint = path / f"checkpoint-{step}"
    state = read_json(checkpoint / "trainer_state.json")
    if (state["global_step"], state["max_steps"]) != (step, note["total"]):
        raise ValueError("Trainer state differs from the logged step or budget")
    files = [path / "run.json", path / "initial.safetensors", path / "events.jsonl"]
    files.extend(checkpoint / name for name in ("trainer_state.json", "adapter_model.safetensors",
                 "adapter_config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"))
    if any(not f.is_file() or not f.stat().st_size for f in files):
        raise ValueError("Missing or empty checkpoint evidence")
    return dict(checkpoint=checkpoint.name, paused_at=now(),
                sha256={f.relative_to(path).as_posix(): file_hash(f) for f in files})


def record(phase, arm, *, paused=False):
    """Capture a count from completed updates or atomically saved evaluation batches."""
    path = directory(arm)
    if phase == "train":
        total = read_json(MANIFEST / "budget.json")["updates"]
        rows = [r for r in read_jsonl(path / "events.jsonl", tolerate_tail=True)
                if r["event"] == "optimizer_step"]
    else:
        split = "sampled" if phase == "sample" else "long_test"
        total = (SPEC if phase == "sample" else SPECS[split])[1]
        files = sorted((path / f"eval-{split}").glob("batch-*.json"))
        rows = [r for file in files for r in read_json(file)]
    note = milestone(phase, arm, rows, total)
    if paused:
        note.update(pause_evidence(path, note))
    suffix = "-paused" if paused else ""
    write_json(MILESTONES / f"{phase}-{arm}-{len(rows):04d}{suffix}.json", note)


def utc(stamp):
    """Use UTC throughout, independent of the reader's time zone."""
    return datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def status(plan, names, resources, milestones):
    """Identify the next outstanding phase from completed evidence on disk."""
    done = {(r["phase"], r["arm"]): r["finished"] for r in resources if not r.get("failed")}
    groups = {"Initial training": [], "Greedy evaluations": [], "Sampled evaluations": [],
              "Eight-term training": [], "Eight-term evaluations": []}
    for phase, arm in plan:
        group = (("Eight-term training" if arm in LONG else "Initial training") if phase == "train"
                 else {"evaluate": "Greedy evaluations", "sample": "Sampled evaluations",
                       "long": "Eight-term evaluations"}[phase])
        groups[group].append((phase, arm) in done)
    stages = " · ".join(f"{key} {sum(values)}/{len(values)}" for key, values in groups.items())
    last = ""
    if done:
        key = max(done, key=done.get)
        last = f"Last completed at {utc(done[key])} — {names[key[1]]}, {DESCRIPTIONS[key[0]]}."
    pending = next((p for p in plan if p not in done), None)
    if pending is None:
        return dict(stages=stages, last=last, next="All scheduled arithmetic phases are complete.")
    phase, arm = pending
    upcoming = f"Next outstanding phase — {names[arm]}, {DESCRIPTIONS[phase]}."
    notes = [m for m in milestones if (m["phase"], m["arm"]) == pending]
    if notes:
        m = max(notes, key=lambda x: (x["time"], x.get("paused_at", "")))
        if m.get("paused_at"):
            remaining = m["total"] - m["count"]
            pause = (f"Last logged update at {utc(m['time'])}. Pause recorded at {utc(m['paused_at'])}. "
                     f"{names[arm]} saved {m['count']}/{m['total']} "
                     f"updates at {m['checkpoint']}. The remaining {remaining} updates and all subsequent "
                     "phases are postponed. No automatic restart is scheduled. Partial work is excluded from scores.")
            return dict(stages=stages, last=last, next=pause, paused_at=m["paused_at"])
        unit = "updates logged" if phase == "train" else "answers saved"
        upcoming += (f" At {utc(m['time'])}, {m['count']}/{m['total']} {unit}. "
                     "Partial results are excluded from comparisons.")
    return dict(stages=stages, last=last, next=upcoming)
