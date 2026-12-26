"""Read-only local progress for the most recently active benchmark phase."""

from ..io import read_jsonl, runs_dir
from .design import STREAMS


def current_outputs(rows):
    """Stream only the most recent request. Replace fragments by exact final decodes."""
    start = next((i for i in range(len(rows)-1, -1, -1) if rows[i]["event"] == "llm_prompt"), None)
    if start is None:
        return []
    prompt = rows[start]
    eos = prompt.get("eos_token_ids", [])
    streams, stopped = {}, set()
    for event in rows[start+1:]:
        kind = event["event"]
        if kind == "batch_tokens" and event.get("text"):
            for i, (token, fragment) in enumerate(zip(event["ids"], event["text"], strict=True)):
                if i not in stopped:
                    streams[i] = streams.get(i, "") + fragment
                    if token in eos:
                        stopped.add(i)
        elif kind == "llm_stream":
            streams[0] = streams.get(0, "") + event["text"]
        elif kind == "llm_output":
            streams[event.get("index", 0)] = event["trace"]
    return [streams[k] for k in sorted(streams)]


def running(rows):
    """Keep calibration and held-out examples separate and never merge training draws."""
    samples = [e for e in rows if e["event"] in ("rollout", "evaluation")]
    split = samples[-1].get("split") if samples else None
    groups = [e for e in rows if e["event"] == "group"]
    updates = [{key: e[key] for key in ("step", "grad_norm", "loss")} for e in rows
               if e["event"] == "training_metrics" and "grad_norm" in e and "loss" in e]
    if split:
        # A stopped evaluation can repeat a partially logged batch. Values are
        # provisional until collection validates against the committed batch.
        samples = list({s["task_id"]: s for s in samples if s["split"] == split}.values())
        correct, curve = 0, []
        for i, sample in enumerate(samples, 1):
            correct += sample["correct"]
            curve.append(dict(step=i, accuracy=correct/i))
    else:
        curve = [{key: g[key] for key in ("step", "reward", "accuracy")} for g in groups]
    return dict(n=len(samples), correct=sum(r["correct"] for r in samples),
                proof=sum(r["proof"] for r in samples), exhausted=sum(r["stop"] != "eos" for r in samples),
                equations=sum(r["equations"] for r in samples) if split == "long_test" else None,
                split=split, variable=sum(g["reward_spread"] > 0 for g in groups),
                curve=curve, updates=updates, sample=samples[-1] if samples else None)


def latest():
    """Expose the current prompt, latest completed answer and cumulative progress."""
    root = runs_dir() / "chain"
    paths = [path for name in ("events", *STREAMS) for path in root.glob(f"*/{name}.jsonl")]
    if not paths:
        return {}
    path = max(paths, key=lambda p: p.stat().st_mtime)
    rows = read_jsonl(path, tolerate_tail=True)
    def last(kind):
        return next((e for e in reversed(rows) if e["event"] == kind), {})
    prompt = last("llm_prompt")
    # Show real lifecycle events only. The live page never predicts loading percentages.
    markers = [{"time": e["time"], "event": e["event"]} for e in rows if e["event"] in
               ("phase_start", "training_only_waiver", "parameter_count", "optimizer_step",
                "training_finished", "panel_finished", "phase_complete", "phase_failed")]
    first = next((e for e in rows if e["event"] == "llm_prompt"), None)
    if first:
        markers.append(dict(time=first["time"], event="first_policy_prompt"))
    return dict(name=path.parent.name, phase=path.stem, latest=rows[-1]["event"] if rows else "",
                time=rows[-1]["time"] if rows else "", steps=last("optimizer_step").get("step", 0),
                prompt=prompt.get("messages"), role=prompt.get("role"), outputs=current_outputs(rows),
                output=last("llm_output").get("trace"), markers=sorted(markers, key=lambda e:e["time"])[-8:],
                metrics=last("training_metrics"), **running(rows))
