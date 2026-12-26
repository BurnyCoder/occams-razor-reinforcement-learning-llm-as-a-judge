"""Read-only local progress for the most recently active benchmark phase."""

from ..io import read_jsonl, runs_dir


def latest():
    """Expose the current prompt, latest completed answer and cumulative progress."""
    root = runs_dir() / "chain"
    paths = [*root.glob("*/events.jsonl"), *root.glob("*/evaluation.jsonl")]
    if not paths:
        return {}
    path = max(paths, key=lambda p: p.stat().st_mtime)
    rows = read_jsonl(path, tolerate_tail=True)
    samples = [e for e in rows if e["event"] in ("rollout", "evaluation")]
    def last(kind):
        return next((e for e in reversed(rows) if e["event"] == kind), {})
    prompt = last("llm_prompt")
    return dict(name=path.parent.name, phase=path.stem, latest=rows[-1]["event"] if rows else "",
                time=rows[-1]["time"] if rows else "", n=len(samples),
                correct=sum(r["correct"] for r in samples), steps=last("optimizer_step").get("step", 0),
                prompt=prompt.get("messages"), role=prompt.get("role"), output=last("llm_output").get("trace"),
                sample=samples[-1] if samples else None, metrics=last("training_metrics"))
