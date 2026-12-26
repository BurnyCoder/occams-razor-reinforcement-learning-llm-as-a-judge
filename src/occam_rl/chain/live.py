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


def latest():
    """Expose the current prompt, latest completed answer and cumulative progress."""
    root = runs_dir() / "chain"
    paths = [path for name in ("events", *STREAMS) for path in root.glob(f"*/{name}.jsonl")]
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
                prompt=prompt.get("messages"), role=prompt.get("role"), outputs=current_outputs(rows),
                output=last("llm_output").get("trace"),
                sample=samples[-1] if samples else None, metrics=last("training_metrics"))
