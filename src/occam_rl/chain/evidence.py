"""Verify raw generation records and adapter bytes offline, without model inference."""

from pathlib import Path

from ..io import ROOT, file_hash, read_json, read_jsonl
from ..prompts import judge_messages
from ..schema import PROMPT_ARMS
from ..study_audit import parse_judgment
from .data import tasks_for
from .design import STREAMS, stream_for, training_split
from .study import directory


def changed_tensors(initial, final):
    """Compare the actual parameter arrays after PEFT removes the adapter name.

    https://github.com/safetensors/safetensors#usage
    """
    import numpy as np
    from safetensors import safe_open
    with safe_open(initial, framework="numpy") as a, safe_open(final, framework="numpy") as b:
        keys = {k.replace(".default.weight", ".weight"): k for k in a.keys()}
        if not keys or len(keys) != len(a.keys()) or keys.keys() != set(b.keys()):
            raise ValueError("Adapter tensor identities differ")
        changes = 0
        for name, old in keys.items():
            x, y = a.get_tensor(old), b.get_tensor(name)
            if (x.shape != y.shape or x.dtype != y.dtype
                    or not np.isfinite(x).all() or not np.isfinite(y).all()):
                raise ValueError(f"Invalid parameter array {name}")
            changes += int(not np.array_equal(x, y))
        return changes, len(keys)


def check_decoding(tokenizer, messages, row, eos):
    """Reconstruct the text-only, non-thinking Qwen chat template independently.

    https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja
    https://huggingface.co/docs/tokenizers/main/en/api/tokenizer
    """
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages)
    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    expected = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    ids = row["completion_ids"]
    if (None in expected or set(eos) != expected or not ids or len(ids) != row["tokens"]
            or expected.intersection(ids[:-1])
            or tokenizer.decode(row["prompt_ids"], skip_special_tokens=False) != prompt
            or tokenizer.decode(ids, skip_special_tokens=False) != row["trace"]):
        raise ValueError("Prompt, completion text or termination disagrees with saved token IDs")


def check_judges(tasks, samples, prompts, outputs, decisions):
    """The first occurrence of each eligible (task, trace) requires one greedy call."""
    cache = {}
    for row in samples:
        if not row["judged"]:
            continue
        key = row["task_id"], row["trace"]
        if cache.setdefault(key, row["judgment"]) != row["judgment"]:
            raise ValueError("Identical eligible candidates received different judgments")
    for (key, saved), prompt, response, decision in zip(cache.items(), prompts, outputs, decisions, strict=True):
        task_id, trace = key
        raw = response["trace"]
        parsed = parse_judgment(raw)
        expected = parsed.model_dump() if parsed else None
        if (prompt["messages"] != judge_messages(tasks[task_id], trace)
                or decision["task_id"] != task_id or expected != saved
                or decision["event"] != ("judgment" if parsed else "judge_invalid")
                or (parsed and (decision["judgment"] != expected or decision["simplicity"] != parsed.simplicity))
                or (not parsed and decision["raw"] != raw)):
            raise ValueError(f"Unmatched judge evidence for {task_id}")


def replay(cfg, label):
    """Read the full Hub-style logs and pinned local tokenizers, never contact a service."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    root = directory(label)
    revisions = read_json(ROOT / "manifests/revisions.json")["revisions"]
    result, tokens = {}, {}

    def decoder(role):
        if role not in tokens:
            model = cfg[role]
            path = hf_hub_download(model, "tokenizer.json", revision=revisions[model], local_files_only=True)
            result[role + "_tokenizer"] = file_hash(Path(path))
            tokens[role] = Tokenizer.from_file(path)
        return tokens[role]

    if label not in PROMPT_ARMS:
        status = read_json(root / "status.json")
        initial, final = root / "initial.safetensors", root / "adapter/adapter_model.safetensors"
        changed, total = changed_tensors(initial, final)
        if (file_hash(initial) != status["initialization"] or file_hash(final) != status["adapter_hash"]
                or changed != status["changed_parameter_tensors"]):
            raise ValueError("Adapter comparison disagrees with training record")
        result.update(changed=changed, tensors_checked=total)

    streams = ["events"] if label not in PROMPT_ARMS else []
    streams.extend(s for s in STREAMS if (root / f"{s}.jsonl").exists())
    if label in PROMPT_ARMS and "evaluation" not in streams:
        raise ValueError("Missing unchanged-policy evaluation")
    if any(stream_for(p.parent.name.removeprefix("eval-")) not in streams
           for p in root.glob("eval-*/complete.json")):
        raise ValueError("Missing raw stream for a completed panel")
    for stream in streams:
        path = root / (stream + ".jsonl")
        events = read_jsonl(path)
        if not events or events[-1]["event"] != "phase_complete":
            raise ValueError(f"Incomplete {stream} log")
        prompt = None
        policy, prompts, outputs, decisions, samples = [], [], [], [], []
        for e in events:
            kind = e["event"]
            if kind == "llm_prompt":
                prompt = e
                if prompt["role"] == "judge":
                    prompts.append(prompt)
            if kind == "llm_output":
                role = e["role"]
                if not prompt or prompt["role"] != role or prompt["thinking"]:
                    raise ValueError("Unmatched prompt or unexpected thinking mode")
                messages = prompt["messages"] if role == "judge" else prompt["messages"][e["index"]]
                check_decoding(decoder(role), messages, e, prompt["eos_token_ids"])
                if role == "judge":
                    outputs.append(e)
                else:
                    policy.append(e)
            if kind in ("judgment", "judge_invalid"):
                decisions.append(e)
            if kind in ("rollout", "evaluation"):
                samples.append(e)
        if stream == "events":
            tasks = tasks_for(cfg, training_split(label))
            check_judges({t.id: t for t in tasks}, samples, prompts, outputs, decisions)
        elif prompts or outputs or decisions:
            raise ValueError("Unexpected judgment during exact evaluation")
        # A failed evaluation may reissue a batch. Check each retained generation
        # against the corresponding raw call, independent of JSON batch digests.
        if stream != "events":
            issued = {tuple(r["prompt_ids"]): r for r in policy}
            graded = {s["task_id"]: s for s in samples}
            samples = [r for f in sorted(root.glob("eval-*/batch-*.json"))
                       if stream_for(f.parent.name.removeprefix("eval-")) == stream for r in read_json(f)]
            if not samples or any(graded[s["task_id"]] != s for s in samples):
                raise ValueError("Retained evaluation differs from raw log")
            policy = [issued[tuple(s["prompt_ids"])] for s in samples]
        fields = ("trace", "tokens", "stop", "repeated")
        if stream != "events":
            fields += ("prompt_ids", "completion_ids")
        for raw, sample in zip(policy, samples, strict=True):
            if any(raw[k] != sample[k] for k in fields):
                raise ValueError("Recorded response differs from raw generation")
        result[stream] = dict(sha256=file_hash(path), policy_outputs=len(samples),
                              judge_calls=len(outputs), invalid=sum(e["event"] == "judge_invalid" for e in decisions))
    return result
