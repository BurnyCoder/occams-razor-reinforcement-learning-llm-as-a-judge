"""Reconcile the first retained arithmetic update with its saved LoRA initialization."""

import json
import math
import re
from pathlib import Path

from ..io import file_hash, read_json, read_jsonl


def _adapter(path: Path, expected: str) -> dict:
    """Read the Safetensors header and verify zero B factors without importing a model.

    https://github.com/safetensors/safetensors#format specifies a little-endian
    header size and offsets relative to the data, with an exclusive upper bound.
    """
    if file_hash(path) != expected:
        raise ValueError("Initialization hash disagrees with the retained run")
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError("Invalid Safetensors header length")
        header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        # Restrict this diagnostic to the actual paired FP32 adapter layout.
        factors, params, offset, zero_b = {}, 0, 0, 0
        for name, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            match = re.fullmatch(r"(.+\.(mlp|self_attn)\.\w+)\.lora_([AB])\.default\.weight", name)
            shape = info["shape"]
            if not match or info["dtype"] != "F32" or len(shape) != 2 or min(shape) <= 0:
                raise ValueError(f"Unexpected initialization tensor {name}")
            start, end = info["data_offsets"]
            if start != offset or end - start != math.prod(shape) * 4:
                raise ValueError("Inconsistent adapter offsets")
            params += math.prod(shape)
            offset = end
            factors.setdefault(match[1], {})[match[3]] = shape
            if match[3] == "B":
                stream.seek(8 + size + start)
                zero_b += not any(stream.read(end - start))
        if (not factors or path.stat().st_size != 8 + size + offset
                or any(set(pair) != {"A", "B"} or pair["A"][0] != pair["B"][1]
                       for pair in factors.values())):
            raise ValueError("Incomplete LoRA factor pairs")
    return dict(parameters=params, tensors=len(header), b_count=len(factors), zero_b=zero_b,
                mlp=sum(".mlp." in k for k in factors), attention=sum(".self_attn." in k for k in factors))


def _first_update(path: Path):
    """Use only outputs preceding the first optimizer metric, preserving sample order."""
    tokens, rows = [], []
    for event in read_jsonl(path):
        if event["event"] == "llm_output" and event["role"] == "policy":
            tokens.append((event["prompt_ids"], event["completion_ids"]))
        elif event["event"] == "rollout":
            rows.append(event)
        elif event["event"] == "training_metrics" and "grad_norm" in event:
            if (event["step"] != 1 or len(rows) < 2 or len(tokens) != len(rows)
                    or any((r["step"], r["sample"], r["task_id"]) != (0, i, rows[0]["task_id"])
                           for i, r in enumerate(rows))):
                raise ValueError(f"Invalid first group in {path}")
            rewards = [row["reward"] for row in rows]
            kl, grad = event["kl"], event["grad_norm"]
            if not all(map(math.isfinite, [kl, grad, *rewards])):
                raise ValueError(f"Nonfinite initial metric in {path}")
            return tokens, dict(spread=max(rewards) - min(rewards), kl=kl, grad_norm=grad)
    raise ValueError(f"Missing first update in {path}")


def collect(results: Path, initial: Path | None = None) -> dict:
    """Match only the completed main four-term arms sharing Occam's original seed."""
    base = read_json(results / "occam/status.json")
    seed, expected = base["seed"], base["initialization"]
    runs, first = {}, None
    for status in sorted(results.glob("*/status.json")):
        run = read_json(status)
        if (run["pilot"] or not run["complete"] or run["seed"] != seed
                or status.parent.name not in {"occam", "accuracy", "formal", "token", "shuffled", "steps"}):
            continue
        if run["arm"] != status.parent.name:
            raise ValueError(f"Incorrect treatment label for {status.parent.name}")
        if run["initialization"] != expected:
            raise ValueError(f"Initialization hash differs for {status.parent.name}")
        tokens, metric = _first_update(status.with_name("events.jsonl"))
        if first is not None and first != tokens:
            raise ValueError("First-group token IDs differ across arms")
        first = tokens
        runs[status.parent.name] = metric
    if "occam" not in runs:
        raise ValueError("No complete retained Occam run")
    adapter = _adapter(initial, expected) if initial is not None and initial.is_file() else None
    return dict(seed=seed, initialization=expected, adapter=adapter, runs=runs,
                uniform_positive=sum(r["spread"] == 0 and r["kl"] > 0 and r["grad_norm"] > 0
                                     for r in runs.values()))


def markdown(data: dict) -> str:
    """Explain the zero-update prediction and the limits of aggregate training logs."""
    archive = ("https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge"
               "/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain")
    runs, adapter = data["runs"], data["adapter"]
    text = ["### Was the first update driven by reward differences?",
            f"At seed {data['seed']}, the first group had identical prompt and completion token IDs "
            f"across the retained four-term arms. In {data['uniform_positive']}/{len(runs)} runs the rewards "
            "were constant within the group, yet both the logged KL estimate and the gradient norm "
            "were positive. Constant rewards give zero advantage after group centering."]
    if adapter:
        initial = ("https://huggingface.co/BurnyCoder/occam-rl-chain-occam-seed17/blob/"
                   "aec17996a9c842b187a1a288e6dd0e90e6f2e466/training-state/initial.safetensors")
        text.append(f"The [recorded hash]({archive}/occam/status.json) matched the [saved initialization]({initial}) "
                    "by SHA-256. "
                    f"Its {adapter['tensors']} FP32 tensors contain {adapter['parameters']:,} LoRA parameters "
                    f"across {adapter['mlp']} feed-forward and {adapter['attention']} self-attention projections. "
                    "The base uses BF16. [PEFT documents this precision distinction]"
                    "(https://huggingface.co/docs/peft/developer_guides/troubleshooting#selecting-the-dtype-of-the-adapter). "
                    f"{adapter['zero_b']}/{adapter['b_count']} B matrices contained only zero bytes.")
        if adapter["zero_b"] == adapter["b_count"]:
            text.append("With zero B, the [LoRA update](https://arxiv.org/abs/2106.09685) BA vanishes. "
                        "Identical policy and reference probabilities in exact arithmetic would give zero "
                        "[sampled KL penalty](https://arxiv.org/pdf/2402.03300#page=14) before the first update.")
        else:
            text.append("Some B factors have nonzero bytes. We cannot assume an unchanged initial policy.")
    else:
        text.append("The initialization file was unavailable. The recorded hashes agree, but the adapter "
                    "precision and zero initialization could not be checked from the logs.")
    table = ["| Arm and log | Reward range width | Sampled KL | Gradient norm |", "|---|---:|---:|---:|"]
    for label, row in runs.items():
        table.append(f"| [{label}]({archive}/{label}/events.jsonl) | {row['spread']:.5g} | "
                     f"{row['kl']:.5g} | {row['grad_norm']:.5g} |")
    text.append("\n".join(table))
    text.append("The logs cannot separate [floating-point differences]"
                "(https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) from other implementation "
                "effects. A gradient alone cannot establish that the simplicity bonus taught the model. "
                "Before future training, compare token log probabilities with adapters enabled and disabled "
                "on identical inputs and repeat each calculation to measure numerical variation.")
    return "\n\n".join(text)
