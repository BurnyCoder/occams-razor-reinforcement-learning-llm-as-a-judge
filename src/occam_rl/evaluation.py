"""Two-stage local evaluation: save complete policy outputs, then load Gemma."""

from .data import load_tasks
from .io import ROOT, data_dir, digest, read_json, read_jsonl, runs_dir, write_json
from .models import GemmaJudge, clear_gpu, generate, load_policy
from .prompts import policy_messages
from .publication import require_data_manifest, require_first_occam
from .rewards import code_structure, formal_length
from .schema import DOMAINS, PROMPT_ARMS
from .protocol import calibration_record, evaluation_manifest
from .scoring import unresolved
from .verify import verify


def evaluate(cfg: dict, log, commit: str, arm: str, seed: int, split: str, limit: int | None = None) -> None:
    """Resume by task ID; each task gets a stable RNG seed independent of interruption."""
    require_data_manifest(data_dir() / f"{split}.jsonl")
    if arm != "occam":
        require_first_occam()
    tasks = load_tasks(split)
    if limit is not None:
        # Equal-domain exploratory subset; never silently label a limited run confirmatory.
        tasks = [t for d in DOMAINS for t in [x for x in tasks if x.domain == d][:limit]]
    suffix = f"-limit{limit}" if limit is not None else ""
    disputed = unresolved(tasks)
    if disputed:
        raise ValueError(f"Unresolved reference or split conflicts in requested population: {disputed}")
    output = runs_dir() / f"{arm}-seed{seed}" / f"eval-{split}{suffix}"
    manifest = evaluation_manifest(cfg, commit, arm, seed, split, limit, [t.id for t in tasks], ROOT, runs_dir())
    manifest_hash = digest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() and read_json(output / "manifest.json") != manifest:
        raise RuntimeError("Evaluation resume mismatch")
    write_json(output / "manifest.json", manifest)
    from .io import EventLog
    generations_log = EventLog(output / "generations.jsonl")
    saved = {row["task_id"]: row for row in read_jsonl(generations_log.path)}
    if any(t.id not in saved for t in tasks):
        adapter = None if arm in PROMPT_ARMS else runs_dir() / f"{arm}-seed{seed}" / "adapter"
        model, tokenizer = load_policy(cfg, seed, adapter, base_only=arm in PROMPT_ARMS)
        from transformers import set_seed
        try:
            for task in tasks:
                if task.id in saved:
                    continue
                set_seed(int(digest([seed, task.id])[:8], 16))
                result = generate(model, tokenizer, policy_messages(task, arm), cfg, log)
                verified = verify(task, result["trace"], cfg["docker_image"])
                saved[task.id] = generations_log.emit("generation", task_id=task.id, domain=task.domain,
                    family=task.family, source=task.source, arm=arm, seed=seed, git_commit=commit, manifest_hash=manifest_hash,
                    correct=int(verified.correct), verifier=verified.model_dump(), **result,
                    formal_length=formal_length(result["trace"]), **code_structure(result["trace"]))
        finally:
            del model, tokenizer
            clear_gpu()
    results_log = EventLog(output / "results.jsonl")
    done = {r["task_id"] for r in read_jsonl(results_log.path)}
    with GemmaJudge(cfg, log) as judge:
        for task in tasks:
            if task.id in done:
                continue
            row = dict(saved[task.id])
            assessed = judge.assess(task, row["trace"])
            row.pop("event", None)
            row.pop("time", None)
            row.update(judgment=assessed.model_dump() if assessed else None,
                       adequate=int(bool(assessed and assessed.adequate)),
                       simplicity=assessed.simplicity if assessed else 0,
                       judge_invalid=assessed is None)
            row["quality"] = row["correct"] * row["adequate"] * row["simplicity"]
            results_log.emit("evaluation", **row)
    log.emit("evaluation_complete", arm=arm, seed=seed, split=split, count=len(tasks), exploratory=limit is not None)


def calibrate(cfg: dict, log) -> None:
    """Freeze positive median lengths from ordinary prompting on calibration only."""
    require_first_occam()
    require_data_manifest(data_dir() / "calibration.jsonl")
    result = calibration_record(cfg, ROOT, runs_dir())
    path = ROOT / "manifests/normalizers.json"
    if path.exists():
        if digest(read_json(path)) != digest(result):
            raise ValueError("Calibration drift. Preserve existing normalizers and review the source.")
    else:
        write_json(path, result)
    log.emit("normalizers_frozen", normalizers={d: result[d] for d in DOMAINS}, **result["_calibration"])
