"""Phase prerequisites, training-only reward, and exact held-out scoring."""

import random
import re
import statistics
import time

from ..gpu import MemoryMonitor
from ..io import ROOT, digest, file_hash, read_json, runs_dir, write_json
from ..models import load_policy
from ..publication import require_hf_publication
from ..rewards import formal_length
from ..schema import Task, PROMPT_ARMS
from ..training import fit_grpo, require_qualification
from .data import EQUATION_RULE, MANIFEST, manifest_path, messages, normalizers, tasks_for, score
from .design import SEED, assignment, chain_reward, label_for, needs_judge, training_split
from .longer import LONG, ORDER
from .runtime import SerializedJudge, generate_batch
from .sampling import ARMS, draw_settings


def directory(arm):
    """Keep these runs outside the multitask study's run discovery pattern."""
    method, seed = assignment(arm)
    name = (arm if arm == "pilot" or arm in LONG else method).replace("_", "-")
    return runs_dir() / "chain" / f"chain-{name}-seed{seed}"


def check_receipt(record, arm, cfg_hash):
    """Never use the old pilot, a different experiment or a partial adapter as a release."""
    _, seed = assignment(arm)
    if (record.get("study") != "chain" or record.get("seed") != seed
            or record.get("pilot") is not False or record.get("arm") != arm
            or record.get("complete") is not True or record.get("config_hash") != cfg_hash
            or not re.fullmatch(r"[a-f0-9]{40}", record.get("hf_commit", ""))
            or not re.fullmatch(r"[a-f0-9]{64}", record.get("adapter_hash", ""))):
        raise RuntimeError(f"Publish complete Chain Sum {arm} seed {seed} first")


def published(cfg, arm):
    """Check that the actual evaluation weights still match the published adapter."""
    receipt = read_json(MANIFEST / arm / "published.json")
    check_receipt(receipt, arm, digest(cfg))
    path = directory(arm) / "adapter"
    if (file_hash(path / "adapter_model.safetensors") != receipt["adapter_hash"]
            or file_hash(path / "adapter_config.json") != receipt["adapter_config_hash"]):
        raise RuntimeError(f"Unpublished changes to {arm} adapter")
    return path


def ready(cfg, commit, *, baseline):
    """Honor both publication checks, frozen training judge and the new GPU profile."""
    require_hf_publication(commit)
    profile = read_json(MANIFEST / "preflight.json")
    if not profile["passed"] or profile["config_hash"] != digest(cfg):
        raise RuntimeError("Chain Sum GPU profile missing or stale")
    if baseline:
        published(cfg, "occam")


def freeze_budget(cfg, log):
    """Apply the registered timing rule only to a successful training-only pilot."""
    pilot = read_json(directory("pilot") / "status.json")
    run = read_json(directory("pilot") / "run.json")
    if (not pilot["complete"] or not pilot["optimization"] or not pilot["pilot"]
            or run["config"] != cfg or pilot["arm"] != "occam" or pilot["seed"] != SEED):
        raise RuntimeError("No compatible, informative Chain Sum pilot")
    cost = pilot["seconds"] / pilot["steps"]
    choices = [n for n in cfg["choices"] if cost*n <= cfg["budget_seconds"]]
    if not choices:
        raise RuntimeError("Amend the budget before retained training")
    record = dict(updates=max(choices), seconds_per_update=cost, pilot=pilot, config_hash=digest(cfg))
    write_json(MANIFEST / "budget.json", record)
    log.emit("budget_frozen", **record)


def train(cfg, log, commit, label, resume=False):
    """Run the same TRL update path for every reward on the same sequence of prompts."""
    pilot = label == "pilot"
    arm, seed = assignment(label)
    ready(cfg, commit, baseline=label not in ("occam", "pilot"))
    if label in LONG and label != "long_occam":
        published(cfg, "long_occam")
    if seed != SEED and arm != "occam":
        published(cfg, label_for("occam", seed))
    audit = require_qualification("qwen", cfg, allow_unqualified=cfg["allow_unqualified_training_judge"])
    if not audit["passed"]:
        log.emit("training_only_waiver", passed=False, judge_used=needs_judge(arm),
                 model=audit["model"], audit_hash=audit["audit_hash"])
    split = training_split(label)
    tasks = tasks_for(cfg, split)
    budget = None if pilot else read_json(MANIFEST / "budget.json")
    if not pilot and budget["config_hash"] != digest(cfg):
        raise RuntimeError("Stale training budget")
    scales = read_json(MANIFEST / "normalizers.json") if arm in ("token", "formal") else {}
    if scales and scales["config_hash"] != digest(cfg):
        raise RuntimeError("Stale calibration")
    identity = dict(config=cfg, arm=arm, pilot=pilot, seed=seed, budget=budget, scales=scales,
                    equation_rule=EQUATION_RULE,
                    judge=digest(audit), data=read_json(manifest_path(split))["files"][split],
                    revisions=read_json(ROOT / "manifests/revisions.json"),
                    prompts=digest([messages(t, arm) for t in tasks]))
    output = directory(label)
    marker = output / "run.json"
    if marker.exists():
        if not resume or read_json(marker)["fingerprint"] != digest(identity):
            raise RuntimeError("Use --resume only with unchanged Chain Sum settings")
        if (output / "status.json").exists() and read_json(output / "status.json")["complete"]:
            raise RuntimeError("Run already completed")
    elif resume:
        raise RuntimeError("Missing run fingerprint")
    else:
        write_json(marker, dict(git_commit=commit, fingerprint=digest(identity), **identity))

    model, tokenizer = load_policy(cfg, seed)
    from datasets import Dataset
    from transformers import set_seed
    set_seed(seed)
    dataset = Dataset.from_list([dict(prompt=messages(t, arm), task_json=t.model_dump_json()) for t in tasks])
    judge = SerializedJudge(cfg, log)

    def rollout(prompts, trainer):
        """TRL repeats one prompt four times. Issue one independent batched sample."""
        if len(prompts) != cfg["group_size"] or any(p != prompts[0] for p in prompts):
            raise RuntimeError("Unexpected group composition")
        rows = generate_batch(trainer.accelerator.unwrap_model(trainer.model), tokenizer,
                              prompts, cfg, log, sample=True)
        return dict(prompt_ids=[r["prompt_ids"] for r in rows], logprobs=None,
                    completion_ids=[r["completion_ids"] for r in rows],
                    full_trace=[r["trace"] for r in rows], termination=[r["stop"] for r in rows],
                    repeats=[r["repeated"] for r in rows])

    def grade(completions, completion_ids, task_json, full_trace, termination, repeats,
              trainer_state=None, **kwargs):
        """Exactness and verified equations are prerequisites for any judged bonus."""
        if len(set(task_json)) != 1 or len(task_json) != cfg["group_size"]:
            raise ValueError("Mixed or incomplete reward group")
        task = Task.model_validate_json(task_json[0])
        if trainer_state is None:
            raise RuntimeError("The TRL reward hook must supply its global step")
        step = trainer_state.global_step
        grades = [score(task, trace, stop, rule=identity["equation_rule"])
                  for trace, stop in zip(full_trace, termination, strict=True)]
        judgments = [None] * len(grades)
        eligible = [i for i, g in enumerate(grades) if g["proof"] and needs_judge(arm)]
        if eligible:
            with judge.active(model) as active:
                # The judge is greedy. Reuse an identical candidate on this task only.
                cache = {}
                for i in eligible:
                    trace = full_trace[i]
                    if trace not in cache:
                        cache[trace] = active.assess(task, trace)
                    judgments[i] = cache[trace]
        accepted = [i for i in eligible if judgments[i] and judgments[i].adequate]
        order = accepted[:]
        if arm == "shuffled":
            random.Random(seed * 1000003 + step * 97).shuffle(order)
        shuffled = {i: judgments[j].simplicity for i, j in zip(accepted, order, strict=True)}
        rewards = []
        for i, g in enumerate(grades):
            trace, judged = full_trace[i], judgments[i]
            symbols, length = formal_length(trace), len(completion_ids[i])
            value = chain_reward(g, judged, arm, length, symbols, scales, cfg["bonus"], shuffled.get(i))
            log.emit("rollout", task_id=task.id, question=task.question, target=task.answer,
                     step=step, sample=i, arm=arm, seed=seed, trace=trace, stop=termination[i],
                     repeated=repeats[i], reward=value, tokens=length, formal_length=symbols,
                     judgment=judged.model_dump() if judged else None, judged=i in eligible,
                     shuffled_from=dict(zip(accepted, order)).get(i) if arm == "shuffled" else None, **g)
            rewards.append(value)
        bonuses = [v-g["correct"] for v, g in zip(rewards, grades, strict=True)]
        log.emit("group", step=step, task_id=task.id, reward_spread=max(rewards)-min(rewards),
                 accuracy=statistics.mean(g["correct"] for g in grades), reward=statistics.mean(rewards),
                 bonus_spread=max(bonuses)-min(bonuses), unique=len(set(full_trace)),
                 correct_spread=len({v for v in rewards if v >= 1}) > 1)
        return rewards

    try:
        effective = cfg if pilot else cfg | {"updates": budget["updates"]}
        return fit_grpo(effective, log, commit, arm, seed, pilot, resume, output,
                        identity, audit, model, tokenizer, dataset, rollout, grade)
    finally:
        judge.close()


def evaluate(cfg, log, commit, arm, *, sampled=False, longer=False):
    """One pass with no reference or judge visible, isolating the optional fresh panel."""
    ready(cfg, commit, baseline=True)
    if longer:
        if sampled or arm not in ORDER:
            raise ValueError("Unregistered eight-term comparison")
        published(cfg, "long_occam")
    elif arm in LONG:
        raise ValueError("Eight-term adapters require the separate long panel")
    _, seed = assignment(arm)
    adapter = None if arm in PROMPT_ARMS else published(cfg, arm)
    splits = (["calibration"] if arm == "prompt_ordinary" else []) + ["test", "transfer"]
    if longer:
        splits = ["long_test"]
    elif sampled:
        if arm not in ARMS:
            raise ValueError("Unregistered sampled comparison")
        splits = ["sampled"]
    panels = {s: tasks_for(cfg, s) for s in splits}
    start = time.monotonic()
    with MemoryMonitor(cfg["headroom_mib"], log, "chain_evaluation") as monitor:
        model, tokenizer = load_policy(cfg, seed, adapter=adapter, base_only=adapter is None)
        for split, tasks in panels.items():
            path = directory(arm) / f"eval-{split}"
            identity = dict(arm=arm, seed=seed, split=split, config_hash=digest(cfg),
                            equation_rule=EQUATION_RULE,
                            data=file_hash(MANIFEST / f"{split}.jsonl"),
                            model=file_hash(adapter / "adapter_model.safetensors") if adapter else cfg["policy"],
                            prompt_hash=digest([messages(t, arm) for t in tasks]),
                            revision=read_json(ROOT / "manifests/revisions.json")["revisions"][cfg["policy"]])
            if sampled:
                identity["first_draw"] = draw_settings(cfg, 0)
            stamp = path / "identity.json"
            if stamp.exists() and read_json(stamp) != identity:
                raise RuntimeError("Incompatible evaluation resume")
            write_json(stamp, identity)
            for offset in range(0, len(tasks), cfg["eval_batch"]):
                group = tasks[offset:offset+cfg["eval_batch"]]
                block = path / f"batch-{offset:04d}.json"
                if block.exists():
                    continue
                draw = draw_settings(cfg, offset) if sampled else None
                generations = generate_batch(model, tokenizer, [messages(t, arm) for t in group],
                                             cfg, log, sample=sampled, draw=draw)
                rows = []
                for task, result in zip(group, generations, strict=True):
                    grade = score(task, result["trace"], result["stop"], rule=identity["equation_rule"])
                    rows.append(log.emit("evaluation", task_id=task.id, question=task.question,
                        target=task.answer, arm=arm, split=split, git_commit=commit,
                        formal_length=formal_length(result["trace"]), **result, **grade, **(draw or {})))
                monitor.check()
                write_json(block, rows)
            rows = [r for f in sorted(path.glob("batch-*.json")) for r in read_json(f)]
            if [r["task_id"] for r in rows] != [t.id for t in tasks]:
                raise RuntimeError("Invalid panel or task order")
            write_json(path / "complete.json", dict(**identity, git_commit=commit, n=len(rows),
                       seconds_elapsed=time.monotonic()-start, minimum_free_mib=monitor.minimum,
                       rows_hash=digest(rows)))
            if split == "calibration":
                write_json(MANIFEST / "normalizers.json", normalizers(cfg, rows))
            log.emit("panel_finished", arm=arm, split=split, n=len(rows),
                     correct=sum(r["correct"] for r in rows))
