"""Orchestrate TRL GRPO with Unsloth's patched loss and runtime.

Sources: https://huggingface.co/docs/trl/grpo_trainer and
https://unsloth.ai/docs/models/qwen3.5/fine-tune . The rollout hook serializes
generation for the small GPU; frozen judging temporarily parks the policy in RAM.
"""

import math
import random
import signal
import time
from pathlib import Path

from .data import load_tasks
from .gpu import MemoryMonitor
from .io import ROOT, data_dir, digest, read_json, read_jsonl, runs_dir, write_json
from .models import QwenJudge, clear_gpu, generate, load_policy, parked_policy
from .prompts import policy_messages
from .publication import require_data_manifest, require_first_occam, require_hf_publication
from .rewards import formal_length, reward
from .schema import DOMAINS, Task
from .scoring import scoring_identity
from .verify import verify


def require_qualification(role: str, cfg: dict, *, allow_unqualified=False) -> dict:
    """Bind the audit to this judge; an explicit training-only waiver keeps its failure."""
    from .prompts import JUDGE
    from .models import revision
    from .readiness import recount_audit

    result = read_json(ROOT / f"manifests/judge-{role}.json")
    expected = cfg["judge"] if role == "qwen" else read_json(ROOT / "manifests/gemma-selection.json")["model"]
    audit_path = ROOT / cfg.get(f"{role}_audit", "configs/judge-audit.json")
    audit = read_json(audit_path)
    failure = f"{role} judge is not qualified for the current prompt/model"
    if (result.get("role") != role or result.get("model") != expected
            or result.get("prompt_hash") != digest(JUDGE) or result.get("revision") != revision(expected)
            or result.get("audit_hash") != digest(audit)):
        raise RuntimeError(failure)
    # preflight.qualify emits one ordered row per locked case. Even a failed
    # panel must be complete and internally consistent to use the training waiver.
    cases = [f"audit/pair/{i}" for i in range(len(audit["pairs"]))]
    cases += [f"audit/omission/{i}" for i in range(len(audit["omissions"]))]
    try:
        if [row["id"] for row in result["rows"]] != cases:
            raise ValueError("Unexpected qualification cases")
        passed = recount_audit(result)["passed"]
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{failure}: inconsistent qualification evidence") from exc
    if not passed and not (role == "qwen" and allow_unqualified):
        raise RuntimeError(failure)
    # Preserve the original manifest, including its exact contents for resume hashes.
    return result


def assert_unstarted_run(output: Path) -> None:
    """A startup retry may reset the seed only if no rollout or optimizer work exists."""
    events = read_jsonl(output / "events.jsonl", tolerate_tail=True)
    if any(row.get("event") in {"llm_prompt", "rollout", "group", "optimizer_step"} for row in events):
        raise RuntimeError("No full checkpoint exists, but rollout/optimizer work was recorded")


def train(cfg: dict, log, commit: str, arm: str, seed: int, *, pilot=False, resume=False) -> Path:
    """Train one run; every dependent artifact must already be published."""
    require_hf_publication(commit)
    require_data_manifest(data_dir() / "train.jsonl")
    # Validate task deserialization before spending time loading GPU libraries/weights.
    tasks = load_tasks("train")
    judge_audit = require_qualification("qwen", cfg,
        allow_unqualified=cfg.get("allow_unqualified_training_judge", False))
    if not judge_audit["passed"]:
        log.emit("exploratory_judge_override", audit=judge_audit,
                 reason="User authorized training despite residual judge-quality failures")
    if arm != "occam":
        require_first_occam()
    preflight = read_json(ROOT / "manifests/preflight.json")
    if not preflight["passed"] or preflight["config_hash"] != digest(cfg):
        raise RuntimeError("GPU profile and state-preservation checks must pass for this configuration")
    # Bind calibration to the published configuration before applying the pilot budget.
    from .protocol import require_normalizers
    normalizers = require_normalizers(cfg, ROOT, runs_dir()) if arm in ("token", "formal") else {}
    if not pilot:
        budget = read_json(ROOT / "manifests/budget.json")
        cfg = cfg | {"updates": budget["updates"]}
    name = f"{arm}-seed{seed}" + ("-pilot" if pilot else "")
    output = runs_dir() / name
    # A verifier change alters the reward even with identical tasks and configuration.
    fingerprint = {"config": cfg, "arm": arm, "seed": seed, "pilot": pilot, "scorer": scoring_identity(),
                   "data": read_json(ROOT / "manifests/data.json")["files"]["train.jsonl"],
                   "revisions": read_json(ROOT / "manifests/revisions.json"), "normalizers": normalizers,
                   "judge": read_json(ROOT / "manifests/judge-qwen.json")}
    marker = output / "run.json"
    if marker.exists():
        previous = read_json(marker)
        if not resume or previous["fingerprint"] != digest(fingerprint):
            raise RuntimeError("Existing run: use --resume only with unchanged scientific configuration")
    else:
        if resume:
            raise RuntimeError("Cannot resume a run without its identity manifest")
        write_json(marker, {"name": name, "git_commit": commit, "fingerprint": digest(fingerprint), **fingerprint})

    # Import Unsloth before Transformers/TRL so its documented patches are applied.
    model, tokenizer = load_policy(cfg, seed)
    from datasets import Dataset
    from transformers import set_seed

    set_seed(seed)
    per_domain = {d: [t for t in tasks if t.domain == d] for d in DOMAINS}
    if len({len(v) for v in per_domain.values()}) != 1:
        raise RuntimeError("Equal-domain training counts are required; fix and publish the data")
    rows = []
    for i in range(len(per_domain["math"])):
        for domain in DOMAINS:
            task = per_domain[domain][i]
            rows.append({"prompt": policy_messages(task), "task_json": task.model_dump_json()})
    dataset = Dataset.from_list(rows)

    def rollout(prompts, trainer):
        """TRL repeats each prompt G times; generate one completion per supplied row."""
        results = [generate(trainer.accelerator.unwrap_model(trainer.model), tokenizer, prompt, cfg, log) for prompt in prompts]
        return {"prompt_ids": [r["prompt_ids"] for r in results],
                "completion_ids": [r["completion_ids"] for r in results], "logprobs": None,
                "full_trace": [r["trace"] for r in results], "truncated": [r["truncated"] for r in results],
                "duration": [r["seconds"] for r in results]}

    def occam_reward(completions, completion_ids, task_json, full_trace, truncated, duration,
                     trainer_state=None, **kwargs):
        """Verify first, then assess every eligible full trace with the frozen judge."""
        batch_tasks = [Task.model_validate_json(raw) for raw in task_json]
        verdicts = [verify(t, trace, cfg["docker_image"]) for t,trace in zip(batch_tasks, full_trace, strict=True)]
        judgments = [None] * len(verdicts)
        if arm != "accuracy" and any(v.correct for v in verdicts):
            with parked_policy(model):
                with QwenJudge(cfg, log) as judge:
                    for i, (task, trace, verdict) in enumerate(zip(batch_tasks, full_trace, verdicts, strict=True)):
                        if verdict.correct:
                            judgments[i] = judge.assess(task, trace)
        step = trainer_state.global_step if trainer_state is not None else 0
        shuffled = [None] * len(verdicts)
        if arm == "shuffled":
            for start in range(0, len(verdicts), cfg["group_size"]):
                eligible = [i for i in range(start, start+cfg["group_size"]) if verdicts[i].correct and judgments[i] and judgments[i].adequate]
                scores = [judgments[i].simplicity for i in eligible]
                random.Random(seed * 1000003 + step * 97 + start).shuffle(scores)
                for i, score in zip(eligible, scores, strict=True):
                    shuffled[i] = score
        rewards = []
        for i, (task, trace, verdict, judged) in enumerate(zip(batch_tasks, full_trace, verdicts, judgments, strict=True)):
            symbols = formal_length(trace)
            score = reward(verdict.correct, judged, arm, len(completion_ids[i]), symbols,
                           normalizers.get(task.domain), cfg["bonus"], shuffled[i])
            rewards.append(score)
            log.emit("rollout", run=name, step=step, task_id=task.id, domain=task.domain,
                     family=task.family, arm=arm, seed=seed, trace=trace, correct=int(verdict.correct),
                     verifier=verdict.model_dump(), judgment=judged.model_dump() if judged else None,
                     adequate=int(bool(judged and judged.adequate)), reward=score,
                     tokens=len(completion_ids[i]), formal_length=symbols, truncated=truncated[i], seconds=duration[i])
        log.emit("group", run=name, step=step, reward_spread=max(rewards)-min(rewards),
                 accuracy=sum(v.correct for v in verdicts)/len(verdicts))
        return rewards

    return fit_grpo(cfg, log, commit, arm, seed, pilot, resume, output, fingerprint,
                    judge_audit, model, tokenizer, dataset, rollout, occam_reward)


def check_initial_adapter(model):
    """Check the additive LoRA update before loading any saved checkpoint.

    Unsloth 2026.11.5 removes TRL's ref adapter creation in models/rl.py.
    The registered reference disables adapters. At initialization BA must be
    zero under PEFT's default zero-B initialization. This does not test kernels.
    https://huggingface.co/docs/peft/package_reference/lora
    """
    weights = [p for name, p in model.named_parameters() if name.endswith(".lora_B.default.weight")]
    if (set(model.peft_config) != {"default"} or not weights
            or any(not p.requires_grad or p.count_nonzero() for p in weights)):
        raise RuntimeError("Check adapter initialization and disabled-adapter reference")


def check_initial_kl(trainer, group_size, log):
    """Provisional safety check on KL as measured in the loss path, before any update.

    A nonzero value can reflect numerical differences. Zero after reduction and
    rounding cannot prove tokenwise equality. Investigate discrepancies on GPU
    before allowing a fresh run, without silently changing the training rule.
    """
    kl = trainer._metrics.get("train", {}).get("kl", [])
    # Unsloth 2026.11.5 defers scalar reads until logging. Read only the entries
    # destined for this exact list and leave its pending queue intact.
    # https://github.com/unslothai/unsloth/blob/main/unsloth/models/rl_replacements.py
    pending = getattr(trainer, "_unsloth_pending_metrics", ())
    values = [float(v) for v in kl] + [float(v) for target, v in pending if target is kl]
    passed = len(values) == group_size and all(v == 0 for v in values)
    log.emit("initial_reference_check", passed=passed, expected_microbatches=group_size,
             kl_by_microbatch=[v if math.isfinite(v) else str(v) for v in values])
    if not passed:
        raise RuntimeError("Missing or nonzero initial KL. Compare policy and reference token log probabilities before training.")


def fit_grpo(cfg, log, commit, arm, seed, pilot, resume, output, fingerprint,
             judge_audit, model, tokenizer, dataset, rollout, occam_reward):
    """Share the upstream TRL optimizer, checkpoints and logging across study designs."""
    import torch
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer
    name = output.name
    stop_requested = False

    def request_stop(signum, frame):
        """Finish the current optimizer step before saving full resume state."""
        nonlocal stop_requested
        stop_requested = True
        log.emit("interrupt_requested", signal=signum, run=name)

    previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    class LogCallback(TrainerCallback):
        """Live metrics and clean-interruption checkpointing at optimizer boundaries."""

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            # https://huggingface.co/docs/transformers/main_classes/callback#transformers.TrainerCallback.on_pre_optimizer_step
            # At a resumed positive step, nonzero KL is expected.
            if state.global_step == 0 and args.beta != 0:
                check_initial_kl(trainer, cfg["group_size"], log)

        def on_log(self, args, state, control, logs=None, **kwargs):
            log.emit("training_metrics", run=name, step=state.global_step, **(logs or {}))
            for key in ("grad_norm", "loss"):
                if key in (logs or {}) and not math.isfinite(float(logs[key])):
                    raise FloatingPointError(f"Nonfinite {key}")

        def on_step_end(self, args, state, control, **kwargs):
            monitor.check()
            if cfg.get("study") == "chain" and state.global_step == 1:
                control.should_save = True
            log.emit("optimizer_step", run=name, step=state.global_step,
                     peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            if stop_requested:
                control.should_save, control.should_training_stop = True, True
            return control

    steps = cfg["pilot_updates"] if pilot else cfg["updates"]
    args = GRPOConfig(output_dir=str(output), max_steps=steps, learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=1, gradient_accumulation_steps=cfg["group_size"], num_generations=cfg["group_size"],
        max_completion_length=cfg["max_completion_tokens"], beta=cfg["beta"], epsilon=cfg["epsilon"],
        loss_type="dr_grpo", scale_rewards="none", num_iterations=1, bf16=True,
        gradient_checkpointing=True, optim="adamw_torch", lr_scheduler_type="constant", warmup_steps=0,
        weight_decay=0, max_grad_norm=1.0, seed=seed, data_seed=seed, remove_unused_columns=False,
        temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"], min_p=0.0,
        repetition_penalty=1.0, use_vllm=False, report_to="none", logging_steps=1,
        save_strategy="steps", save_steps=cfg["checkpoint_updates"], save_total_limit=3,
        dataloader_num_workers=0, mask_truncated_completions=False)
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=args, train_dataset=dataset,
                          reward_funcs=occam_reward, rollout_func=rollout, callbacks=[LogCallback()])
    if args.beta != 0:
        check_initial_adapter(model)
    checkpoint = get_last_checkpoint(str(output)) if resume else None
    if resume and checkpoint is None:
        assert_unstarted_run(output)
        log.emit("restart_before_first_rollout", run=name, seed=seed,
                 reason="Previous attempt failed during startup; no checkpoint or rollout exists")
    start = time.monotonic()
    trainable_before = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    if cfg.get("study") == "chain":
        from safetensors.torch import save_file, load_file
        initial = output / "initial.safetensors"
        if initial.exists():
            saved = load_file(str(initial))
            if saved.keys() != trainable_before.keys() or any(
                    not torch.equal(saved[k], v) for k, v in trainable_before.items()):
                raise RuntimeError("Adapter initialization differs from original run")
        else:
            save_file(trainable_before, str(initial))
        log.emit("parameter_count", all_parameters=sum(p.numel() for p in model.parameters()),
                 trained=sum(p.numel() for p in trainable_before.values()))
    try:
        with MemoryMonitor(cfg["headroom_mib"], log, "training") as monitor:
            trainer.train(resume_from_checkpoint=checkpoint)
        # Full-state checkpoint at the final step includes optimizer/scheduler/RNG.
        trainer._save_checkpoint(trainer.model, trial=None)
        trainer.save_model(str(output / "adapter"))
        tokenizer.save_pretrained(output / "adapter")
        changed = sum(not torch.equal(trainable_before[n], p.detach().cpu()) for n,p in model.named_parameters() if p.requires_grad)
        status = {"name": name, "arm": arm, "seed": seed, "pilot": pilot, "steps": trainer.state.global_step,
                  "judge_qualified": judge_audit["passed"],
                  "waiver_permitted": cfg.get("allow_unqualified_training_judge", False),
                  "exploratory_judge_override": not judge_audit["passed"],
                  "target_steps": steps, "complete": trainer.state.global_step >= steps,
                  "seconds": time.monotonic()-start, "changed_parameter_tensors": changed,
                  "git_commit": commit, "fingerprint": digest(fingerprint)}
        if cfg.get("study") == "chain":
            from .io import file_hash
            from .chain.analysis import optimization
            events = read_jsonl(output / "events.jsonl")
            groups = [e for e in events if e["event"] == "group"]
            metrics = [e for e in events if e["event"] == "training_metrics"]
            status.update(study="chain", minimum_free_mib=monitor.minimum,
                          initialization=file_hash(initial),
                          adapter_hash=file_hash(output / "adapter/adapter_model.safetensors"),
                          optimization=optimization(groups, metrics, changed))
        write_json(output / "status.json", status)
        log.emit("training_finished", **status)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        del trainer, model
        clear_gpu()
    return output
