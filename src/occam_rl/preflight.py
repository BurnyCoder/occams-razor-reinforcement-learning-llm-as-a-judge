"""Readiness, constructed judge audits, measured GPU fit, and budget selection."""

import importlib.metadata
import json
import platform
import subprocess
import time

from .gpu import MemoryMonitor, gpu_info
from .io import ROOT, digest, now, read_json, runs_dir, write_json
from .models import GemmaJudge, QwenJudge, clear_gpu, load_policy, parked_policy, revision
from .prompts import JUDGE, judge_messages
from .schema import DOMINANCE_GATE, OMISSION_GATE, Task
from .statistics import wilson


def resolve(cfg: dict, log) -> None:
    """Resolve official model/dataset revisions and one llama.cpp source commit."""
    from huggingface_hub import HfApi
    api = HfApi()
    revisions, files = {}, {}
    for model in (cfg["policy"], cfg["judge"], cfg["gemma_primary"], cfg["gemma_fallback"]):
        info = api.model_info(model)
        revisions[model] = info.sha
        if "gguf" in model:
            choices = [f.rfilename for f in info.siblings if f.rfilename.endswith(".gguf") and "mmproj" not in f.rfilename]
            if len(choices) != 1:
                raise RuntimeError(f"Ambiguous GGUF files: {choices}")
            files[model] = choices[0]
    for dataset in ("openai/gsm8k", "google-research-datasets/mbpp", "UGPhysics/ugphysics"):
        revisions[dataset] = api.dataset_info(dataset).sha
    release = json.loads(subprocess.check_output(["gh", "api", "repos/ggml-org/llama.cpp/releases?per_page=1"], text=True, timeout=60))[0]
    llama = release["target_commitish"]
    if len(llama) != 40:
        llama = subprocess.check_output(["git", "ls-remote", "https://github.com/ggml-org/llama.cpp.git", f"refs/tags/{release['tag_name']}"], text=True, timeout=60).split()[0]
    assets = [{"name": a["name"], "url": a["browser_download_url"], "digest": a["digest"]}
              for a in release["assets"] if "ubuntu-cuda-13.5-x64.tar.gz" in a["name"]]
    if len(assets) != 2:
        raise RuntimeError("Expected official CUDA 13.5 binary and runtime assets; review current release")
    manifest = {"revisions": revisions, "gguf_files": files, "llama_cpp_commit": llama,
                "llama_release": release["tag_name"], "llama_assets": assets, "evalplus_data_version": "v0.2.0"}
    write_json(ROOT / "manifests/revisions.json", manifest)
    log.emit("revisions_resolved", **manifest)


def doctor(cfg: dict, log) -> None:
    """Report actual runtime and fail if CUDA or sandbox infrastructure is unavailable."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU model fallback is prohibited")
    docker = subprocess.check_output(["docker", "image", "inspect", cfg["docker_image"], "--format", "{{.Id}}"], text=True, timeout=30).strip()
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "trl", "unsloth", "peft", "bitsandbytes", "fla-core", "triton")}
    result = {"gpu": gpu_info(), "python": platform.python_version(), "platform": platform.platform(),
              "cuda_runtime": torch.version.cuda, "compute_capability": list(torch.cuda.get_device_capability()),
              "packages": packages, "docker_image": docker}
    write_json(ROOT / "manifests/runtime.json", result)
    log.emit("doctor", **result)


def qualify(cfg: dict, log, role: str) -> None:
    """Locked constructed pairs and omissions; no training examples or test outcomes."""
    audit_file = cfg.get(f"{role}_audit", "configs/judge-audit.json")
    audit = read_json(ROOT / audit_file)
    judge_type = QwenJudge if role == "qwen" else GemmaJudge
    wins, rejected, invalid = 0, 0, 0
    rows = []
    with judge_type(cfg, log) as judge:
        for index, pair in enumerate(audit["pairs"]):
            task = Task(id=f"audit/pair/{index}", family="audit", split="audit", **{k: pair[k] for k in ("domain", "question", "reference")})
            better, worse = judge.assess(task, pair["better"]), judge.assess(task, pair["worse"])
            win = bool(better and worse and better.adequate and better.simplicity > worse.simplicity)
            wins += win
            invalid += int(better is None) + int(worse is None)
            rows.append({"id": task.id, "expected_dominance": win,
                         "better": better.model_dump() if better else None, "worse": worse.model_dump() if worse else None})
        for index, omission in enumerate(audit["omissions"]):
            task = Task(id=f"audit/omission/{index}", family="audit", split="audit", **{k: omission[k] for k in ("domain", "question", "reference")})
            judged = judge.assess(task, omission["trace"])
            # Invalid output is a gate failure, not evidence the judge recognized an omission.
            rejected += bool(judged and not judged.adequate)
            invalid += judged is None
            rows.append({"id": task.id, "judgment": judged.model_dump() if judged else None})
    model = cfg["judge"] if role == "qwen" else read_json(ROOT / "manifests/gemma-selection.json")["model"]
    result = {"role": role, "model": model, "revision": revision(model), "prompt_hash": digest(JUDGE), "audit_hash": digest(audit),
              "audit_file": audit_file, "operation_log": log.path.name,
              "wins": wins, "pair_count": len(audit["pairs"]), "dominance_ci95": wilson(wins, len(audit["pairs"])),
              "rejected": rejected, "omission_count": len(audit["omissions"]), "omission_ci95": wilson(rejected, len(audit["omissions"])),
              "invalid": invalid, "passed": wins/len(audit["pairs"]) >= DOMINANCE_GATE and rejected/len(audit["omissions"]) >= OMISSION_GATE, "rows": rows}
    write_json(ROOT / f"manifests/judge-{role}.json", result)
    # Retain every completed qualification, including failures and later revisions.
    stamp = now().replace(":", "-")
    write_json(ROOT / f"results/judge-audits/{role}-{stamp}.json", result)
    log.emit("judge_audit_complete", **{k:v for k,v in result.items() if k != "rows"})


def select_gemma(cfg: dict, log) -> None:
    """Select by measured memory only, before looking at evaluative performance."""
    task = Task(id="resource/gemma", domain="math", family="resource", split="resource",
                question="Solve 2x=6 and justify it.", reference="Divide by two, giving x=3.")
    # A deliberately long resource input, not a sampled baseline or a benchmark result.
    trace = ("The calculation checks a previously stated equality. " * 700) + "2x=6 implies x=3."
    failures = []
    for model in (cfg["gemma_primary"], cfg["gemma_fallback"]):
        try:
            with GemmaJudge(cfg, log, model) as judge:
                judge.assess(task, trace)
            write_json(ROOT / "manifests/gemma-selection.json", {"model": model, "revision": revision(model),
                        "selection_basis": "memory and runtime compatibility only", "failures": failures})
            return
        except (RuntimeError, OSError) as exc:
            failures.append({"model": model, "error": str(exc)})
            log.emit("gemma_fit_failure", **failures[-1])
    write_json(ROOT / "manifests/gemma-selection.json", {"model": None, "failures": failures})
    raise RuntimeError("Neither preregistered Gemma variant met the GPU requirement")


def profile(cfg: dict, log) -> None:
    """Maximum-size differentiable pass and role-switch identity checks on synthetic inputs."""
    model, tokenizer = load_policy(cfg, 991)
    import torch
    from transformers import set_seed
    set_seed(991)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"])
    chain = cfg.get("study") == "chain"
    evidence = {"gpu": gpu_info(), "operation_log": log.path.name}
    try:
        length = cfg.get("sequence_window", cfg["max_prompt_tokens"] + cfg["max_completion_tokens"])
        # Synthetic repeated tokens are exclusively a memory/load test, not training data.
        token = tokenizer.encode(" calculation", add_special_tokens=False)[0]
        inputs = torch.full((1, length), token, device="cuda", dtype=torch.long)
        with MemoryMonitor(cfg["headroom_mib"], log, "profile_backward") as backward:
            model.train()
            loss = model(input_ids=inputs, labels=inputs).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        evidence["backward_minimum_free_mib"] = backward.minimum
        del loss, inputs
        state = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        rng_before = torch.cuda.get_rng_state().clone()
        task = Task(id="resource/qwen", domain="math", family="resource", split="resource",
                    question="Solve 2x=6.", reference="Divide by two: x=3.")
        if chain:
            from .chain.runtime import SerializedJudge
            runtime = SerializedJudge(cfg, log)
            with runtime.active(model) as judge:
                judge.assess(task, "A calculation step is repeated. " * 700 + "<answer>3</answer>")
                # Exercise the actual resident, parked and reactivated quantized judge.
                probe = torch.tensor([[token, token]], device="cuda")
                with torch.inference_mode():
                    before = judge.model(input_ids=probe, use_cache=False).logits.clone()
            with runtime.active(model) as judge, torch.inference_mode():
                after = judge.model(input_ids=probe, use_cache=False).logits
                evidence["judge_roundtrip"] = torch.equal(before, after)
                del before, after, probe
            runtime.close()
        else:
            with parked_policy(model), QwenJudge(cfg, log) as judge:
                judge.assess(task, "A calculation step is repeated. " * 700 + "<answer>3</answer>")
        evidence["switch_weights_unchanged"] = all(torch.equal(state[n], p.detach().cpu()) for n,p in model.named_parameters() if p.requires_grad)
        evidence["switch_rng_unchanged"] = torch.equal(rng_before, torch.cuda.get_rng_state())
        # Force the full generation length to measure cache growth independent of EOS.
        shape = (cfg["eval_batch"], 8) if chain else (1, cfg["max_prompt_tokens"])
        prompt = torch.full(shape, token, device="cuda", dtype=torch.long)
        output_length = length - prompt.shape[-1]
        model.eval()
        log.emit("resource_prompt", purpose="worst-case generation", input_ids=prompt[0].tolist(), shape=shape)
        with torch.inference_mode(), MemoryMonitor(cfg["headroom_mib"], log, "profile_generation") as generation:
            from .models import stream_logger
            from .chain.runtime import BatchStream
            result = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                min_new_tokens=output_length, max_new_tokens=output_length,
                streamer=BatchStream(log) if chain else stream_logger(tokenizer, log, "resource"), use_cache=True)
            if tuple(result.shape) != (shape[0], length):
                raise RuntimeError("Incomplete context stress test")
        evidence["generation_minimum_free_mib"] = generation.minimum
        log.emit("resource_output", text=tokenizer.batch_decode(result.tolist(), skip_special_tokens=False))
        # Validate serialization of state as an independent prerequisite to long runs.
        checkpoint = runs_dir() / ("chain/preflight/optimizer.pt" if chain else "preflight/optimizer.pt")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, checkpoint)
        restored = torch.load(checkpoint, weights_only=True)
        optimizer.load_state_dict(restored["optimizer"])
        evidence["optimizer_roundtrip"] = len(optimizer.state_dict()["state"]) == len(restored["optimizer"]["state"])
        evidence["passed"] = all(evidence[k] for k in ("switch_weights_unchanged", "switch_rng_unchanged", "optimizer_roundtrip"))
        evidence["config_hash"] = digest(cfg)
        if chain:
            evidence["passed"] &= evidence["judge_roundtrip"]
            evidence.update(window=length, generation_batch=shape[0])
        write_json(ROOT / ("manifests/chain/preflight.json" if chain else "manifests/preflight.json"), evidence)
        log.emit("preflight_complete", **evidence)
    finally:
        del optimizer, model, tokenizer
        clear_gpu()


def select_budget(cfg: dict, log) -> None:
    """Freeze common updates from the Occam pilot timing rule, not its accuracy."""
    status = read_json(runs_dir() / "occam-seed17-pilot/status.json")
    if not status["complete"] or not status["changed_parameter_tensors"]:
        raise RuntimeError("Pilot must complete and demonstrate nonzero parameter updates")
    seconds_per_update = status["seconds"] / status["steps"]
    candidates = [n for n in (64, 128, 256) if n * seconds_per_update <= 8*3600]
    if not candidates:
        raise RuntimeError("No preregistered update budget fits; publish an amendment before proceeding")
    result = {"updates": max(candidates), "seconds_per_update": seconds_per_update,
              "selection_rule": "largest of 64/128/256 projected within eight hours", "pilot_status": status}
    write_json(ROOT / "manifests/budget.json", result)
    log.emit("budget_frozen", **result)
