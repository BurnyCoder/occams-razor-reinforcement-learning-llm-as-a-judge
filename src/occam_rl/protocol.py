"""Reconstruct retained treatment, evaluator, decoding and scorer identities without models."""

import re
from statistics import median

from .io import digest, file_hash, read_json, read_jsonl
from .prompts import JUDGE, policy_messages
from .readiness import recount_audit
from .rewards import formal_length
from .schema import DOMAINS, PROMPT_ARMS, Task
from .scoring import scoring_identity, verified_eval_image


def evaluation_manifest(cfg, commit, arm, seed, split, limit, ids, root, runs):
    """Use one provenance contract for writing generations and replaying calibration."""
    protocol = evaluation_protocol(cfg, arm, seed, root, runs)
    return {"arm": arm, "seed": seed, "split": split, "limit_per_domain": limit, "tasks": ids,
            "git_commit": commit, "protocol": protocol, "provenance": {
                "policy_revision": protocol["base"], "judge_hash": protocol["evaluator"],
                "adapter_sha256": protocol["adapter"]},
            "exploratory_judge_override": protocol["waiver"],
            "config_hash": digest(cfg), "data": read_json(root / "manifests/data.json")["files"][f"{split}.jsonl"]}


def calibration_record(cfg, root, runs):
    """Reconstruct positive medians using only the ordinary seed-17 calibration population.

    The preregistration specifies k=1 if there are no positive lengths.
    https://docs.python.org/3.12/library/statistics.html#statistics.median
    """
    directory = runs / "prompt_ordinary-seed17/eval-calibration"
    manifest = read_json(directory / "manifest.json")
    commit = manifest.get("git_commit")
    tasks = [t for t in read_json(root / "manifests/data.json")["tasks"] if t["split"] == "calibration"]
    population = {t["id"]: t for t in tasks}
    expected = evaluation_manifest(cfg, commit, "prompt_ordinary", 17, "calibration", None,
                                   list(population), root, runs)
    if (not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit)
            or digest(manifest) != digest(expected) or len(population) != len(tasks)
            or len(tasks) != expected["data"]["count"]):
        raise ValueError("Calibration manifest disagrees with the frozen protocol or population")
    rows = read_jsonl(directory / "generations.jsonl")
    if len(rows) != len(population) or {r.get("task_id") for r in rows} != population.keys():
        raise ValueError("Missing, duplicate or unexpected calibration tasks")
    identity = dict(event="generation", arm="prompt_ordinary", seed=17, git_commit=commit,
                    manifest_hash=digest(manifest))
    for row in rows:
        task = population[row["task_id"]]
        fields = identity | {key: task[key] for key in ("domain", "family", "source")}
        ids, trace = row.get("completion_ids"), row.get("trace")
        if (any(row.get(k) != v for k, v in fields.items()) or type(row.get("seed")) is not int
                or not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids)
                or type(row.get("tokens")) is not int or row["tokens"] != len(ids)
                or len(ids) > cfg["max_completion_tokens"] or not isinstance(trace, str)
                or type(row.get("formal_length")) is not int or row["formal_length"] != formal_length(trace)):
            raise ValueError(f"Invalid calibration identity or lengths for {task['id']}")
    scales, fallback = {}, []
    for domain in DOMAINS:
        subset = [r for r in rows if r["domain"] == domain]
        if not subset or len(subset) != cfg["calibration_per_domain"]:
            raise ValueError(f"Wrong calibration sample size for {domain}")
        scales[domain] = {}
        for arm, field in (("token", "tokens"), ("formal", "formal_length")):
            values = [r[field] for r in subset if r[field] > 0]
            if not values:
                fallback.append(f"{domain}.{arm}")
            scales[domain][arm] = median(values) if values else 1
    scales["_calibration"] = dict(manifest_hash=digest(manifest), source_hash=digest(rows), fallback=fallback)
    return scales


def require_normalizers(cfg, root, runs):
    """Fail closed if a published scale or the calibration underlying it changes."""
    frozen = read_json(root / "manifests/normalizers.json")
    if digest(frozen) != digest(calibration_record(cfg, root, runs)):
        raise ValueError("Calibration drift from frozen normalizers")
    return frozen


def evaluation_protocol(cfg, arm, seed, root, runs):
    """Derive provenance from original files; evaluation-time waiver switches cannot erase history."""
    manifest = root / "manifests"
    revisions = read_json(manifest / "revisions.json")["revisions"]
    judge = read_json(manifest / "judge-gemma.json")
    selected = read_json(manifest / "gemma-selection.json")
    audit = read_json(root / cfg.get("gemma_audit", "configs/judge-audit.json"))
    expected_cases = [f"audit/pair/{i}" for i in range(len(audit["pairs"]))]
    expected_cases += [f"audit/omission/{i}" for i in range(len(audit["omissions"]))]
    if (judge["role"] != "gemma" or judge["model"] != selected["model"]
            or judge["revision"] != selected["revision"] or judge["revision"] != revisions[selected["model"]]
            or judge["prompt_hash"] != digest(JUDGE) or judge["audit_hash"] != digest(audit)
            or [r["id"] for r in judge["rows"]] != expected_cases or not recount_audit(judge)["passed"]):
        raise ValueError("Independent evaluator qualification is missing or inconsistent")
    task = Task(id="identity", domain="math", family="identity", split="dev", question="", reference="")
    protocol = dict(scorer=scoring_identity(), evalplus_image=verified_eval_image(), evaluator=digest(judge), base=revisions[cfg["policy"]],
                    instruction=digest(policy_messages(task, arm)[0]), adapter=None, training=None,
                    waiver=False, decoding=digest({k: cfg[k] for k in ("temperature", "top_p", "top_k",
                    "max_prompt_tokens", "max_completion_tokens")} | {"thinking": True, "min_p": 0,
                    "repetition_penalty": 1, "sampling": True}))
    if arm in PROMPT_ARMS:
        return protocol
    directory = runs / f"{arm}-seed{seed}"
    run, status = (read_json(directory / name) for name in ("run.json", "status.json"))
    if arm in ("token", "formal"):
        # Both controls share the calibration. Occam itself has no length scale.
        protocol["calibration"] = digest(require_normalizers(cfg, root, runs))
        if digest(run["normalizers"]) != protocol["calibration"]:
            raise ValueError("Training used different length normalizers")
    if run.get("scorer") != protocol["scorer"]:
        raise ValueError("Training used a missing or different scorer revision")
    fingerprint = {k: run[k] for k in ("config", "arm", "seed", "pilot", "data", "revisions", "normalizers", "judge", "scorer")}
    if (any((r["arm"], r["seed"], r["pilot"]) != (arm, seed, False) for r in (run, status))
            or not status["complete"] or status["steps"] != status["target_steps"]
            or digest(fingerprint) != status["fingerprint"] or status["fingerprint"] != run["fingerprint"]
            or run["revisions"]["revisions"][run["config"]["policy"]] != protocol["base"]
            or run["data"] != read_json(manifest / "data.json")["files"]["train.jsonl"]
            or run["judge"]["role"] != "qwen" or run["judge"]["model"] != run["config"]["judge"]
            or run["judge"]["revision"] != run["revisions"]["revisions"][run["config"]["judge"]]
            or run["judge"]["prompt_hash"] != digest(JUDGE)
            or run["judge"]["audit_hash"] != digest(read_json(root/run["config"].get("qwen_audit","configs/judge-audit.json")))
            or recount_audit(run["judge"])["passed"] != status["judge_qualified"]):
        raise ValueError("Training identity is incomplete or inconsistent")
    model_digest = file_hash(directory / "adapter/adapter_model.safetensors")
    protocol.update(adapter=model_digest, training=digest([run, status]),
                    waiver=bool(status["exploratory_judge_override"] or not status["judge_qualified"]),
                    matched_training=digest([{k: fingerprint[k] for k in ("config", "data", "revisions", "judge", "scorer")},
                                             status["target_steps"]]))
    return protocol
