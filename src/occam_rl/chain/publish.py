"""Publish verified models, resume state and complete logs in the existing collection."""

from ..io import ROOT, digest, file_hash, read_json, write_json
from ..publishing import hub
from ..schema import PROMPT_ARMS
from .data import MANIFEST
from .design import assignment
from .study import directory


def publish(cfg, log, commit, label):
    """Keep these receipts distinct from the original three-domain release gate."""
    api, collection = hub(cfg)
    run = directory(label)
    source = ROOT / "results/chain" / label
    dataset = cfg["hf_artifacts_repo"]
    method, seed = assignment(label)
    record = dict(study="chain", arm=label, seed=seed, config_hash=digest(cfg),
                  collection=collection, git_commit=commit)
    if label not in PROMPT_ARMS:
        status = read_json(source / "status.json")
        if (status != read_json(run / "status.json") or not status["complete"]
                or status["arm"] != method or status["seed"] != seed):
            raise RuntimeError("Collect the complete run before publication")
        adapter = run / "adapter"
        if status["adapter_hash"] != file_hash(adapter / "adapter_model.safetensors"):
            raise RuntimeError("Adapter checksum mismatch")
        repo = "BurnyCoder/occam-rl-" + run.name
        api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
        card = source / "card.md"
        (adapter / "README.md").write_bytes(card.read_bytes())
        api.upload_folder(repo_id=repo, folder_path=str(adapter), commit_message=f"Publish {run.name} with evidence")
        state = api.upload_folder(repo_id=repo, folder_path=str(run), path_in_repo="training-state",
            allow_patterns=["initial.safetensors", "run.json", "status.json", f"checkpoint-{status['steps']}/**"],
            commit_message=f"Archive initialization and final checkpoint for {run.name}")
        api.add_collection_item(collection, item_id=repo, item_type="model", exists_ok=True)
        record.update(repo=repo, hf_commit=state.oid, complete=True, pilot=status["pilot"],
                      adapter_hash=status["adapter_hash"], adapter_config_hash=file_hash(adapter / "adapter_config.json"))
    else:
        for split in ("test", "transfer"):
            if not (source / f"{split}.jsonl").is_file():
                raise RuntimeError("Publish collected complete prompt evaluations only")
        record.update(repo=dataset, complete=True, artifact_type="evaluation")
    logs = api.upload_folder(repo_id=dataset, repo_type="dataset", folder_path=str(run),
        path_in_repo=f"runs/chain/{run.name}", allow_patterns=["*.jsonl", "*.json", "eval-*/**"],
        ignore_patterns=["adapter/**", "checkpoint-*/**", ".cache/**"],
        commit_message=f"Archive raw Chain Sum logs for {run.name}")
    record.setdefault("hf_commit", logs.oid)
    record["log_commit"] = logs.oid
    write_json(MANIFEST / label / "published.json", record)
    log.emit("chain_published", **record)
