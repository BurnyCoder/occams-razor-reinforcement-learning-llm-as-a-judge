"""Verify current public bytes; this does not establish historical push times.

Uses the Hub's documented repository API and SHA-256 LFS identities:
https://huggingface.co/docs/huggingface_hub/package_reference/hf_api
Run after source/card upload and Pages deployment, from a clean pushed checkout.
"""

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from huggingface_hub import HfApi

from occam_rl.publication import assert_published


def main():
    root = Path(__file__).resolve().parents[1]
    commit = assert_published()
    cfg = json.loads((root / "configs/experiment.json").read_text())
    audit = json.loads((root / "results/independent-fact-check.json").read_text())
    receipt = json.loads((root / ".local/hf-publication.json").read_text())
    if receipt["git_commit"] != commit:
        raise RuntimeError("Upload the current source before verification")
    checks = []

    def fetch(url):
        # A transient CDN error is different from a content mismatch. Never retry a bad digest.
        for delay in (1, 3, 0):
            try:
                with urlopen(Request(url, headers={"User-Agent": "occam-research-verification"}), timeout=60) as response:
                    return response.read()
            except (URLError, TimeoutError) as exc:
                if not delay or getattr(exc, "code", 503) not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(delay)

    def compare(url, expected, surface):
        actual = fetch(url)
        if actual != expected:
            raise RuntimeError(f"Published bytes differ: {url}")
        checks.append(dict(surface=surface, url=url, sha256=hashlib.sha256(actual).hexdigest()))

    pages = "https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/"
    for path in sorted((root / "site").rglob("*")):
        if path.is_file():
            name = path.relative_to(root).as_posix()
            expected = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
            compare(pages + path.relative_to(root / "site").as_posix() + "?audit=" + commit, expected, "pages")

    dataset = cfg["hf_artifacts_repo"]
    api = HfApi()
    revision = receipt["hf_commit"]
    hub_root = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/"
    files = {"README.md": "docs/hf-artifacts.md", "research-README.md": "README.md"}
    for name in ("paper/paper.md", "output/pdf/paper.pdf", "reports/independent-fact-check.md",
                 "reports/claim-register.json", "reports/amendment-004-scoring.md", "configs/physics-review.psv",
                 "results/scientific-audit.json", "reports/reviews/2026-11-26-scientific-audit.md",
                 "reports/summary.md", "results/tests/scientific-cpu.xml", "results/summary.json", "site/data.json"):
        files[name] = name
    for remote, local in files.items():
        compare(hub_root + remote, (root / local).read_bytes(), "huggingface-source")
    # The Hub exposes content identities for both Git blobs and large-file objects.
    # Compare the complete tracked inventory as well as fetching the principal surfaces.
    tree = {item.path:item for item in api.list_repo_tree(dataset,repo_type="dataset",revision=revision,recursive=True)}
    for local in subprocess.check_output(["git","ls-files"],cwd=root,text=True).splitlines():
        name = "research-README.md" if local=="README.md" else local
        url = hub_root+name
        expected = (root/local).read_bytes()
        if local == ".gitattributes":
            # The Hub appends LFS rules for uploaded binaries to the source attributes.
            actual = fetch(url)
            extra = actual.removeprefix(expected).splitlines()
            if not actual.startswith(expected) or not all(line.endswith(b" filter=lfs diff=lfs merge=lfs -text") for line in extra):
                raise RuntimeError("Unexpected Hub changes to .gitattributes")
            checks.append(dict(surface="source-attributes-with-hub-lfs-rules",url=url,sha256=hashlib.sha256(actual).hexdigest()))
            continue
        item = tree[name]
        sha = hashlib.sha256(expected).hexdigest()
        git_blob = hashlib.sha1(f"blob {len(expected)}\0".encode()+expected).hexdigest()
        if (item.lfs.sha256 != sha if item.lfs else item.blob_id != git_blob):
            raise RuntimeError(f"Hub source identity differs: {name}")
        checks.append(dict(surface="tracked-source",url=url,sha256=sha))
    for row in audit["frozen"]["files"]:
        url = hub_root + "frozen-data/" + row["file"]
        actual = hashlib.sha256(fetch(url)).hexdigest()
        if actual != row["sha256"]:
            raise RuntimeError(f"Published frozen data differ: {url}")
        checks.append(dict(surface="frozen-data", url=url, sha256=actual))

    model = "BurnyCoder/occam-rl-occam-seed17-pilot"
    pilot_revision = api.model_info(model).sha
    compare(f"https://huggingface.co/{model}/resolve/{pilot_revision}/README.md",
            (root / "docs/model-cards/occam-seed17-pilot.md").read_bytes(), "model-card")
    checkpoint_path = "training-state/checkpoint-4"
    tree = {item.path: item for item in api.list_repo_tree(model, revision=pilot_revision,
                                                         path_in_repo=checkpoint_path, recursive=True)}
    for name, expected in audit["preserved"]["checkpoint_sha256"].items():
        item = tree[checkpoint_path + "/" + name]
        url = f"https://huggingface.co/{model}/resolve/{pilot_revision}/{checkpoint_path}/{name}"
        actual = item.lfs.sha256 if item.lfs else hashlib.sha256(fetch(url)).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Published checkpoint differs: {name}")
        checks.append(dict(surface="checkpoint", url=url, sha256=actual))
    expected_repos = {dataset, model}
    for path in sorted((root / "manifests/chain").glob("*/published.json")):
        row = json.loads(path.read_text())
        repo = row["repo"]
        if repo == dataset:
            continue  # Unchanged-model prompts have evaluation records only.
        expected_repos.add(repo)
        info = api.model_info(repo, files_metadata=True)
        remote = f"https://huggingface.co/{repo}/resolve/{info.sha}/"
        compare(remote + "README.md", (root / "results/chain" / row["arm"] / "card.md").read_bytes(),
                "model-card")
        files = {f.rfilename: f for f in info.siblings}
        for filename, field in (("adapter_model.safetensors", "adapter_hash"),
                                ("adapter_config.json", "adapter_config_hash")):
            item = files[filename]
            actual = item.lfs.sha256 if item.lfs else hashlib.sha256(fetch(remote + filename)).hexdigest()
            if actual != row[field]:
                raise RuntimeError(f"Adapter differs from {path}: {filename}")
            checks.append(dict(surface="chain-adapter", url=remote + filename, sha256=actual))
    collection = api.get_collection(receipt["collection"])
    items = {item.item_id for item in collection.items}
    if not expected_repos <= items:
        raise RuntimeError("Existing research collection is missing an artifact repository")
    result = dict(verified_at=datetime.now(timezone.utc).isoformat(), git_commit=commit,
                  hf_source_commit=receipt["hf_commit"], collection=collection.slug,
                  collection_items=sorted(items), checks=checks)
    # Keep the live receipt outside Git: including it in its own source snapshot
    # would create a circular commit identity. A dated copy may be published later.
    destination = root / ".local/publication-verification.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verified_commit": commit, "checks": len(checks), "receipt": str(destination)}))


if __name__ == "__main__":
    main()
