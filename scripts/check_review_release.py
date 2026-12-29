"""Verify the publication against the immediate pre-review commit, offline and model-free."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
BASE = "fd3919c19931a6700dd16429540007beaf4cf037"


def git(*args):
    """Use repository bytes for the immutable baseline, including binary assets."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def require(value, label):
    if not value:
        raise ValueError(f"Review release check failed: {label}")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def preserve():
    """Check all starting paths and freeze original observations and dated reports."""
    base = set(git("ls-tree", "-r", "--name-only", BASE).decode().splitlines())
    tracked = set(git("ls-files").decode().splitlines())
    require(base <= tracked, sorted(base - tracked))
    require(all((ROOT / name).is_file() for name in tracked), "missing tracked files")
    immutable = ("results/runtime/", "results/judge-audits/", "results/chain/", "manifests/",
                 "reports/preregistration", "reports/amendment-", "reports/reviews/20")
    for path in set(git("diff", "--name-only", BASE).decode().splitlines()) & base:
        if path.startswith(immutable):
            require(path.endswith("/card.md"), path)
    old = git("show", BASE + ":README.md").decode()
    current = (ROOT / "README.md").read_text(encoding="utf-8")
    images = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    for target in images.findall(old):
        require(images.findall(current).count(target) >= images.findall(old).count(target), target)
    require(all(h in current for h in old.splitlines() if h.startswith("##")), "lost README heading")
    for name in sorted(p for p in tracked if p.endswith(".md")):
        path = ROOT / name
        text = re.sub(r"^(`{3}|~{3})[^\n]*\n.*?^\1\s*$", "", path.read_text(encoding="utf-8"), flags=re.M|re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            target = urlsplit(link)
            if not target.scheme and target.path:
                require((path.parent / unquote(target.path)).exists(), (name, link))
    print(f"Preserved {len(base)} baseline paths and {len(images.findall(old))} README image references.")
    print(f"Checked relative file links in {sum(p.endswith('.md') for p in tracked)} Markdown files.")


def reconcile():
    """Cross-check independent counts, published panels, and propagation of corrections."""
    chain = read("site/chain.json")
    require(chain == read("results/chain/summary.json"), "Chain Sum site")
    require(read("site/data.json") == read("results/summary.json"), "original study site")
    require((ROOT / "reports/paper.pdf").read_bytes() == (ROOT / "output/pdf/paper.pdf").read_bytes(), "PDF")
    data = read("results/audit/2026-12-29.json")
    require(data["baseline"] == BASE, "source release")
    counts = data["equations"]["splits"]
    require(counts["training"]["n"] == data["replay"]["training"], "training coverage")
    require(sum(v["n"] for k, v in counts.items() if k != "training") == data["replay"]["evaluation"],
            "evaluation coverage")
    for arm, row in data["alternative"]["arms"].items():
        original = chain["panels"]["sampled"][arm]
        require(original["proof"] == row["original"] and original["correct"] == row["correct"], arm)
        require(row["expanded"] == row["original"] + len(set(row["added_ids"])), arm)
    old = read("results/audit/original.json")["physics"]
    audit = read("results/scientific-audit.json")
    require(audit["counts"]["blocked"] == old["disputed"] + 2, "new physics holds")
    require(set(audit["inventory"]) == set(git("ls-files").decode().splitlines()), "incomplete path inventory")
    for name in ["README.md", "paper/paper.md", "reports/summary.md", "reports/experiments/chain/experiment.md",
                 "reports/reviews/2026-12-29-review.md", *ROOT.glob("results/chain/*/card.md")]:
        require("matched pairs that differed by a blank line" in (ROOT / name).read_text(encoding="utf-8"), name)
    print("Raw observations, panels, diagnostic counts, paper copies and card disclosures agree.")


if __name__ == "__main__":
    preserve()
    reconcile()
