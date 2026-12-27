"""Reconcile the December publication with its Git baseline and independent CPU calculations.

Run after the report build. This script uses no project imports or model code.
Git tree and diff formats: https://git-scm.com/docs/git-ls-tree and https://git-scm.com/docs/git-diff
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
BASE = "7f6d22e262351242ac793a8cf521f604808b393b"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(condition, context):
    if not condition:
        raise ValueError(context)


def preserve():
    """Keep inputs, original outcomes, diagrams and raw traces independent of presentation changes."""
    names = set(git("ls-tree", "-r", "--name-only", BASE).decode().splitlines())
    tracked = set(git("ls-files").decode().splitlines())
    require(names <= tracked, sorted(names - tracked))
    changed = set(git("diff", "--name-only", BASE).decode().splitlines()) & names
    for path in changed:
        if path.startswith(("manifests/", "configs/", "reports/amendment-", "reports/preregistration",
                            "reports/reviews/", "results/runtime/", "results/judge-audits/", "results/chain/")):
            require(path.endswith("/card.md") or path in {"configs/physics-review.psv", "results/chain/summary.json"}, path)
    for row in read("results/audit/hub-before.json"):
        require(row["match"] and hashlib.sha256(git("show", BASE + ":" + row["local"])).hexdigest() == row["sha256"],
                row["repo"])
    snapshot = read("results/audit/site-before.json")
    require(snapshot["git_commit"] == BASE, "Wrong Pages baseline")
    require({r["file"] for r in snapshot["files"]} == {p for p in names if p.startswith("site/")}, "Pages files")
    for row in snapshot["files"]:
        require(row["match"] and hashlib.sha256(git("show", BASE + ":" + row["file"])).hexdigest() == row["sha256"],
                row["file"])
    images = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    original = images.findall(git("show", BASE + ":README.md").decode())
    current = (ROOT / "README.md").read_text(encoding="utf-8")
    require(set(original) <= set(images.findall(current)), "README lost an illustration")
    require("completed sets passed the constructed checks" in current, "Judge headline")
    require((ROOT / "reports/paper.pdf").read_bytes() == (ROOT / "output/pdf/paper.pdf").read_bytes(), "PDF copies")
    # Resolve relative inline destinations outside code fences. HTTP availability is a separate check.
    for name in sorted(tracked):
        if not name.endswith(".md"):
            continue
        file = ROOT / name
        body = re.sub(r"^(\x60{3}|~{3})[^\n]*\n.*?^\1\s*$", "", file.read_text(encoding="utf-8"), flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", body):
            target = urlsplit(link)
            if not target.scheme and target.path:
                require((file.parent / unquote(target.path)).exists(), (name, link))
    return len(names), len(original)


def measure():
    """Reconcile the two exported dashboards and render comparisons directly from the saved evidence."""
    chain = read("site/chain.json")
    old = json.loads(git("show", BASE + ":site/chain.json"))
    require(chain == read("results/chain/summary.json"), "Arithmetic explorer")
    require(read("site/data.json") == read("results/summary.json"), "Original explorer")
    for key in ("training", "examples", "panels", "comparisons", "extra_pairs", "training_pairs", "sensitivity"):
        require(chain[key] == old[key], key)
    independent = read("results/audit/chain.json")
    equations = chain["post_hoc_sampled_equations"]
    require(equations["counts"] == independent["diagnostic_equations_regardless_of_final_answer"]["sampled"],
            "Post hoc equation counts")
    counts = read("results/scientific-audit.json")["counts"]
    physics = read("results/audit/original.json")["physics"]
    prior = {s.split("|")[0] for s in git("show", BASE + ":configs/physics-review.psv").decode().splitlines()
             if s.split("|")[-1].startswith("!")}
    require(prior <= set(physics["disputed_keys"]) and counts["blocked"] == physics["disputed"], "Physics holds")
    runs = list(read("results/audit/training.json")["runs"].values())
    def total(key):
        return sum(run[key] for run in runs)

    left, right = "occam", "prompt_ordinary"
    primary = independent["comparisons"]["test"][right]
    secondary = independent["comparisons"]["test"]["accuracy"]
    rows = independent["panels"]["sampled"]
    strict = independent["comparisons"]["sampled"][right]
    check = equations["paired"][right]
    def interval(pair):
        low, high = pair["ci"]
        return f"{100 * pair['difference']:+.2f} | {100 * low:+.2f} to {100 * high:+.2f}"

    return [
        f"**Judge qualification.** {counts['qualified']}/{counts['completed']} completed sets passed. "
        f"The designated answer was shorter on {counts['shorter']}/{counts['pairs']} constructed pairs. "
        f"**Physics.** {counts['blocked']}/{counts['physics']} references require review, up from {len(prior)}. "
        f"The additional {counts['blocked'] - len(prior)} holds apply to future grading.",
        f"**Chain Sum.** Reconstructed {sum(independent['expressions'].values()):,} expressions. Checked "
        f"{independent['training_rows']:,} training, {independent['calibration_rows']} calibration and "
        f"{independent['evaluation_rows']:,} held-out response records. Repeated questions across policies "
        "contribute multiple records.",
        f"**Training.** {total('invalid_calls')}/{total('judge_calls')} judge calls failed, affecting "
        f"{total('invalid_judged_samples')} samples. Across all completed arms, including the arithmetic pilot, "
        f"{total('multiple_accepted_samples')} groups contained multiple samples judged adequate. Only "
        f"{total('multiple_accepted_traces')} contained distinct accepted texts. Their mean rubric scores "
        f"differed within {total('different_eligible_ratings')} of those groups. "
        f"{total('constant_reward_positive_gradient')}/{total('groups')} groups had constant reward "
        "and a positive recorded gradient norm.",
        f"**Greedy decoding.** Against the unchanged ordinary prompt, Occam recorded {primary['wins']} wins "
        f"and {primary['losses']} losses on the primary panel (two-sided exact p = {primary['p']:.3g}). "
        f"Against correctness-only training the secondary comparison favored Occam (Holm p = {secondary['adjusted']:.4g}).",
        f"**One sampled response per question.** Both policies answered the same {rows[left]['n']:,} questions. "
        f"The intervals use {strict['batches']} paired batches. Differences are percentage points.",
        "| Check | Occam | Ordinary | Difference | 95% batch interval |\n|---|---:|---:|---:|---:|\n"
        f"| Registered strict answer | {rows[left]['correct']} | {rows[right]['correct']} | {interval(strict)} |\n"
        f"| Equations regardless of final answer, post hoc | {equations['counts'][left]} | "
        f"{equations['counts'][right]} | {interval(check)} |\n"
        f"| Last integer, diagnostic | {rows[left]['last_integer']} | {rows[right]['last_integer']} | "
        f"{100 * (rows[left]['last_integer'] - rows[right]['last_integer']) / rows[left]['n']:+.2f} | — |",
    ]


if __name__ == "__main__":
    files, figures = preserve()
    report = ROOT / "reports/reviews/2026-12-27-evidence.md"
    before, _, after = report.read_text(encoding="utf-8").split("<!-- measurements -->")
    report.write_text("<!-- measurements -->".join((before, "\n\n" + "\n\n".join(measure()) + "\n\n", after)),
                      encoding="utf-8", newline="\n")
    print(f"Retained {files} baseline paths and {figures} README illustrations. Compared saved endpoints and examples.")
