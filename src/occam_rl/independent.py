"""Rebuild the December 29 review from frozen records without loading model weights."""

import math
import re
from pathlib import Path

from . import oracle_review
from .chain import equation_review, equivalence, initial_review, judge_review
from .io import ROOT, data_dir, read_json, read_jsonl, write_json

REVIEW = "reports/reviews/2026-12-29-review.md"
EVIDENCE = "results/audit/2026-12-29.json"
REVISION = "fd3919c19931a6700dd16429540007beaf4cf037"
PROJECT = "https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge"
LINK = f"{PROJECT}/blob/main/{REVIEW}"


def check_text(tokenizer, row):
    """Two copies of the same string do not prove that the generated IDs decode to it."""
    if tokenizer.decode(row["completion_ids"], skip_special_tokens=False) != row["trace"]:
        raise ValueError(f"Trace differs from saved tokens for {row.get('task_id', 'training sample')}")


def paired_exact(left, right):
    """Sum equally or more extreme outcomes under the conditional binomial null.

    https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
    """
    diffs = [int(a) - int(b) for a, b in zip(left, right, strict=True)]
    wins, losses = diffs.count(1), diffs.count(-1)
    n = wins + losses
    mass = sum(math.comb(n, k) for k in range(n + 1) if abs(2*k - n) >= abs(wins - losses))
    return wins, losses, mass / 2**n


def replay(results: Path, cfg, chain):
    """Retokenize policy messages, decode completions and independently score final totals.

    https://huggingface.co/docs/transformers/chat_templating
    The logged batches include retries. Only committed rows enter the estimates.
    """
    from transformers import AutoTokenizer
    revision = read_json(ROOT / "manifests/revisions.json")["revisions"][cfg["policy"]]
    tokenizer = AutoTokenizer.from_pretrained(cfg["policy"], revision=revision, local_files_only=True)
    counts = dict(prompt_rows=0, training=0, evaluation=0)
    for arm in sorted(results.iterdir()):
        for log in ("events", "evaluation", "sampling"):
            for row in read_jsonl(arm / f"{log}.jsonl"):
                if row["event"] == "llm_prompt" and row["role"] == "policy":
                    tokens = tokenizer.apply_chat_template(row["messages"], tokenize=True,
                        add_generation_prompt=True, enable_thinking=False, return_dict=False)
                    if tokens != row["prompt_ids"]:
                        raise ValueError(f"Policy template mismatch in {arm.name}/{log}")
                    counts["prompt_rows"] += len(tokens)
                if log == "events" and row["event"] == "llm_output" and row["role"] == "policy":
                    check_text(tokenizer, row)
                    counts["training"] += 1
    greedy = {}
    for split in ("calibration", "test", "transfer", "sampled"):
        for path in sorted(results.glob(f"*/{split}.jsonl")):
            scores = []
            for row in read_jsonl(path):
                check_text(tokenizer, row)
                total = sum(map(int, row["question"].replace(" ", "").replace("-", "+-").split("+")))
                text = row["trace"].strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
                text = text.replace("−", "-")
                tags = re.findall(r"</?answer\b", text.lower())
                answer = text.rpartition("<answer>")[2].removesuffix("</answer>").strip()
                valid = (row["stop"] == "eos" and tags == ["<answer", "</answer"]
                         and text.endswith("</answer>") and bool(re.fullmatch(r"[+-]?[0-9]+", answer)))
                correct = valid and int(answer) == total
                if (str(total), valid, correct) != (row["target"], row["submitted"], row["correct"]):
                    raise ValueError(f"Independent strict score mismatch in {path} at {row['task_id']}")
                scores.append(correct)
            counts["evaluation"] += len(scores)
            if split == "test":
                greedy[path.parent.name] = scores
    exact = {}
    for arm, pair in chain["comparisons"]["test"].items():
        wins, losses, p = paired_exact(greedy["occam"], greedy[arm])
        if (wins, losses, p) != (pair["wins"], pair["losses"], pair["p"]):
            raise ValueError(f"Unmatched exact paired test for {arm}")
        exact[arm] = dict(wins=wins, losses=losses, p=p)
    return dict(**counts, tokenizer_revision=revision, exact=exact)


def collect(cfg, chain):
    """All post hoc diagnostics are separate from submitted scores and training feedback."""
    results = ROOT / "results/chain"
    initial = data_dir().parent / "pause-20261227/chain-long-occam-seed17/initial.safetensors"
    return dict(baseline=REVISION, replay=replay(results, cfg, chain),
                oracle=oracle_review.collect(data_dir()), judgment=judge_review.collect(results),
                equations=equation_review.collect(results), alternative=equivalence.collect(results),
                initialization=initial_review.collect(results, initial))


def summary(data):
    """Use one measured summary across publication surfaces."""
    judge, alt = data["judgment"], data["alternative"]
    control = alt["arms"]["accuracy"]
    old, new = (100*control[k + "_pair"]["difference"] for k in ("original", "expanded"))
    return (f"Judge output parsed for only one version in {judge['discordant']}/{judge['pairs']} matched "
            "pairs that differed by a blank line. The judge could therefore change training credit for "
            "identical arithmetic. On the sampled panel, accepting two additional exact ways of writing "
            f"the steps narrows Occam’s lead over correctness-only training from {old:.2f} to {new:.2f} "
            "percentage points for a correct tagged answer with steps. These post hoc checks leave "
            "the registered scores unchanged.")


def publish(cfg, chain):
    """Render a dated review and the evidence tables in the same build as the paper."""
    data = collect(cfg, chain)
    original = read_json(ROOT / "results/scientific-audit.json")
    write_json(ROOT / EVIDENCE, data)
    intro = summary(data)
    parts = [judge_review.markdown(data["judgment"]), initial_review.markdown(data["initialization"]),
             equivalence.markdown(data["alternative"]), equation_review.markdown(data["equations"])]
    report = (ROOT / "reports/reviews/independent.template.md").read_text(encoding="utf-8")
    replayed, p = data["replay"], chain["comparisons"]["test"]["prompt_ordinary"]
    trial = next(t for t in original["qualifications"] if t.get("suite") == "judge-audit-v3.json")
    n = original["counts"]
    text = report.format(intro=intro, oracle=oracle_review.markdown(data["oracle"]),
                         checks="\n\n".join(parts), n=n, trial=trial, pilot=original["pilot"],
                         replay=replayed, primary=p, raw=chain["panels"]["test"],
                         sensitivity=chain["sensitivity"], progress=chain["progress"])
    (ROOT / REVIEW).write_text(text, encoding="utf-8")
    return intro, parts
