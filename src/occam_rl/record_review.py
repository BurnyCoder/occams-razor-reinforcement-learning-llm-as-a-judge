"""Render the dated review from independently reconstructed counts."""

from .io import ROOT, read_json


def render_review():
    """Keep the original verdict separate from the post hoc paired differences."""
    data = read_json(ROOT / "results/record-checks.json")
    original = data["original"]
    greedy = data["counts"]["test"]
    primary = data["paired"]["test"]["prompt_ordinary"]
    sampled = data["paired"]["sampled"]
    n = data["counts"]["sampled"]["occam"]["n"]
    training = [r for a, r in data["training"].items() if a != "pilot"]
    flat = sum(r["distinct_rewards"] == 1 and r["kl"] > 0 and r["grad_norm"] > 0 for r in training)
    hub = "https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/frozen-data"
    overlaps = []
    for r in original["overlap"]:
        links = [f"[{r[s]}]({hub}/{s}.jsonl#L{r[s+'_line']})" for s in ("train", "test")]
        overlaps.append(f"| {r['operation']} | {' | '.join(links)} | {r['checked']} | `{r['shared'][0]}` |")
    pairs = []
    for a, p in sampled.items():
        for field in ("submitted", "wrong", "correct"):
            part = p[field]
            lo, hi = part["ci"]
            pairs.append(f"| {a} | {field} | {part['count']:+d} | {100*part['difference']:+.2f} | "
                         f"{100*lo:+.2f} to {100*hi:+.2f} |")
    sensitivity = []
    for split, r in data["equations"].items():
        sensitivity.append(f"| {split} | {r['rows']} | {r['old']} | {r['new']} | {r['lost']} | "
                           f"{r['gained']} | {r['proof_flips']} |")
    report = f"""# Independent review of the saved records · 2027-01-01

**Decision.** Preserve the pause. The [original hypotheses](../preregistration.md) remain untested. The [pilot](../../results/runtime/occam-pilot-thinking-events.jsonl) exhausted the limit on all {original['pilot']} rollouts, with no reward or semantic judgment. The [final training judge](../../manifests/judge-qwen.json) met the preference criterion on {original['wins']}/{original['pairs']} pairs and rejected {original['rejected']}/{original['omissions']} omissions. The [qualification rule](../../src/occam_rl/schema.py) failed. Neither an unqualified judge nor a correct integer establishes adequate reasoning.

## What changed on the arithmetic tests?

On the [greedy primary test](../amendment-005-chain-sum.md), Occam scored {greedy['occam']['correct']}/{greedy['occam']['n']} and unchanged Qwen scored {greedy['prompt_ordinary']['correct']}/{greedy['prompt_ordinary']['n']}. There were {primary['wins']} wins and {primary['losses']} losses for Occam. Under equal discordance probabilities the [two-sided exact McNemar test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) gives p = {primary['p']:.3g}. The direction remains unresolved. Resampling these observed pairs cannot produce a win for Occam. Treat the percentile interval accordingly. A ceiling leaves no room for an observed improvement over this baseline on these items. See [all controls and seed comparisons](../experiments/chain/experiment.md).

On the separate [sampled panel](../amendment-007-sampled-accuracy.md), every correct answer is a valid submission. For each of the {n} questions, correct = submitted − wrong submitted integer. The table subtracts each comparator from Occam over **all** questions. Conditioning on valid submissions would compare selected subsets. More valid submissions can coexist with more wrong answers, as happens against the unchanged prompt. Against correctness-only and step-only training the gain instead accompanies fewer wrong submitted integers. These descriptive differences cannot identify a causal effect of simplicity, formatting or the judge.

| Comparator | Outcome | Count difference | Difference (pp) | Pointwise 95% interval (pp) |
|---|---|---:|---:|---:|
{chr(10).join(pairs)}

The decomposition is post hoc. For each outcome we form paired differences, average within each shared batch of eight and use the mean ± 1.96 times the sample standard deviation of batch means divided by the square root of the number of batches. This [paired analysis](https://arxiv.org/abs/2411.00640) assumes independent batches. The intervals represent question and draw variation under that assumption. They omit training-seed uncertainty and selection of the diagnostic. The bounds cannot be subtracted because the components covary. The greedy and sampled items differ.

## Which step grades depend on the syntax?

The historical matcher can find `22 - 39 = -17` inside the false equation `1 + 22 - 39 = -17`. The [regression test](../../tests/test_chain.py) is a constructed counterexample. The proposed [binary-lines-v2 rule](../../src/occam_rl/chain/data.py) requires a whole binary equation on each line containing an equals sign before the answer. One enclosing dollar pair is optional. This narrows accepted notation, including rejection of inline explanations and unmatched delimiters. It does not check the truth of other prose. For example, [Occam sampled item 1388](../../results/chain/occam/sampled.jsonl#L1389) has correct arithmetic with an unmatched dollar sign.

| Panel | Traces | Old equations | New equations | Lost | Gained | Changed correct-with-steps |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(sensitivity)}

Events include the arithmetic pilot and training. The last column also requires the correct tagged answer. No strict integer score changes. This holds the text fixed and cannot predict learning under a changed reward. See [raw text and metrics](../../results/chain) and [checks by arm](../../results/record-checks.json).

## Public tasks and references

We checked file hashes, counts and distinct IDs across {original['tasks']} [frozen tasks](../../manifests/data.json). The following operations reproduce all supplied test outputs for the indicated tasks. Each shares at least one concrete example with training after adapting a length or exponent argument where needed. Sorting instructions specify different algorithms. Shared outputs alone cannot prove identical specifications, policy exposure or memorization. This targeted search supplies examples, not an exhaustive leakage estimate.

| Operation | Train | Test | Test cases checked | Shared training assertion |
|---|---|---|---:|---|
{chr(10).join(overlaps)}

The [prospective gate](../../src/occam_rl/scoring.py) holds these tasks. Resolve related tasks as groups and adjudicate [physics references](../../configs/physics-review.psv) before freezing new splits. The [numeric tests](../../tests/test_verifier_contract.py) reject malformed comma grouping, check half-increment endpoints across units and distinguish a tiny nonzero field from zero. [Rational magnitudes](https://docs.python.org/3.12/library/fractions.html) reduce boundary error. [Pint conversions](https://pint.readthedocs.io/en/stable/getting/tutorial.html) and angular reduction can still involve approximations. Compatibility with [EvalPlus](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/eval/__init__.py) cannot validate an incorrect public reference.

## What a later training run must resolve

In {flat}/{len(training)} retained arithmetic runs the first group had constant reward, a positive logged KL estimate and a positive gradient norm. Group centering in [GRPO](https://arxiv.org/abs/2402.03300) removes the relative reward signal there. The loss can also contain a reference penalty. The aggregates do not identify the cause. The [locked](../../uv.lock) [Unsloth patch](https://github.com/unslothai/unsloth/blob/main/unsloth/models/rl.py) changes the upstream reference path. Check the actual patched trainer. [Default LoRA initialization](https://huggingface.co/docs/peft/package_reference/lora) gives a zero additive update.

1. Keep the [paused run](../resume.md#chain-sum) separate. With explicit authorization, compare per-token policy and disabled-adapter log probabilities on identical IDs and masks before updating. Check dropout, precision, loss kernels and the reference path. The new [pre-update checks](../../src/occam_rl/training.py) fail closed on missing or nonzero initial KL. Rounding can trigger this hold or hide a discrepancy. The GPU path remains untested.
2. Qualify a fresh judge on held-out adequacy and formatting controls. Freeze the grammar, judge failure policy, splits, seed matrix and paired tests before collecting new outputs. Use new run directories and repeat matched controls. Preserve the [original version](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/37d02d07fcf18324d25af6e0bc065b815b39598a).

## Reproduction and limits

Use the [CPU instructions](../../docs/usage.md#cpu-only-scientific-reporting) and [reconstruction code](../../src/occam_rl/record_checks.py). The [machine-readable results](../../results/record-checks.json) retain the numerators, standard errors and first-step metrics. [Offline replay](../../docs/chain.md) also checks decoded tokens, judgment association and saved adapter arrays. Neither procedure reruns a model or certifies every external reference. Historical protocols and dated reports describe their own versions.
"""
    (ROOT / "reports/reviews/2027-01-01.md").write_text(report, encoding="utf-8")
