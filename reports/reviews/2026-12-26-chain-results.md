# Evidence review of the arithmetic comparisons

## Retained Occam training

The [retained run](../../results/chain/occam/status.json) passed the [registered optimization check](../amendment-005-chain-sum.md). [Token and parameter replay](../../results/chain/occam/replay.json) verified the actual arrays and matched each distinct judged trace to the saved request and answer. The independently checked initial file matches the training-only pilot's initial file, so the retained model did not start from the optimized pilot. The adapter was saved at the fixed endpoint. The [group counts](../experiments/chain/experiment.md) include all-wrong and all-right groups. Positive gradient norms in groups with uniform rewards cannot by themselves show learning from the task because the loss also includes a reference penalty.

[The first pair distinguished by the bonus](../experiments/chain/learnings.md) differs by an extra identity equation. The program can count it without a model. Every adequate request received the highest rating. Some requests were invalid, so the effective objective also depends on judgment availability. Reusing an identical request spreads a single failure across identical samples. The recorded request count and the number of affected samples are different denominators. These data show a functioning optimization path but no within-question preference between eligible responses from the judge. See [the algebraic check](2026-12-26-chain-signal.md).

The greedy comparison, matched training controls and separate sampling test address different questions. Do not select a checkpoint based on any of them. The original cross-domain hypotheses and the independent semantic evaluator remain outside this benchmark.

## First held-out readout

The retained policy produced valid terminal submissions throughout both panels. Every failure was a submitted wrong integer. Comparing the [four-term answers](../../results/chain/occam/test.jsonl) and [six-term answers](../../results/chain/occam/transfer.jsonl) with the frozen expressions shows arithmetic mistakes even in well-formed traces. All strict successes also met the ordered-equation condition. The [generated intervals](../experiments/chain/experiment.md) show how imprecise the smaller transfer panel is. Accuracy close to the upper bound makes paired disagreements particularly informative. No item or output was excluded.

## Unchanged ordinary control

The [frozen base policy](../../results/chain/prompt_ordinary/test.jsonl) hit the ceiling on the primary panel. Its input IDs match the retained treatment task by task. All four discordant cases were wrong integers submitted by Occam. Under the null, getting every discordant case in one direction has two-sided probability 2 × (1/2)⁴ = 0.125. An independent [SciPy binomial check](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) agreed with the [registered test](../amendment-005-chain-sum.md). The percentile bootstrap interval can exclude zero even here because resampling observed pairs cannot create an Occam win when none was observed. The exact test governs the decision. There is no evidence for the predicted improvement in this run.

Inspect the [longer unchanged outputs](../../results/chain/prompt_ordinary/transfer.jsonl). Most of the strict gains there are explained by correctly calculated final integers with missing answer tags in the baseline. The [paired tables](../experiments/chain/experiment.md) preserve both views. The transfer panel is descriptive and cannot rescue the primary prediction. The calibration medians were calculated from the disjoint calibration items, without either test set.
