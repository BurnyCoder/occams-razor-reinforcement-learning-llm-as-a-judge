# Does training improve accuracy when sampling?

Libor “Burny” Burian · Hypercurious Lab · 2026-12-26

This prospective **descriptive diagnostic** was added during training of the first retained arithmetic policy. Only sampled training data were available. The [original greedy primary endpoint](amendment-005-chain-sum.md), its six secondary comparisons and the [seed analysis](amendment-006-step-control.md) remain unchanged. No model selection, extra training, adjustment to the primary decision or optional stopping follows from this check. Report it regardless of the greedy results.

## Prediction and interpretation

Training maximizes a group-relative objective under stochastic decoding. A change to the probability of errors might not change the most likely token. Predict that Occam training increases strict single-draw accuracy relative to the unchanged model using the same sampler. A tie or loss contradicts this direction on the measured panel. An interval spanning zero leaves the direction uncertain. Compare to matched correctness-only and deterministic step training under precisely the same decoding. A gain over the unchanged policy is insufficient to attribute any change to the judge.

## Procedure

- After the initial matrix and seed checks, evaluate the final seed 17 Occam adapter, unchanged ordinary policy, correctness-only adapter and deterministic step adapter, in that order. Reuse exactly the published weights. Use no judge at evaluation.
- Draw 2,048 new four-term [Reasoning Gym Chain Sum](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) expressions with seed 66000000. Use the same generator, formatting and verification rules. Fail on any duplicate within this panel or with any earlier split. Freeze and publish the manifest and JSONL before inference. All policies see identical prompts and question order. No reference or answer goes into the prompt.
- Produce exactly one stochastic completion per question, using the training temperature of 1, top-p 0.95 and top-k 20. Use non-thinking mode and stop at either declared end token or the same combined context limit. Keep all failures. For batches of eight questions, reset the CUDA sampler to 67000000 plus the zero-based batch index before each generation. Use the same seeds across policies. This pairs the pseudorandom inputs and makes an interrupted batch repeatable. Generated trajectories and numerical kernels can still differ.
- Report the strict correct count and proportion, correct with steps, valid submissions, last integer, average length and context exhaustion. Keep wins and losses relative to Occam, counting a win only when Occam is strictly correct and the comparator fails. The paired effect is the difference of these counts divided by the number of questions.
- Calculate a descriptive 95% normal interval from the mean and sample standard deviation of the 256 paired batch differences. Divide the standard deviation by the square root of 256 for the standard error and use a 1.96 multiplier. Also show the paired standard error. Flag zero observed spread. There is no additional significance test. These intervals describe joint question and sampling variation for these fixed policies. They do not cover the effect of retraining.

## Why this design?

See [Miller (2024), §§3–5](https://arxiv.org/pdf/2411.00640) for effects of decoding and paired comparisons. The sample size is eight times the original greedy panel, chosen to give more precision for rare errors at a feasible local cost. Different questions in the two panels prevent a causal interpretation of the difference between greedy and sampled scores. Within the sampled panel, the independent units for uncertainty are batches because all eight draws use a common generator state. Preserve each completion and report partial runs as incomplete.
