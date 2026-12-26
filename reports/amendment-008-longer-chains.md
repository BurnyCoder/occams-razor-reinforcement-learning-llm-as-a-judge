# Eight-term arithmetic after a ceiling

Libor “Burny” Burian · Hypercurious Lab · 2026-12-26

This is a new **exploratory** experiment after seeing the [four- and six-term comparison](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/04bc95d/results/chain). Unchanged Qwen answered the entire primary panel correctly. Much of the apparent gain on six terms involved a missing answer tag. Neither finding will be replaced by this follow-up. The [original analysis](amendment-005-chain-sum.md), [seed checks](amendment-006-step-control.md) and [sampling study](amendment-007-sampled-accuracy.md) continue as specified.

## What would show useful arithmetic learning?

Predict that training directly on longer chains increases **complete ordered equation accuracy** relative to the unchanged ordinary model. This is the fraction of new eight-term expressions for which the model stops normally and includes exactly the seven expected signed binary equations in order. Use the existing equation checker independently of the final answer. An omitted or incorrect final tag alone does not invalidate correctly written equations. A missing, extra or wrong equality does. Keep strict final accuracy and the conjunction of correct equations and a correct tagged final answer adjacent. A gain in strict answers without an equation gain does not support the prediction. A tie or loss on the equation endpoint contradicts the direction on this sample.

Mathematical checking refers only to the required equations in the prescribed format. Unsupported prose, alternate valid derivations and incorrect reporting after a correct derivation are possible. This is neither a general reasoning test nor evidence for the original semantic hypotheses.

## Frozen design

Generate a new 256-expression training pool with seed 68000000 and 512 held-out expressions with seed 69000000. Use the pinned [Reasoning Gym generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py), eight positive two-digit operands, binary addition and subtraction, and the same three-term worked prompt. Use the same disjointness and independent integer checks across every earlier split. Publish manifests before training. Do not select or drop any item based on model performance.

After the earlier matrix, train a new seed 17 Occam adapter from the unchanged model using the same fixed budget, optimizer, prompt, sampler, GPU profile, judge and eligibility rule. Retain the final checkpoint. Train new matched correctness-only and deterministic step-only adapters. Match initialization, prompt order and update count within this cohort. No long-chain data go into the earlier adapters. Changing the training distribution can change both example difficulty and the number of generated tokens, so equal updates need not mean equal compute.

Evaluate nine policies on the identical eight-term panel with greedy decoding. Start with the newly trained Occam policy. Then run the unchanged ordinary, concise and full-rubric models, followed by the four-term Occam, correctness-only and deterministic step models at seed 17. Finish with the newly trained eight-term correctness-only model and the corresponding deterministic step model. Publish each trained model before evaluation. No semantic judge is used for evaluation.

## Analysis

Use paired task IDs. Report counts, Wilson intervals for the fraction of complete ordered equations and the three accuracy measures together with submission rate, loose last integer, average completion length and exhausted context. For each comparator give the equation difference against eight-term Occam, discordant counts and paired 95% percentile bootstrap intervals from 10,000 question resamples with seed 1997. Give the two-sided exact McNemar p-value for the single focal comparison against the unchanged ordinary model, only as a descriptive measure of evidence. A positive point estimate with an interval spanning zero or an exact p-value at least .05 leaves an improvement uncertain. There is no new confirmatory decision, pooled endpoint or adjustment of the original tests. Compare against correctness-only and the deterministic step bonus before attributing any advantage to judging. Report every run and negative result. Do not tune on this panel or expand the task again based on the outcome.
