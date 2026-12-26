# What the reward can teach on the sampled groups

The [protocol](../amendment-005-chain-sum.md) calls for an optimizer check and separate counts of bonus variation and differences among correct traces. After examining the pilot and a partial training log, I added a descriptive partition of the observed bonuses, before seeing held-out results. This analysis does not affect training or the test decision.

Let C be binary correctness and R the final [reward](../../src/occam_rl/rewards.py). All incorrect candidates receive zero. The [training code](../../src/occam_rl/training.py) uses the [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) group mean and disables standard deviation scaling. Write B = R − C. Subtracting the group mean from R gives exactly the sum of centered C and centered B.

1. If B is constant, it cancels. All-wrong groups have no task advantage. All-correct groups can still supply an advantage when bonuses vary.
2. If every correct answer gets the same positive b and at least one answer fails, R = (1 + b)C. The bonus scales the existing advantage without changing which answers rank higher. Update magnitudes can still change. Neither optimizer state nor the KL penalty is held fixed across separate training runs.
3. If correct candidates receive different rewards, their tie under correctness is broken. This may reflect eligibility, a missing judge response, length or rating differences. The [replay](../../src/occam_rl/chain/validation.py) checks variation among eligible answers separately. A usable judgment and a differing judgment are distinct observations.

This is an algebraic decomposition of the same sampled responses, without new model calls. The [matched training controls](../amendment-006-step-control.md) test what happens under other training rules. Even with identical starts and task order, later responses can differ, so the decomposition cannot be used to predict the exact results of those controls.
