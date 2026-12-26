# Additional Chain Sum controls and sensitivity · 2026-12-26

This is a prospective **extension** to [amendment 005](amendment-005-chain-sum.md), written after the [training-only pilot](experiments/chain/experiment.md) and while the first retained policy was training. No held-out policy results were available when these choices were specified. The initial arithmetic comparison and its statistical decision are unchanged. Keep all original arms, including the shuffled control. The original three-domain H1–H3 remain separate.

## Rationale

The pilot showed that a correctly tagged integer can receive different rewards solely because one trace repeats an equation. A judge can also fail to return a usable decision. The registered comparison with correctness alone changes both the deterministic step requirement and the judge. A deterministic step-only bonus helps distinguish these mechanisms. This is a response-level reward, not a learned process reward model. See [process supervision](https://arxiv.org/abs/2305.20050), [verifiable process feedback](https://arxiv.org/abs/2604.20659) and [uncertainty in RL evaluation](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf).

## Design

After the original single-seed matrix, train a seed 17 ablation with the same base policy, initial adapter, task order, prompt, optimizer, sampling, training budget, evaluation and endpoint. Give a verified final answer one point. Add the entire registered 0.2 bonus exactly when the deterministic ordered-equation check passes, with no judge. Its contrast with Occam jointly removes judgment failures, rejection and graded simplicity, and cannot separate them.

Then run the same Occam, correctness-only and deterministic step-only procedures under seeds 29 and 43, in that order within each seed. Use fresh initialization from the same base, changing the training seed throughout. A changed seed can change both the initialization and which training expressions are selected. Check identical starting tensors and the actual question order *within* each seed across the three procedures. Keep the final checkpoint and report every attempted run. Publish each Occam checkpoint before the corresponding new seed's controls. The deterministic unchanged-model ordinary comparator is shared and is not another training replicate. Length, shuffle and prompt variants remain in the original matrix.

## Interpretation and failure conditions

For each seed give the strict four-term answer count, full-equation success, six-term transfer and paired differences of Occam minus each control. Count whether Occam exceeds the same unchanged policy, correctness-only and the deterministic step bonus on four terms in each run. A tie or loss refutes a strictly positive direction in every observed run. Report all individual values and ranges. These checks are descriptive, with no new significance decision, selection, pooled question count or inference to a seed population. An improvement over the unchanged model alone does not establish added value of a learned judge. A small or ineffective shuffle means that the shuffled control has little power to distinguish ranking mechanisms.

The question-level win and loss breakdown is also descriptive. For each discordant pair classify the losing output as a submitted wrong integer or no valid submission. Record whether its last integer would have matched. An incidental match does not establish that the model calculated correctly. All malformed answers remain failures of the registered strict endpoint. Never tune training, decoding, task selection or scoring on these evaluations.
