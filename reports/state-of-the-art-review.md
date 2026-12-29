# State of the art and gap

## Validity of arithmetic credit · 2026-12-29

[Reasoning Gym](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) supplies the task generator. The [project-specific grading code](../src/occam_rl/chain/data.py) adds answer tags and a prescribed derivation. The [alternative-notation comparison](reviews/2026-12-29-review.md#post-hoc-check-of-equivalent-arithmetic) shows why scores under this rule cannot be ranked directly against published final-answer results.

## Bounded arithmetic follow-up · 2026-12-26

The [initial measured comparison](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/04bc95d/results/chain) exhibits a ceiling for greedy questions with four operands and a formatting effect on longer questions. To address both limitations the [longer follow-up](amendment-008-longer-chains.md) changes chain length and separately verifies all required equations without using the final tag. It reuses the same [generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) and [training algorithm](https://huggingface.co/docs/trl/grpo_trainer).

The [evaluation literature](https://www.anthropic.com/research/statistical-approach-to-model-evals) distinguishes an average over the model's answers from a single deterministic decoding policy. [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation) already provides both behaviors. The sampled check reuses the training sampler and the deterministic answer checker. We do not select a best answer or credit the model for any success from multiple attempts.

[GRPO-VPS, §§3–4](https://arxiv.org/pdf/2604.20659) studies verifiable feedback with segmentation and finer credit assignment. Our narrower question can be addressed with a terminal indicator that every required transition is present. We use a single scalar per completion throughout the comparison and cannot claim to replicate per-step advantage estimation.

[TinyZero](https://github.com/Jiayi-Pan/TinyZero) demonstrates a compact verifiable-reward setup for Countdown. [Reasoning Gym](https://github.com/open-thought/reasoning-gym) lets us freeze a narrower difficulty band and check each operation without searching over equivalent expression trees. The new comparison targets small-model trainability on this task. It makes no leaderboard or general reasoning claim. [TRL](https://huggingface.co/docs/trl/grpo_trainer) supplies the optimizer loop, constant-denominator loss, reference-policy term and reward centering. The project keeps its failed judge qualification visible. Exact arithmetic offers a separate evaluation endpoint while independent semantic evaluation remains blocked.

2026-11-19 independent update: the model choices below are pinned candidates, not a verified newest/best ranking. Their runtime suitability is empirical and Gemma qualification remains pending. See [source verification](source-verification.md) for source revisions and limits.

Update before model results: [ConciseRL](https://aclanthology.org/2025.findings-emnlp.927/) already combines judged semantic conciseness with correctness and discourages missing reasoning. Treat this project as a controlled extension and evaluation study; direct replication is additional roadmap work.

2026-11-17. This is a scoped review of efficient reasoning and local implementation, not a leaderboard claiming coverage of every publication.

Existing work establishes several relevant approaches: sampled optimal length ([ShorterBetter](https://arxiv.org/abs/2504.21370)), length harmonization ([O1-Pruner](https://arxiv.org/abs/2501.12570)), step-level pruning ([StepPruner](https://arxiv.org/abs/2510.03805)), and changes to normalization in the RL objective ([Dr. GRPO](https://arxiv.org/abs/2503.20783)). Their training budgets, models, prompts, and metrics differ, so cross-paper score rankings would be misleading.

The [original design](preregistration.md) asks whether a local judge's semantic parsimony signal helps beyond matched length signals when both correctness and essential reasoning are required. No training judge passed [qualification](reviews/2026-12-27-original-study.md#training-and-judge-evidence). The [exploratory waiver](amendment-002-judge-decoding.md) permits investigating an imperfect reward without treating it as validated. Matching training conditions across the shaping arms would reduce confounding. Prompt-only controls compare the specific instructions tested. This design makes no claim to be the first semantic simplicity objective.

| Choice | Current official support | Consequence |
|---|---|---|
| Qwen3.5 small dense models | [Model cards](https://huggingface.co/Qwen/Qwen3.5-0.8B), [Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5) | Start small and profile, retain larger-model roadmap. |
| Local GRPO / BF16 LoRA | [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune), [TRL](https://huggingface.co/docs/trl/grpo_trainer) | Reuse supported implementations; avoid assuming four-bit training is interchangeable with BF16. |
| Candidate independent judge | [Google release history](https://ai.google.dev/gemma/docs/releases), [Gemma 4 documentation](https://ai.google.dev/gemma/docs/core), [pinned revisions](../manifests/revisions.json) | Try E4B first and consider E2B if memory precludes E4B. Both paths require independent qualification before evaluation. Suitability remains unresolved. |
| Structural formal proofs | [Lean expressions](https://lean-lang.org/doc/api/Lean/Expr.html), [proof validation](https://lean-lang.org/doc/reference/latest/ValidatingProofs/) | Proof-term and dependency measurements are future construct-validation work, not an implemented current reward. |

Main risks are weak small-model judges, reward exploitation, zero-variance rollout groups, insufficient statistical power, model-family dependence, public-data contamination, quantization effects, and compute limits. Each requires measurement; none is resolved merely by using Occam's razor as a label. See the frozen [analysis plan](preregistration.md).

## Scope of comparison · 2026-11-26

ConciseRL supplies a direct semantic-conciseness precedent. The local experimental design adds explicit adequacy and four graded simplicity dimensions with independent paired controls. The available pilot data supply no ranking against ConciseRL or any registered baseline. [ConciseRL](https://aclanthology.org/2025.findings-emnlp.927/) · [Registered design](preregistration.md) · [Pilot record](../results/runtime/occam-pilot-thinking-events.jsonl)
