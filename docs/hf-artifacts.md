---
license: other
license_name: source-specific-research-artifacts
license_link: https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/docs/sources.md
task_categories:
- text-generation
language:
- en
tags:
- reinforcement-learning
- reproducibility
---
# Occam RL research artifacts

**Training is paused.** The [January review](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md) separates wrong integers from missing submissions and documents shared programming examples. The stricter equation grammar was tested on stored responses only. Applying it to training requires a fresh comparison.

The [December 29 independent review](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) finds cross-split programming task overlap, inconsistent references and different reward credit for identical arithmetic. Accepting additional exact derivations narrows the sampled gap against correctness-only training. All original scores and weights are preserved. The alternate calculation is post hoc.

**2026-12-27 pause.** The [arithmetic comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge#can-the-model-learn-to-show-its-arithmetic) include all initial, seed and single-draw results. Eight-term training stopped at a [local checkpoint](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/resume.md#chain-sum). There is no completed eight-term adapter or evaluation in this release.

The [independent review](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-evidence.md) links the original release, additional physics reference holds and a post hoc comparison of sampled equations. The frozen answers and recorded grades are unchanged.

The [format sensitivity check](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-followup.md) accepts one additional layout with exact equations and a separately displayed correct total. The observed sampled gap against the ordinary prompt changes sign under this post hoc rule. The interval includes zero. See the [earlier card](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/ea474f8acad13ec67891fc7fb62b8acd07cb9162/README.md) and [paired results](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md#post-hoc-check-of-answer-formatting).

The [Chain Sum follow-up](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) is a separate arithmetic experiment. See the [research README](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/research-README.md) for its status and paired comparisons. It uses [Reasoning Gym](https://github.com/open-thought/reasoning-gym) expressions with an explicit equation requirement and independent integer checks.

H1, H2 and H3 await retained, independently judged held-out comparisons. The prospective scoring amendment records prompt-visible code examples, corrected physics units and unresolved references. The stored training and qualification evidence retains its original scoring history. [Scientific audit](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-11-26-scientific-audit.md)

Research author: Libor “Burny” Burian. This dataset repository mirrors published source, frozen task splits, complete model outputs and evaluation records for the [research repository](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge). Uploads do not imply that training or evaluation succeeded. Inspect run status and raw records.

The implementation and original procedural generators are Apache-2.0. Public task records retain their original licenses and attribution: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) MIT, [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) CC-BY-4.0, and [UGPhysics](https://huggingface.co/datasets/UGPhysics/ugphysics) CC-BY-NC-SA-4.0. UGPhysics is used only for evaluation. Records and logs containing those tasks retain the source's conditions; this mixed collection is not covered by a blanket Apache license. See each task's source/license fields and the linked source notes before reuse.

`manifests/data.json` records file hashes, counts and task metadata for `frozen-data/`. See [the data contract](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/docs/data.md) for revisions, seeds and exclusions. `runs/` contains timestamped records, including failures. The original multitask pilot finished scheduled updates with no verifier-accepted trace or recorded tensor change. Its checkpoint exists, but interrupted-training resumption remains untested. Baseline and held-out policy evaluations for that original study are pending. See the [independent evidence audit](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/independent-fact-check.md).

The [Chain Sum results](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md) distinguish the training-only arithmetic pilot from retained adapters and unchanged-model prompt controls. The latter require no adapter. [Step and seed checks](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-006-step-control.md) are descriptive. All held-out arithmetic scores come from deterministic checks, independent of the unqualified training judge.

The [sampled evaluation](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-007-sampled-accuracy.md) uses one response per fresh expression. The [planned longer-chain evaluation](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-008-longer-chains.md) specifies ordered equations as its endpoint independently of the final answer tag. Compare policies within each panel using the [run matrix](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/runs.md) and [raw arithmetic records](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/tree/main/results/chain).
