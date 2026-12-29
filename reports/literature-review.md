# Literature review

## What can a judge comparison establish? · 2026-12-29

[Zheng et al.](https://arxiv.org/abs/2306.05685) document biases in LLM judgments, including sensitivity to verbosity. A preference for concise answers can also be a shortcut when the preferred response is always shorter. The [qualification examples and recorded judgments](reviews/2026-12-29-review.md#can-the-judge-measure-the-intended-preference) motivate separately varying length, formatting and adequacy. Agreement with human judgments on this task remains unmeasured.

## Chain Sum follow-up · 2026-12-26

The [Reasoning Gym paper](https://arxiv.org/pdf/2505.24760) describes procedural generation and task-specific difficulty controls. Its [Chain Sum generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) exposes the number of terms separately from operand size. This makes it possible to increase the number of transitions while keeping the same range of inputs and the same benchmark family. [Lightman et al.](https://arxiv.org/pdf/2305.20050) distinguish process from final outcome. In this experiment a deterministic check can verify the specific binary transitions the prompt requires. It cannot certify arbitrary surrounding reasoning.

[Miller (2024), §§2–5 and appendices](https://arxiv.org/pdf/2411.00640) separates variation in question difficulty from variation among answers sampled for each question. Changing decoding can change the quantity being estimated. Here a solution consists of an entire generated trajectory, so a first-token probability cannot replace checking an actual answer. We measure the greedy policy and a single draw under the training sampler separately. Procedural questions are cheap, so the latter uses new questions rather than many answers for each.

The [step-by-step verification study, §§2–4](https://arxiv.org/pdf/2305.20050) compares reward models trained with human step labels or outcome supervision and measures solution selection. Its estimates cannot be imported as effects of a policy update. The arithmetic ablation gives one score to a completed response. The contrast asks what is lost or gained by consulting an imperfect judge after deterministic checks.

[Reasoning Gym, §§2–5 and appendix A](https://arxiv.org/html/2505.24760v1) supplies parametric tasks and reports abrupt drops in performance as difficulty increases. Its curriculum example concerns spelled words. We reuse the [Chain Sum generator](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/arithmetic/chain_sum.py) and independently check each prefix sum. Generalization to more operations is a separate measurement. The [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B#thinking-mode) documents loops in thinking mode. This motivates switching off that mode while retaining explicit arithmetic. Task, budget and prompt also change, so the comparison with the old pilot cannot isolate the cause.

[Liu et al., §3 and appendix A](https://arxiv.org/html/2503.20783v2) distinguish response length and question difficulty biases in GRPO. Retain the constant denominator and unscaled centered rewards. [DAPO, §3.2](https://arxiv.org/html/2503.14476v1) motivates tracking prompts with uniform success or failure. We keep all sampled groups, including the uninformative ones, to preserve equal budgets and task order. A nonzero gradient alone can reflect the KL penalty. Check reward contrasts, parameter changes, then held-out accuracy separately.

Libor “Burny” Burian · 2026-11-17 · Before model experiments

## Scope and synthesis

The question is whether semantic parsimony, conditioned on both correctness and adequate justification, improves small-model mathematical, physical, and coding solutions relative to length rewards. This is an empirical operationalization, not a formalization of the entire philosophical principle.

| Perspective | What it contributes | Boundary for this experiment |
|---|---|---|
| William of Ockham, as discussed in the [Stanford Encyclopedia](https://plato.stanford.edu/entries/ockham/) | Avoid positing entities without necessity; necessity is essential to the maxim. | Do not remove necessary steps or assumptions. The familiar maxim has a complicated attribution history. |
| [SEP: Simplicity](https://plato.stanford.edu/entries/simplicity/) | Distinguishes elegance/syntactic simplicity from parsimony/ontological simplicity; simplicity depends on representation and background commitments. | Count concepts and assumptions separately from words; hold the task and explanatory obligations fixed. |
| [Grünwald's MDL tutorial](https://arxiv.org/abs/math/0406077) | Trades model description against unexplained data through a coding framework. | Motivates economical explanation, but a judge score is not a description-length code or MDL estimator. |
| [Wikipedia's Occam overview](https://en.wikipedia.org/wiki/Occam%27s_razor) | Accessible overview and route to historical/statistical perspectives. | Secondary orientation; contested historical attribution and empirical claims must be checked against primary sources. |

Our synthesis: **prefer the least unnecessarily complicated solution among solutions that meet the same correctness and explanatory obligations**. “Fewest elements” means fewest necessary conceptual commitments, not fewest printed characters. In physics, an explicitly needed idealization is preferable to silently omitting it. In code, readable use of an established abstraction can be simpler than a short obfuscated expression. In mathematics, a valid standard lemma can shorten a proof without making a missing justification valid. These are proposed rubric choices, to be audited.

## Closest technical work

[ConciseRL](https://aclanthology.org/2025.findings-emnlp.927/) is particularly close prior art: it uses an LLM conciseness reward, correctness gating, and explicitly discourages answer-only traces. Our separately audited binary sufficiency gate and multidimensional protocol are experimental design differences, not claims to invent semantic conciseness or reasoning completeness. Its [repository](https://github.com/RazvanDu/ConciseRL) is Apache-2.0.

Reading its appendix also provides a concrete caution. Figure 11 reaches the correct final answer for the roots-of-unity problem but describes all roots of `z^4+z^2+1` as primitive sixth roots. Algebraically, a primitive cube root satisfies `z^3=1`, `z!=1`, and therefore `z^4+z^2+1=z+z^2+1=0`; its order is three. This is a deductive counterexample to that intermediate statement, not an estimate of the method's error rate. The final answer remains six because primitive sixth roots are also present. Answer verification alone cannot certify the reasoning. [Source, Figure 11](https://aclanthology.org/2025.findings-emnlp.927.pdf).

| Source | Method and evidence relevant here | Reuse / difference |
|---|---|---|
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) | GRPO uses groups of outputs and relative rewards, avoiding a separate learned critic. | Reuse maintained GRPO machinery, with explicitly documented objective changes. Its original experiments do not validate our judges or GPU configuration. |
| [Understanding R1-Zero / Dr. GRPO](https://arxiv.org/abs/2503.20783) | Analyzes response-length and group-standard-deviation normalization; studies template effects, pretraining, ablations, and independent runs. | Use a constant token denominator and unscaled centered rewards. Keep a small KL term because our semantic reward is fallible; this differs from the paper's zero-KL experiments. |
| [ShorterBetter](https://arxiv.org/abs/2504.21370) | Defines the shortest correct sampled response as a length target, with fallback when no correct answer exists. Includes math/code evaluations, a collapse ablation, and reasoning-category analysis. | Strong prior art for concise RL. Our length arms are controlled matched-budget baselines, not exact reproductions of its SOL objective. |
| [O1-Pruner](https://arxiv.org/abs/2501.12570) | Studies length-harmonizing fine-tuning for efficient reasoning. | Motivates reporting accuracy and length jointly. Original code is [MIT](https://github.com/StarDewXXX/O1-Pruner). |
| [StepPruner](https://arxiv.org/abs/2510.03805) | Uses step-level reasoning structure and pruning incentives, including discussion of reward exploitation. | Counting paragraphs is not semantic simplicity; representation-changing attacks belong in our audit. [Code](https://github.com/Guncuke/StepPruner). |
| [LLM-as-a-judge / MT-Bench, §3.3](https://arxiv.org/abs/2306.05685v4) | Demonstrates position and verbosity biases; its self-enhancement investigation is inconclusive. | Blind judges to arm names; use a different model family for evaluation, perturb formatting, and report audit failures. Agreement does not prove validity. |
| [G-Eval](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/03/2303.16634.pdf) | Separates criteria, generated evaluation steps and form-based scoring, with probability-weighted ratings. Its evaluations concern summarization/dialogue and show sensitivity to evaluator design. | Clarify rating direction and evidence fields; this is not a replication of its scoring rule or proof of reliability for small local judges. |
| [GFPO](https://arxiv.org/abs/2508.09726) | Further evidence that group-level filtering and efficient reasoning objectives are active research topics. | Novelty must be limited to this particular adequacy-gated semantic comparison, not length-aware RL generally. |

The argument “complex explanations overfit” does not itself establish better generalization here. Statistical model complexity, explanatory complexity, and output length are different constructs. The [original registration](preregistration.md) plans tests on held-out tasks and template families. Those comparisons [remain untested](reviews/2026-12-27-original-study.md).

## Reusable implementation and data

Use [TRL](https://huggingface.co/docs/trl/grpo_trainer) rather than reimplementing PPO clipping; [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune) for documented Qwen3.5 optimization; [PEFT](https://huggingface.co/docs/peft/index) for adapters; [Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5) for text-only Qwen3.5; [bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes) for judge quantization; [llama.cpp](https://github.com/ggml-org/llama.cpp) for local Gemma GGUF inference. Version and model revision pins must be recorded. Supporting a model in documentation is not proof that a specific Blackwell laptop configuration works.

[Reasoning Gym](https://github.com/open-thought/reasoning-gym) supplies procedural-task patterns and exact-answer generators. [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), [UGPhysics](https://huggingface.co/datasets/UGPhysics/ugphysics), and [EvalPlus](https://github.com/evalplus/evalplus) supply public comparison tasks. Test counts alone do not establish correctness; generated programs must execute in isolation, and physics answers require unit-aware checks. Public benchmark exposure during pretraining remains unknown.

## Research practice

[Lones](https://arxiv.org/abs/2108.02497) motivates controls against leakage, inadequate baselines, and evaluation mistakes. [Lipton and Steinhardt](https://arxiv.org/abs/1807.03341) motivate separating explanation from speculation and improvements from claims of understanding. The [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) motivates explicit uncertainty, compute accounting, reproducibility, and limitations. The user's requested [Nanda research-process essay](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand) is contextual advice; its browser response was unreadable, so no substantive claim is attributed to it. [Schulman's research guide](https://joschu.net/blog/opinionated-guide-ml-research.html) is an additional methodological reference, not empirical support for the hypothesis.

## Reading and fact-check record

2026-11-19 independent update: see [source verification](source-verification.md) for exact inspected revisions, sections, reading depth and remaining limits. Earlier audit prose supplies no authority. The contextual references below are not claims that every external experiment or derivation has been independently reproduced.

Primary papers were retrieved as PDFs in a local, untracked literature cache. Technical decisions are checked against paper methods and current official documentation; sections not yet fully inspected remain on the implementation checklist. Numerical performance claims from prior papers are deliberately not transferred to this hardware or model family. The review is not an exhaustive novelty search and does not establish absence of similar work. Sources may be updated; resolved revisions belong in the experiment manifest.

## November 26 comparison with the registered intervention

ConciseRL's reward and judge prompts explicitly address correctness, reasoning completeness and conciseness. Its published positive results concern its models and benchmarks. Here the independent empirical question is the paired comparison of adequacy-gated semantic scoring with matched length rewards, correctness-only training and prompt-only instructions. Dr. GRPO removes two normalization factors. The local trainer additionally retains the configured reference-policy KL term. These specifications do not imply the effects of either paper transfer to the pilot. [ConciseRL, §§3–4 and Appendix](https://aclanthology.org/2025.findings-emnlp.927.pdf) · [Dr. GRPO, §3.2 and Appendix G](https://arxiv.org/html/2503.20783v2) · [Pinned TRL implementation](https://github.com/huggingface/trl/blob/v1.15.0/trl/trainer/grpo_trainer.py) · [Local reward implementation](../src/occam_rl/rewards.py)

## Continuing after the requested equations

[Caldarella et al. (2026), sections 2–3 and appendices C–D](https://arxiv.org/pdf/2606.02835) probe generated prefixes by prompting the model to terminate and answer. They distinguish redundant working from later deviations and explain why identifying a first correct prefix with the reference is an oracle procedure. Their intervention, model families and answer extractor differ from this study. Here the specified running equations make it possible to inspect what was actually written. A correct running total before a later wrong submission does not establish what Qwen would have answered under an earlier stopping rule.

## Local arithmetic and fidelity to the question

[Zheng et al., ProcessBench, §3.1](https://aclanthology.org/2025.acl-long.50.pdf) ask where the first mistake occurs. Later deductions can be locally sound given a false premise. Their [benchmark](https://huggingface.co/datasets/Qwen/ProcessBench) uses human annotations and does not require the annotators to assign error types. In our much narrower task, [exact integer checks](../src/occam_rl/chain/errors.py) let us ask whether a recorded response is a valid calculation on a different signed sequence. We report that as a post hoc property of the text. We do not run ProcessBench or use its scores.
