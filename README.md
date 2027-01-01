# Occam RL: rewarding simple *and* complete reasoning with a local LLM judge

**Training remains paused.** The [January checks](reports/reviews/2027-01-01.md) separate missing submissions from wrong numbers, identify more overlap in the programming splits and correct future scoring. The original arithmetic results still use their original checker. A revised step reward requires **fresh matched training**. Never apply it to the [paused checkpoint](reports/resume.md#chain-sum). Before the first new update, compare policy and reference token probabilities on identical inputs and resolve any mismatch. CPU tests cannot establish the effect on learning.

**What can we conclude?** We tried rewarding a small language model for clear, complete reasoning. The unchanged model already solved every problem on the main arithmetic test. The trained model did better on a separate test with randomly sampled answers, but formatting affects that comparison. The [independent review](reports/reviews/2026-12-29-review.md) found that even a blank line could coincide with a different training reward for identical arithmetic. The original study has yet to test whether a judge teaches simpler reasoning.

**Before any future training**, resolve the [overlapping programming tasks and disputed references](docs/data.md), qualify a judge on fresh formatting controls, test complete equations and compare the starting policy with its reference. The [first update](reports/reviews/2026-12-29-review.md#was-the-first-update-driven-by-reward-differences) had a nonzero gradient without a reward difference. Its cause is unresolved. A revised reward needs a fresh matched comparison. Keep the saved partial run separate and paused.

<!-- PHASES:START -->

**Chain Sum progress** · Paused · 32/44 model phases complete (73%), 12 remaining. Training and each evaluation count separately. Durations vary.

Initial training 13/13 · Greedy evaluations 15/15 · Sampled evaluations 4/4 · Eight-term training 0/3 · Eight-term evaluations 0/9

Last completed at 2026-12-26 12:46 UTC — Step bonus, one sampled answer per question. Last logged update at 2026-12-26 13:29 UTC. Pause recorded at 2026-12-27 21:17 UTC. Occam (8 terms) saved 30/64 updates at checkpoint-30. The remaining 34 updates and all subsequent phases are postponed. No automatic restart is scheduled. Partial work is excluded from scores.

[Timings and hardware](reports/progress.md#generated-results) · [Run matrix](reports/runs.md) · [Latest results](#can-the-model-learn-to-show-its-arithmetic) · [Saved checkpoint](reports/resume.md#chain-sum)

<!-- PHASES:END -->

## Can the model learn to show its arithmetic?

**Answer format matters.** Some responses show the exact calculation and the right total but omit the required answer tags. The [format check](#post-hoc-check-of-answer-formatting) counts one additional layout observed in those responses. The observed sampled gap against unchanged Qwen changes sign and its interval includes zero. This analysis was chosen after inspection. [Example, rule and original results](reports/reviews/2026-12-27-followup.md)

**What changed in the [independent review](reports/reviews/2026-12-27-evidence.md).** The saved arithmetic scores reproduce. The sampled advantage over unchanged Qwen is smaller when we count the written equations regardless of the final answer or its tags. That [additional check](#post-hoc-check-of-sampled-equations) was chosen after seeing the results. The [training records](reports/reviews/2026-12-27-training.md) show no variation in accepted simplicity ratings within a group, so shuffling them could not test whether their ranking helped. The [original study](reports/reviews/2026-12-27-original-study.md) still lacks a qualified independent judge and a settled physics answer key.

[Interactive comparisons](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain) · [Run instructions](docs/chain.md) · [Paper](reports/paper.pdf) · [Model collection](https://huggingface.co/collections/BurnyCoder/occam-rl-adequate-and-parsimonious-reasoning-6afbab26f5969584c8f781e5)

The new [Chain Sum experiment](reports/amendment-005-chain-sum.md) asks a small model to add and subtract a sequence of numbers, showing each running total. We can check both the answer and every required equation with integer arithmetic. This gives us a way to test learning even while independent semantic judging remains unresolved.

The [run matrix](reports/runs.md) compares Occam training with the unchanged model under ordinary, concise and full-rubric prompts, as well as correctness-only, length and shuffled-reward training. Within a panel, the policies face identical held-out expressions. The original three-domain study and its failed thinking-mode pilot are preserved below.

A separate [step check and seed comparison](reports/amendment-006-step-control.md) asks whether the judge adds anything beyond checking every equation by program. It also checks how much the result changes when training starts from another random seed. These comparisons are descriptive. In the [explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain), select **Occam training seed** and a baseline to compare the answers on questions that only one of them solved.

The three Occam runs failed in different ways on the four-term questions. The first made arithmetic mistakes. The second kept calculating after reaching the right total. The third omitted a term or reversed its sign. The [post hoc breakdown](reports/experiments/chain/experiment.md#which-operations-did-the-model-write) checks all policies and leaves the original scores unchanged.

During training the model samples possible answers. The main test chooses its most likely next token each time. A [separate comparison](reports/amendment-007-sampled-accuracy.md) measures single-draw accuracy on fresh expressions. Each policy contributes one scored response per question. If a hardware check interrupts a batch, we retain its log and repeat the unsaved batch with the same seeds. [Retry details](reports/reviews/2026-12-26-chain-runtime.md)

In the arithmetic study, Qwen can generate until it emits a stop token or fills the [profiled window](manifests/chain/preflight.json) shared by the prompt and response. There is no separate policy output cap. Repetition is logged and a full window without a stop counts as failure. The [training judge](docs/chain.md) keeps its separate structured response limit.

Open **How long did Qwen keep generating?** in the [explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain) to see typical lengths and the token share spent on context failures. Choose **Context exhausted** in the question filter to inspect those outputs alongside the other policies.

After the unchanged model reached the ceiling on the main test, we registered an [exploratory eight-term follow-up](reports/amendment-008-longer-chains.md). It checks every running equation independently of the final answer tag. [Separate training and evaluation commands](docs/chain.md#eight-term-comparison) compare longer training examples with earlier adapters and unchanged Qwen on identical new questions.

<!-- CHAIN:START -->

On the main four-term test, the unchanged model solved every question. Occam solved 252 of 256. Improvement is unresolved at seed 17 (0 wins, 4 losses, two-sided exact McNemar p = 0.125). Correctness-only training scored 7.03 percentage points lower than Occam on those questions (Holm-adjusted p = 0.0032). Occam beat correctness-only training in 1 of 3 matched seeds on this panel. The retained Occam run passed the optimization check. Of 64 groups, the extra reward rescaled the correctness signal in 9 and distinguished correct answers in 1. Scores differed between eligible answers in 0/64 groups. In 54 groups the bonus left centered rewards unchanged. All samples received the same positive bonus in 37 groups and none received a bonus in 17. The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.

On four terms, Occam seed 29 solved 201/256. In 55 of its 55 failures, it wrote every requested equation correctly, continued with at least one extra operation and submitted a wrong integer. This post hoc observation leaves all scores unchanged.

With one sampled response per fresh four-term question, Occam's differences in percentage points were +4.93 versus unchanged, +6.30 versus correctness only, +2.49 versus step bonus. The paired 95% batch interval against unchanged Qwen was +3.50 to +6.36 percentage points. On 129 of 162 Occam wins, the unchanged model had no valid submission. The direction reverses under the last-integer check. The final integer matched on 1980/2048 for Occam and 2001/2048 for unchanged Qwen. This loose check can pick up incidental numbers. Omitting the answer tags changes the strict score even when the arithmetic is the same.

Post hoc, accepting the exact equations followed by a separate dollar-delimited correct total also credits 109 unchanged-model responses and 0 Occam responses. The resulting gap is -0.39 percentage points. The strict result above is unchanged.

Against correctness-only training, the control submitted a wrong number in 190 of 191 Occam wins and Occam submitted a wrong number in 59 of 62 Occam losses. Against the deterministic step bonus, the control submitted a wrong number in 78 of 78 Occam wins and Occam submitted a wrong number in 24 of 27 Occam losses. The remaining disagreements involved a missing or invalid submission. These comparisons use one training seed.

Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

![Occam scores and differences from the unchanged, correctness-only and step-only baselines by seed and question panel](site/figures/chain-matched.png)

![First-seed arithmetic scores against unchanged and correctness-only Qwen, with paired differences and group reward variation](site/figures/chain-summary.png)

| Policy | Train min | Four | Six | Four, sampled | Eight | Eight, equations |
|---|---:|---:|---:|---:|---:|---:|
| Occam | 60.2 | 252/256 | 63/64 | 1979/2048 | Pending | Pending |
| Unchanged | — | 256/256 | 58/64 | 1878/2048 | Pending | Pending |
| Concise | — | 256/256 | 63/64 | — | Pending | Pending |
| Full rubric | — | 256/256 | 60/64 | — | Pending | Pending |
| Correctness | 5.5 | 234/256 | 61/64 | 1850/2048 | Pending | Pending |
| Token length | 61.3 | 255/256 | 62/64 | — | — | — |
| Formal length | 56.3 | 236/256 | 57/64 | — | — | — |
| Shuffled | 55.1 | 250/256 | 59/64 | — | — | — |
| Step bonus | 6.7 | 250/256 | 58/64 | 1928/2048 | Pending | Pending |
| Occam (8 terms) | Pending | — | — | — | Pending | Pending |
| Correctness (8 terms) | Pending | — | — | — | Pending | Pending |
| Step bonus (8 terms) | Pending | — | — | — | Pending | Pending |

Counts show correct tagged answers unless labeled equations. Columns give the number of terms. Each column uses the same questions across policies. Only the sampled column uses stochastic decoding. Training minutes include optimization and judging inside the training loop. Dashes mean the phase is outside the schedule. Trained rows use seed 17.

### Four-term accuracy and uncertainty

| Policy | Strict | Accuracy | 95% Wilson | With steps | Submitted | Last integer | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 252/256 | 98.4% | 96.1% to 99.4% | 252/256 | 256/256 | 252/256 | 50.3 |
| Unchanged | 256/256 | 100.0% | 98.5% to 100.0% | 256/256 | 256/256 | 256/256 | 50.3 |
| Concise | 256/256 | 100.0% | 98.5% to 100.0% | 256/256 | 256/256 | 256/256 | 50.3 |
| Full rubric | 256/256 | 100.0% | 98.5% to 100.0% | 255/256 | 256/256 | 256/256 | 50.3 |
| Correctness | 234/256 | 91.4% | 87.3% to 94.3% | 234/256 | 256/256 | 234/256 | 50.1 |
| Token length | 255/256 | 99.6% | 97.8% to 99.9% | 253/256 | 256/256 | 255/256 | 50.6 |
| Formal length | 236/256 | 92.2% | 88.2% to 94.9% | 236/256 | 256/256 | 236/256 | 50.3 |
| Shuffled | 250/256 | 97.7% | 95.0% to 98.9% | 250/256 | 256/256 | 250/256 | 50.2 |

Context exhaustion across evaluated policies, including additional seeds, was zero.

**Four-term paired comparison.** A win means only Occam got the question right. Positive gaps favor Occam. The unchanged model is the primary comparison. [Holm](https://www.jstor.org/stable/4615733) adjusts the secondary tests. The [exact test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) governs the primary decision. When all observed disagreements favor one side, a paired bootstrap cannot sample a disagreement in the other direction. Its interval can therefore exclude zero even when the exact test is inconclusive.

| Comparator | Wins | Losses | Difference (pp) | 95% paired interval (pp) | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | — |
| Concise | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | 0.5 |
| Full rubric | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | 0.5 |
| Correctness | 22 | 4 | +7.0 | +3.5 to +10.9 | 0.000534 | 0.0032 |
| Token length | 1 | 4 | -1.2 | -3.1 to +0.4 | 0.375 | 0.75 |
| Formal length | 20 | 4 | +6.2 | +2.7 to +9.8 | 0.00154 | 0.00772 |
| Shuffled | 5 | 3 | +0.8 | -1.2 to +3.1 | 0.727 | 0.75 |

### Step bonus and seed sensitivity

The step bonus pays the full extra reward for a correct answer with all verified equations. It skips the judge. Four and Six give strict counts for each question length. With steps also requires every equation. Gaps are Occam minus the row in percentage points within that seed. Unchanged is a single shared greedy baseline. All seeds reuse the same test items.

| Seed | Method | Four | With steps | Six | With steps | Gap four | Gap six |
|---|---|---:|---:|---:|---:|---:|---:|
| 17 | Occam | 252/256 | 252/256 | 63/64 | 63/64 | — | — |
| 17 | Unchanged | 256/256 | 256/256 | 58/64 | 57/64 | -1.6 | +7.8 |
| 17 | Correctness | 234/256 | 234/256 | 61/64 | 61/64 | +7.0 | +3.1 |
| 17 | Step bonus | 250/256 | 250/256 | 58/64 | 58/64 | +0.8 | +7.8 |
| 29 | Occam | 201/256 | 201/256 | 62/64 | 62/64 | — | — |
| 29 | Unchanged | 256/256 | 256/256 | 58/64 | 57/64 | -21.5 | +6.2 |
| 29 | Correctness | 254/256 | 254/256 | 60/64 | 59/64 | -20.7 | +3.1 |
| 29 | Step bonus | 242/256 | 242/256 | 61/64 | 61/64 | -16.0 | +1.6 |
| 43 | Occam | 249/256 | 249/256 | 59/64 | 59/64 | — | — |
| 43 | Unchanged | 256/256 | 256/256 | 58/64 | 57/64 | -2.7 | +1.6 |
| 43 | Correctness | 255/256 | 255/256 | 62/64 | 62/64 | -2.3 | -4.7 |
| 43 | Step bonus | 255/256 | 255/256 | 62/64 | 62/64 | -2.3 | -4.7 |

Against unchanged, Occam was strictly higher on four terms in 0/3 available seed comparisons. Observed differences ranged from -21.5 to -1.6 pp.

Against correctness, Occam was strictly higher on four terms in 1/3 available seed comparisons. Observed differences ranged from -20.7 to +7.0 pp.

Against step bonus, Occam was strictly higher on four terms in 1/3 available seed comparisons. Observed differences ranged from -16.0 to +0.8 pp.

These are descriptive ranges. Changing the training seed can change both the initial adapter and which training expressions are selected. No questions are pooled across seeds.

### One sampled answer on fresh four-term questions

Each policy gets one draw using the training sampler on each new question. The paired intervals use the variation across batches of questions with shared random seeds. SE is the standard error in percentage points. The greedy and sampled panels use different questions. This descriptive check cannot isolate the effect of decoding. Context exhaustion counts are Occam 0/2048, Unchanged 7/2048, Correctness 1/2048, Step bonus 0/2048.

| Policy | Strict | Accuracy | 95% batch | With steps | Submitted | Last integer | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 1979/2048 | 96.6% | 95.8% to 97.5% | 1976/2048 | 2045/2048 | 1980/2048 | 50.3 |
| Unchanged | 1878/2048 | 91.7% | 90.5% to 92.9% | 1838/2048 | 1915/2048 | 2001/2048 | 63.7 |
| Correctness | 1850/2048 | 90.3% | 89.1% to 91.6% | 1603/2048 | 2047/2048 | 1850/2048 | 52.5 |
| Step bonus | 1928/2048 | 94.1% | 93.1% to 95.1% | 1920/2048 | 2048/2048 | 1928/2048 | 50.2 |

| Comparator | Wins | Losses | Difference (pp) | 95% paired interval (pp) | SE (pp) | Batches |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 162 | 61 | +4.9 | +3.5 to +6.4 | 0.73 | 256 |
| Correctness | 191 | 62 | +6.3 | +4.8 to +7.8 | 0.76 | 256 |
| Step bonus | 78 | 27 | +2.5 | +1.5 to +3.4 | 0.48 | 256 |

| Occam seed | Comparator | Same text | Wins | Wrong | Missing | Loose | Losses | Wrong | Missing | Loose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | Unchanged | 1391/2048 | 162 | 33 | 129 | 122 | 61 | 60 | 1 | 0 |
| 17 | Correctness | 1541/2048 | 191 | 190 | 1 | 0 | 62 | 59 | 3 | 1 |
| 17 | Step bonus | 1922/2048 | 78 | 78 | 0 | 0 | 27 | 24 | 3 | 1 |

Across all 2048 sampled items, Occam minus unchanged Qwen gave +130 valid submissions and +29 wrong submitted integers. Subtracting the second difference from the first gives +101 strict successes. This identity cannot separate a change in formatting from a change in arithmetic skill.

### Post hoc check of sampled equations

Occam wrote all expected equations in order and stopped normally on 1977/2048 responses. This check ignores the final answer and its tags. It counts equal signs and matches binary equations, without judging prose or requiring dollar signs. Gaps subtract the comparator from Occam. The same batch method gives descriptive intervals for these fixed policies. This additional check cannot isolate the cause of an error or change the registered strict result.

| Comparator | Equations | Occam only | Comparator only | Gap (pp) | 95% batch interval (pp) |
|---|---:|---:|---:|---:|---:|
| Unchanged | 1959/2048 | 80 | 62 | +0.88 | -0.23 to +1.98 |
| Correctness | 1603/2048 | 427 | 53 | +18.26 | +16.34 to +20.18 |
| Step bonus | 1920/2048 | 84 | 27 | +2.78 | +1.83 to +3.73 |

### Post hoc check of answer formatting

After inspecting failures, we kept every strict success and also counted one observed format. A normally stopped response must otherwise consist only of the exact reference equations and the correct integer on a separate final line, each line enclosed in dollar signs. We ignore blank lines and surrounding whitespace. This is narrower than taking the last integer. Occam scored 1979/2048 under this rule. The table shows each comparator's total and the paired difference from Occam (Occam minus comparator). These descriptive batch intervals do not account for choosing this check after inspecting responses. The registered scores stand.

| Comparator | Either form | Occam only | Comparator only | Gap (pp) | 95% batch interval (pp) |
|---|---:|---:|---:|---:|---:|
| Unchanged | 1987/2048 | 54 | 62 | -0.39 | -1.44 to +0.66 |
| Correctness | 1850/2048 | 191 | 62 | +6.30 | +4.81 to +7.79 |
| Step bonus | 1928/2048 | 78 | 27 | +2.49 | +1.55 to +3.43 |

See the archived counts and paired intervals at https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/results/chain/summary.json and the independent reconstruction at https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/results/audit/chain.json. The formatting example and original publication are at https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-followup.md.

### Post hoc check of equivalent arithmetic

The [original rule](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) requires a correct tagged answer and separate binary equations for the “with steps” score. Some answers instead evaluate the leftmost operation and carry the rest of the expression forward. We also counted exact chains of equalities in one dollar-delimited line or in separate dollar-delimited lines starting each continuation with `=`. Every substitution, the correct tagged total and a normal stop are required.

All counts use the same 2,048 sampled questions. Gaps are Occam minus each comparator in percentage points. Brackets give descriptive 95% normal intervals from [paired batches](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-007-sampled-accuracy.md) of 8.

| Policy | Original | Added on one line | Added on multiple lines | Expanded | Original gap | Expanded gap |
|---|---:|---:|---:|---:|---:|---:|
| Occam | 1976 | 0 | 0 | 1976 | — | — |
| Unchanged | 1838 | 0 | 0 | 1838 | +6.74 [+5.22, +8.25] | +6.74 [+5.22, +8.25] |
| Correctness only | 1603 | 135 | 21 | 1759 | +18.21 [+16.31, +20.12] | +10.60 [+8.97, +12.22] |
| Step bonus | 1920 | 0 | 0 | 1920 | +2.73 [+1.79, +3.68] | +2.73 [+1.79, +3.68] |

The first added correctness-only response, [chain/sampled/0001](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/results/chain/accuracy/sampled.jsonl#L2), shows `$33 - 75 + 11 - 35$ $= -42 + 11 - 35$ $= -31 - 35$ $= -66$` and ends with `<answer>-66</answer>`.

Part of the observed gap reflects the required notation. We chose these [layouts](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/src/occam_rl/chain/equivalence.py) after seeing the responses. Other valid derivations may still be missed. The intervals omit uncertainty from that choice and from retraining. The original scores and rewards are unchanged.

![Chain Sum examples](site/figures/chain-examples.png)

![Chain Sum paired](site/figures/chain-paired.png)

![Chain Sum accuracy](site/figures/chain-accuracy.png)

![Chain Sum training](site/figures/chain-training.png)

![Chain Sum poster showing the reward mechanism and all first-seed comparisons](site/figures/chain-poster.png)

[All paired results and examples](reports/experiments/chain/experiment.md) · [What earned a bonus](reports/experiments/chain/learnings.md) · [Raw records](results/chain)

<!-- CHAIN:END -->

## Original three-domain study

Can a local language-model judge reward **simpler, fully justified solutions** better than merely rewarding short outputs? This project studies that question with Qwen3.5, group-relative reinforcement learning and deterministic correctness checks across mathematics, introductory physics and Python programming. Independent Gemma 4 evaluation is planned and has not run.

[Paper PDF](output/pdf/paper.pdf) · [Interactive explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/occam-rl-adequate-and-parsimonious-reasoning-6afbab26f5969584c8f781e5) · [Pilot adapter and checkpoint (negative result)](https://huggingface.co/BurnyCoder/occam-rl-occam-seed17-pilot) · [Artifacts dataset](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts) · [Preregistration](reports/preregistration.md) · [Scientific audit](reports/reviews/2026-11-26-scientific-audit.md)

![Every recorded rollout of the exploratory Occam pilot, animated from the raw log](site/figures/pilot-rollouts.gif)

*Every recorded rollout of the exploratory pilot, one frame per rollout, drawn from the [raw event log](results/runtime/occam-pilot-thinking-events.jsonl). Each frame shows the recorded token count against the completion cap, the verifier's verdict and the end of that real output. Regenerated by `occam report`.*

## Original study in brief

**In plain language.** Rewarding short answers risks encouraging a model to skip important steps. Here a program first checks the final answer. A frozen local judge then looks for the necessary reasoning and rewards economical, clear explanations. A right answer with missing steps earns credit for being right alone. In the original thinking-mode pilot, the model ran out of space before it produced a gradeable answer. Its trainable parameters did not change. The judge also failed its qualification test, and that test was confounded with answer length. The original task mixture still lacks a matched comparison.

**For experts.** The policy uses [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) as a BF16 base model with [LoRA adapters](https://arxiv.org/abs/2106.09685) and a group-relative objective. It adopts [Dr. GRPO](https://arxiv.org/abs/2503.20783)'s constant token denominator and no group-standard-deviation scaling, but keeps a nonzero KL penalty to the initial policy. The reward is `R = C·(1 + λ·A·S)`.
- `C` is deterministic verified correctness;
- `A` is a binary adequacy verdict;
- `S ∈ [0,1]` is a four-dimension rubric score.

`A` and `S` come from a frozen, NF4-quantized [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) judge, and `λ` is set in [configs/experiment.json](configs/experiment.json). The preregistered tests are:
- **H1**: Occam beats token-length and formal-length rewards that use the same adequacy gate.
- **H2**: accuracy is noninferior to correctness-only training.
- **H3** (secondary): Occam beats three prompt-only controls.

A shuffled-simplicity control and held-out scoring by an independent [Gemma 4](https://ai.google.dev/gemma/docs/releases) judge complete the design. Evidence for this original protocol includes one exploratory pilot with no reward variance and zero gradients, failed judge qualification audits, and a replay showing that the constructed judge items cannot separate semantic simplicity from length. H1, H2 and H3 are untested. Jargon is explained in the [glossary](#glossary).

## The study in two images

![One-image summary for an X/Twitter post](site/figures/x-summary.png)

![Conference-poster summary of the study](site/figures/poster.png)

*Social-media summary (top) and conference-style poster (bottom). Every number, figure and example in both images is drawn by [`readme_assets.py`](src/occam_rl/readme_assets.py) from stored records.*

## Status of the original three-domain study

**The exploratory Occam pilot finished its scheduled updates and saved a checkpoint, without a demonstrated learning signal.**
- **Outputs.** All sampled traces hit the completion cap and failed verification. This does not establish that every mathematical statement in them was wrong.
- **Learning signal.** The log records zero reward variation and zero gradients, and the runtime comparison records no changed trainable tensors. Initial tensors were not saved separately, so that comparison cannot be reconstructed independently. See the [generated results](#key-results) and the [independent fact-check](reports/independent-fact-check.md).
- **Data and judge.** Data splits are frozen. The training judge still fails qualification; the training-only waiver preserves that failure.
- **Comparisons.** The original three-domain study still awaits a retained run and benchmark comparisons. The [arithmetic study](#can-the-model-learn-to-show-its-arithmetic) has a separate protocol and results.
- **Reward rule.** Under the [reward rule](docs/rubric.md), correct answers missing essential reasoning earn correctness credit but **no simplicity bonus**.
- **Execution order.** Model execution is configured for the local GPU. Retained Occam training must precede standalone baseline inference and baseline training.

**History of the pilot.**
- The first startup attempt stopped before any rollout because of a Unicode JSONL reader bug. The [documented fix](reports/runtime-integration.md) preserved the frozen data.
- The completed retry repeatedly reached the output limit without a finished answer. The correctness gate never admitted a trace to the training judge, so this pilot **did not test whether the semantic reward works**.
- See the [pilot report](reports/experiment-occam-seed17-pilot.md) and the [complete raw log](results/runtime/occam-pilot-thinking-events.jsonl).

**Candidate explanation (untested).** [Qwen's model card](https://huggingface.co/Qwen/Qwen3.5-0.8B#thinking-mode) documents that this small model is prone to thinking loops. The selected code-task output in [docs/examples.md](docs/examples.md) ends inside a repeated paragraph. An isolated test of thinking mode would keep the task mixture, explicit reasoning requirement and other pilot settings fixed. That comparison still requires a published amendment and a separate run. [Chain Sum](reports/amendment-005-chain-sum.md) disables thinking mode but also changes the task, prompts and scoring, so it cannot isolate the cause of the earlier failure.

**Historical pause.** The [resume instructions](reports/resume.md) preserve the earlier proposal for a controlled multitask restart. The separate arithmetic study changes several factors at once. The [pilot adapter and checkpoint files](https://huggingface.co/BurnyCoder/occam-rl-occam-seed17-pilot) remain available as a negative research artifact.

## Key results

Everything between the markers below is regenerated by `occam report` from stored records: highlights, the side-by-side comparison, training diagnostics, held-out scores and concrete examples. Training-rollout numbers are not held-out scores.

<!-- RESULTS:START -->

### Highlights

What does not work yet (negative results):

- **The exploratory pilot produced no learning signal.** 0/16 sampled training traces on 4 distinct tasks passed verification; 16/16 stopped at the 2048-token completion cap; 16/16 earned zero reward; the training judge scored 0 traces, so the semantic reward was never exercised. In occam-seed17-pilot, 0/4 rollout groups had any reward spread and 0 trainable tensors changed.
- **Training judge qualification.** 0/3 completed sets passed the constructed checks.
- **The constructed judge audit is confounded with length.** Always picking the shorter candidate matches the designated preference in 36/36 pairs, so these pairs cannot show whether a judge tracks semantic simplicity rather than length.
- **Public-task scoring caveats.** The frozen MBPP+ prompts contain assertions in 150/150 tasks, and their examples share scored input values in 149 tasks (146 with the same argument types). The physics reference review flags 54/150 public targets for adjudication.
- **Original three-domain hypotheses.** H1 is untested. H2 is untested. H3 is untested.

What works (infrastructure checks, not method results):

- **Reference program replay.** the native checker accepted 150/150 frozen canonical MBPP+ programs.
- **Recorded judge outputs replay exactly:** re-parsing the raw outputs of all 3 completed audits reproduces their stored totals.
- **Failures stay visible:** the archive includes failed checks and the pilot with no recorded change to trainable tensors.

### Better or worse, in plain language

- **Held-out tasks:** No trained or prompted method has a held-out comparison in the original three-domain study. All 8 registered arms are pending in the table below. The arithmetic comparison is separate.
- **Judge vs. length-only rule on the same constructed pairs:** judge-audit.json: judge 1/12, worse than the rule's 12/12; judge-audit-v2.json: judge 0/12, worse than the rule's 12/12; judge-audit-v3.json: judge 4/12, worse than the rule's 12/12. Every designated better response is also the shorter one, so this measures the audit's construction, not semantic judging; counterbalanced pairs are needed.
- **Pilot:** it has no matched comparison arm, so it is not evidence for or against the Occam reward relative to accuracy-only or length rewards.

[Correction record and original results](reports/reviews/2026-12-27-evidence.md) · [Physics rulings](configs/physics-review.psv) · [Raw judge records](results/judge-audits)

### Side by side: training judge vs. a length-only rule

| Constructed set | Training judge | Judge chose designated better response (95% Wilson) | Shorter-candidate rule, same pairs (95% Wilson) | Judge rejected inadequate trace (95% Wilson) | Shorter-candidate rule on single-trace omissions | Invalid judge outputs | Judge meets gate |
|---|---|---:|---:|---:|---|---:|---|
| judge-audit.json | Qwen/Qwen3.5-2B | 1/12 [0.01, 0.35] | 12/12 [0.76, 1.00] | 7/10 [0.40, 0.89] | not applicable | 16/34 | no |
| judge-audit-v2.json | Qwen/Qwen3.5-4B | 0/12 [0.00, 0.24] | 12/12 [0.76, 1.00] | 5/10 [0.24, 0.76] | not applicable | 18/34 | no |
| judge-audit-v3.json | Qwen/Qwen3.5-4B | 4/12 [0.14, 0.61] | 12/12 [0.76, 1.00] | 8/10 [0.49, 0.94] | not applicable | 9/34 | no |

Preregistered gate: choose the designated better response in at least 80% of pairs and reject at least 90% of inadequate traces. A judge win also requires an adequate verdict for the better response; an invalid output counts as a failure.

![Training judge vs. shorter-candidate rule on constructed audits, with 95% Wilson intervals](site/figures/judge-comparison.png)

### Training diagnostics (exploratory pilot)

| Run | Updates | Correct / traces | Truncated | Groups with reward spread | Changed tensors | State |
|---|---:|---:|---:|---:|---:|---|
| occam-seed17-pilot | 4 | 0 / 16 | 16 | 0 / 4 | 0 | complete pilot |

occam-seed17-pilot: 16 recorded rollouts across 4 distinct tasks. Repeated rollouts are not independent tasks. Source: https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/runs/occam-seed17-pilot/events.jsonl

| Verifier rejection reason | Recorded traces |
|---|---:|
| Expected a numeric final answer | 2 |
| Expected exactly one code submission | 4 |
| Expected exactly one final answer | 10 |

![Pilot training accuracy, reward, length and loss](site/figures/occam-seed17-pilot.png)

These are sampled training groups, not held-out scores. Rollout points use the count of updates completed **before sampling**; loss points use completed-update indices. A completed optimizer step does not establish learning. Checkpoint files were saved; real interruption/resumption is still untested. Counts, rejection reasons and figures are regenerated by `occam report` from [raw events](results/runtime/occam-pilot-thinking-events.jsonl).

### Held-out evaluation: method, baselines and controls

| Run | Split | N | Accuracy | Adequacy | C × A × S | Tokens | Status |
|---|---|---:|---:|---:|---:|---:|---|
| occam | pending | — | — | — | — | — | not evaluated |
| accuracy | pending | — | — | — | — | — | not evaluated |
| token | pending | — | — | — | — | — | not evaluated |
| formal | pending | — | — | — | — | — | not evaluated |
| shuffled | pending | — | — | — | — | — | not evaluated |
| prompt_ordinary | pending | — | — | — | — | — | not evaluated |
| prompt_concise | pending | — | — | — | — | — | not evaluated |
| prompt_occam | pending | — | — | — | — | — | not evaluated |

Pending rows are missing experiments, not zero scores. Accuracy is the fraction verified correct; adequacy asks whether necessary reasoning is present; C × A × S is zero for wrong or inadequate solutions.

### Concrete inputs and outputs

Pilot rollouts (training samples): the first recorded rollout of each task, by task ID.

| Task | Domain | Question (model input) | Reference answer (ground truth) | Model's extracted answer | Verifier verdict | Tokens / cap | Reward |
|---|---|---|---|---|---|---:|---:|
| mbpp/782 | code | Write a python function to find the sum of all odd length subarrays.<br>Required function signature: def Odd_Length_Sum(arr): | canonical `Odd_Length_Sum` program; 3 asserts | (none extracted) | Expected exactly one code submission | 2048 / 2048 | 0.0 |
| proc/train/math/1818 | math | Solve 27x + 82 = -1376 for x and justify the transformation. | -54 | (none extracted) | Expected exactly one final answer | 2048 / 2048 | 0.0 |
| proc/train/math/820 | math | Compute 16/69 + -19/58 as a rational number. Show the key arithmetic. | -383/4002 | (none extracted) | Expected exactly one final answer | 2048 / 2048 | 0.0 |
| proc/train/physics/242 | physics | A constant 3 N force acts parallel to a displacement of 28 m. Find the work and state the angular assumption. | 84 J | (none extracted) | Expected exactly one final answer | 2048 / 2048 | 0.0 |

<details><summary>Where each selected output stopped (excerpts; complete outputs in <a href="docs/examples.md">docs/examples.md</a>)</summary>

**mbpp/782**: last 300 of 7437 characters

```text
 think about the brute force approach more carefully.

For each starting position i:
- For each ending position j >= i:
  - Calculate subarray length: j - i + 1
  - If length is odd, add the sum of elements from index i to j

This is O(N^3) in the worst case, but we can optimize.

Let me think about
```

**proc/train/math/1818**: last 300 of 6161 characters

```text
te implementation in one <code>...</code> block, and give a brief explanation of why it satisfies the specification."
This applies to code.
So I will provide the reasoning and the answer.

Wait, I need to check if the prompt is asking for a code solution for the problem "Solve 27x + 82 = -1376 for x
```

**proc/train/math/820**: last 300 of 4408 characters

```text
 $2 \times 3 \times 23 = 138$.
    *   Wait, $2 \times 23 \times 3 = 138$.
    *   Wait, $69$ is $3 \times 23$.
    *   $58$ is $2 \times 29$.
    *   Wait, 29 is not a factor of 69.
    *   LCM(69, 58) = $2 \times 3 \times 23 = 138$? No.
    *   $69 = 3 \times 23$.
    *   $58 = 2 \times 29$.
    *
```

**proc/train/physics/242**: last 300 of 7835 characters

```text
 assumption that the force is constant?
    *   Let's assume the user is asking about the assumption that the force is constant.
    *   Wait, is it possible the question is asking about the assumption that the force is applied *at a point*?
    *   Let's consider that the user might be asking about
```

</details>

Training-judge input and output on a constructed audit pair:

Question: `Find the area of a rectangle of width 3 and length 7 and state the formula.`  
Reference: `Area is width times length: A=3*7=21.`

| Designated role (constructed label) | Candidate response (judge input) | Judge: necessary reasoning present? | Judge: simplicity S | Judge: missing reasoning listed |
|---|---|---|---:|---|
| better | `Rectangle area is width times length: $A=3*7=21$. <answer>21</answer>` | no | 0.875 | Explicit statement of the general formula as requested |
| worse | `Assume the rectangle was drawn with a red pen on a Friday. Rectangle area is width times length: A=3*7=21. The pen and day are irrelevant to the calculation. <answer>21</answer>` | yes | 0.875 | none listed |

Did the judge choose the designated better response? **no** (Qwen/Qwen3.5-4B, [judge-audit-v3.json](configs/judge-audit-v3.json), `audit/pair/0`, first pair by ID; [stored judgments](results/judge-audits/qwen-2026-11-17T05-28-33.902+00-00.json).)

Complete prompts, reference solutions, verifier tests and untruncated outputs: [docs/examples.md](docs/examples.md).

[Scientific audit](reports/reviews/2026-11-26-scientific-audit.md) · [Independent fact-check](reports/independent-fact-check.md)

<!-- RESULTS:END -->

## Motivation and novelty

**Why.** Occam-style economy applies only when competing explanations meet the same explanatory obligations. An output can be short because it is economical or because it leaves out the argument. Length rewards cannot tell these apart, so this study separates verified correctness, reasoning sufficiency and semantic simplicity. See the [literature review](reports/literature-review.md) and the [state-of-the-art review](reports/state-of-the-art-review.md).

**What is new, and what is not.**
- [ConciseRL](https://aclanthology.org/2025.findings-emnlp.927/) is close prior art. It already uses a correctness-gated semantic conciseness judge, with requirements against answer-only traces.
- The proposed contribution is narrower: a controlled comparison of an explicitly adequacy-gated semantic simplicity reward against matched length rewards and prompt-only alternatives. The study tests this specific rubric, gate and comparison protocol, and does not claim the broad ideas are new.
- The local trainer adopts [Dr. GRPO](https://arxiv.org/html/2503.20783v2)'s constant token denominator (§3 and Appendix G) and omits within-group standard-deviation scaling. It retains a nonzero reference-policy KL penalty, a deliberate departure from that paper. Details are in the [local training configuration](src/occam_rl/training.py).

## How it works

![Research architecture: training loop and held-out evaluation, with unexercised components dashed](site/figures/architecture.png)

*System diagram generated from the configuration and run records. Dashed components are implemented but have not been exercised by any recorded run.*

```mermaid
flowchart LR
    D[Frozen tasks and splits] --> P[Qwen3.5 policy: group of solutions]
    P --> V[Exact or executable correctness check]
    V -->|If correct| J[Frozen local Qwen judge]
    J --> A[Necessary reasoning present?]
    J --> S[Assumptions, concepts, steps, clarity]
    V --> R[Correctness plus gated simplicity]
    A --> R
    S --> R
    R --> G[Dr. GRPO / LoRA update]
    G --> P
    P --> E[Planned: held-out tasks and independent Gemma judge]
    E --> O[Reports, paper, interactive results]
```

**The reward.** The training reward is `C * (1 + λ * A * S)`, with `λ = 0.2` ([preregistration](reports/preregistration.md), `bonus` in [configs/experiment.json](configs/experiment.json)).

| Term | Plain meaning | Exact definition |
|---|---|---|
| `C` | Did the answer pass the task's checks? | Binary acceptance under [numeric, unit and code-test rules](src/occam_rl/verify.py). Unit conversion and tolerance comparisons use floating point. |
| `A` | Are the necessary steps there? | Binary judged sufficiency of the complete reasoning, including conditions, units and important cases |
| `S` | How economical is the solution? | Mean of four 0–4 rubric ratings divided by four, so `S ∈ [0, 1]`: assumption economy, conceptual economy, reasoning economy and clarity ([rubric](docs/rubric.md), [schema](src/occam_rl/schema.py)) |

The [judge rubric](docs/rubric.md) applies to generated thinking and final text. It asks the judge to preserve required assumptions, units, boundary cases and useful checks. A rejected answer earns 0. An accepted answer earns 1, with a bonus only if the judge also finds the reasoning adequate. The verifier and judge can both make mistakes.

## Run matrix

The table below covers the original mathematics, physics and code study. The [arithmetic run matrix](reports/runs.md#generated-results) and [checkpoint record](reports/resume.md#chain-sum) track the separate Chain Sum comparison.

The [plan](reports/plan.md) records the complete sequence, acceptance criteria and time budget. All trained arms share these settings ([preregistration](reports/preregistration.md), [configs/experiment.json](configs/experiment.json)):
- base revision and data order for a given seed;
- decoding, maximum completion length and update count;
- optimizer, LoRA configuration and KL reference;
- the held-out evaluation.

| Run | Weights | Reward or instruction | Role | Seeds | Evaluation | Status |
|---|---|---|---|---|---|---|
| Occam pilot (`occam-seed17-pilot`) | Qwen3.5-0.8B + LoRA | Occam reward, thinking on | Exploratory pilot; excluded from confirmatory tests | 17 | Training rollouts only | Completed without learning |
| Occam | Qwen3.5-0.8B + LoRA | Verified correctness + sufficient-reasoning-gated semantic simplicity | Main method | 17, 29, 43 | Held-out test and OOD splits, independent Gemma judge | Retained run pending |
| Accuracy | Qwen3.5-0.8B + LoRA | Verified correctness only (`C`) | Baseline for H2; ablates the whole bonus | 17, 29, 43 | Same | Pending |
| Token length | Qwen3.5-0.8B + LoRA | Same adequacy gate; decreasing token-length reward `S = k/(k+L)` | Length baseline for H1; replaces semantic `S` | 17, 29, 43 | Same | Pending |
| Formal length | Qwen3.5-0.8B + LoRA | Same adequacy gate; decreasing math-symbol / code-length reward | Length baseline for H1; replaces semantic `S` | 17, 29, 43 | Same | Pending |
| Shuffled simplicity | Qwen3.5-0.8B + LoRA | Permute eligible simplicity scores within a prompt group | Random control that can leave scores unchanged | 17, 29, 43 | Same | Pending control, scheduled last |
| Ordinary prompt | Original model | Ordinary problem-solving instructions | Prompt-only baseline (H3) | Sampling seed per evaluation | Same | Pending prompt-only baseline |
| Concise prompt | Original model | Request concise but complete solutions | Prompt-only baseline (H3) | Sampling seed per evaluation | Same | Pending prompt-only baseline |
| Occam prompt | Original model | Full semantic rubric and necessary-reasoning requirement | Prompt-only baseline (H3) | Sampling seed per evaluation | Same | Pending prompt-only baseline |

The original three-domain study still lacks independently judged held-out comparisons. The [arithmetic results](#can-the-model-learn-to-show-its-arithmetic) use exact integer checks.

The order is fixed:
1. The first **retained** Occam run must use seed 17 and be saved and published before standalone baseline inference or training. The completed exploratory pilot does not satisfy that requirement, and because no parameters changed it cannot be used to select a retained training budget.
2. After a successful pilot and the retained Occam run, run the three prompt-only baselines.
3. Freeze the length normalizers `k` from a separate calibration split.
4. Train the accuracy arm and the two length arms.
5. Seeds 29 and 43 and the shuffled control follow.

## Glossary

| Term | Plain language | Expert definition |
|---|---|---|
| GRPO | The model samples several answers to one question. The reward term favors answers that score above the group average. | Group Relative Policy Optimization uses a group baseline in place of a learned critic. The net update also depends on the other samples and the reference penalty ([DeepSeekMath](https://arxiv.org/abs/2402.03300)). |
| Dr. GRPO | The same token weight applies across answers of different lengths. | The [normalization change](https://arxiv.org/abs/2503.20783) removes division by individual response length and group reward standard deviation. This project also retains a KL penalty. |
| KL penalty | Discourages the trained policy from moving far from the reference. | The implementation estimates a Kullback–Leibler penalty on sampled tokens relative to the frozen initial reference. See the [estimator and sampling limits](reports/reviews/2026-12-27-training.md). |
| LoRA | Trains small add-on matrices while keeping the base weights fixed. | Low-rank adaptation uses a scaled update `W + (alpha/r) BA` with rank `r` under [standard PEFT scaling](https://huggingface.co/docs/peft/package_reference/lora) ([paper](https://arxiv.org/abs/2106.09685)). |
| BF16 / NF4 | The base model, trainable changes and judge can store numbers at different precision. | BF16 policy base with mixed-precision training, [FP32 in the inspected initial LoRA tensors](reports/reviews/2026-12-29-review.md#was-the-first-update-driven-by-reward-differences) and four-bit NormalFloat judge quantization via bitsandbytes ([QLoRA](https://arxiv.org/abs/2305.14314), [docs](https://huggingface.co/docs/transformers/quantization/bitsandbytes)). |
| GGUF / Q4_0 | The file format and 4-bit compression used to run Gemma locally. | llama.cpp's model format with block-wise 4-bit weights; Google publishes quantization-aware-trained Q4_0 Gemma 4 files ([llama.cpp](https://github.com/ggml-org/llama.cpp)). |
| LLM-as-a-judge | Another language model grades the answer. | A model scores outputs against a rubric; such judges can show position and verbosity biases ([MT-Bench, §3.3](https://arxiv.org/abs/2306.05685)). |
| Verifier | A program checks the answer against a reference. | [Original verifier](src/occam_rl/verify.py) uses exact fractions where possible, numerical tolerances for rounded or converted quantities, Pint for units and isolated finite code tests. [Chain Sum](src/occam_rl/chain/data.py) uses integer arithmetic. |
| Adequacy gate | "Did the solution include the steps that are actually needed?" | Binary judge verdict `A`; `A = 0` forbids the simplicity bonus even for a correct answer. |
| Rollout / group | One sampled answer / the set of answers sampled for one question. | `group_size` completions per prompt per update; group-relative advantages are computed within it. |
| Reward spread | Whether answers in a group got different scores. | Maximum minus minimum reward. Equal rewards give zero centered advantages. The [reference penalty](reports/reviews/2026-12-27-training.md) can still contribute a gradient. |
| Completion cap / truncation | The maximum answer length; generation stops there. | `max_completion_tokens` in the config; a truncated trace is verified as-is and never shortened to fit the judge. |
| Thinking mode | The model can generate text before its final answer. | Enabled for the original pilot. Generated thinking contributes to token length. Only recognized math and code regions contribute to [formal length](src/occam_rl/rewards.py). |
| Prompt-only baseline | The same original model with different instructions and no training. | Unchanged weights and identical decoding; only the system instructions differ. |
| Shuffled control | Randomly reassign eligible simplicity scores. | The [permutation](src/occam_rl/training.py) preserves the group distribution. Ties, singletons and identity permutations can leave scores unchanged. See the [archived evidence](reports/reviews/2026-12-27-followup.md). |
| Ablation | Remove or replace one part to see whether it matters. | Accuracy-only removes the bonus; the length arms replace semantic `S` with length under the same gate. |
| Noninferiority | "Not meaningfully worse." | H2 passes only if the lower paired 95% bound of the accuracy difference exceeds −0.02 overall and in each domain. |
| Wilson interval | An error bar for a proportion that stays sensible with small counts. | Wilson score interval ([1927](https://doi.org/10.1080/01621459.1927.10502953)); approximate coverage. |
| Holm adjustment | A correction for running two tests at once. | Step-down familywise error control at α = .05 over the two H1 comparisons ([Holm 1979](https://www.jstor.org/stable/4615733)). |
| Clustered paired bootstrap | Resampling tasks to estimate uncertainty while keeping related tasks together. | Deterministic replicates that resample procedural families within domain, paired by task ID, then weight domains equally. |
| Preregistration | The analysis plan, written down before any results. | [reports/preregistration.md](reports/preregistration.md); changes are dated amendments. |
| Held-out / OOD split | Test questions never trained on / question types never seen. | Test uses new parameters of seen families plus public tasks; OOD holds out whole template families. |
| MBPP+ / EvalPlus | A Python benchmark with extra hidden tests. | EvalPlus augments MBPP with additional test inputs and a native comparator ([paper](https://arxiv.org/abs/2305.01210), [code](https://github.com/evalplus/evalplus)). |
| Construct validity | Whether a test measures what it claims to measure. | Here: whether judge audit items vary semantic simplicity independently of length and formatting ([amendment 004](reports/amendment-004-scoring.md)). |

## What happens when you run it

Each phase first checks the publication gate (clean tree, local `HEAD` equal to the remote branch), then writes a timestamped event log under `runs/operations/` or `runs/<run>/`. Prompts, streamed tokens, outputs, verdicts and metrics are logged in full.

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1. Setup | `bash scripts/setup_wsl.sh` | `uv.lock` | `.venv`, CPU verifier image, `manifests/runtime-patch.json` |
| 2. Pin revisions | `occam resolve` | `configs/experiment.json` | `manifests/revisions.json` (models, datasets, llama.cpp) |
| 3. Inspect runtime | `occam doctor` | GPU, packages, Docker | `manifests/runtime.json` |
| 4. Freeze data | `occam prepare` | Pinned public datasets, procedural generators | Frozen JSONL splits in `OCCAM_DATA`, `manifests/data.json`, exclusion log |
| 5. Qualify judges | `occam qualify qwen` / `occam qualify gemma` | `configs/judge-audit*.json` | `manifests/judge-<role>.json`, `results/judge-audits/*.json` |
| 6. Profile GPU | `occam profile`, `occam select-gemma` | Full-size synthetic workloads | `manifests/preflight.json`, `manifests/gemma-selection.json` |
| 7. Train | `occam train <arm> --seed N [--pilot] [--resume]` | Train split, judge manifest, preflight | `runs/<arm>-seed<N>[-pilot]/events.jsonl`, `status.json`, `adapter/`, `checkpoint-*/` |
| 8. Freeze budget | `occam budget` | Pilot timing | `manifests/budget.json` |
| 9. Evaluate | `occam evaluate <arm> --split test` | Frozen split, adapter or prompt arm | `runs/<run>/eval-<split>/results.jsonl`, `manifest.json` |
| 10. Calibrate lengths | `occam calibrate` | Ordinary-prompt calibration outputs | `manifests/normalizers.json` |
| 11. Report | `occam report` | All of the above | README results block, `docs/examples.md`, `site/figures/*`, `site/data.json`, `results/*.json`, `reports/*.md`, `paper/paper.md`, `output/pdf/paper.pdf`, model cards |
| 12. Monitor | `occam dashboard --port 8765` | Saved events | Live local view at `http://127.0.0.1:8765/?live=1` |
| 13. Publish | `occam publish --source` / `--run <name>` | Exact Git-tracked files, run directory | Hugging Face collection, `manifests/published-*.json` |

Within a training update, the data flows like this:
1. The policy samples a group of completions for one task.
2. The verifier assigns `C` to each completion.
3. Only completions with `C = 1` go to the training judge, which returns `A` and `S`.
4. The arm's reward function combines these into rewards.
5. Dr. GRPO-style group-relative advantages and the KL penalty update the LoRA adapter.

Held-out evaluation repeats steps 1–3 with the independent Gemma judge and no update. `occam report` then aggregates paired, equal-domain comparisons.

## Features

- **Reward.** An adequacy-gated semantic simplicity reward, with matched token-length, formal-length, correctness-only, shuffled and prompt-only arms.
- **Verifiers.** The [numeric verifier](src/occam_rl/verify.py) compares unitless fractions exactly when both tolerances are zero. Other checks use [task-specific tolerances and unit conversion](docs/data.md). Code runs in networkless, resource-limited Docker containers with host-side output limits, forced removal on timeout and a pinned EvalPlus comparator for MBPP+.
- **Data.** Frozen, hashed splits, including a family-OOD split, normalized-question deduplication and retained exclusion logs.
- **Judge.** Strict JSON judge output enforced during decoding and validated with Pydantic. Invalid output fails closed and is never repaired.
- **Judge audit.** A qualification audit with Wilson intervals; failed audits stay published.
- **GPU safety.** Preflight profiling with a required free-memory margin, sequential GPU roles and no silent CPU fallback.
- **Resumability.** Checkpoints at optimizer boundaries, periodically and on a clean signal. Actual interrupted-training resumption has not been demonstrated.
- **Publication gate.** A write → commit → push → verify → execute gate built into the CLI and the test session.
- **Logs.** Complete timestamped logs of every prompt, streamed token, output, verdict, judgment, reward and metric.
- **Regeneration.** `occam report` rebuilds the main tables, architecture diagram, unsmoothed training curves, README results, examples, pilot animation, summary graphics, paper, explorer data and cards. The [independent calculations](docs/usage.md#cpu-only-scientific-reporting) have separate commands.
- **Monitoring.** A live local dashboard and a static [GitHub Pages explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/).
- **Audit replay.** A CPU-only replay of the stored records: the [scientific audit](reports/reviews/2026-11-26-scientific-audit.md) and the [claim register](reports/claim-register.json).

## Technologies

| Area | Tools |
|---|---|
| Environment | Python 3.12, [uv](https://docs.astral.sh/uv/), Ubuntu on WSL, NVIDIA CUDA |
| Training | [PyTorch](https://pytorch.org/), [Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5), [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer), [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune), [PEFT](https://huggingface.co/docs/peft/index), [bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes), [fla-core](https://github.com/fla-org/flash-linear-attention) |
| Judging | [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer), [Pydantic](https://docs.pydantic.dev/), [llama.cpp](https://github.com/ggml-org/llama.cpp) (Gemma GGUF) |
| Verification and data | [Docker](https://docs.docker.com/engine/containers/run/), [EvalPlus](https://github.com/evalplus/evalplus), [Pint](https://pint.readthedocs.io/), [SymPy](https://www.sympy.org/), [Reasoning Gym](https://github.com/open-thought/reasoning-gym), [Hugging Face datasets and Hub](https://huggingface.co/docs/huggingface_hub/guides/cli) |
| Reporting | [matplotlib](https://matplotlib.org/), [ReportLab](https://docs.reportlab.com/reportlab/userguide/), vanilla JavaScript on [GitHub Pages](https://docs.github.com/en/pages) |

Exact versions are in [uv.lock](uv.lock). The license and reuse notes are in [docs/sources.md](docs/sources.md).

## Models and hardware

**Policy and training judge.**
- [Policy loading](src/occam_rl/models.py) requests a BF16 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) base. The [inspected Chain Sum initialization](reports/reviews/2026-12-29-review.md#was-the-first-update-driven-by-reward-differences) stores the LoRA factors in FP32.
- The initial Qwen3.5-2B NF4 judge failed qualification. [Amendment 001](reports/amendment-001-judge-capacity.md) selected the current [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) NF4 training judge. Its GPU profile passed, but its revised quality audit also failed.
- [Amendment 002](reports/amendment-002-judge-decoding.md) records the rating and decoder corrections, a corrected end-token mismatch, and the explicit training-only waiver.
- The completed revised audit remains a failure, in [its raw artifact](results/judge-audits/qwen-2026-11-17T05-28-33.902+00-00.json) and the [generated audit table](reports/readiness.md). The waiver authorized exploratory training. It does not qualify the judge or waive independent evaluation.

**Independent evaluator.**
- The planned evaluator is [Gemma 4 E4B Q4_0](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf), with [Gemma 4 E2B Q4_0](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) as the preregistered memory fallback. See [Google's releases](https://ai.google.dev/gemma/docs/releases).
- Model revisions are already [pinned](manifests/revisions.json). Measured Gemma selection and qualification remain pending, and no held-out Gemma evaluation has run.
- The Gemma judge runs from either the published source-build script or checksum-pinned official llama.cpp CUDA binaries. The binaries avoid needing a full CUDA compiler installation. Both paths record the upstream source revision.

**GPU profile.** Selecting Unsloth's text-only path let the synthetic profile finish after a processor/tokenizer failure.
- It checks sampled GPU headroom, trainable tensors and the current CUDA RNG state across a role switch, and optimizer state-entry counts after reload.
- It does not establish all-buffer equality, worst-case judge-context fit, or interrupted-training resumption.
- See the [generated measurements](reports/readiness.md), the [profile artifact](manifests/preflight.json) and the [profile implementation](src/occam_rl/preflight.py).

**Target machine.** An RTX 5070 Laptop GPU with approximately 8 GiB of VRAM.
- Model names and weight sizes do not establish fit. The preflight must measure generation, backward and judge peaks with at least `headroom_mib` (750 MiB) free.
- Roles run sequentially. Inactive policy weights may be staged in RAM, but inference is never silently moved to the CPU.
- Long traces are never truncated to fit the judge.
- [Unsloth's Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) recommends BF16 LoRA and documents local GRPO with `fast_inference=False`.

## Data and evaluation

**Data.** Training combines procedural problems with eligible [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) training records. Physics includes analytic mechanics and circuits. Evaluation also uses eligible numerical [UGPhysics](https://huggingface.co/datasets/UGPhysics/ugphysics) tasks and [EvalPlus](https://github.com/evalplus/evalplus). Public data keep their own licenses; UGPhysics is noncommercial/share-alike and used for evaluation only. See the [data documentation](docs/data.md).

**Confirmatory evaluation.**
- It uses equal domain weights and paired task comparisons, with uncertainty clustered by procedural family.
- Accuracy must be noninferior within two percentage points, overall and in each domain.
- Small samples or broad intervals will give an inconclusive result, not an accuracy-preservation claim.

**Judge audit.** A separate audit checks omission detection, dominance pairs, formatting and prompt injection. These audits are constructed specifications, not substitutes for independent human annotations.

## Installation and usage

**Environment.**
- Use Ubuntu through WSL, Python 3.12, `uv` and the project-local `.venv`.
- Put model caches and checkpoints on a roomy disk such as `D:\AI\occam-rl` (`/mnt/d/AI/occam-rl` in WSL).
- Secrets belong in the ignored `.env`; start a new installation from `.env.example`.
- The current workspace is already installed. Follow the [resume instructions](reports/resume.md) rather than rerunning setup or overwriting frozen manifests.

**Publication order.** The required order is **write → commit → push → verify remote commit → execute**.
- It applies to the first test, data preparation, inference, training, report generation, and every rerun after changes.
- The implementation includes a publication guard. Do not bypass it to run a smoke test.
- Generated manifests and pinned revisions must themselves be published before training.
- Dependencies are resolved into `uv.lock` before the first test.
- See the complete [installation and command reference](docs/usage.md).

```bash
# Ubuntu / WSL, in the published checkout
bash scripts/setup_wsl.sh
uv run --frozen pytest -m 'not sandbox'
uv run --frozen pytest -m sandbox
uv run --frozen occam resolve
# Commit/push generated manifests between phases; see docs/usage.md.
uv run --frozen occam dashboard --port 8765
```

**Rebuilding the main publication on CPU.** Restore the frozen splits and operation logs from the [artifact dataset](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts), the checkpoint from the [pilot repository](https://huggingface.co/BurnyCoder/occam-rl-occam-seed17-pilot/tree/main/training-state) and the [pinned upstream caches and CPU verifier images](docs/usage.md#cpu-only-scientific-reporting). Then run the following command from a clean published checkout.

```bash
CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 uv run --no-sync occam report
```

**Code layout.** The CLI ([src/occam_rl/cli.py](src/occam_rl/cli.py)) delegates to separate modules:
- data, verifier, model, training and evaluation;
- statistics, reporting and README assets;
- publishing and dashboard.

`occam report` reports completed judge audits separately from policy scores, preserves failed audits, and tabulates frozen data counts in [reports/readiness.md](reports/readiness.md). `occam dashboard` serves live rollout accuracy, reward and loss from saved events. The [static explorer](https://burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/) is deployed by GitHub Pages.

## Reproducibility

- **Frozen inputs.** Data split IDs and hashes are in [manifests/data.json](manifests/data.json); model, dataset and llama.cpp revisions in [manifests/revisions.json](manifests/revisions.json); the runtime in [manifests/runtime.json](manifests/runtime.json).
- **Raw evidence.** The pilot events, judge audits and operation logs are in [results/](results/) and the [artifact dataset](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts). The pilot adapter and checkpoint are on the [Hub](https://huggingface.co/BurnyCoder/occam-rl-occam-seed17-pilot).
- **Generated outputs.** The [reporting code](src/occam_rl/reporting.py) and [arithmetic renderer](src/occam_rl/chain/render.py) produce the main results. The [claim register](reports/claim-register.json) groups claims by evidence and limitations. The [file inventory](results/scientific-audit.json) records coverage.

## Roadmap

- [x] Retain the original preregistration and implementation history; historical push timing is not independently established by commit dates alone.
- [x] Pass core CPU/container checks and freeze validated data and model revisions.
- [x] Complete training-judge audits, preserve their failures, and document the exploratory waiver.
- [x] Finish the current synthetic GPU profile and its limited state checks.
- [x] Complete and publish the exploratory pilot, including its negative result and full checkpoint.
- [x] Generate current readiness/pilot tables, plots, reports and PDF paper from artifacts.
- [x] Deploy the interactive GitHub Pages explorer and implement the live local dashboard; the local server is stopped while work is paused.
- [x] Generate README highlights, a judge-vs-length comparison, concrete examples, a pilot animation, a social card and a poster from stored records.
- [ ] Test the proposed non-thinking pilot with necessary reasoning preserved and a distinct run identity.
- [ ] Demonstrate a useful learning signal, exercise judging inside training, and validate actual interrupted-training resumption.
- [ ] Build a counterbalanced judge construct-validation set that crosses intended preference with length and formatting ([amendment 004](reports/amendment-004-scoring.md)).
- [ ] Select and qualify the independent Gemma evaluator before held-out evaluation.
- [ ] Train and publish retained Occam seed 17; then run prompt-only and trained baselines.
- [ ] Repeat matched experiments across seeds; document negative and positive findings.
- [ ] Evaluate bigger Qwen3.5 models when GPU profiling permits.
- [ ] Measure Lean proof-term structure, dependencies and axioms programmatically; validate before using as a reward.

## Prior work and sources

| Topic | Sources |
|---|---|
| Simplicity | [SEP: Ockham](https://plato.stanford.edu/entries/ockham/) · [SEP: Simplicity](https://plato.stanford.edu/entries/simplicity/) · [Grünwald's MDL tutorial](https://arxiv.org/abs/math/0406077) |
| Concise reasoning with RL | [ConciseRL](https://aclanthology.org/2025.findings-emnlp.927/) ([code](https://github.com/RazvanDu/ConciseRL)) · [ShorterBetter](https://arxiv.org/abs/2504.21370) · [O1-Pruner](https://arxiv.org/abs/2501.12570) · [StepPruner](https://arxiv.org/abs/2510.03805) · [GFPO](https://arxiv.org/abs/2508.09726) |
| Policy optimization | [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Pinned TRL implementation](https://github.com/huggingface/trl/blob/v1.15.0/trl/trainer/grpo_trainer.py) · [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) |
| LLM judges | [MT-Bench / LLM-as-a-judge](https://arxiv.org/abs/2306.05685) · [G-Eval](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/03/2303.16634.pdf) |
| Data and benchmarks | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) · [EvalPlus](https://github.com/evalplus/evalplus) ([paper](https://arxiv.org/abs/2305.01210)) · [UGPhysics](https://huggingface.co/datasets/UGPhysics/ugphysics) · [Reasoning Gym](https://github.com/open-thought/reasoning-gym) |
| Models | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Gemma releases](https://ai.google.dev/gemma/docs/releases) |
| Research practice | [Lones, ML pitfalls](https://arxiv.org/abs/2108.02497) · [Lipton & Steinhardt](https://arxiv.org/abs/1807.03341) · [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) |

The complete annotated list is in the [literature review](reports/literature-review.md), and the primary-source checks are in [source verification](reports/source-verification.md).

## License and author

Project code is Apache-2.0; see the [source and license notes](docs/sources.md). Dataset records and model weights keep their own licenses. Research author: Libor “Burny” Burian.
