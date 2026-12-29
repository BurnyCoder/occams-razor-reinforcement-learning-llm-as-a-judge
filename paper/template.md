# Adequate Simplicity under Local GRPO

Libor “Burny” Burian

{{REPORT_DATE}}. Living research report with a preserved preregistration and dated amendments. Artifact regeneration: {{GENERATED_AT}}.

## Abstract

We study whether a local language-model judge can encourage simpler solutions without rewarding missing reasoning. The proposed reward adds a semantic simplicity bonus only when a deterministic verifier accepts the answer and a frozen judge finds the reasoning adequate. The original study covers mathematics, introductory physics and Python functions. Its pilot produced no verified answer or recorded change to the trainable tensors. The registered test requires superiority over length baselines on quality and noninferiority on accuracy. Independent Gemma 4 qualification and held-out evaluation remain pending. Original analysis status is {{ANALYSIS_STATUS}}. A pending cell indicates an unmeasured result.

## Context, motivation, and introduction

Occam-style economy applies when competing explanations meet the same explanatory obligations. The Stanford Encyclopedia distinguishes ontological parsimony from syntactic elegance [1,2]. An output can be short because it is economical or because it omits the argument. We therefore separate verified correctness, reasoning sufficiency, and semantic simplicity. This operational definition is fallible and context-dependent; it is not a computable universal notion of simplicity.

## Background and related work

DeepSeekMath introduced GRPO with grouped reward estimates rather than a separate learned critic [3]. Dr. GRPO analyzes length and reward-standard-deviation normalization and motivates a constant-denominator objective [4]. ShorterBetter optimizes sample-optimal reasoning length [5]; O1-Pruner and StepPruner study related efficiency objectives [6,7]. MT-Bench demonstrates position and verbosity biases in its tested judges; its self-enhancement investigation is inconclusive [8, §3.3]. Our proposed distinction is the controlled adequacy-gated semantic comparison, not the invention of concise reasoning. Prompt-only controls test whether instructions provide a sufficient alternative to training.

## Method

ConciseRL already combines semantic conciseness judging, correctness gating and instructions against answer-only traces [15]. Our claim is limited to evaluating this explicit gate and rubric under the registered controls.

The reward is R=C(1+0.2 A S): binary verified correctness C, a binary adequacy judgment A, and semantic simplicity S in [0,1]. S sums assumption economy, conceptual economy, reasoning economy, and clarity scores and divides by sixteen; each score ranges from zero to four. The configured judge receives all generated thinking and final text. A correct final answer judged to have essential omissions receives no simplicity bonus. Necessary conditions, units, boundary cases, and useful checks must remain.

The planned token and formal-length controls use the same adequacy gate and S=k/(k+L). The first counts generated tokens. The second counts lexical units in marked math and non-whitespace characters in recognized code regions, with limitations for malformed or overlapping markup [25]. The protocol calls for calibration after the first retained Occam run and before length-arm training. Correctness-only uses C. The shuffle preserves the eligible score distribution within a question. Equal scores, a single eligible response or an identity permutation leave assignments unchanged. Prompt-only controls use the original weights and ordinary, concise-but-complete or full Occam instructions. The design holds decoding, task IDs and output budgets fixed.

The local TRL configuration centers rewards within each sampled group, omits division by the group reward standard deviation, and divides the masked token-loss sum by a constant token budget. We retain a sampled penalty for divergence from the frozen initial reference. Dr. GRPO's reported training omitted that penalty [4,9]. A positive gradient can occur even if all rewards in a group are equal. The recorded sampler filters tokens by rank and cumulative probability. We do not infer an unbiased gradient for that filtered distribution or a guaranteed probability increase for any one response [22].

The implementation uses TRL, Unsloth, PEFT and Transformers for local training [9,10,22]. The planned independent evaluation uses llama.cpp. Policy and judge take turns on the local GPU. The policy uses BF16 with low-rank adapters and the frozen training judge uses four-bit weights. The archive records sampled headroom, traces, failures, environment versions and checkpoint state. The published manifests and run records give the configurations and model revisions [22,23].

## Data and experimental design

The public MBPP+ prompts include a worked assertion. Prospective scoring uses the pinned EvalPlus native comparator, including task-specific equivalences. The physics review checks units, rounding and ambiguity. Additional source inconsistencies and unstated assumptions require adjudication before evaluating the affected population. The original items and labels remain frozen. No retained policy in this three-domain study has been evaluated [20,21,23].

Procedural tasks combine exact references, analytic physics laws and finite Python function tests withheld from policy prompts. Public sources are GSM8K, MBPP, eligible numerical UGPhysics, and MBPP+ [11-14]. Source licenses remain in force; UGPhysics is evaluation-only and noncommercial/share-alike. Split IDs and normalized question hashes are in manifests/data.json; revisions are in manifests/revisions.json; exclusion reasons are in preparation logs. These artifacts remain frozen. Family-OOD tasks are distinguished from new parameters of a seen family. Public pretraining contamination remains unknown. Expected MBPP assertions execute with candidate code inside the container; passing finite tests is not a proof of program correctness or resistance to harness manipulation [16].

Judge qualification uses constructed dominance and omission examples, including fixed-answer omissions, unnecessary assumptions, redundant reasoning, obfuscation and injection. It is a specification audit, not independent human validation. Failed audits and prompt revisions must be disclosed. Confirmatory evaluation uses a different model family from the training judge.

## Results

### Prerequisite checks

{{SCIENTIFIC_AUDIT}} The systematically shorter labeled preferences and unbalanced math formatting confound an interpretation of the qualification exercise as measuring semantic simplicity [23]. For the correction record and links to the original publication, see https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-evidence.md

{{READINESS}}

These are constructed specification checks, not policy benchmark results. Under amendment 002, the user authorized exploratory training despite residual training-judge quality failures after mechanical corrections. The failed audit remains visible, and current model/prompt identity, GPU fit and verifier checks remain required. Independent Gemma evaluation still requires qualification. Individual reports retain labels and Wilson intervals; small constructed sets cannot establish general validity.

### Training diagnostics

{{TRAINING}}

These are repeated completions of sampled training tasks, not independent benchmark observations. Reward variation within a group is required for a nonzero centered task-reward advantage; a KL gradient can in principle exist independently. Completed optimizer steps alone do not demonstrate learning. The runtime compares trainable tensors; initial tensors were not separately persisted for an independent reconstruction. Pilot runs are excluded from retained comparisons. Rollout plots index completed updates before sampling, while loss plots index completed updates [16].

The completed initial pilot produced no verifier-accepted trace and recorded no changed trainable tensors. Its outputs exhausted the completion cap. Missing or unparsable submissions caused rejection; this does not establish that every intermediate mathematical statement was false. The training judge was never called on an eligible solution, so this pilot cannot test the semantic reward. Qwen documents thinking-loop susceptibility and defaults this policy to non-thinking mode (https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md). This motivates a controlled follow-up, not a proven causal diagnosis. Full traces and the startup failure remain in runtime artifacts [16].

### Policy comparisons

{{RESULTS}}

No claim should be inferred from an unfilled cell. Complete comparisons, when available, are computed from raw results with paired family-cluster uncertainty, corrected primary tests, domain-specific accuracy intervals, and seed sensitivity. A one-seed milestone is exploratory. Training rollout metrics describe the training distribution only.

## Claims, implications, and discussion

Public task identities alone did not prevent overlap in the underlying programming operations. The increasing-subsequence example in Mbpp/468 conflicts with the stated optimization problem. Additional electromagnetic explanations require review before a judge relies on them. See the [case-level calculations and scoring holds](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md). No retained three-domain comparison is available to correct.

The primary claim under test is higher independently judged C*A*S than each matched length baseline while retaining verified accuracy within the registered margin. Samplewise reward separation does not guarantee aggregate accuracy retention. If the intervals are broad or the effect absent, the registered claim is not established. Shorter outputs alone do not establish greater explanatory power or better generalization.

## Limitations

Small local judges can miss gaps, prefer superficial style, or be exploited. Agreement on constructed examples does not establish reliable judgment on all model outputs. The semantic metric is not independent of its own rubric. Quantization, model-family dependence, procedural simplicity, limited family counts, imperfect code tests, public-data contamination and few training seeds limit interpretation. The selected numerical UGPhysics and JSON-compatible code subsets are not the full benchmarks. GPU sampling may miss transient memory peaks; allocator measurements and failure logs supplement it.

## Conclusion

The original semantic hypothesis remains open. The arithmetic comparison shows why the choice of baseline and scoring rule matters. A policy can gain credit by marking its final answer more reliably. It can also compute a valid result in a form that fails the prescribed equation check. The matched training controls and replay of the same sampled answers limit what can be attributed to the judge. Future work includes larger models and Lean proof-term measurements as described in reports/plan.md.

## Appendix: reproducibility and analysis

The original preregistration specifies the primary metric, falsification criteria, paired bootstrap, multiplicity adjustment, accuracy margin, seeds, and execution order. Push-before-execution is an enforced current workflow; historical commit dates alone do not prove historical push timing. Checkpoint files contain optimizer, scheduler, random-number and trainer state; successful interrupted-training resumption remains untested. The synthetic profile compares trainable tensors, current CUDA RNG and optimizer state-entry counts after reload, not all state tensors. It does not establish worst-case judge-context fit. One report command regenerates measured tables, figures, examples, this PDF, model-card metrics and explorer data. Amendment 003 requires exact evaluation task membership, domain coverage and consistent recorded provenance before complete/confirmatory labels. Explicit failed judgments retain the preregistered zero score [16]. Wilson intervals are descriptive score intervals on constructed audits; the paired family bootstrap conditions on recorded seeds, with seed resampling only as a sensitivity analysis [17-19].

## References

[1] Stanford Encyclopedia of Philosophy, William of Ockham. https://plato.stanford.edu/entries/ockham/

[2] Stanford Encyclopedia of Philosophy, Simplicity. https://plato.stanford.edu/entries/simplicity/

[3] Shao et al., DeepSeekMath. https://arxiv.org/abs/2402.03300

[4] Liu et al., Understanding R1-Zero-Like Training. https://arxiv.org/abs/2503.20783

[5] Yi et al., ShorterBetter. https://arxiv.org/abs/2504.21370

[6] O1-Pruner. https://arxiv.org/abs/2501.12570

[7] StepPruner. https://arxiv.org/abs/2510.03805

[8] Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. https://arxiv.org/abs/2306.05685

[9] Hugging Face TRL GRPO documentation. https://huggingface.co/docs/trl/grpo_trainer

[10] Unsloth Qwen3.5 fine-tuning guide. https://unsloth.ai/docs/models/qwen3.5/fine-tune

[11] GSM8K. https://huggingface.co/datasets/openai/gsm8k

[12] MBPP. https://huggingface.co/datasets/google-research-datasets/mbpp

[13] UGPhysics. https://huggingface.co/datasets/UGPhysics/ugphysics

[14] EvalPlus. https://github.com/evalplus/evalplus

[15] Dumitru et al., ConciseRL. https://aclanthology.org/2025.findings-emnlp.927/

[16] Independent evidence audit, source map, raw-record checks and dated amendment. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/independent-fact-check.md

[17] Wilson (1927), probable inference and the score interval. https://doi.org/10.1080/01621459.1927.10502953

[18] Holm (1979), a simple sequentially rejective multiple test procedure. https://www.jstor.org/stable/4615733

[19] Efron and Tibshirani (1986), bootstrap methods. The project's domain/family/seed hierarchy is its own registered choice. https://doi.org/10.1214/ss/1177013815

[20] Independent scoring review, qualification recount and prospective amendment. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-11-26-scientific-audit.md

[21] EvalPlus v0.3.1, native checking and task-specific oracles. https://github.com/evalplus/evalplus/tree/v0.3.1/evalplus/eval

[22] Training records, reference penalty and independent checks of the objective. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-training.md

[23] Reconstructed pilot, judge qualifications and prospective physics rulings. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-original-study.md

[24] Frozen expressions, response records and paired estimates. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/results/audit/chain.json

[25] Verifier tolerances, marked-region counts, permutation controls and answer formatting. https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-followup.md

## AI statement

Codex wrote this codebase and paper from the exact specification provided by a human; Claude Code (Anthropic) later added the generated README highlights, examples, comparison chart, pilot animation, social card and poster (`src/occam_rl/readme_assets.py`) from the same specification. Human cleanup and rewriting are in progress.
