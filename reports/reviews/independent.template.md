# Independent scientific review of Occam RL · 2026-12-29

**Recommendation — major revision for any claim of learned simplicity.** The evidence supports a narrower study of arithmetic and output format. None of the original semantic hypotheses has been tested. There is no basis to claim independent generalization, accuracy preservation or an advantage from ranking solutions by simplicity.

{intro}

This review uses the [starting release](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/fd3919c19931a6700dd16429540007beaf4cf037), frozen prompts and responses, run identities, [source records](../../results/chain), and [prospective rules](../preregistration.md). Earlier reviews supply no verdicts. The [machine-readable checks](../../results/audit/2026-12-29.json) keep diagnostic examples separate from observations. The [reproduction guide](../../docs/usage.md#cpu-only-scientific-reporting) describes the CPU build.

## What survives independent checks?

| Registered question | Required comparison | Judgment |
|---|---|---|
| H1, quality | Higher independently judged correctness × adequacy × simplicity than both length arms, positive paired intervals and Holm-adjusted tests | Untested. No retained matched panel or qualified independent judge. |
| H2, accuracy | Lower paired 95% bound above −0.02 against correctness alone overall and in every domain | Untested. No interval exists. The training reward cannot guarantee this margin. |
| H3, secondary | Three independent-judge quality contrasts against ordinary, concise and full-rubric prompting | Untested. Chain Sum prompt controls use another task and endpoint. |
| Chain Sum, greedy | Strict four-term accuracy against unchanged Qwen | Occam {raw[occam][correct]}/{raw[occam][n]}, unchanged {raw[prompt_ordinary][correct]}/{raw[prompt_ordinary][n]}. {primary[wins]} wins and {primary[losses]} losses, exact two-sided p = {primary[p]:.3g}. Improvement unresolved. |
| Seed sensitivity | Strictly higher four-term accuracy in every matched run | Contradicted on this panel. The unchanged model is at ceiling. Differences against trained controls change across seeds. |
| Single draw | Direction of the strict paired sampled difference | Positive against unchanged Qwen on these fixed draws. The notation checks show why this cannot establish better arithmetic reasoning. |
| Longer chains | Complete ordered equations on a fresh panel | Pending. Exclude the [interrupted checkpoint](../resume.md#chain-sum) and its unfinished log. |

The [registered rules](../amendment-004-scoring.md) require the conjunction of H1 and H2. The [original pilot](../../results/runtime/occam-pilot-thinking-events.jsonl) recorded {pilot[correct]}/{pilot[rollouts]} accepted completions on {pilot[distinct_tasks]} tasks and {pilot[reward_judgments]} reward judgments. It did not exercise semantic preference learning. A zero score can reflect an absent submission. A retained result cannot be inferred from this pilot.

The [four-term experiment](../amendment-005-chain-sum.md) passed its optimization check. The original task effect and the ablations are different questions. [Three observed seeds](../amendment-006-step-control.md) share items, while training seeds can change both initialization and the selected training examples. The [sampled panel](../amendment-007-sampled-accuracy.md) changes questions as well as decoding. Six terms change length within the same generator. The [eight-term plan](../amendment-008-longer-chains.md) followed the ceiling observation. None of these panels is a replication of the original three-domain experiment.

## Major concerns

### Can the judge measure the intended preference?

The [current qualification](../../manifests/judge-qwen.json) has {trial[wins]}/{trial[pairs]} strict wins and {trial[rejected]}/{trial[omissions]} valid omission rejections. Only {trial[valid_pairs]} pairs have two valid ratings. Counting parse failures as adequate rejections or dropping them would change the target. Qualification passed in {n[qualified]}/{n[completed]} completed sets. The [criteria and Wilson intervals](current-scoring.md) describe constructed tests, not human preferences.

The shorter answer is labeled better in {n[shorter]}/{n[pairs]} pairs across these sets. A length heuristic can succeed without understanding sufficiency. Repeated material, including the circuit example and the first-item function in the [first](../../configs/judge-audit.json) and [last](../../configs/judge-audit-v3.json) suites, limits independence. Before using a new judge, freeze fresh pairs that balance length and orthogonally vary missing steps, correct answers, formatting and irrelevant material. Report parse failures separately. See [Zheng et al. on judge biases](https://arxiv.org/abs/2306.05685).

{checks}

### What the algorithm tests

The [reward](../../src/occam_rl/chain/design.py) gives correctness priority for each response. The extra payment requires the ordered equations and a valid adequate rating. [Group centering](../../src/occam_rl/training.py) subtracts the mean. A common bonus cancels, and multiplying all correct responses by the same factor only rescales a mixed group. The [shuffled control](../experiments/chain/experiment.md) has no power to detect a ranking mechanism where accepted scores are constant. The step-only contrast jointly changes parsing failures, adequacy and graded reward. None isolates a pure semantic effect.

The [pinned TRL implementation](https://github.com/huggingface/trl/blob/v1.15.0/trl/trainer/grpo_trainer.py) uses a fixed response budget in the Dr. GRPO loss here and omits division by the group reward standard deviation. The nonzero reference penalty differs from the experiments of [Liu et al.](https://arxiv.org/abs/2503.20783). Compare [DeepSeekMath](https://arxiv.org/abs/2402.03300) and the [actual settings](../../configs/experiment.json). The original thinking pilot and the [arithmetic design](../../configs/chain.json) differ in task, prompt, thinking mode, learning rate, sampling and window. Their contrast cannot attribute change to any one component.

## Data integrity and prospective scoring

{oracle}

### Physics references

The [current rulings](../../configs/physics-review.psv) hold {n[blocked]}/{n[physics]} public physics targets. Two additional conflicts concern the explanations a judge would read. See the [original frozen questions and solutions](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/frozen-data/test.jsonl).

- **E196.** For a zero-current start the prefactor in the [RL step response](https://openstax.org/books/university-physics-volume-2/pages/14-4-rl-circuits) is the steady current V/R. Multiplying the rise by the initial current would give zero at all times. This error does not by itself invalidate the scalar time constant L/R.
- **E367.** [Gauss’s law](https://openstax.org/books/university-physics-volume-2/pages/6-3-applying-gausss-law) gives enclosed charge 4π ε₀ A r exp(−br). For nonzero A its limit at infinity is zero only for positive b. The limit at the origin is zero. The alternative density derivation inserts an unsupported point charge.

Public code examples also share scored input values in {n[with_overlap]}/{n[mbpp_tasks]} tasks. This is prompt exposure even when no training example was seen. The [unchanged split manifest](../../manifests/data.json) and [per-task checks](../../results/scientific-audit.json) support exact identity checks. They cannot establish semantic independence, absence of pretraining contamination or correctness of every public solution.

## Statistical and reproducibility assessment

The [token replay](../../src/occam_rl/independent.py) reconstructed {replay[prompt_rows]:,} logged policy prompt rows, including repeated prompts and retries, with the [pinned tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/{replay[tokenizer_revision]}). It decoded {replay[training]:,} saved training completions and {replay[evaluation]:,} committed calibration and evaluation completions. Their text and the independently calculated strict final scores agree with the records. The checks cannot establish whether an independent training run would reproduce those tokens.

For the [paired test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html), conditioning on discordant pairs leaves very little information at ceiling. Even unanimous discordances in this sample cannot meet the specified significance threshold. The percentile bootstrap can exclude zero here because it cannot draw a win. Follow the exact decision. Keep [Holm adjustment](https://www.jstor.org/stable/4615733) on the original six secondary contrasts. The [sampled intervals](../../src/occam_rl/chain/sampling.py) use paired batch means, with no inference over training seeds. [Miller](https://arxiv.org/abs/2411.00640) discusses sampling and dependence. There is no basis for a noninferiority claim from nonsignificance or for treating repeated samples as independent seeds.

The [registration history](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/commits/main/reports/preregistration.md), [arithmetic amendments](../amendment-005-chain-sum.md) and [run receipts](../../manifests/chain) establish a recorded sequence, not independent proof of every remote publication time or absence of unlogged selections. All new checks here are retrospective. Their intervals omit selection of diagnostics. Retain all failed attempts and original endpoints.

## Required follow-up and limits

Keep the model pause in force. Resolve public task conflicts and issue a new version before collecting evidence. Check initial adapter-on versus adapter-off log probabilities, test the full equation parser and require a fresh qualified judge. Publish the exact protocol and repeat all affected treatments and controls from matched starts if feedback changes. A corrected training effect cannot be recovered by reweighting saved answers. The current [qualification](../../src/occam_rl/training.py) and [calibration](../../src/occam_rl/protocol.py) checks guard prospective runs. They supply no missing outcomes.

The [file inventory](../../results/independent-fact-check.json) maps tracked paths to [claim groups](../claim-register.json). This is a coverage index. It does not certify every line, external dependency, external reference or natural-language judgment. Static code and CPU tests cannot validate live GPU execution, an interrupted resume or an unrun comparison. The review follows the [NeurIPS reporting checklist](https://neurips.cc/public/guides/PaperChecklist).
