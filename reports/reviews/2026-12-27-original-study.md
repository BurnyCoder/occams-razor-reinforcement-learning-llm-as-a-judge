# Original three-domain study · independent review and prospective correction

**H1, H2 and H3 remain untested.** The [published original pilot](../../manifests/published-occam-seed17-pilot.json) is a training diagnostic. There is no retained test panel for this study in the [starting publication](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/7f6d22e262351242ac793a8cf521f604808b393b/results). The [separate arithmetic experiment](../amendment-005-chain-sum.md) cannot supply its missing semantic evaluations.

## What the archive establishes

Run `uv run --no-project --python 3.12 scripts/check_original_archive.py <archive>` from the checkout. Supply [the archived task bodies](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/tree/871c53db9a32d1ce7b91abb7845d2432c69105b8/frozen-data) in `frozen-data/` and [qualification logs](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/tree/871c53db9a32d1ce7b91abb7845d2432c69105b8/operations) in `operations/` under that directory. The [standard library script](../../scripts/check_original_archive.py) also accepts the local project archive with `data/` and `runs/operations/`. It generates the figures below and [machine-readable checks](../../results/audit/original.json) directly from source records, without loading a model or executing a submission.

<!-- calculations -->
Reconciled 2,856 task IDs and 2,856 distinct normalized questions. Reconstructed the expected values for 1,881 local procedural tasks. Visible assertions occur in 150 MBPP+ prompts.

All 16 pilot completions across 4 questions reached the limit. The 4 groups earned a total reward of 0.

| Constructed judge set | Preferred wins | Omissions rejected | Invalid outputs | Preferred text shorter |
|---|---:|---:|---:|---:|
| 1 | 1/12 | 7/10 | 16/34 | 12/12 |
| 2 | 0/12 | 5/10 | 18/34 | 12/12 |
| 3 | 4/12 | 8/10 | 9/34 | 12/12 |

**52/150 public physics labels require adjudication.** The table gives conditional calculations for review, without replacing the frozen labels.

| Task | Independent substitution | Unit |
|---|---:|---|
| E21 | 1.11212e-10 | C |
| E63 | 4.98546e-10 | J |
| E93 | 39478.4 | J |
| M1745 | 1.92423e-06 | m^3/s |
| M2324 | 0.446321 | kg/s |

M2331 gives a Reynolds number of 13,325. M2611 has peak and tail crossings at 0.0208333 s and 0.0416667 s.
<!-- end calculations -->

The [frozen manifest](../../manifests/data.json) matches the files, split assignment, task metadata and normalized hashes. Training and out-of-distribution family labels are disjoint. The selected MBPP training and MBPP+ test IDs are disjoint after case folding. These checks cannot detect all paraphrases, shared templates or prior model exposure. The [generator](../../src/occam_rl/data.py) samples a balanced pool by domain. A short training prefix need not be balanced, as the [pilot domain counts](../../results/audit/original.json) show.

### Training and judge evidence

The [pilot trace](../../results/runtime/occam-pilot-thinking-events.jsonl) contains missing or multiple submission regions and nonnumeric placeholders. The checker matched each prompt, completion, stop-token list and recorded failure. No response cleared the correctness gate. Every recorded gradient norm was zero. The [tensor change count](../../results/runtime/occam-pilot-thinking-status.json) is a runtime observation. The initial parameter tensors are unavailable for a fresh comparison. These records cannot identify the cause of nontermination or demonstrate that semantic rewards help or hurt.

For the [constructed judgments](../../results/judge-audits/), the checker independently parses outputs and reconciles each planned candidate and reference with its logged prompt. A win requires two valid judgments, adequacy of the preferred response and a strictly higher sum of ratings. Rejection needs a valid negative adequacy rating. Invalid output earns neither. Recomputed counts and [Wilson intervals](https://doi.org/10.1080/01621459.1927.10502953) agree with the recorded values. No completed configuration met both [thresholds](../preregistration.md). Failed starts and the interrupted attempt stay separate. Character length alone ranks every constructed pair correctly, so agreement cannot isolate sensitivity to semantic simplicity. This observation does not identify which cue the model used.

The [reward](../../src/occam_rl/rewards.py) gates the bonus on verifier correctness and judged adequacy. The [training code](../../src/occam_rl/training.py) chooses a constant token denominator, no standard-deviation scaling and a nonzero reference penalty. Compare [TRL's reduction](https://github.com/huggingface/trl/blob/v1.15.0/trl/trainer/grpo_trainer.py#L3089-L3093) with [Liu et al., §3](https://arxiv.org/pdf/2503.20783). Centered rewards vanish within a uniform group. This alone does not force the gradient of the reference penalty to vanish. The [waiver](../amendment-002-judge-decoding.md) permits exploratory training and leaves independent judge qualification mandatory.

### Decision rules

Under the [registration](../preregistration.md) and [scoring amendment](../amendment-004-scoring.md), H1 needs positive paired quality intervals and [Holm](https://www.jstor.org/stable/4615733) rejection for both length comparisons. H2 needs the accuracy interval above the negative margin overall and in every domain. H3 concerns the three prompt-only contrasts. The [implementation](../../src/occam_rl/inference.py) applies those separate rules. Its [bootstrap](../../src/occam_rl/statistics.py) resamples families within domains and carries paired arms and observed seeds together. The main interval conditions on those seeds. Few large families and a degenerate resampling distribution can make it uninformative. Uncertainty over retraining requires separate evidence.

## Prospective physics correction

The [previous table](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/7f6d22e262351242ac793a8cf521f604808b393b/configs/physics-review.psv) left the following cases eligible. The [revised table](../../configs/physics-review.psv) and [scorer version](../../src/occam_rl/scoring.py) flag them before any future evaluation. The [original inputs and labels](https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/871c53db9a32d1ce7b91abb7845d2432c69105b8/frozen-data/test.jsonl) are unchanged. M and E denote the mechanics and electromagnetism source indices. Any unresolved item blocks the affected population under [amendment 004](../amendment-004-scoring.md). No question was discarded or assigned a policy error.

- **E21 and E63.** For a spherical shell use [capacitance and energy](https://openstax.org/books/university-physics-volume-2/pages/8-key-equations), taking the outer radius to infinity. E21 gives $Q=4π ε_0 r V$. E63 gives $ΔU=Q^2(1/r_2-1/r_1)/(8π ε_0)$ with the charge in its own question. Its solution instead uses a potential inconsistent with that charge. Both questions use the same setup, so the template sensitivity now groups them together.
- **E93, E234 and E307.** [Inductance equations](https://openstax.org/books/university-physics-volume-2/pages/14-key-equations) give $U=μ_0 N^2π r^2 I^2/(2l)$. E93 rounds inductance before computing energy, missing the scoring tolerance. E234 uses resistance in $τ=L/R$ but states impedance and refers to a missing figure. E307 requires mutual inductance in $q=M ΔI/R$ for the charge magnitude. The stated current and resistance alone do not determine it.
- **M1745, M2324 and M2331.** Apply [Poiseuille's law and hydrostatics](https://openstax.org/books/university-physics-volume-1/pages/14-key-equations) in SI units. M1745 gives $πρghr^4/(8ηL)$. M2324 gives upward mass flow $ρπr^4(Δp/L-ρg)/(8η)$ if the larger pressure is at the lower gauge. Both use the textbook approximation for gravity in the script. M2331 assumes laminar flow. Substituting its radius and volume flow into the [Reynolds number](https://openstax.org/books/university-physics-volume-1/pages/14-7-viscosity-and-turbulence) gives a value well above the usual transition range.
- **M2242 and M2273.** Wax gives the sign of the initial detuning but the [beat frequency](https://openstax.org/books/university-physics-volume-1/pages/17-6-beats) needed for its magnitude is missing. A single traveling sinusoid lacks [fixed nodes](https://openstax.org/books/university-physics-volume-1/pages/16-6-standing-waves-and-resonance). M2273 adds an unstated reflected wave.
- **M2611, M2045 and E409.** Divide the peak and tail travel distances by pulse speed. The literal rounded interval straddles both crossings, so the velocity changes. The Earth deformation question never defines its dimensionless parameter λ. The magnet solution uses unspecified winding dimensions and gap length. Neither prompt fixes the reference calculation without extra assumptions.

These are checks of specific sources of error. The remaining public labels still require subject review before any claim of complete validation. This pass did not rerun public programs, identify all contamination, reproduce training, test GPU behavior or establish human agreement with the judge.
