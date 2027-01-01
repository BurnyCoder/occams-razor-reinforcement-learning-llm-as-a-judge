# Execution matrix · Chain Sum

[Protocol and stopping rule](amendment-005-chain-sum.md) · [Earlier experiments](experiments.md) · [Published progress](progress.md)

**Paused on 2026-12-27.** All greedy and single-draw arithmetic comparisons are complete. The [eight-term schedule](#new-study-after-observing-the-primary-ceiling) is postponed from the first training run onward. The [checkpoint](resume.md#chain-sum) has no held-out score. No restart is scheduled.

All rows use the same local Qwen3.5-0.8B base, explicit equations and non-thinking decoding. The initial matrix uses stochastic training and paired greedy evaluations on the same four-term and six-term panels. The [separate sampling diagnostic](#additional-evaluation-only) also uses stochastic evaluation. Planned counts below are design inputs. Measured counts, runtime and resources come from the generated study report.

| Order | Run | Difference | Initial state |
|---|---|---|---|
| 1 | Occam pilot | Disjoint training-only prompts, choose budget by time | Planned |
| 2 | Occam seed 17 | Fresh LoRA, correct plus verified and judged bonus | Planned |
| 3 | Ordinary | Frozen model with common prompt, also calibration | After Occam publication |
| 4 | Concise | Frozen model with concise instruction | After Occam publication |
| 5 | Full rubric | Frozen model with rating anchors | After Occam publication |
| 6 | Correctness only | Matched LoRA trained on exact answers only | After prompt comparisons |
| 7–8 | Token and formal length | Same gate as Occam, length substitutes for judge score | After calibration |
| 9 | Shuffled | Permute eligible scores within prompt | Last |

This table preserves the initial schedule. The [generated results](#generated-results) below give the current state, including observed resource use. Original three-domain runs remain separate and pending.

## Additional controls after the original matrix

The [prospective extension](amendment-006-step-control.md) uses the [same update budget](../manifests/chain/budget.json) and frozen panels. It leaves the original seed 17 analysis in place.

| Order | Training seed | Policy | Reason |
|---|---|---|---|
| 10 | 17 | Deterministic step bonus | Remove the training judge but keep a step bonus |
| 11–13 | 29 | Occam, correctness only, deterministic step bonus | Repeat the closest comparisons with a new seed |
| 14–16 | 43 | Occam, correctness only, deterministic step bonus | Check the direction under another new seed |

These are planned workload identifiers. Timings for judged runs depend on the number of eligible outputs. Correctness-only and deterministic step training skip judgment. Each added run is trained and evaluated once, with its own publication receipt. The unchanged prompt is shared across the seed comparisons.

## Additional evaluation only

After those runs, the [sampling diagnostic](amendment-007-sampled-accuracy.md) evaluates four published policies on the same fresh four-term questions. In order, use seed 17 Occam, unchanged, correctness only and deterministic step bonus. This adds four inference phases and no new training. Keep scores and timing separate from the greedy matrix. No held-out score may change the planned order or checkpoints.


## New study after observing the primary ceiling

The [eight-term study](amendment-008-longer-chains.md) follows all previous evaluations. Its first comparison checks all required equations independently of the final tag. Use fresh training and held-out expressions with the same training budget, hardware and deterministic evaluation controls.

| Order | Training | Policies in order |
|---|---|---|
| 1 | Eight terms, fresh seed 17 LoRA | Occam |
| 2–4 | Unchanged Qwen | Ordinary, concise, full rubric |
| 5–7 | Existing four-term seed 17 adapters | Occam, correctness, deterministic steps |
| 8–9 | Eight terms, fresh seed 17 LoRA | Correctness, deterministic steps |

This adds three training and nine evaluation phases. Longer answers take more time and the number of judged candidates varies by run. Use the measured costs below for planning. No separate commercial compute is allocated.

## Generated results

<!-- CHAIN:START -->

### Chain Sum

**Chain Sum progress** · Paused · 32/44 model phases complete (73%), 12 remaining. Training and each evaluation count separately. Durations vary.

Initial training 13/13 · Greedy evaluations 15/15 · Sampled evaluations 4/4 · Eight-term training 0/3 · Eight-term evaluations 0/9

Last completed at 2026-12-26 12:46 UTC — Step bonus, one sampled answer per question. Last logged update at 2026-12-26 13:29 UTC. Pause recorded at 2026-12-27 21:17 UTC. Occam (8 terms) saved 30/64 updates at checkpoint-30. The remaining 34 updates and all subsequent phases are postponed. No automatic restart is scheduled. Partial work is excluded from scores.

On the main four-term test, the unchanged model solved every question. Occam solved 252 of 256. Improvement is unresolved at seed 17 (0 wins, 4 losses, two-sided exact McNemar p = 0.125). Correctness-only training scored 7.03 percentage points lower than Occam on those questions (Holm-adjusted p = 0.0032). Occam beat correctness-only training in 1 of 3 matched seeds on this panel. The retained Occam run passed the optimization check. Of 64 groups, the extra reward rescaled the correctness signal in 9 and distinguished correct answers in 1. Scores differed between eligible answers in 0/64 groups. In 54 groups the bonus left centered rewards unchanged. All samples received the same positive bonus in 37 groups and none received a bonus in 17. The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.

On four terms, Occam seed 29 solved 201/256. In 55 of its 55 failures, it wrote every requested equation correctly, continued with at least one extra operation and submitted a wrong integer. This post hoc observation leaves all scores unchanged.

With one sampled response per fresh four-term question, Occam's differences in percentage points were +4.93 versus unchanged, +6.30 versus correctness only, +2.49 versus step bonus. The paired 95% batch interval against unchanged Qwen was +3.50 to +6.36 percentage points. On 129 of 162 Occam wins, the unchanged model had no valid submission. The direction reverses under the last-integer check. The final integer matched on 1980/2048 for Occam and 2001/2048 for unchanged Qwen. This loose check can pick up incidental numbers. Omitting the answer tags changes the strict score even when the arithmetic is the same.

Post hoc, accepting the exact equations followed by a separate dollar-delimited correct total also credits 109 unchanged-model responses and 0 Occam responses. The resulting gap is -0.39 percentage points. The strict result above is unchanged.

Against correctness-only training, the control submitted a wrong number in 190 of 191 Occam wins and Occam submitted a wrong number in 59 of 62 Occam losses. Against the deterministic step bonus, the control submitted a wrong number in 78 of 78 Occam wins and Occam submitted a wrong number in 24 of 27 Occam losses. The remaining disagreements involved a missing or invalid submission. These comparisons use one training seed.

Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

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

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 29/32 | 24/32 | 3/8 | 3/8 | 1/8 | 8/8 | 192 |
| Occam | 229/256 | 174/256 | 12/64 | 10/64 | 1/64 | 64/64 | 192 |
| Correctness | 237/256 | 0/256 | 9/64 | 0/64 | 0/64 | 64/64 | 192 |
| Token length | 237/256 | 177/256 | 20/64 | 16/64 | 11/64 | 64/64 | 192 |
| Formal length | 238/256 | 186/256 | 7/64 | 5/64 | 2/64 | 64/64 | 192 |
| Shuffled | 229/256 | 175/256 | 8/64 | 6/64 | 0/64 | 64/64 | 192 |
| Step bonus | 231/256 | 230/256 | 10/64 | 10/64 | 1/64 | 64/64 | 192 |
| Occam 29 | 244/256 | 216/256 | 8/64 | 6/64 | 2/64 | 64/64 | 192 |
| Correctness 29 | 238/256 | 0/256 | 7/64 | 0/64 | 0/64 | 64/64 | 192 |
| Step bonus 29 | 246/256 | 244/256 | 9/64 | 9/64 | 2/64 | 64/64 | 192 |
| Occam 43 | 240/256 | 190/256 | 12/64 | 10/64 | 0/64 | 64/64 | 192 |
| Correctness 43 | 245/256 | 0/256 | 8/64 | 0/64 | 0/64 | 64/64 | 192 |
| Step bonus 43 | 245/256 | 245/256 | 8/64 | 8/64 | 0/64 | 64/64 | 192 |

Pilot completed 8 updates in 10.6 training minutes. Minimum sampled free GPU memory was 3848 MiB. 0 responses exhausted context. 1/8 judge calls were invalid, affecting 4/28 eligible candidate samples after reusing identical judgments within a question. Of 2 groups with both a success and a strict failure, 1 included a wrong tagged integer alongside a correct one. 31/32 responses had a valid submission and 30/32 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 1/8 groups. Among eligible responses, the paid scores differed in 0/8 groups.

Occam completed 64 updates in 60.2 training minutes. Minimum sampled free GPU memory was 4124 MiB. 0 responses exhausted context. 15/63 judge calls were invalid, affecting 52/226 eligible candidate samples after reusing identical judgments within a question. Of 11 groups with both a success and a strict failure, 9 included a wrong tagged integer alongside a correct one. 253/256 responses had a valid submission and 231/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 1/64 groups. Among eligible responses, the paid scores differed in 0/64 groups.

Correctness completed 64 updates in 5.5 training minutes. Minimum sampled free GPU memory was 5738 MiB. No samples were judged. Of 9 groups with both a success and a strict failure, 8 included a wrong tagged integer alongside a correct one. 254/256 responses had a valid submission and 239/256 ended with the right last integer under the loose diagnostic.

Token length completed 64 updates in 61.3 training minutes. Minimum sampled free GPU memory was 4084 MiB. 0 responses exhausted context. 16/70 judge calls were invalid, affecting 50/227 eligible candidate samples after reusing identical judgments within a question. Of 12 groups with both a success and a strict failure, 11 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 238/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 8/64 groups. Among eligible responses, the paid scores differed in 3/64 groups.

Formal length completed 64 updates in 56.3 training minutes. Minimum sampled free GPU memory was 4106 MiB. 0 responses exhausted context. 14/64 judge calls were invalid, affecting 49/235 eligible candidate samples after reusing identical judgments within a question. Of 5 groups with both a success and a strict failure, 4 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 239/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 2/64 groups. Among eligible responses, the paid scores differed in 0/64 groups.

Shuffled completed 64 updates in 55.1 training minutes. Minimum sampled free GPU memory was 4126 MiB. 0 responses exhausted context. 15/62 judge calls were invalid, affecting 54/229 eligible candidate samples after reusing identical judgments within a question. Of 8 groups with both a success and a strict failure, 7 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 230/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 0/64 groups. Among eligible responses, the paid scores differed in 0/64 groups. Shuffling changed 0/256 assigned scores across 0/64 groups.

Step bonus completed 64 updates in 6.7 training minutes. Minimum sampled free GPU memory was 4426 MiB. No samples were judged. Of 9 groups with both a success and a strict failure, 7 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 233/256 ended with the right last integer under the loose diagnostic.

Occam 29 completed 64 updates in 47.1 training minutes. Minimum sampled free GPU memory was 4122 MiB. 0 responses exhausted context. 8/68 judge calls were invalid, affecting 27/243 eligible candidate samples after reusing identical judgments within a question. Of 6 groups with both a success and a strict failure, 5 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 245/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 2/64 groups. Among eligible responses, the paid scores differed in 0/64 groups.

Correctness 29 completed 64 updates in 5.9 training minutes. Minimum sampled free GPU memory was 5730 MiB. No samples were judged. Of 7 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 239/256 ended with the right last integer under the loose diagnostic.

Step bonus 29 completed 64 updates in 5.7 training minutes. Minimum sampled free GPU memory was 5730 MiB. No samples were judged. Of 7 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 247/256 ended with the right last integer under the loose diagnostic.

Occam 43 completed 64 updates in 46.2 training minutes. Minimum sampled free GPU memory was 3719 MiB. 0 responses exhausted context. 13/67 judge calls were invalid, affecting 50/240 eligible candidate samples after reusing identical judgments within a question. Of 12 groups with both a success and a strict failure, 8 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 243/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 0/64 groups. Among eligible responses, the paid scores differed in 0/64 groups.

Correctness 43 completed 64 updates in 4.9 training minutes. Minimum sampled free GPU memory was 5613 MiB. No samples were judged. Of 8 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 248/256 ended with the right last integer under the loose diagnostic.

Step bonus 43 completed 64 updates in 4.8 training minutes. Minimum sampled free GPU memory was 5615 MiB. No samples were judged. Of 8 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 248/256 ended with the right last integer under the loose diagnostic.

16/16 initial runs complete, 0 remaining in that matrix. Completed training phases total 13. Policies evaluated on both panels total 15. A retained run requires both greedy panels. The pilot has no evaluation. Additional sampled evaluations complete 4/4. Eight-term training complete 0/3. Eight-term evaluations complete 0/9.

Successful attempts recorded 8.49 hours on the monotonic clock and 7.75 CPU hours over the process lifetimes (about 0.91 cores). Peak process RAM was 11.76 GiB. Totals exclude interrupted attempts, including work reused on retry, and the unfinished run. Across 32/32 phases with device samples, mean reported GPU utilization was 8.9% (5029/5031 readings available) and peak observed VRAM was 4.02 GiB. WSL telemetry has limited support. Readings include other applications and may miss peaks.

The timed pilot averaged 79.4 seconds per update. The frozen budget is 64 updates for each retained adapter, projecting 84.7 training minutes per judged arm at that rate. This estimate includes warm-up inside the training loop. Judgment counts and compilation can change the timing.

| Policy and phase | Elapsed minutes | CPU seconds | Peak process MiB | Min free GPU MiB |
|---|---:|---:|---:|---:|
| Pilot train | 11.9 | 701.9 | 10680 | 3848 |
| Occam train | 61.4 | 3818.8 | 12039 | 4124 |
| Occam evaluate | 2.5 | 144.5 | 3353 | 5696 |
| Unchanged evaluate | 2.2 | 129.5 | 3354 | 5706 |
| Concise evaluate | 2.0 | 121.7 | 3354 | 5674 |
| Full rubric evaluate | 2.2 | 129.2 | 3360 | 5194 |
| Correctness train | 6.5 | 403.3 | 3719 | 5738 |
| Correctness evaluate | 2.0 | 123.1 | 3337 | 5652 |
| Token length train | 62.4 | 3877.2 | 11682 | 4084 |
| Token length evaluate #1 (interrupted) | 4.5 UTC | — | — | 4064 |
| Token length evaluate #2 (interrupted) | 3.9 UTC | — | — | 4248 |
| Token length evaluate #3 | 3.1 | 155.1 | 3329 | 4024 |
| Formal length train | 57.6 | 3549.5 | 10449 | 4106 |
| Formal length evaluate | 2.4 | 138.3 | 3337 | 5578 |
| Shuffled train | 56.4 | 3418.5 | 10068 | 4126 |
| Shuffled evaluate | 2.4 | 129.6 | 3320 | 5652 |
| Step bonus train | 7.7 | 424.6 | 3976 | 4426 |
| Step bonus evaluate | 2.4 | 129.0 | 3329 | 5652 |
| Occam 29 train | 48.1 | 2841.1 | 9412 | 4122 |
| Occam 29 evaluate | 2.6 | 131.1 | 3342 | 5578 |
| Correctness 29 train | 6.9 | 371.0 | 3678 | 5730 |
| Correctness 29 evaluate #1 (interrupted) | 1.5 UTC | — | — | 7891 |
| Correctness 29 evaluate #2 | 2.3 | 117.9 | 3340 | 5652 |
| Step bonus 29 train | 6.6 | 361.8 | 3694 | 5730 |
| Step bonus 29 evaluate | 2.5 | 131.7 | 3343 | 5578 |
| Occam 43 train | 47.5 | 2882.9 | 9548 | 3719 |
| Occam 43 evaluate | 2.6 | 143.6 | 3343 | 5534 |
| Correctness 43 train | 5.8 | 323.1 | 3705 | 5613 |
| Correctness 43 evaluate | 2.2 | 123.1 | 3338 | 5535 |
| Step bonus 43 train | 5.7 | 304.9 | 3701 | 5615 |
| Step bonus 43 evaluate | 2.4 | 124.2 | 3344 | 5461 |
| Occam sample | 10.5 | 419.1 | 3338 | 5494 |
| Unchanged sample #1 (interrupted) | 11.9 UTC | — | — | 3956 |
| Unchanged sample #2 | 44.0 | 1001.5 | 3349 | 3985 |
| Correctness sample | 22.5 | 819.0 | 3339 | 3965 |
| Step bonus sample | 12.1 | 394.0 | 3342 | 5588 |

Elapsed time includes loading the models within each phase. CPU seconds and peak resident memory cover the main process. GPU headroom is a sampled device-wide minimum during optimization or evaluation. No rented GPU or hosted inference was used. Electricity cost was not measured.

Interrupted rows show the UTC span of logged events. CPU time and peak RAM are unavailable for those attempts. Completed rows use a monotonic timer. Gaps between attempts are excluded. Only saved batches count toward accuracy.

Unchanged sample #1 (interrupted) had a GPU sampling error. The minimum covers available readings only.

Unchanged sample #2 regenerated 8 answers. Token sequences differed from the previous attempt for 0.

Token length evaluate #1 (interrupted) had a GPU sampling error. The minimum covers available readings only.

Token length evaluate #2 (interrupted) had a GPU sampling error. The minimum covers available readings only.

Token length evaluate #2 (interrupted) regenerated 8 answers. Token sequences differed from the previous attempt for 0.

Token length evaluate #3 regenerated 8 answers. Token sequences differed from the previous attempt for 0.

Correctness 29 evaluate #1 (interrupted) had a GPU sampling error. The minimum covers available readings only.

Correctness 29 evaluate #2 regenerated 8 answers. Token sequences differed from the previous attempt for 0.

| Policy and phase | GPU readings / samples | Mean GPU busy | Peak used MiB | Mean W | Max °C | Max gap (s) |
|---|---:|---:|---:|---:|---:|---:|
| Pilot train | 147/147 | 7.2% | 4044 | 12.8 | 62 | 6.1 |
| Occam train | 762/762 | 8.8% | 3768 | 17.2 | 67 | 6.7 |
| Occam evaluate | 30/30 | 16.7% | 2196 | 17.2 | 66 | 6.3 |
| Unchanged evaluate | 27/27 | 17.9% | 2186 | 21.2 | 67 | 6.4 |
| Concise evaluate | 26/26 | 23.0% | 2218 | 19.8 | 66 | 6.4 |
| Full rubric evaluate | 27/27 | 21.2% | 2698 | 23.5 | 67 | 6.6 |
| Correctness train | 81/81 | 14.3% | 2154 | 20.6 | 66 | 6.5 |
| Correctness evaluate | 25/25 | 17.7% | 2240 | 20.3 | 66 | 6.5 |
| Token length train | 774/774 | 9.0% | 3808 | 17.4 | 63 | 7.5 |
| Token length evaluate #1 (interrupted) | 33/33 | 18.9% | 3828 | 16.6 | 65 | 51.6 |
| Token length evaluate #2 (interrupted) | 30/30 | 5.0% | 3868 | 7.5 | 61 | 51.2 |
| Token length evaluate #3 | 20/20 | 5.6% | 3868 | 8.8 | 59 | 57.1 |
| Formal length train | 702/702 | 8.3% | 3786 | 16.2 | 64 | 9.3 |
| Formal length evaluate | 30/30 | 15.3% | 2314 | 17.9 | 65 | 6.7 |
| Shuffled train | 639/639 | 8.0% | 3766 | 15.9 | 63 | 15.7 |
| Shuffled evaluate | 30/30 | 10.7% | 2240 | 16.2 | 62 | 7.1 |
| Step bonus train | 84/84 | 12.9% | 3466 | 17.4 | 69 | 13.4 |
| Step bonus evaluate | 28/28 | 4.5% | 2240 | 15.7 | 64 | 9.0 |
| Occam 29 train | 442/442 | 8.4% | 3770 | 13.9 | 63 | 103.1 |
| Occam 29 evaluate | 31/31 | 10.0% | 2314 | 15.2 | 61 | 8.1 |
| Correctness 29 train | 72/72 | 6.6% | 2162 | 11.1 | 63 | 12.2 |
| Correctness 29 evaluate #1 (interrupted) | 18/18 | 3.6% | 2240 | 5.7 | 54 | 6.9 |
| Correctness 29 evaluate #2 | 27/27 | 3.3% | 2240 | 15.9 | 56 | 6.9 |
| Step bonus 29 train | 69/69 | 7.3% | 2162 | 11.2 | 62 | 10.8 |
| Step bonus 29 evaluate | 30/30 | 0.8% | 2314 | 13.5 | 55 | 8.3 |
| Occam 43 train | 536/536 | 8.7% | 4117 | 16.4 | 62 | 25.1 |
| Occam 43 evaluate | 32/32 | 14.8% | 2358 | 15.3 | 62 | 8.4 |
| Correctness 43 train | 65/65 | 8.8% | 2270 | 13.8 | 64 | 10.1 |
| Correctness 43 evaluate | 27/27 | 12.9% | 2356 | 17.4 | 62 | 8.1 |
| Step bonus 43 train | 63/63 | 10.2% | 2276 | 15.0 | 62 | 9.8 |
| Step bonus 43 evaluate | 29/29 | 2.3% | 2431 | 11.2 | 54 | 7.7 |
| Occam sample | 116/116 | 7.8% | 2398 | 11.7 | 67 | 9.6 |
| Unchanged sample #1 (interrupted) | 51/51 | 7.8% | 3936 | 9.4 | 60 | 236.1 |
| Unchanged sample #2 | 21/21 | 0.2% | 3907 | 4.6 | 51 | 1991.3 |
| Correctness sample | 23/23 | 15.8% | 3927 | 10.9 | 58 | 1026.3 |
| Step bonus sample | 14/16 | 0.1% | 2304 | 5.1 | 41 | 655.9 |

Device readings include other applications. GPU readings count numeric utilization values out of all device samples. Driver errors leave utilization missing. The other fields retain valid measurements. Each utilization sample covers a short driver window. The maximum gap between device samples includes the phase boundaries. Memory peaks between samples can be missed. Unobserved phases are omitted here. See [NVIDIA's definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) and [WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/).

[Paired comparisons](experiments/chain/experiment.md)

<!-- CHAIN:END -->
