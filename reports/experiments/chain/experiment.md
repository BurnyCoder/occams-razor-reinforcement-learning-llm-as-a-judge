# Chain Sum

On the main four-term test, the unchanged model solved every question. Occam solved 252 of 256. Improvement is unresolved at seed 17 (0 wins, 4 losses, two-sided exact McNemar p = 0.125). Correctness-only training scored 7.03 percentage points lower than Occam on those questions (Holm-adjusted p = 0.0032). Occam beat correctness-only training in 1 of 3 matched seeds on this panel. The retained Occam run passed the optimization check. Of 64 groups, the extra reward rescaled the correctness signal in 9 and distinguished correct answers in 1. Scores differed between eligible answers in 0/64 groups. In 54 groups the bonus left centered rewards unchanged. All samples received the same positive bonus in 37 groups and none received a bonus in 17. The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.

On four terms, Occam seed 29 solved 201/256. In 55 of its 55 failures, it wrote every requested equation correctly, continued with at least one extra operation and submitted a wrong integer. This post hoc observation leaves all scores unchanged.

With one sampled response per fresh four-term question, Occam's differences in percentage points were +4.93 versus unchanged, +6.30 versus correctness only, +2.49 versus step bonus. The paired 95% batch interval against unchanged Qwen was +3.50 to +6.36 percentage points. On 129 of 162 Occam wins, the unchanged model had no valid submission. The direction reverses under the last-integer check. The final integer matched on 1980/2048 for Occam and 2001/2048 for unchanged Qwen. This loose check can pick up incidental numbers. Omitting the answer tags changes the strict score even when the arithmetic is the same.

Post hoc, accepting the exact equations followed by a separate dollar-delimited correct total also credits 109 unchanged-model responses and 0 Occam responses. The resulting gap is -0.39 percentage points. The strict result above is unchanged.

Against correctness-only training, the control submitted a wrong number in 190 of 191 Occam wins and Occam submitted a wrong number in 59 of 62 Occam losses. Against the deterministic step bonus, the control submitted a wrong number in 78 of 78 Occam wins and Occam submitted a wrong number in 24 of 27 Occam losses. The remaining disagreements involved a missing or invalid submission. These comparisons use one training seed.

Paused · 32/44 model phases complete (73%), 12 remaining. Training and each evaluation count separately. Durations vary. Last logged update at 2026-12-26 13:29 UTC. Pause recorded at 2026-12-27 21:17 UTC. Occam (8 terms) saved 30/64 updates at checkpoint-30. The remaining 34 updates and all subsequent phases are postponed. No automatic restart is scheduled. Partial work is excluded from scores.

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

### Four terms · held-out questions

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

| Comparator | Wins | Losses | Difference (pp) | 95% paired interval (pp) | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | — |
| Concise | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | 0.5 |
| Full rubric | 0 | 4 | -1.6 | -3.1 to -0.4 | 0.125 | 0.5 |
| Correctness | 22 | 4 | +7.0 | +3.5 to +10.9 | 0.000534 | 0.0032 |
| Token length | 1 | 4 | -1.2 | -3.1 to +0.4 | 0.375 | 0.75 |
| Formal length | 20 | 4 | +6.2 | +2.7 to +9.8 | 0.00154 | 0.00772 |
| Shuffled | 5 | 3 | +0.8 | -1.2 to +3.1 | 0.727 | 0.75 |

| Occam seed | Comparator | Same text | Wins | Wrong | Missing | Loose | Losses | Wrong | Missing | Loose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | Unchanged | 250/256 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Concise | 252/256 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Full rubric | 251/256 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Correctness | 230/256 | 22 | 22 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Token length | 251/256 | 1 | 1 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Formal length | 232/256 | 20 | 20 | 0 | 0 | 4 | 4 | 0 | 0 |
| 17 | Shuffled | 248/256 | 5 | 5 | 0 | 0 | 3 | 3 | 0 | 0 |
| 17 | Step bonus | 252/256 | 3 | 3 | 0 | 0 | 1 | 1 | 0 | 0 |
| 29 | Unchanged | 2/256 | 0 | 0 | 0 | 0 | 55 | 55 | 0 | 0 |
| 29 | Correctness 29 | 2/256 | 1 | 1 | 0 | 0 | 54 | 54 | 0 | 0 |
| 29 | Step bonus 29 | 0/256 | 9 | 9 | 0 | 0 | 50 | 50 | 0 | 0 |
| 43 | Unchanged | 247/256 | 0 | 0 | 0 | 0 | 7 | 7 | 0 | 0 |
| 43 | Correctness 43 | 248/256 | 1 | 1 | 0 | 0 | 7 | 7 | 0 | 0 |
| 43 | Step bonus 43 | 248/256 | 1 | 1 | 0 | 0 | 7 | 7 | 0 | 0 |

### Six terms · length transfer

| Policy | Strict | Accuracy | 95% Wilson | With steps | Submitted | Last integer | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 63/64 | 98.4% | 91.7% to 99.7% | 63/64 | 64/64 | 63/64 | 79.5 |
| Unchanged | 58/64 | 90.6% | 81.0% to 95.6% | 57/64 | 60/64 | 62/64 | 79.2 |
| Concise | 63/64 | 98.4% | 91.7% to 99.7% | 62/64 | 64/64 | 63/64 | 79.2 |
| Full rubric | 60/64 | 93.8% | 85.0% to 97.5% | 60/64 | 64/64 | 60/64 | 78.9 |
| Correctness | 61/64 | 95.3% | 87.1% to 98.4% | 61/64 | 64/64 | 61/64 | 79.4 |
| Token length | 62/64 | 96.9% | 89.3% to 99.1% | 62/64 | 63/64 | 62/64 | 132.1 |
| Formal length | 57/64 | 89.1% | 79.1% to 94.6% | 57/64 | 64/64 | 57/64 | 82.2 |
| Shuffled | 59/64 | 92.2% | 83.0% to 96.6% | 59/64 | 64/64 | 59/64 | 79.5 |

Context exhaustion across evaluated policies, including additional seeds, Token length 1/64. All others had zero.

| Comparator | Wins | Losses | Difference (pp) | 95% paired interval (pp) | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 6 | 1 | +7.8 | +0.0 to +15.6 | 0.125 | — |
| Concise | 1 | 1 | +0.0 | -4.7 to +4.7 | 1 | — |
| Full rubric | 4 | 1 | +4.7 | -1.6 to +12.5 | 0.375 | — |
| Correctness | 3 | 1 | +3.1 | -3.1 to +9.4 | 0.625 | — |
| Token length | 1 | 0 | +1.6 | +0.0 to +4.7 | 1 | — |
| Formal length | 7 | 1 | +9.4 | +1.6 to +18.8 | 0.0703 | — |
| Shuffled | 4 | 0 | +6.2 | +1.6 to +12.5 | 0.125 | — |

| Occam seed | Comparator | Same text | Wins | Wrong | Missing | Loose | Losses | Wrong | Missing | Loose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | Unchanged | 41/64 | 6 | 2 | 4 | 4 | 1 | 1 | 0 | 0 |
| 17 | Concise | 59/64 | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| 17 | Full rubric | 59/64 | 4 | 4 | 0 | 0 | 1 | 1 | 0 | 0 |
| 17 | Correctness | 60/64 | 3 | 3 | 0 | 0 | 1 | 1 | 0 | 0 |
| 17 | Token length | 62/64 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| 17 | Formal length | 56/64 | 7 | 7 | 0 | 0 | 1 | 1 | 0 | 0 |
| 17 | Shuffled | 60/64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| 17 | Step bonus | 59/64 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| 29 | Unchanged | 14/64 | 6 | 2 | 4 | 4 | 2 | 2 | 0 | 0 |
| 29 | Correctness 29 | 15/64 | 4 | 4 | 0 | 0 | 2 | 2 | 0 | 0 |
| 29 | Step bonus 29 | 0/64 | 3 | 3 | 0 | 0 | 2 | 2 | 0 | 0 |
| 43 | Unchanged | 40/64 | 4 | 2 | 2 | 2 | 3 | 3 | 0 | 0 |
| 43 | Correctness 43 | 59/64 | 1 | 1 | 0 | 0 | 4 | 4 | 0 | 0 |
| 43 | Step bonus 43 | 59/64 | 1 | 1 | 0 | 0 | 4 | 4 | 0 | 0 |

### Optimization checks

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

Paired answers are a descriptive breakdown. Same text includes all paired outputs, even identical errors. Wins are questions only Occam got right. Losses are questions only the comparator got right. Wrong means the losing answer submitted an incorrect tagged integer. Missing means it lacked a valid submission. Missing answers may also contain arithmetic errors. Loose counts losing answers with the correct last integer. It overlaps the other error columns and never changes the verdict. The additional seed and step comparisons have no significance tests.

Strict requires one correct terminal integer in answer tags. With steps additionally requires every running equation. Submitted counts syntactically valid answers. Last integer is a loose diagnostic that may include incidental numbers. Positive differences favor Occam. Paired bootstrap intervals cover question variation within one generator and seed. The exact test uses discordant pairs. Holm adjusts the secondary four-term tests. Six-term comparisons are descriptive. When every disagreement favors the same policy, bootstrap resampling cannot produce an opposite disagreement. The interval can exclude zero even when the exact McNemar test leaves the direction unresolved. The exact test governs the primary decision. See https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html and https://arxiv.org/abs/2411.00640 for paired analysis.

Training counts use sampled completions for correctness and bonus payments. Other counts use groups or updates. Among correct counts groups where two correct samples earned different rewards. Grad > 0 counts positive gradient norms, including possible KL contributions.

### What changed the training signal?

| Groups | All right | Mixed | All failed | No change | Rescaled | Separated | Max rating |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 6 | 2 | 0 | 5 | 2 | 1 | 7/7 |
| Occam | 50 | 11 | 3 | 54 | 9 | 1 | 48/48 |
| Correctness | 54 | 9 | 1 | 64 | 0 | 0 | — |
| Token length | 52 | 12 | 0 | 48 | 5 | 11 | 54/54 |
| Formal length | 56 | 5 | 3 | 59 | 3 | 2 | 50/50 |
| Shuffled | 52 | 8 | 4 | 58 | 6 | 0 | 47/47 |
| Step bonus | 52 | 9 | 3 | 54 | 9 | 1 | — |
| Occam 29 | 57 | 6 | 1 | 58 | 4 | 2 | 60/60 |
| Correctness 29 | 55 | 7 | 2 | 64 | 0 | 0 | — |
| Step bonus 29 | 57 | 7 | 0 | 55 | 7 | 2 | — |
| Occam 43 | 52 | 12 | 0 | 54 | 10 | 0 | 54/54 |
| Correctness 43 | 56 | 8 | 0 | 64 | 0 | 0 | — |
| Step bonus 43 | 56 | 8 | 0 | 56 | 8 | 0 | — |

The first three counts classify groups by final correctness. The next three compare the assigned reward with correctness alone on those same outputs. No change means the bonus vanishes after subtracting the group mean. Rescaled means it increases the gap between right and wrong without separating correct answers. Separated means correct answers received different rewards. Max rating counts adequate judge calls that received the highest score, excluding repeated uses of each call. The two partitions each sum to the update count. This replay holds responses fixed and cannot predict the trajectory from retraining.

### What did the judge change beyond a programmatic step bonus?

Post hoc replay on the same sampled answers. Compare Occam with paying the full bonus for every correct tagged answer with all required equations. Count samples with invalid judgments, valid denials or reduced ratings on adequate answers. A changed group has different rewards after subtracting each rule's group mean. Classify those groups by the source of the reduction. A uniform reduction cancels, even when it affects every sample. These calculations cannot predict the responses of a separately trained model.

| Occam run | Invalid | Denied | Discounted | Changed groups | Invalid only | Valid only | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 4 | 0 | 0 | 0/8 | 0 | 0 | 0 |
| Occam | 52 | 0 | 0 | 4/64 | 4 | 0 | 0 |
| Occam 29 | 27 | 0 | 0 | 3/64 | 3 | 0 | 0 |
| Occam 43 | 50 | 0 | 0 | 2/64 | 2 | 0 | 0 |

### Can a length reward distinguish correct calculations?

Verified counts samples with the correct tagged answer and ordered equations. Below reference counts those with fewer marked mathematical symbols than the fully marked reference equations. Omitting math delimiters can reduce this count. Paid below counts such cases that earned a bonus. The last columns count questions with different token or symbol counts among verified samples. The same length across a group cannot rank its members by that length.

| Training | Verified | Below reference | Paid below | Token count varies | Symbol count varies |
|---|---:|---:|---:|---:|---:|
| Pilot | 28 | 0 | 0 | 0 | 0 |
| Occam | 226 | 0 | 0 | 0 | 0 |
| Correctness | 233 | 0 | 0 | 0 | 0 |
| Token length | 227 | 3 | 2 | 6 | 6 |
| Formal length | 235 | 0 | 0 | 0 | 0 |
| Shuffled | 229 | 0 | 0 | 0 | 0 |
| Step bonus | 230 | 0 | 0 | 0 | 0 |
| Occam 29 | 243 | 1 | 1 | 2 | 2 |
| Correctness 29 | 236 | 1 | 0 | 2 | 2 |
| Step bonus 29 | 244 | 2 | 2 | 3 | 3 |
| Occam 43 | 240 | 1 | 1 | 3 | 1 |
| Correctness 43 | 245 | 1 | 0 | 0 | 1 |
| Step bonus 43 | 245 | 1 | 1 | 0 | 1 |

### When did training samples first differ?

| Reference | Comparison | Same text | First different group | Prior credit change | First gradient norms |
|---|---|---:|---:|---:|---:|
| Occam | Correctness | 211/256 | 2 | None | 1.518e-05 / 1.506e-05 |
| Occam | Token length | 202/256 | 3 | None | 1.518e-05 / 1.555e-05 |
| Occam | Formal length | 207/256 | 2 | None | 1.518e-05 / 1.555e-05 |
| Occam | Shuffled | 229/256 | 24 | None | 1.518e-05 / 1.52e-05 |
| Occam | Step bonus | 234/256 | 3 | 2 | 1.518e-05 / 1.517e-05 |
| Correctness | Step bonus | 213/256 | 2 | None | 1.506e-05 / 1.517e-05 |
| Occam 29 | Correctness 29 | 58/256 | 4 | 2 | 0.000192 / 0.0001983 |
| Occam 29 | Step bonus 29 | 21/256 | 4 | 2 | 0.000192 / 0.000192 |
| Correctness 29 | Step bonus 29 | 200/256 | 11 | 8 | 0.0001983 / 0.000192 |
| Occam 43 | Correctness 43 | 237/256 | 23 | 1 | 0.01849 / 0.01465 |
| Occam 43 | Step bonus 43 | 237/256 | 23 | 15 | 0.01849 / 0.01761 |
| Correctness 43 | Step bonus 43 | 254/256 | 47 | 1 | 0.01465 / 0.01761 |

Post hoc diagnostic. Rows match initial adapter tensors, seed, questions and sample positions. Same text counts all identical completions. Group numbers start at one. Prior credit change gives the first group with different centered rewards among consecutive identical groups at the start. A constant reward offset cancels. Once any text differs we stop this credit comparison. The first gradient norms include the reference penalty. Matching the seed does not guarantee identical updates. An early difference cannot be explained by a later bonus.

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

### Wrong answers after an extra operation

Post hoc after inspecting Occam seed 29. Each count gives matches out of strict final-answer errors. The response starts with the exact reference equations in dollar signs, then immediately writes at least one more marked binary equation starting at the right total and submits a wrong integer. The check matches the form of the first extra line. It does not check the extra arithmetic, count later operations or require the last result to equal the submitted integer. Alternative renderings may escape this check. Dashes mean no observation. A correct prefix does not establish the effect of an earlier stop. Compare https://arxiv.org/abs/2606.02835.

| Policy | Four | Six | Four, sampled | Eight |
|---|---:|---:|---:|---:|
| Occam | 0/4 | 0/1 | 0/69 | — |
| Unchanged | No errors | 0/6 | 0/170 | — |
| Concise | No errors | 0/1 | — | — |
| Full rubric | No errors | 0/4 | — | — |
| Correctness | 0/22 | 0/3 | 0/198 | — |
| Token length | 0/1 | 0/2 | — | — |
| Formal length | 0/20 | 0/7 | — | — |
| Shuffled | 0/6 | 0/5 | — | — |
| Step bonus | 0/6 | 0/6 | 0/120 | — |
| Occam 29 | 55/55 | 2/2 | — | — |
| Correctness 29 | 0/2 | 0/4 | — | — |
| Step bonus 29 | 0/14 | 1/3 | — | — |
| Occam 43 | 0/7 | 0/5 | — | — |
| Correctness 43 | 0/1 | 0/2 | — | — |
| Step bonus 43 | 0/1 | 0/2 | — | — |

### Which operations did the model write?

Post hoc after inspecting the third Occam seed. Count each strict answer failure once. Missing includes invalid submissions and exhausted contexts. Extra uses the preceding additional-operation check. For the next three categories, require one plain or dollar-marked equation per nonempty line, starting at the first number, carrying each result forward and ending at the submitted integer. Arithmetic means the model kept the requested operations and wrote at least one false equality. Omitted and Flipped require every equality to be true but one signed term after the first to be absent or have its sign reversed. Other includes mixed errors and unrecognized formats. A locally valid calculation can use the wrong input. These are observations about text. They cannot identify the cause of the errors. For related work on inspecting individual steps see https://aclanthology.org/2025.acl-long.50.pdf.

| Four terms | Failed | Missing | Extra | Arithmetic | Omitted | Flipped | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 4 | 0 | 0 | 4 | 0 | 0 | 0 |
| Unchanged | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Concise | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Full rubric | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Correctness | 22 | 0 | 0 | 19 | 3 | 0 | 0 |
| Token length | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| Formal length | 20 | 0 | 0 | 20 | 0 | 0 | 0 |
| Shuffled | 6 | 0 | 0 | 5 | 1 | 0 | 0 |
| Step bonus | 6 | 0 | 0 | 6 | 0 | 0 | 0 |
| Occam 29 | 55 | 0 | 55 | 0 | 0 | 0 | 0 |
| Correctness 29 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |
| Step bonus 29 | 14 | 0 | 0 | 14 | 0 | 0 | 0 |
| Occam 43 | 7 | 0 | 0 | 0 | 3 | 4 | 0 |
| Correctness 43 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| Step bonus 43 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |

| Six terms | Failed | Missing | Extra | Arithmetic | Omitted | Flipped | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| Unchanged | 6 | 4 | 0 | 0 | 1 | 1 | 0 |
| Concise | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Full rubric | 4 | 0 | 0 | 1 | 1 | 1 | 1 |
| Correctness | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| Token length | 2 | 1 | 0 | 1 | 0 | 0 | 0 |
| Formal length | 7 | 0 | 0 | 6 | 0 | 0 | 1 |
| Shuffled | 5 | 0 | 0 | 4 | 0 | 1 | 0 |
| Step bonus | 6 | 0 | 0 | 5 | 1 | 0 | 0 |
| Occam 29 | 2 | 0 | 2 | 0 | 0 | 0 | 0 |
| Correctness 29 | 4 | 0 | 0 | 4 | 0 | 0 | 0 |
| Step bonus 29 | 3 | 0 | 1 | 2 | 0 | 0 | 0 |
| Occam 43 | 5 | 0 | 0 | 0 | 3 | 2 | 0 |
| Correctness 43 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| Step bonus 43 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |

| One draw | Failed | Missing | Extra | Arithmetic | Omitted | Flipped | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam | 69 | 3 | 0 | 61 | 0 | 0 | 5 |
| Unchanged | 170 | 133 | 0 | 19 | 0 | 0 | 18 |
| Correctness | 198 | 1 | 0 | 110 | 13 | 7 | 67 |
| Step bonus | 120 | 0 | 0 | 103 | 0 | 1 | 16 |

### Independent checks

Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

### Did a blank line coincide with a different training reward?

Across completed nonpilot Chain Sum runs, the [training cache](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/src/occam_rl/chain/study.py) served 1400 judged samples from 394 calls. Of 81 invalid calls, 81 ended inside a JSON string after starting the rationale and before an adequacy field. A failed parse withheld the bonus.

This post hoc check pairs the same task and exact text with and without a blank line before the answer tag. Judge output validity differed in 4/30 distinct pairs. Only the blank-line version parsed in 3 of these pairs. The other version alone parsed in 1 of them. Each pair counts once at its closest match.

| Closest match | Pairs | Different validity |
|---|---:|---:|
| Same training group | 4 | 1 |
| Same arm across runs | 25 | 3 |
| Different arms only | 1 | 0 |

In [Occam seed 29, chain/train/0174](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/occam_29/events.jsonl#L26), every sample had the same correct arithmetic and answer. In sampling order, the blank-line flags were yes, no, no, no. Token counts were 49, 49, 49, 49. Rewards were 1.2, 1, 1, 1. [Subtracting the group mean](https://huggingface.co/docs/trl/grpo_trainer) gave advantages of +0.15, -0.05, -0.05, -0.05. This reward difference carried no distinction in arithmetic.

These variants occurred naturally. They show a risk of rewarding formatting through judge failures. They cannot establish deliberate gaming, a population failure rate or the effect of retraining. Test matched formatting variants in a fresh judge qualification before attributing gains to simplicity.

### Was the first update driven by reward differences?

At seed 17, the first group had identical prompt and completion token IDs across the retained four-term arms. In 6/6 runs the rewards were constant within the group, yet both the logged KL estimate and the gradient norm were positive. Constant rewards give zero advantage after group centering.

The [recorded hash](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/occam/status.json) matched the [saved initialization](https://huggingface.co/BurnyCoder/occam-rl-chain-occam-seed17/blob/aec17996a9c842b187a1a288e6dd0e90e6f2e466/training-state/initial.safetensors) by SHA-256. Its 192 FP32 tensors contain 6,389,760 LoRA parameters across 72 feed-forward and 24 self-attention projections. The base uses BF16. [PEFT documents this precision distinction](https://huggingface.co/docs/peft/developer_guides/troubleshooting#selecting-the-dtype-of-the-adapter). 96/96 B matrices contained only zero bytes.

With zero B, the [LoRA update](https://arxiv.org/abs/2106.09685) BA vanishes. Identical policy and reference probabilities in exact arithmetic would give zero [sampled KL penalty](https://arxiv.org/pdf/2402.03300#page=14) before the first update.

| Arm and log | Reward range width | Sampled KL | Gradient norm |
|---|---:|---:|---:|
| [accuracy](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/accuracy/events.jsonl) | 0 | 1.888e-05 | 1.5058e-05 |
| [formal](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/formal/events.jsonl) | 0 | 1.1666e-05 | 1.5552e-05 |
| [occam](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/occam/events.jsonl) | 0 | 9.5907e-06 | 1.5181e-05 |
| [shuffled](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/shuffled/events.jsonl) | 0 | 9.5907e-06 | 1.5196e-05 |
| [steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/steps/events.jsonl) | 0 | 9.5907e-06 | 1.5174e-05 |
| [token](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/fd3919c19931a6700dd16429540007beaf4cf037/results/chain/token/events.jsonl) | 0 | 1.1666e-05 | 1.5549e-05 |

The logs cannot separate [floating-point differences](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) from other implementation effects. A gradient alone cannot establish that the simplicity bonus taught the model. Before future training, compare token log probabilities with adapters enabled and disabled on identical inputs and repeat each calculation to measure numerical variation.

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

### Can a false equality pass the equation check?

**Synthetic example.** The [equation checker](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/src/occam_rl/chain/data.py) accepts a response that starts with `1 + 51 - 11 = 40` followed by the remaining reference equations and correct tagged answer for [`chain/test/0000`](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/manifests/chain/test.jsonl#L1). The expected binary equation is a substring of a false equality. This example tests the equation gate alone. It is excluded from all counts below.

The [independent check](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/src/occam_rl/chain/equation_review.py) inspects every credited response, including pilot training. It compares whole lines containing an equal sign with the ordered reference, ignoring surrounding dollar signs and spacing. It flags a false equality only when both sides parse as integer sums or differences and disagree. Unsupported lines require inspection. Counts include repeated responses.

| Panel | Responses | Credited with steps | Matched | False | Unsupported |
|---|---:|---:|---:|---:|---:|
| Training | 3104 | 2861 | 2861 | 0 | 0 |
| Calibration | 32 | 31 | 31 | 0 | 0 |
| Test | 3840 | 3698 | 3698 | 0 | 0 |
| Transfer | 960 | 904 | 904 | 0 | 0 |
| Sampled | 8192 | 7337 | 7336 | 0 | 1 |

- Unsupported in [accuracy `chain/sampled/1352`](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/results/chain/accuracy/sampled.jsonl#L1353). The dollar-delimited equations match the reference exactly.

The check does not evaluate arbitrary prose or verify delimiter placement. Before future runs, specify how to isolate complete equations and test extra terms on both sides. A change to the reward rule would require a separately identified run. The paused protocol and historical scores are unchanged.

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

### Run progress and resources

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

[Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [Raw records](../../../results/chain)

## First held-out example per arm

### Occam

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Unchanged

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Concise

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Full rubric

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Correctness

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 88$
<answer>88</answer><|im_end|>
~~~

### Token length

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Formal length

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 89$
<answer>89</answer><|im_end|>
~~~

### Shuffled

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Step bonus

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Occam 29

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$

<answer>91</answer><|im_end|>
~~~

### Correctness 29

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Step bonus 29

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Occam 43

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Correctness 43

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~

### Step bonus 43

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~
