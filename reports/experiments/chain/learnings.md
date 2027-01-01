# What the experiment shows

On the main four-term test, the unchanged model solved every question. Occam solved 252 of 256. Improvement is unresolved at seed 17 (0 wins, 4 losses, two-sided exact McNemar p = 0.125). Correctness-only training scored 7.03 percentage points lower than Occam on those questions (Holm-adjusted p = 0.0032). Occam beat correctness-only training in 1 of 3 matched seeds on this panel. The retained Occam run passed the optimization check. Of 64 groups, the extra reward rescaled the correctness signal in 9 and distinguished correct answers in 1. Scores differed between eligible answers in 0/64 groups. In 54 groups the bonus left centered rewards unchanged. All samples received the same positive bonus in 37 groups and none received a bonus in 17. The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.

Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

[Group counts and examples](experiment.md) · [Interpretation](../../reviews/2026-12-26-chain-signal.md) · [Design and limitations](../../reviews/2026-12-26-chain-design.md)

On four terms, Occam seed 29 solved 201/256. In 55 of its 55 failures, it wrote every requested equation correctly, continued with at least one extra operation and submitted a wrong integer. This post hoc observation leaves all scores unchanged.

With one sampled response per fresh four-term question, Occam's differences in percentage points were +4.93 versus unchanged, +6.30 versus correctness only, +2.49 versus step bonus. The paired 95% batch interval against unchanged Qwen was +3.50 to +6.36 percentage points. On 129 of 162 Occam wins, the unchanged model had no valid submission. The direction reverses under the last-integer check. The final integer matched on 1980/2048 for Occam and 2001/2048 for unchanged Qwen. This loose check can pick up incidental numbers. Omitting the answer tags changes the strict score even when the arithmetic is the same.

Post hoc, accepting the exact equations followed by a separate dollar-delimited correct total also credits 109 unchanged-model responses and 0 Occam responses. The resulting gap is -0.39 percentage points. The strict result above is unchanged.

Against correctness-only training, the control submitted a wrong number in 190 of 191 Occam wins and Occam submitted a wrong number in 59 of 62 Occam losses. Against the deterministic step bonus, the control submitted a wrong number in 78 of 78 Occam wins and Occam submitted a wrong number in 24 of 27 Occam losses. The remaining disagreements involved a missing or invalid submission. These comparisons use one training seed.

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

### Pilot · training update 1

Both answers to `24 + 29 - 66 + 98` returned `85`. This is the first pair of correct responses with different rewards in the same group.

Reward 1.2 · steps verified, adequate

~~~text
$24 + 29 = 53$
$53 - 66 = -13$
$-13 + 98 = 85$
<answer>85</answer><|im_end|>
~~~

Reward 1 · step check failed

~~~text
To solve the expression $24 + 29 - 66 + 98$ from left to right:

1.  **First operation**: $24 + 29$
    $24 + 29 = 53$
    Equation: $24 + 29 = 53$

2.  **Second operation**: $53 - 66$
    $53 - 66 = -13$
    Equation: $53 - 66 = -13$

3.  **Third operation**: $-13 + 98$
    $-13 + 98 = 85$
    Equation: $-13 + 98 = 85$

The final result is 85.

<answer>85</answer><|im_end|>
~~~

### Occam · training update 41

Both answers to `79 - 99 + 49 + 64` returned `93`. This is the first pair of correct responses with different rewards in the same group.

Reward 1 · step check failed

~~~text
$79 = 79$
$79 - 99 = -20$
$-20 + 49 = 29$
$29 + 64 = 93$
<answer>93</answer><|im_end|>
~~~

Reward 1.2 · steps verified, adequate

~~~text
$79 - 99 = -20$
$-20 + 49 = 29$
$29 + 64 = 93$
<answer>93</answer><|im_end|>
~~~

### Token length · training update 4

Both answers to `31 + 82 + 95 + 63` returned `271`. This is the first pair of correct responses with different rewards in the same group.

Reward 1.096 · steps verified, adequate

~~~text
$31 + 82 = 113$
$113 + 95 = 208$
$208 + 63 = 271$
<answer>271</answer><|im_end|>
~~~

Reward 1 · step check failed

~~~text
$31 + 82 = 113$
$113 + 95 = 208$
$208 + 63 = 271$

$208 + 63 = 271$
<answer>271</answer><|im_end|>
~~~

### Formal length · training update 4

Both answers to `31 + 82 + 95 + 63` returned `271`. This is the first pair of correct responses with different rewards in the same group.

Reward 1.103 · steps verified, adequate

~~~text
$31 + 82 = 113$
$113 + 95 = 208$
$208 + 63 = 271$

<answer>271</answer><|im_end|>
~~~

Reward 1 · step check failed

~~~text
To calculate $31 + 82 + 95 + 63$ from left to right, we perform each addition step-by-step, using the result of the previous step as the input for the next.

1.  First, add 31 and 82:
    $31 + 82 = 113$
    This gives: $31 + 82 = 113$

2.  Next, add the result (113) and 95:
    $113 + 95 = 208$
    This gives: $113 + 95 = 208$

3.  Finally, add the result (208) and 63:
    $208 + 63 = 271$
    This gives: $208 + 63 = 271$

<answer>271</answer><|im_end|>
~~~

### Step bonus · training update 47

Both answers to `77 - 98 + 67 - 17` returned `29`. This is the first pair of correct responses with different rewards in the same group.

Reward 1 · step check failed

~~~text
$77 = 77$
$77 - 98 = -21$
$-21 + 67 = 46$
$46 - 17 = 29$
<answer>29</answer><|im_end|>
~~~

Reward 1.2 · steps verified

~~~text
$77 - 98 = -21$
$-21 + 67 = 46$
$46 - 17 = 29$
<answer>29</answer><|im_end|>
~~~

### Occam 29 · training update 2

Both answers to `77 - 98 + 67 - 17` returned `29`. This is the first pair of correct responses with different rewards in the same group.

Reward 1.2 · steps verified, adequate

~~~text
$77 - 98 = -21$
$-21 + 67 = 46$
$46 - 17 = 29$

<answer>29</answer><|im_end|>
~~~

Reward 1 · steps verified, invalid judgment

~~~text
$77 - 98 = -21$
$-21 + 67 = 46$
$46 - 17 = 29$
<answer>29</answer><|im_end|>
~~~

### Step bonus 29 · training update 19

Both answers to `66 + 91 - 80 + 35` returned `112`. This is the first pair of correct responses with different rewards in the same group.

Reward 1.2 · steps verified

~~~text
$66 + 91 = 157$
$157 - 80 = 77$
$77 + 35 = 112$
<answer>112</answer><|im_end|>
~~~

Reward 1 · step check failed

~~~text
$66 + 91 - 80 = 77$
$77 + 35 = 112$
<answer>112</answer><|im_end|>
~~~
