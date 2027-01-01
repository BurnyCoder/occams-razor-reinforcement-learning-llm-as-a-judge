---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Correctness 43

Exploratory seed 43 adapter. Correctness 43 completed 64 updates in 4.9 training minutes. Minimum sampled free GPU memory was 5613 MiB. No samples were judged. Of 8 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 248/256 ended with the right last integer under the loose diagnostic. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md) · [Records for this adapter](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/main/results/chain/accuracy_43) · [Independent checks and limitations](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-evidence.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correctness 43 | 245/256 | 0/256 | 8/64 | 0/64 | 0/64 | 64/64 | 192 |

**Study-wide limitations.** Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

Four-term strict accuracy was 255/256.

## First held-out example

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~
