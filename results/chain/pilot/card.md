---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Pilot

Exploratory seed 17 adapter. Pilot completed 8 updates in 10.6 training minutes. Minimum sampled free GPU memory was 3848 MiB. 0 responses exhausted context. 1/8 judge calls were invalid, affecting 4/28 eligible candidate samples after reusing identical judgments within a question. Of 2 groups with both a success and a strict failure, 1 included a wrong tagged integer alongside a correct one. 31/32 responses had a valid submission and 30/32 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 1/8 groups. Among eligible responses, the paid scores differed in 0/8 groups. The training judge did not qualify. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md) · [Records for this adapter](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/main/results/chain/pilot) · [Independent checks and limitations](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-evidence.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 29/32 | 24/32 | 3/8 | 3/8 | 1/8 | 8/8 | 192 |

**Study-wide limitations.** Judge output parsed for only one version in 4/30 matched pairs that differed by a blank line. The judge could therefore change training credit for identical arithmetic. On the sampled panel, accepting two additional exact ways of writing the steps narrows Occam’s lead over correctness-only training from 18.21 to 10.60 percentage points for a correct tagged answer with steps. These post hoc checks leave the registered scores unchanged. [Checks and limits](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-29-review.md) The original checker could accept part of a longer equation. The proposed whole-line rule also rejects some valid arithmetic in other formats. Keep these scores on their original rule. A revised reward needs fresh matched training after checking initial policy and reference log probabilities. Training remains paused. [Evidence and next steps](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md)

## First training example

Input: 24 + 29 - 66 + 98

Reference: 85

~~~text
$24 + 29 = 53$
$53 - 66 = -13$
$-13 + 98 = 85$
<answer>85</answer><|im_end|>
~~~
