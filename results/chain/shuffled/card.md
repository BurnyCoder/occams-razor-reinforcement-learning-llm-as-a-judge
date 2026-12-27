---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Shuffled

Exploratory seed 17 adapter. Shuffled completed 64 updates in 55.1 training minutes. Minimum sampled free GPU memory was 4126 MiB. 0 responses exhausted context. 15/62 judge calls were invalid, affecting 54/229 eligible candidate samples after reusing identical judgments within a question. Of 8 groups with both a success and a strict failure, 7 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 230/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 0/64 groups. Among eligible responses, the paid scores differed in 0/64 groups. Shuffling changed 0/256 assigned scores across 0/64 groups. The training judge did not qualify. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md) · [Records for this adapter](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/tree/main/results/chain/shuffled) · [Independent checks and limitations](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2026-12-27-evidence.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shuffled | 229/256 | 175/256 | 8/64 | 6/64 | 0/64 | 64/64 | 192 |

Four-term strict accuracy was 250/256.

## First held-out example

Input: 51 - 11 + 37 + 14

Reference: 91

~~~text
$51 - 11 = 40$
$40 + 37 = 77$
$77 + 14 = 91$
<answer>91</answer><|im_end|>
~~~
