---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Occam 43

Exploratory seed 43 adapter. Occam 43 completed 64 updates in 46.2 training minutes. Minimum sampled free GPU memory was 3719 MiB. 0 responses exhausted context. 13/67 judge calls were invalid, affecting 50/240 eligible candidate samples after reusing identical judgments within a question. Of 12 groups with both a success and a strict failure, 8 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 243/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 0/64 groups. Among eligible responses, the paid scores differed in 0/64 groups. The training judge did not qualify. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam 43 | 240/256 | 190/256 | 12/64 | 10/64 | 0/64 | 64/64 | 192 |

## First training example

Input: 11 + 18 - 76 + 23

Reference: -24

~~~text
$11 + 18 = 29$
$29 - 76 = -47$
$-47 + 23 = -24$
<answer>-24</answer><|im_end|>
~~~
