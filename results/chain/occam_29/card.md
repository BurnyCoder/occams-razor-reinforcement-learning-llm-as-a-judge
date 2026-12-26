---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Occam 29

Exploratory seed 29 adapter. Occam 29 completed 64 updates in 47.1 training minutes. Minimum sampled free GPU memory was 4122 MiB. 0 responses exhausted context. 8/68 judge calls were invalid, affecting 27/243 eligible candidate samples after reusing identical judgments within a question. Of 6 groups with both a success and a strict failure, 5 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 245/256 ended with the right last integer under the loose diagnostic. Eligibility for a bonus differed among correct responses in 2/64 groups. Among eligible responses, the paid scores differed in 0/64 groups. The training judge did not qualify. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Occam 29 | 244/256 | 216/256 | 8/64 | 6/64 | 2/64 | 64/64 | 192 |

## First training example

Input: 31 + 82 + 95 + 63

Reference: 271

~~~text
$31 + 82 = 113$
$113 + 95 = 208$
$208 + 63 = 271$
<answer>271</answer><|im_end|>
~~~
