---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Correctness 29

Exploratory seed 29 adapter. Correctness 29 completed 64 updates in 5.9 training minutes. Minimum sampled free GPU memory was 5730 MiB. No samples were judged. Of 7 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 255/256 responses had a valid submission and 239/256 ended with the right last integer under the loose diagnostic. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correctness 29 | 238/256 | 0/256 | 7/64 | 0/64 | 0/64 | 64/64 | 192 |

## First training example

Input: 31 + 82 + 95 + 63

Reference: 271

~~~text
$31 + 82 = 113$
$113 + 95 = 208$
$208 + 63 = 271$
<answer>271</answer><|im_end|>
~~~
