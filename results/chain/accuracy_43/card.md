---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags:
- reinforcement-learning
- lora
---
# Chain Sum · Correctness 43

Exploratory seed 43 adapter. Correctness 43 completed 64 updates in 4.9 training minutes. Minimum sampled free GPU memory was 5613 MiB. No samples were judged. Of 8 groups with both a success and a strict failure, 6 included a wrong tagged integer alongside a correct one. 252/256 responses had a valid submission and 248/256 ended with the right last integer under the loose diagnostic. [Protocol](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/amendment-005-chain-sum.md) · [All comparisons](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/experiments/chain/experiment.md)

| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correctness 43 | 245/256 | 0/256 | 8/64 | 0/64 | 0/64 | 64/64 | 192 |

## First training example

Input: 11 + 18 - 76 + 23

Reference: -24

~~~text
$11 + 18 = 29$
$29 - 76 = -47$
$-47 + 23 = -24$
<answer>-24</answer><|im_end|>
~~~
