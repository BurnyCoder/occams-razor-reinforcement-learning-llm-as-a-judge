# Execution matrix · Chain Sum

[Protocol and stopping rule](amendment-005-chain-sum.md) · [Earlier experiments](experiments.md) · [Live progress](progress.md)

All rows use the same local Qwen3.5-0.8B base, explicit equations and non-thinking decoding. Only training samples stochastically. Final comparisons are greedy and paired on the same four-term and six-term panels. Planned counts below are design inputs. Measured counts, runtime and resources come from the generated study report.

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


## Generated results

<!-- CHAIN:START -->

### Chain Sum

The primary comparison with the unchanged policy is pending. The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.

No completed Chain Sum training runs yet.



[Paired comparisons](experiments/chain/experiment.md)

<!-- CHAIN:END -->
