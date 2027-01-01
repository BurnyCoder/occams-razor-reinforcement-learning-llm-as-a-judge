# What the experiments tell us

The [paired counts](../reviews/2027-01-01.md) show that higher strict accuracy can coincide with more wrong submitted integers when fewer answers are missing. Check both outcomes over the same questions.

The [independent comparison](../reviews/2026-12-29-review.md#did-a-blank-line-coincide-with-a-different-training-reward) found identical calculations with different training rewards. Future experiments need paired formatting controls and explicit reporting of judge failures. [Alternative derivations](../reviews/2026-12-29-review.md#post-hoc-check-of-equivalent-arithmetic) also explain part of the observed gap against correctness-only training.

The [original pilot](../experiment-occam-seed17-pilot.md) never reached a verified answer. The [arithmetic study](chain/learnings.md) obtained different rewards within a question and changed the adapter weights. It also changed the task, prompts and thinking mode together. It cannot tell us why the original pilot failed.

The [paired comparisons](chain/experiment.md) separate correct answers from compliance with the requested equations. The [trace review](../reviews/2026-12-26-chain-results.md) shows arithmetic errors, missing tags and a valid alternative derivation. Read them alongside the [judging and scoring limitations](../reviews/2026-12-26-chain-signal.md) and [run progress](../progress.md#generated-results).
