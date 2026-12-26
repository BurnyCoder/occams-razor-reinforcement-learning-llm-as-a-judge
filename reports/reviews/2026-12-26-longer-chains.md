# Review of the eight-term follow-up

The [protocol](../amendment-008-longer-chains.md) was designed after observing shorter tests. New questions mitigate direct selection on outcomes. The task family, same base weights and decision to emphasize equations were still informed by earlier results, so the new analysis remains exploratory.

The equation-only endpoint could count a trace with a contradictory final claim. The combined endpoint and strict answer column make this visible. The same checker also constrains the step bonus, so success can reflect learning a representation convention. Use paired examples, frozen parsing and a separate unjudged step control. Report generated lengths and timing because equal updates can involve different compute. The longer training comparison has one seed. The paired interval quantifies question uncertainty only.

## Implementation review before the first eight-term model

I checked [the two new manifests](../../manifests/chain/longer.json) against the original and sampling files. Independent parsing with Python's [abstract syntax tree](https://docs.python.org/3/library/ast.html) restricted to integer operands, addition and subtraction reproduced every reference answer. IDs and expressions are unique across the full set. Rebuilding the prior snapshot added labels and empty panels without changing any prior scores, examples, tested comparisons or training diagnostics.

The [regression tests](../../tests/test_chain_longer.py) distinguish a correct calculation with a wrong answer from a wrong calculation with a correct answer. Reordering two signed terms can preserve a sum while violating the prompt, as the [earlier prompt controls](2026-12-26-chain-results.md) illustrate. The endpoint measures the requested calculation sequence. It does not evaluate arbitrary prose or alternative correct derivations. The [UI test](../../tests/ui.test.cjs) deliberately makes the equation winner lose on the final answer and checks which examples are displayed.

The [collection code](../../src/occam_rl/chain/report.py) checks initialization against the earlier adapter at the same seed. It compares task order only within the new training distribution. It also recomputes identities for the selected training pool and prompt text. A separate [stream check](../../src/occam_rl/chain/evidence.py) associates each batch with only one phase of a reused policy. Testing the code and validating the data cannot establish the direction of an effect.
