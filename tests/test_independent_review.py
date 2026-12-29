"""Verify that the evidence checks catch consistent-looking but false transcripts."""

import pytest

from occam_rl.independent import check_text, paired_exact


def test_text_must_be_recoverable_from_recorded_ids():
    class Tokenizer:
        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return "".join(map(chr, ids))

    check_text(Tokenizer(), {"completion_ids": [55], "trace": "7"})
    with pytest.raises(ValueError, match="token"):
        check_text(Tokenizer(), {"completion_ids": [54], "trace": "7"})


def test_conditional_binomial_counts_both_tails_and_preserves_pairing():
    assert paired_exact([True], [True]) == (0, 0, 1)
    assert paired_exact([False]*4, [True]*4) == (0, 4, .125)
    assert paired_exact([True, False], [False, True]) == (1, 1, 1)
    with pytest.raises(ValueError):
        paired_exact([True], [])
