"""Explicit input-contract acceptance suite at the public ``score`` layer.

Enumerates every case from the v1.0 scope lock's "Edge cases & input contract"
section plus the additional cases the lock-in checklist requires:

    - Empty response
    - Empty prompt
    - Inputs above the fixed token cap (truncation)
    - Non-English text (NFKD-strip)
    - Accented Latin (NFKD-fold)
    - Response identical to prompt
    - Single word
    - All-stopwords prompt
    - All-stopwords response
    - OOV-only inputs
    - Pure padding response

Each test asserts: the score is bounded to ``[0, 1]`` on every dimension, the
output object carries the correct provenance fields, and the empty-response
wrapper fires exactly when the response has no scorable tokens.
"""

from __future__ import annotations

import pytest

from vrty import VrtyScore, __version__, score
from vrty.data_loader import IDF_DATA_SHA256
from vrty.explanations import DIMENSIONS
from vrty.scoring import MAX_TOKENS


def _assert_bounded(r: VrtyScore) -> None:
    assert 0.0 <= r.composite <= 1.0
    assert 0.0 <= r.relevance <= 1.0
    assert 0.0 <= r.coherence <= 1.0
    assert 0.0 <= r.completeness <= 1.0
    assert 0.0 <= r.conciseness <= 1.0


def _assert_provenance(r: VrtyScore) -> None:
    assert r.vrty_version == __version__
    assert r.idf_sha256 == IDF_DATA_SHA256
    assert set(r.explanations.keys()) == set(DIMENSIONS)


def _assert_empty_response_contract(r: VrtyScore) -> None:
    assert r.composite == 0.0
    assert r.relevance == 0.0
    assert r.coherence == 0.0
    assert r.completeness == 0.0
    assert r.conciseness == 0.0
    for dim in DIMENSIONS:
        assert r.explanations[dim].endswith("response contained no scorable tokens.")


# ---------------------------------------------------------------------------
# Empty response
# ---------------------------------------------------------------------------
class TestEmptyResponse:
    def test_literal_empty(self):
        r = score("anything", "")
        _assert_empty_response_contract(r)
        _assert_provenance(r)

    def test_whitespace_only(self):
        r = score("anything", "   \n\t\r ")
        _assert_empty_response_contract(r)

    def test_punctuation_only(self):
        r = score("anything", "?!?...,")
        _assert_empty_response_contract(r)


# ---------------------------------------------------------------------------
# Empty prompt
# ---------------------------------------------------------------------------
class TestEmptyPrompt:
    def test_empty_prompt_relevance_zero(self):
        r = score("", "the cat runs fast")
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        # Coherence and conciseness depend only on the response, not the prompt
        _assert_bounded(r)
        _assert_provenance(r)

    def test_empty_prompt_response_present_still_bounded(self):
        r = score("", "this is a real response with content")
        _assert_bounded(r)
        assert r.relevance == 0.0
        assert r.completeness == 0.0


# ---------------------------------------------------------------------------
# Oversized inputs - deterministic truncation
# ---------------------------------------------------------------------------
class TestOversizedTruncation:
    def test_oversized_prompt_handled(self):
        big_prompt = " ".join(["cat"] * (MAX_TOKENS * 4))
        r = score(big_prompt, "cat dog fish")
        _assert_bounded(r)
        _assert_provenance(r)

    def test_oversized_response_handled(self):
        big_response = " ".join(["dog"] * (MAX_TOKENS * 4))
        r = score("dog", big_response)
        _assert_bounded(r)
        _assert_provenance(r)

    def test_oversized_both_sides_handled(self):
        big_p = " ".join(["cat"] * (MAX_TOKENS * 4))
        big_r = " ".join(["cat"] * (MAX_TOKENS * 4))
        r = score(big_p, big_r)
        _assert_bounded(r)
        # Both sides truncate to the same prefix; perfect match in the bounded window
        assert r.relevance == pytest.approx(1.0)

    def test_truncation_is_deterministic(self):
        big_response = " ".join(["dog"] * (MAX_TOKENS * 10))
        r1 = score("dog", big_response)
        r2 = score("dog", big_response)
        assert r1 == r2


# ---------------------------------------------------------------------------
# Non-English text
# ---------------------------------------------------------------------------
class TestNonEnglish:
    def test_cjk_only_response_strips_to_empty(self):
        # NFKD then ASCII strip on CJK -> empty -> empty-response wrapper
        r = score("hello", "你好世界")
        _assert_empty_response_contract(r)

    def test_cjk_only_prompt_treated_as_empty_prompt(self):
        r = score("你好世界", "the cat runs")
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        _assert_bounded(r)

    def test_mixed_ascii_and_cjk_keeps_ascii_part(self):
        # ASCII characters survive; CJK is stripped
        r = score("the cat", "the cat 你好 runs fast")
        _assert_bounded(r)
        assert r.relevance > 0.0  # ASCII overlap exists

    def test_french_response_scores_as_latin_text(self):
        # Latin script with diacritics -> NFKD folds to base letters
        r = score("hello", "Bonjour le monde")
        _assert_bounded(r)


# ---------------------------------------------------------------------------
# Accented Latin - NFKD folding
# ---------------------------------------------------------------------------
class TestAccentedLatin:
    def test_cafe_with_and_without_accent_match(self):
        r = score("café", "cafe")
        assert r.relevance == pytest.approx(1.0)

    def test_resume_with_diacritics_folds(self):
        r = score("resume", "résumé")
        assert r.relevance == pytest.approx(1.0)

    def test_mixed_accents_preserve_word_overlap(self):
        r = score("naive", "naïve")
        assert r.relevance == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Response identical to prompt
# ---------------------------------------------------------------------------
class TestIdenticalResponse:
    def test_identical_one_sentence(self):
        r = score("the cat runs fast", "the cat runs fast")
        assert r.relevance == pytest.approx(1.0)
        assert r.coherence == 1.0  # single sentence -> 1.0 by deliberate choice
        assert r.completeness == pytest.approx(1.0)
        _assert_bounded(r)

    def test_identical_multi_sentence(self):
        text = "The cat runs fast. The dog barks loud."
        r = score(text, text)
        assert r.relevance == pytest.approx(1.0)
        assert r.completeness == pytest.approx(1.0)
        _assert_bounded(r)


# ---------------------------------------------------------------------------
# Single word
# ---------------------------------------------------------------------------
class TestSingleWord:
    def test_single_word_match(self):
        r = score("paris", "paris")
        assert r.relevance == pytest.approx(1.0)
        assert r.completeness == pytest.approx(1.0)
        assert r.coherence == 1.0
        assert r.conciseness == pytest.approx(1.0)

    def test_single_word_miss(self):
        r = score("paris", "london")
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        # conciseness, coherence still well-defined
        _assert_bounded(r)

    def test_single_stopword_prompt(self):
        r = score("the", "the cat runs")
        # "the" is a stopword in the bundled list; key terms empty -> completeness 0
        assert r.completeness == 0.0
        # Relevance still nonzero (both vectors have content), bounded
        _assert_bounded(r)

    def test_single_stopword_response(self):
        r = score("cat", "the")
        # Response has only a stopword: relevance 0 (no shared tokens),
        # completeness 0 (response doesn't contain "cat"), conciseness 0.
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        assert r.conciseness == 0.0
        _assert_bounded(r)


# ---------------------------------------------------------------------------
# All-stopwords inputs
# ---------------------------------------------------------------------------
class TestAllStopwords:
    def test_all_stopwords_prompt_completeness_zero(self):
        r = score("the a and of the", "the cat runs fast")
        assert r.completeness == 0.0  # no content terms in prompt
        _assert_bounded(r)

    def test_all_stopwords_response_conciseness_zero(self):
        # "the the and the a" -> 0 unique content tokens / 5 total
        r = score("cat dog", "the the and the a")
        assert r.conciseness == 0.0
        _assert_bounded(r)

    def test_both_sides_all_stopwords(self):
        r = score("the a and", "the the and")
        assert r.completeness == 0.0
        assert r.conciseness == 0.0
        _assert_bounded(r)


# ---------------------------------------------------------------------------
# OOV-only inputs (tokens not in the bundled IDF)
# ---------------------------------------------------------------------------
class TestOOVInputs:
    def test_oov_response_against_oov_prompt_matching(self):
        # Both sides use the same OOV tokens; should score perfect on relevance
        r = score("zorgblat plimph", "plimph zorgblat")
        assert r.relevance == pytest.approx(1.0)
        assert r.completeness == pytest.approx(1.0)
        _assert_bounded(r)

    def test_oov_response_against_in_corpus_prompt(self):
        # No shared tokens at all -> relevance 0
        r = score("cat dog fish", "zorgblat plimph quux")
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        _assert_bounded(r)

    def test_oov_tokens_get_max_idf_weight(self):
        # OOV tokens behave like the rarest possible in-corpus tokens.
        # A prompt of one OOV term, response containing it -> completeness 1.0
        r = score("plimph", "the plimph")
        assert r.completeness == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Pure padding
# ---------------------------------------------------------------------------
class TestPurePadding:
    def test_repeated_token_low_conciseness(self):
        r = score("cat", "cat cat cat cat cat cat cat cat cat cat")
        # 1 unique content token / 10 total = 0.1
        assert r.conciseness == pytest.approx(0.1)
        _assert_bounded(r)

    def test_stopword_padding_low_conciseness(self):
        # "cat the the the the the the the the the" = 1 unique content / 10
        r = score("cat", "cat the the the the the the the the the")
        assert r.conciseness == pytest.approx(0.1)
        _assert_bounded(r)

    def test_padded_response_still_carries_relevance_signal(self):
        # Even heavy padding doesn't zero out relevance if the content term is present
        r = score("cat", "the the the the cat the the the the")
        assert r.relevance > 0.0
        # But conciseness penalty applies
        assert r.conciseness < 0.3


# ---------------------------------------------------------------------------
# Determinism within process (cross-process determinism is in test_determinism)
# ---------------------------------------------------------------------------
class TestWithinProcessDeterminism:
    @pytest.mark.parametrize(
        "prompt,response",
        [
            ("the cat runs fast", "a dog jumps slow"),
            ("", ""),
            ("anything", ""),
            (" ".join(["cat"] * 5000), " ".join(["dog"] * 5000)),
            ("café", "cafe"),
            ("zorgblat", "zorgblat"),
        ],
    )
    def test_identical_inputs_produce_identical_score(self, prompt, response):
        a = score(prompt, response)
        b = score(prompt, response)
        assert a == b
