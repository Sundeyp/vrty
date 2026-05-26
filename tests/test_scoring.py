"""Unit tests for the four pure scoring functions.

Covers: correctness on simple known cases, every input-contract edge case,
[0, 1] boundedness on a mix of inputs, and within-process determinism
(bit-identical floats from identical calls). Cross-process determinism is
asserted in ``test_determinism.py`` (ship-item 5).
"""

from __future__ import annotations

import math

import pytest

from vrty.scoring import (
    MAX_TOKENS,
    coherence,
    completeness,
    conciseness,
    relevance,
)

# Tiny fixture IDF table for unit tests. Stopword-ish words get low IDF,
# content words moderate IDF, "fish" the rarest in-corpus word.
IDF = {
    "cat": 1.0,
    "dog": 1.0,
    "fish": 2.0,
    "runs": 1.5,
    "jumps": 1.5,
    "fast": 1.2,
    "slow": 1.2,
    "swims": 1.5,
    "the": 0.05,
    "a": 0.05,
    "an": 0.05,
    "and": 0.05,
    "is": 0.05,
    "of": 0.05,
    "to": 0.05,
    "in": 0.05,
}
IDF_OOV = 3.0  # higher than every in-corpus IDF, per the maximum-IDF convention

STOPWORDS = frozenset({"the", "a", "an", "and", "is", "of", "to", "in"})


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------
class TestRelevance:
    def test_identical_strings_score_one(self):
        s = "the cat and the dog"
        assert relevance(s, s, idf=IDF, idf_oov=IDF_OOV) == pytest.approx(1.0)

    def test_empty_response_returns_zero(self):
        assert relevance("a cat", "", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_empty_prompt_returns_zero(self):
        assert relevance("", "a cat", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_both_empty_returns_zero(self):
        assert relevance("", "", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_disjoint_content_returns_zero(self):
        # "cat runs" vs "dog jumps" share no tokens at all
        assert relevance("cat runs", "dog jumps", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_partial_overlap_in_unit_interval(self):
        v = relevance(
            "the cat runs fast",
            "the cat jumps slow",
            idf=IDF,
            idf_oov=IDF_OOV,
        )
        assert 0.0 < v < 1.0

    def test_oov_tokens_still_score(self):
        # zorgblat is not in IDF; both sides get IDF_OOV, identical -> cosine 1
        assert relevance("zorgblat", "zorgblat", idf=IDF, idf_oov=IDF_OOV) == pytest.approx(1.0)

    def test_single_word_match(self):
        assert relevance("cat", "cat", idf=IDF, idf_oov=IDF_OOV) == pytest.approx(1.0)

    def test_single_word_miss(self):
        assert relevance("cat", "dog", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_oversized_input_truncated_and_stable(self):
        big = " ".join(["cat"] * (MAX_TOKENS * 4))
        # Both sides truncate to the same MAX_TOKENS "cat" tokens -> identical vectors
        assert relevance(big, big, idf=IDF, idf_oov=IDF_OOV) == pytest.approx(1.0)

    def test_non_english_dropped_to_empty(self):
        # Pure CJK input has no ASCII letters after NFKD strip -> empty -> 0
        assert relevance("the cat", "你好世界", idf=IDF, idf_oov=IDF_OOV) == 0.0

    def test_accented_latin_folds_to_ascii(self):
        # "café" folds to "cafe", which is OOV (same idf_oov on both sides)
        v = relevance("café", "cafe", idf=IDF, idf_oov=IDF_OOV)
        assert v == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "p,r",
        [
            ("cat", "cat dog"),
            ("the the the", "a a a"),
            ("cat dog fish", "fish"),
            ("xyz abc", "cat dog"),
            ("Cat. Dog. Fish.", "fish dog cat"),
            ("", ""),
            ("a", "b"),
        ],
    )
    def test_output_bounded_to_unit_interval(self, p, r):
        v = relevance(p, r, idf=IDF, idf_oov=IDF_OOV)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Coherence
# ---------------------------------------------------------------------------
class TestCoherence:
    def test_empty_response_returns_one_at_function_level(self):
        # Function-level: zero sentences falls through n<2 -> 1.0.
        # The composite wrapper (ship-item 3) enforces the input-contract 0.0
        # for an empty response across all dimensions.
        assert coherence("", idf=IDF, idf_oov=IDF_OOV) == 1.0

    def test_single_sentence_returns_one(self):
        assert coherence("The cat runs fast.", idf=IDF, idf_oov=IDF_OOV) == 1.0

    def test_single_word_returns_one(self):
        assert coherence("cat", idf=IDF, idf_oov=IDF_OOV) == 1.0

    def test_identical_adjacent_sentences_score_one(self):
        v = coherence("The cat runs. The cat runs.", idf=IDF, idf_oov=IDF_OOV)
        assert v == pytest.approx(1.0)

    def test_disjoint_adjacent_sentences_score_zero(self):
        v = coherence("Cat runs fast. Dog jumps slow.", idf=IDF, idf_oov=IDF_OOV)
        assert v == 0.0

    def test_mixed_adjacent_sentences_in_unit_interval(self):
        # Two pairs: (s1,s2) share "cat", (s2,s3) share nothing
        v = coherence(
            "The cat runs. The cat jumps. Dog swims fast.",
            idf=IDF,
            idf_oov=IDF_OOV,
        )
        assert 0.0 < v < 1.0

    def test_punctuation_only_sentence_treated_as_no_tokens(self):
        # "." after split-and-strip yields no tokens -> dropped from sentence list
        # so remaining text is one real sentence -> n<2 -> 1.0
        v = coherence(". The cat runs.", idf=IDF, idf_oov=IDF_OOV)
        assert v == 1.0

    def test_no_sentence_punctuation_treated_as_one_sentence(self):
        v = coherence("the cat runs fast jumps slow", idf=IDF, idf_oov=IDF_OOV)
        assert v == 1.0

    def test_oversized_input_truncated(self):
        # Many identical sentences past the cap -> coherence still 1.0 on the kept prefix
        sent = "The cat runs fast. "
        text = sent * 1000
        assert coherence(text, idf=IDF, idf_oov=IDF_OOV) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Cat.",
            "Cat. Dog.",
            "One. Two. Three.",
            "Cat runs fast. Dog jumps slow. Fish swims.",
            ".",
            "?!?",
        ],
    )
    def test_output_bounded_to_unit_interval(self, text):
        v = coherence(text, idf=IDF, idf_oov=IDF_OOV)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------
class TestCompleteness:
    def test_empty_prompt_returns_zero(self):
        assert completeness(
            "", "cat dog", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        ) == 0.0

    def test_empty_response_returns_zero(self):
        assert completeness(
            "cat dog", "", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        ) == 0.0

    def test_both_empty_returns_zero(self):
        assert completeness(
            "", "", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        ) == 0.0

    def test_all_stopwords_prompt_returns_zero(self):
        assert completeness(
            "the a and", "cat dog", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        ) == 0.0

    def test_full_coverage_scores_one(self):
        v = completeness(
            "cat dog",
            "the cat and the dog jumps",
            idf=IDF,
            idf_oov=IDF_OOV,
            stopwords=STOPWORDS,
        )
        assert v == pytest.approx(1.0)

    def test_zero_coverage_scores_zero(self):
        v = completeness(
            "cat dog", "fish runs", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert v == 0.0

    def test_partial_coverage_idf_weighted(self):
        # Key terms = {cat, dog, fish}; weights = [1.0, 1.0, 2.0]; total = 4.0
        # Response covers "cat" only -> covered = 1.0; ratio = 1/4
        v = completeness(
            "cat dog fish",
            "cat runs",
            idf=IDF,
            idf_oov=IDF_OOV,
            stopwords=STOPWORDS,
        )
        assert v == pytest.approx(1.0 / 4.0)

    def test_single_content_word_prompt_match(self):
        v = completeness(
            "cat", "cat", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert v == pytest.approx(1.0)

    def test_single_content_word_prompt_miss(self):
        v = completeness(
            "cat", "dog", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert v == 0.0

    def test_single_stopword_prompt_returns_zero(self):
        v = completeness(
            "the", "cat dog", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert v == 0.0

    def test_duplicate_prompt_terms_collapse(self):
        # "cat cat cat" should behave like "cat" — key terms are a set
        v = completeness(
            "cat cat cat", "cat", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert v == pytest.approx(1.0)

    def test_oov_prompt_terms_use_oov_idf(self):
        # Both terms OOV, equal weights, both covered -> 1.0
        v = completeness(
            "zorgblat plimph",
            "plimph zorgblat",
            idf=IDF,
            idf_oov=IDF_OOV,
            stopwords=STOPWORDS,
        )
        assert v == pytest.approx(1.0)

    def test_oversized_input_truncated(self):
        # 10000 copies of "cat" in prompt collapses to {cat}; response has "cat"
        v = completeness(
            " ".join(["cat"] * 10000),
            "cat",
            idf=IDF,
            idf_oov=IDF_OOV,
            stopwords=STOPWORDS,
        )
        assert v == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "p,r",
        [
            ("cat", "cat dog"),
            ("the the the", "a a a"),
            ("cat dog fish", "fish"),
            ("xyz abc", "cat dog"),
            ("", ""),
            ("a", "b"),
        ],
    )
    def test_output_bounded_to_unit_interval(self, p, r):
        v = completeness(p, r, idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Conciseness
# ---------------------------------------------------------------------------
class TestConciseness:
    def test_empty_response_returns_zero(self):
        assert conciseness("", stopwords=STOPWORDS) == 0.0

    def test_single_content_word_scores_one(self):
        assert conciseness("cat", stopwords=STOPWORDS) == pytest.approx(1.0)

    def test_single_stopword_scores_zero(self):
        assert conciseness("the", stopwords=STOPWORDS) == 0.0

    def test_pure_padding_scores_zero(self):
        # all-stopword text: unique content = 0
        assert conciseness("the the and the a", stopwords=STOPWORDS) == 0.0

    def test_all_unique_content_scores_one(self):
        assert conciseness("cat dog fish", stopwords=STOPWORDS) == pytest.approx(1.0)

    def test_padding_drops_score(self):
        # 3 unique content tokens (cat, dog, fish), 8 total -> 3/8
        v = conciseness("the cat and the dog and the fish", stopwords=STOPWORDS)
        assert v == pytest.approx(3.0 / 8.0)

    def test_repetition_drops_score(self):
        # 1 unique content token, 4 total -> 1/4
        v = conciseness("cat cat cat cat", stopwords=STOPWORDS)
        assert v == pytest.approx(1.0 / 4.0)

    def test_oversized_input_truncated(self):
        # 4000 copies of "cat" truncate to MAX_TOKENS copies -> 1 / MAX_TOKENS
        v = conciseness(" ".join(["cat"] * 4000), stopwords=STOPWORDS)
        assert v == pytest.approx(1.0 / MAX_TOKENS)

    def test_non_english_dropped(self):
        # All chars stripped by NFKD->ascii -> empty -> 0
        assert conciseness("你好世界", stopwords=STOPWORDS) == 0.0

    @pytest.mark.parametrize(
        "text",
        ["", "a", "cat", "the the", "cat dog fish", "the cat the cat the"],
    )
    def test_output_bounded_to_unit_interval(self, text):
        v = conciseness(text, stopwords=STOPWORDS)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Within-process determinism
# ---------------------------------------------------------------------------
class TestDeterminism:
    """Identical calls within one process must return bit-identical floats.

    Cross-process determinism (three fresh subprocesses) is asserted in
    ``test_determinism.py`` (ship-item 5).
    """

    def test_relevance_idempotent(self):
        p, r = "the cat runs fast", "a dog jumps slow"
        a = relevance(p, r, idf=IDF, idf_oov=IDF_OOV)
        b = relevance(p, r, idf=IDF, idf_oov=IDF_OOV)
        assert a == b
        assert math.frexp(a) == math.frexp(b)

    def test_coherence_idempotent(self):
        text = "Cat runs. Dog jumps. Fish swims."
        a = coherence(text, idf=IDF, idf_oov=IDF_OOV)
        b = coherence(text, idf=IDF, idf_oov=IDF_OOV)
        assert a == b
        assert math.frexp(a) == math.frexp(b)

    def test_completeness_idempotent(self):
        a = completeness(
            "cat dog fish", "the cat", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        b = completeness(
            "cat dog fish", "the cat", idf=IDF, idf_oov=IDF_OOV, stopwords=STOPWORDS
        )
        assert a == b
        assert math.frexp(a) == math.frexp(b)

    def test_conciseness_idempotent(self):
        a = conciseness("the cat and the dog", stopwords=STOPWORDS)
        b = conciseness("the cat and the dog", stopwords=STOPWORDS)
        assert a == b
        assert math.frexp(a) == math.frexp(b)
