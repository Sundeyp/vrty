"""Tests for the composite VRTY score and the public ``score`` entry point.

Covers weight invariants, composite formula correctness, empty-response
contract, provenance fields, output object shape and immutability, and the
pinned-IDF non-drift guarantee.
"""

from __future__ import annotations

import inspect
import json
import math

import pytest

from vrty import VrtyScore, __version__, score
from vrty.composite import (
    WEIGHT_COHERENCE,
    WEIGHT_COMPLETENESS,
    WEIGHT_CONCISENESS,
    WEIGHT_RELEVANCE,
)
from vrty.data_loader import IDF_DATA_SHA256, load_idf


# ---------------------------------------------------------------------------
# Fixed weight invariants
# ---------------------------------------------------------------------------
class TestWeights:
    def test_weights_sum_to_exactly_one(self):
        s = WEIGHT_RELEVANCE + WEIGHT_COHERENCE + WEIGHT_COMPLETENESS + WEIGHT_CONCISENESS
        assert s == 1.0  # exact equality, not approx

    def test_each_weight_in_unit_interval(self):
        for w in (WEIGHT_RELEVANCE, WEIGHT_COHERENCE, WEIGHT_COMPLETENESS, WEIGHT_CONCISENESS):
            assert 0.0 <= w <= 1.0

    def test_pinned_values(self):
        # Locked v1.0 values. Changing any of these requires a v1.x bump and
        # is a public API change.
        assert WEIGHT_RELEVANCE == 0.35
        assert WEIGHT_COHERENCE == 0.20
        assert WEIGHT_COMPLETENESS == 0.30
        assert WEIGHT_CONCISENESS == 0.15


# ---------------------------------------------------------------------------
# Empty-response contract enforcement
# ---------------------------------------------------------------------------
class TestEmptyResponseContract:
    def test_literal_empty_response_zeros_everything(self):
        r = score("what is the cat doing", "")
        assert r.composite == 0.0
        assert r.relevance == 0.0
        assert r.coherence == 0.0
        assert r.completeness == 0.0
        assert r.conciseness == 0.0

    def test_whitespace_only_response_zeros_everything(self):
        r = score("hello", "   \n\t  ")
        assert r.composite == 0.0
        assert r.relevance == 0.0
        assert r.coherence == 0.0
        assert r.completeness == 0.0
        assert r.conciseness == 0.0

    def test_punctuation_only_response_zeros_everything(self):
        r = score("hello", "...?!")
        assert r.composite == 0.0

    def test_non_ascii_only_response_zeros_everything(self):
        # NFKD then ASCII strip removes everything -> no tokens -> 0.0
        r = score("hello", "你好世界")
        assert r.composite == 0.0

    def test_empty_response_still_carries_provenance(self):
        r = score("anything", "")
        assert r.vrty_version == __version__
        assert r.idf_sha256 == IDF_DATA_SHA256


# ---------------------------------------------------------------------------
# Composite formula correctness
# ---------------------------------------------------------------------------
class TestCompositeFormula:
    def test_composite_equals_weighted_sum(self):
        r = score("the cat runs", "the dog jumps fast")
        expected = (
            WEIGHT_RELEVANCE * r.relevance
            + WEIGHT_COHERENCE * r.coherence
            + WEIGHT_COMPLETENESS * r.completeness
            + WEIGHT_CONCISENESS * r.conciseness
        )
        assert r.composite == pytest.approx(expected)

    def test_perfect_identical_response_high_composite(self):
        r = score("the cat runs fast", "the cat runs fast")
        assert r.relevance == pytest.approx(1.0)
        assert r.coherence == 1.0  # single sentence (n<2 -> 1.0)
        assert r.completeness == pytest.approx(1.0)  # all content terms covered
        # composite weighted-sums the four; relevance+coherence+completeness=85% of weight
        assert r.composite > 0.85

    def test_disjoint_response_low_composite(self):
        # Content-disjoint prompt/response: relevance and completeness near zero
        r = score("quantum physics relativity", "kitchen sink dishwasher")
        assert r.relevance == 0.0
        assert r.completeness == 0.0
        # composite reflects only conciseness + (coherence on single sentence)
        assert r.composite < 0.5

    @pytest.mark.parametrize(
        "prompt,response",
        [
            ("cat", "dog"),
            ("the the the", "a a a"),
            ("cat dog fish", "fish"),
            ("xyz abc", "cat dog"),
            ("", "cat"),
            ("cat", ""),
            ("", ""),
            ("a", "b"),
            ("a long prompt with many words", "a short response"),
            ("short", "a very long response with many many many many many many many many many tokens"),
        ],
    )
    def test_composite_bounded_to_unit_interval(self, prompt, response):
        r = score(prompt, response)
        assert 0.0 <= r.composite <= 1.0
        assert 0.0 <= r.relevance <= 1.0
        assert 0.0 <= r.coherence <= 1.0
        assert 0.0 <= r.completeness <= 1.0
        assert 0.0 <= r.conciseness <= 1.0


# ---------------------------------------------------------------------------
# Output object shape
# ---------------------------------------------------------------------------
class TestVrtyScoreObject:
    def test_object_is_frozen(self):
        from dataclasses import FrozenInstanceError

        r = score("cat", "dog")
        with pytest.raises(FrozenInstanceError):
            r.composite = 0.5  # type: ignore[misc]

    def test_provenance_fields_present_and_correct(self):
        r = score("cat", "dog")
        assert r.vrty_version == __version__ == "1.0.0"
        assert len(r.idf_sha256) == 64
        assert r.idf_sha256 == IDF_DATA_SHA256

    def test_weights_field_exposes_pinned_constants(self):
        r = score("cat", "dog")
        assert r.weights["relevance"] == WEIGHT_RELEVANCE
        assert r.weights["coherence"] == WEIGHT_COHERENCE
        assert r.weights["completeness"] == WEIGHT_COMPLETENESS
        assert r.weights["conciseness"] == WEIGHT_CONCISENESS

    def test_weights_view_is_read_only(self):
        r = score("cat", "dog")
        with pytest.raises(TypeError):
            r.weights["relevance"] = 0.99  # type: ignore[index]

    def test_to_dict_round_trips_through_json(self):
        r = score("the cat runs", "the cat runs fast")
        d = r.to_dict()
        s = json.dumps(d, sort_keys=True)
        loaded = json.loads(s)
        assert loaded["composite"] == r.composite
        assert loaded["relevance"] == r.relevance
        assert loaded["coherence"] == r.coherence
        assert loaded["completeness"] == r.completeness
        assert loaded["conciseness"] == r.conciseness
        assert loaded["vrty_version"] == r.vrty_version
        assert loaded["idf_sha256"] == r.idf_sha256
        assert loaded["weights"] == dict(r.weights)

    # Output-shape key set assertion lives in
    # tests/test_explanations.py::TestExplanationsInScoreOutput::test_to_dict_now_has_nine_keys
    # so that any future field add/remove updates the locked shape in one place.


# ---------------------------------------------------------------------------
# Determinism (within-process)
# ---------------------------------------------------------------------------
class TestDeterminism:
    def test_identical_inputs_produce_identical_scores(self):
        a = score("the cat runs fast", "a dog jumps slow")
        b = score("the cat runs fast", "a dog jumps slow")
        assert a == b
        for field in ("composite", "relevance", "coherence", "completeness", "conciseness"):
            x, y = getattr(a, field), getattr(b, field)
            assert x == y
            assert math.frexp(x) == math.frexp(y)


# ---------------------------------------------------------------------------
# idf_oov pinning - corpus rebuild cannot silently drift
# ---------------------------------------------------------------------------
class TestIDFOOVPinning:
    """The v1.0 anti-drift guarantee for idf_oov.

    idf_oov is baked into the bundled IDF JSON; the gzipped file's SHA-256
    is pinned in ``vrty.data_loader.IDF_DATA_SHA256``. A corpus rebuild
    that changes idf_oov necessarily changes the file bytes, which changes
    the SHA-256, which fails the import-time integrity check unless the
    pinned constant is updated in the same commit. This test class makes
    that chain explicit so any future PR that breaks one link fails CI.
    """

    def test_score_signature_accepts_no_idf_oov_argument(self):
        sig = inspect.signature(score)
        params = list(sig.parameters.keys())
        assert params == ["prompt", "response"], (
            f"score() must take only (prompt, response) so callers cannot "
            f"override idf_oov at runtime; got {params}"
        )

    def test_idf_oov_consumed_from_bundled_file(self):
        import gzip
        from importlib.resources import files

        snap = load_idf()
        raw = files("vrty.data").joinpath("idf.json.gz").read_bytes()
        payload = json.loads(gzip.decompress(raw).decode("ascii"))
        # The idf_oov used at scoring time is exactly the value baked into
        # the file — no override path, no environment-variable mutation.
        assert snap.idf_oov == payload["idf_oov"]

    def test_idf_sha256_in_score_matches_pinned_constant(self):
        r = score("cat", "dog")
        assert r.idf_sha256 == IDF_DATA_SHA256

    def test_corpus_rebuild_drift_fails_at_import(self):
        """A rebuilt file with different bytes fails the SHA-256 check.

        See ``test_data_loader.test_integrity_check_rejects_tampered_bytes``
        for the actual mutation test. This test documents the chain: any
        change to idf_oov requires (a) a new gzipped file, (b) a new pinned
        SHA-256, (c) a code change in the same commit.
        """
        from vrty import data_loader

        assert hasattr(data_loader, "IDF_DATA_SHA256")
        assert len(data_loader.IDF_DATA_SHA256) == 64
        # The constant is module-level, not configurable
        assert "IDF_DATA_SHA256" in dir(data_loader)
