"""Tests for the templated one-line per-dimension explanations.

Covers: template selection at every threshold boundary, exact template text,
two-decimal formatting, empty-response special path, immutability of the
returned mapping, and presence-in-output verification at the composite layer.
"""

from __future__ import annotations

import pytest

from vrty import score
from vrty.explanations import (
    DIMENSIONS,
    THRESHOLD_HIGH,
    THRESHOLD_LOW,
    _TEMPLATES,
    _band,
    build_explanations,
    empty_response_explanations,
)


# ---------------------------------------------------------------------------
# Threshold constants
# ---------------------------------------------------------------------------
class TestThresholds:
    def test_threshold_values_pinned(self):
        # Locked v1.0 cutoffs. Changing either is a public API change.
        assert THRESHOLD_LOW == 0.40
        assert THRESHOLD_HIGH == 0.70

    def test_thresholds_strictly_ordered(self):
        assert 0.0 < THRESHOLD_LOW < THRESHOLD_HIGH < 1.0


# ---------------------------------------------------------------------------
# Band selection at every boundary
# ---------------------------------------------------------------------------
class TestBandSelection:
    def test_zero_is_low(self):
        assert _band(0.0) == "low"

    def test_just_below_low_threshold_is_low(self):
        assert _band(0.3999) == "low"

    def test_low_threshold_boundary_is_medium(self):
        # 0.40 falls into medium (inclusive on the low end of each higher band)
        assert _band(0.40) == "medium"

    def test_just_below_high_threshold_is_medium(self):
        assert _band(0.6999) == "medium"

    def test_high_threshold_boundary_is_high(self):
        # 0.70 falls into high
        assert _band(0.70) == "high"

    def test_one_is_high(self):
        assert _band(1.0) == "high"


# ---------------------------------------------------------------------------
# Template inventory
# ---------------------------------------------------------------------------
class TestTemplateInventory:
    def test_exactly_four_dimensions(self):
        assert set(_TEMPLATES.keys()) == {"relevance", "coherence", "completeness", "conciseness"}
        assert DIMENSIONS == ("relevance", "coherence", "completeness", "conciseness")

    def test_each_dimension_has_four_bands(self):
        for dim, bands in _TEMPLATES.items():
            assert set(bands.keys()) == {"low", "medium", "high", "empty"}, (
                f"dimension {dim!r} missing bands"
            )

    def test_sixteen_total_templates(self):
        total = sum(len(bands) for bands in _TEMPLATES.values())
        assert total == 16

    def test_every_template_is_single_line(self):
        for dim, bands in _TEMPLATES.items():
            for band, text in bands.items():
                assert "\n" not in text, f"{dim}/{band} contains a newline"
                assert "\r" not in text, f"{dim}/{band} contains a CR"

    def test_every_scored_template_interpolates_value(self):
        for dim, bands in _TEMPLATES.items():
            for band in ("low", "medium", "high"):
                assert "{value:.2f}" in bands[band], (
                    f"{dim}/{band} must interpolate {{value:.2f}}"
                )

    def test_empty_templates_have_no_format_specifiers(self):
        # Empty-band templates are pre-rendered "0.00" strings; no interpolation
        for dim, bands in _TEMPLATES.items():
            assert "{" not in bands["empty"]
            assert "0.00" in bands["empty"]

    def test_template_text_starts_with_capitalized_dimension(self):
        for dim, bands in _TEMPLATES.items():
            for band, text in bands.items():
                assert text.startswith(dim.capitalize() + ":"), (
                    f"{dim}/{band} should start with {dim.capitalize()!r}: got {text!r}"
                )


# ---------------------------------------------------------------------------
# build_explanations behavior
# ---------------------------------------------------------------------------
class TestBuildExplanations:
    def test_returns_all_four_dimensions(self):
        e = build_explanations(relevance=0.5, coherence=0.5, completeness=0.5, conciseness=0.5)
        assert set(e.keys()) == {"relevance", "coherence", "completeness", "conciseness"}

    def test_iteration_order_is_canonical(self):
        e = build_explanations(relevance=0.5, coherence=0.5, completeness=0.5, conciseness=0.5)
        assert tuple(e.keys()) == DIMENSIONS

    def test_low_band_selected_for_low_score(self):
        e = build_explanations(relevance=0.1, coherence=0.5, completeness=0.5, conciseness=0.5)
        assert e["relevance"] == "Relevance: 0.10 - response shares few terms with the prompt."

    def test_medium_band_selected_for_medium_score(self):
        e = build_explanations(relevance=0.5, coherence=0.5, completeness=0.5, conciseness=0.5)
        assert e["relevance"] == "Relevance: 0.50 - response shares some terms with the prompt."

    def test_high_band_selected_for_high_score(self):
        e = build_explanations(relevance=0.9, coherence=0.5, completeness=0.5, conciseness=0.5)
        assert e["relevance"] == "Relevance: 0.90 - response strongly overlaps with the prompt's key terms."

    def test_exact_template_per_dimension_high_band(self):
        e = build_explanations(relevance=0.9, coherence=0.9, completeness=0.9, conciseness=0.9)
        assert e["relevance"] == "Relevance: 0.90 - response strongly overlaps with the prompt's key terms."
        assert e["coherence"] == "Coherence: 0.90 - adjacent sentences carry consistent topic."
        assert e["completeness"] == "Completeness: 0.90 - most of the prompt's key terms appear in the response."
        assert e["conciseness"] == "Conciseness: 0.90 - response is information-dense with little padding."

    def test_exact_template_per_dimension_low_band(self):
        e = build_explanations(relevance=0.1, coherence=0.1, completeness=0.1, conciseness=0.1)
        assert e["relevance"] == "Relevance: 0.10 - response shares few terms with the prompt."
        assert e["coherence"] == "Coherence: 0.10 - adjacent sentences share little content."
        assert e["completeness"] == "Completeness: 0.10 - few of the prompt's key terms appear in the response."
        assert e["conciseness"] == "Conciseness: 0.10 - response is padded with repetition or filler."

    def test_two_decimal_formatting(self):
        e = build_explanations(
            relevance=0.123456,
            coherence=0.987654,
            completeness=0.500000,
            conciseness=0.499999,
        )
        assert "0.12" in e["relevance"]
        assert "0.99" in e["coherence"]
        assert "0.50" in e["completeness"]
        assert "0.50" in e["conciseness"]  # rounds up from 0.499999

    def test_returned_mapping_is_immutable(self):
        e = build_explanations(relevance=0.5, coherence=0.5, completeness=0.5, conciseness=0.5)
        with pytest.raises(TypeError):
            e["relevance"] = "tampered"  # type: ignore[index]


# ---------------------------------------------------------------------------
# Empty-response special path
# ---------------------------------------------------------------------------
class TestEmptyResponseExplanations:
    def test_returns_all_four_dimensions(self):
        e = empty_response_explanations()
        assert set(e.keys()) == {"relevance", "coherence", "completeness", "conciseness"}

    def test_each_says_no_scorable_tokens(self):
        e = empty_response_explanations()
        for dim in DIMENSIONS:
            assert e[dim].endswith("response contained no scorable tokens.")
            assert "0.00" in e[dim]

    def test_returned_mapping_is_immutable(self):
        e = empty_response_explanations()
        with pytest.raises(TypeError):
            e["relevance"] = "tampered"  # type: ignore[index]


# ---------------------------------------------------------------------------
# Integration with the composite score
# ---------------------------------------------------------------------------
class TestExplanationsInScoreOutput:
    def test_score_carries_explanations_field(self):
        r = score("the cat runs fast", "the cat runs fast")
        assert hasattr(r, "explanations")
        assert set(r.explanations.keys()) == set(DIMENSIONS)

    def test_explanation_text_matches_score_band(self):
        r = score("the cat runs fast", "the cat runs fast")
        # All four scores should be high or medium for this perfect-match case
        for dim in DIMENSIONS:
            value = getattr(r, dim)
            band = _band(value)
            template = _TEMPLATES[dim][band]
            expected = template.format(value=value)
            assert r.explanations[dim] == expected

    def test_empty_response_uses_empty_template(self):
        r = score("anything", "")
        for dim in DIMENSIONS:
            assert r.explanations[dim].endswith("response contained no scorable tokens.")

    def test_to_dict_includes_explanations(self):
        r = score("cat", "dog")
        d = r.to_dict()
        assert "explanations" in d
        assert set(d["explanations"].keys()) == set(DIMENSIONS)

    def test_to_dict_now_has_nine_keys(self):
        # Locked output shape post ship-item 4
        r = score("cat", "dog")
        assert set(r.to_dict().keys()) == {
            "composite", "relevance", "coherence", "completeness", "conciseness",
            "explanations", "vrty_version", "idf_sha256", "weights",
        }

    def test_score_explanations_view_is_read_only(self):
        r = score("cat", "dog")
        with pytest.raises(TypeError):
            r.explanations["relevance"] = "tampered"  # type: ignore[index]
