"""Templated one-line per-dimension explanations.

Fixed string templates with one interpolated float value per template. No
prose generation, no LLM call, no branching beyond the documented threshold
bands. Each dimension has three score-band templates (low / medium / high)
plus one empty-response template selected only when the input-contract
wrapper has zeroed every dimension.

Thresholds and templates are pinned v1.0 constants. Changing the template
text or the band cutoffs is a public API change.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

# Score-band cutoffs. Deliberate v1.0 choice: below 0.40 a dimension signals
# a clear deficiency; at-or-above 0.70 it signals a clear strength; the
# middle is "partial / mixed". Boundaries are inclusive on the low end of
# each higher band: 0.40 -> medium, 0.70 -> high.
THRESHOLD_LOW: float = 0.40
THRESHOLD_HIGH: float = 0.70

# Sixteen fixed templates: 4 dimensions x (3 score bands + 1 empty-response
# band). Every template is one line, plain English, two-decimal interpolation.
_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "relevance": MappingProxyType({
        "low":    "Relevance: {value:.2f} - response shares few terms with the prompt.",
        "medium": "Relevance: {value:.2f} - response shares some terms with the prompt.",
        "high":   "Relevance: {value:.2f} - response strongly overlaps with the prompt's key terms.",
        "empty":  "Relevance: 0.00 - response contained no scorable tokens.",
    }),
    "coherence": MappingProxyType({
        "low":    "Coherence: {value:.2f} - adjacent sentences share little content.",
        "medium": "Coherence: {value:.2f} - sentence-to-sentence flow is moderate.",
        "high":   "Coherence: {value:.2f} - adjacent sentences carry consistent topic.",
        "empty":  "Coherence: 0.00 - response contained no scorable tokens.",
    }),
    "completeness": MappingProxyType({
        "low":    "Completeness: {value:.2f} - few of the prompt's key terms appear in the response.",
        "medium": "Completeness: {value:.2f} - some of the prompt's key terms are covered.",
        "high":   "Completeness: {value:.2f} - most of the prompt's key terms appear in the response.",
        "empty":  "Completeness: 0.00 - response contained no scorable tokens.",
    }),
    "conciseness": MappingProxyType({
        "low":    "Conciseness: {value:.2f} - response is padded with repetition or filler.",
        "medium": "Conciseness: {value:.2f} - response has moderate information density.",
        "high":   "Conciseness: {value:.2f} - response is information-dense with little padding.",
        "empty":  "Conciseness: 0.00 - response contained no scorable tokens.",
    }),
})

DIMENSIONS: tuple[str, ...] = ("relevance", "coherence", "completeness", "conciseness")


def _band(value: float) -> str:
    """Map a dimension score in [0, 1] to one of three score bands."""
    if value < THRESHOLD_LOW:
        return "low"
    if value < THRESHOLD_HIGH:
        return "medium"
    return "high"


def build_explanations(
    *,
    relevance: float,
    coherence: float,
    completeness: float,
    conciseness: float,
) -> Mapping[str, str]:
    """Return a frozen mapping of dimension name -> templated explanation.

    Dimensions are inserted in canonical order
    (relevance, coherence, completeness, conciseness) so iteration order is
    stable across processes (Python dict preserves insertion order).
    """
    values = {
        "relevance": relevance,
        "coherence": coherence,
        "completeness": completeness,
        "conciseness": conciseness,
    }
    out: dict[str, str] = {}
    for dim in DIMENSIONS:
        v = values[dim]
        template = _TEMPLATES[dim][_band(v)]
        out[dim] = template.format(value=v)
    return MappingProxyType(out)


def empty_response_explanations() -> Mapping[str, str]:
    """Return the fixed empty-response explanation set.

    Used by the composite layer's empty-response wrapper instead of feeding
    four zeros through the band logic — the "no scorable tokens" phrasing is
    accurate and avoids saying "adjacent sentences share little content"
    when there are no sentences at all.
    """
    return MappingProxyType({dim: _TEMPLATES[dim]["empty"] for dim in DIMENSIONS})
