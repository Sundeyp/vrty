"""Composite VRTY score: weighted sum of the four pure dimension scores.

The composite layer is the public entry point: ``score(prompt, response)``
returns a frozen ``VrtyScore`` carrying the composite, the per-dimension
breakdown, and the provenance fields (``vrty_version``, ``idf_sha256``,
``weights``) that make any score traceable to the exact scoring logic that
produced it.

Weights are fixed v1.0 constants; they are not configurable. The IDF table
and ``idf_oov`` are loaded from the bundled frozen file via
``data_loader.load_idf()`` and cannot be supplied by the caller — this is
how the v1.0 "version-locked" guarantee is enforced in code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from vrty._version import __version__
from vrty.data_loader import load_idf
from vrty.explanations import build_explanations, empty_response_explanations
from vrty.scoring import (
    _tokenize,
    coherence,
    completeness,
    conciseness,
    relevance,
)

# Fixed weights for v1.0. Pinned constants — not configurable.
# Configurability is explicitly out of scope per the v1.0 scope lock;
# revisiting requires a v1.1 conversation. Weights sum to 1.0 so the
# composite stays in [0, 1] without further normalization.
WEIGHT_RELEVANCE: float = 0.35
WEIGHT_COHERENCE: float = 0.20
WEIGHT_COMPLETENESS: float = 0.30
WEIGHT_CONCISENESS: float = 0.15

_WEIGHTS: Mapping[str, float] = MappingProxyType({
    "relevance": WEIGHT_RELEVANCE,
    "coherence": WEIGHT_COHERENCE,
    "completeness": WEIGHT_COMPLETENESS,
    "conciseness": WEIGHT_CONCISENESS,
})

# Fail-fast at import time: the v1.0 invariant is that weights sum to 1.0.
# Using exact equality is safe because the four numerators (35, 20, 30, 15)
# sum to 100 and dividing by 100 is exact in IEEE-754 binary floating point.
assert sum(_WEIGHTS.values()) == 1.0, (
    f"VRTY weights must sum to 1.0; got {sum(_WEIGHTS.values())!r}"
)


@dataclass(frozen=True)
class VrtyScore:
    """Result of scoring a (prompt, response) pair.

    All numeric fields are bounded to ``[0.0, 1.0]``. The dataclass is frozen
    so a score object cannot be mutated after creation (a downstream consumer
    cannot accidentally change a score it received).

    ``vrty_version`` records the scoring-logic version. ``idf_sha256`` is
    the SHA-256 of the bundled IDF data file used at scoring time; together
    they make any single score reproducible.
    """

    composite: float
    relevance: float
    coherence: float
    completeness: float
    conciseness: float
    explanations: Mapping[str, str]
    vrty_version: str
    idf_sha256: str
    weights: Mapping[str, float] = field(default_factory=lambda: _WEIGHTS)

    def to_dict(self) -> dict:
        """Return a plain JSON-serializable dict (stable key ordering).

        ``json.dumps(score.to_dict(), sort_keys=True)`` produces a byte-stable
        serialization suitable for caching, hashing, or diffing scores.
        """
        return {
            "composite": self.composite,
            "relevance": self.relevance,
            "coherence": self.coherence,
            "completeness": self.completeness,
            "conciseness": self.conciseness,
            "explanations": dict(self.explanations),
            "vrty_version": self.vrty_version,
            "idf_sha256": self.idf_sha256,
            "weights": dict(self.weights),
        }


def score(prompt: str, response: str) -> VrtyScore:
    """Score a (prompt, response) pair across four dimensions and a composite.

    Per the v1.0 input contract, a response with no tokens (empty string,
    whitespace only, punctuation only, or non-ASCII only after NFKD strip)
    returns 0.0 on every dimension and the composite. Other degenerate
    inputs (empty prompt, single word, oversized) are handled by the
    underlying scoring functions per their documented behavior.

    The function takes no IDF or weight arguments. The IDF table and
    ``idf_oov`` are pinned in the bundled frozen data file (integrity-checked
    by SHA-256 at load); the weights are pinned module-level constants.
    There is no API surface through which a caller can silently drift the
    score.
    """
    snap = load_idf()

    # Empty-response wrapper: enforce the input-contract 0.0 across the board
    # before any per-dimension function runs. We detect "no tokens" rather
    # than literal empty string so punctuation-only / non-ASCII-only inputs
    # are treated as empty (consistent with the tokenizer's view).
    if not _tokenize(response):
        return VrtyScore(
            composite=0.0,
            relevance=0.0,
            coherence=0.0,
            completeness=0.0,
            conciseness=0.0,
            explanations=empty_response_explanations(),
            vrty_version=__version__,
            idf_sha256=snap.sha256,
        )

    r = relevance(prompt, response, idf=snap.idf, idf_oov=snap.idf_oov)
    co = coherence(response, idf=snap.idf, idf_oov=snap.idf_oov)
    cm = completeness(
        prompt, response,
        idf=snap.idf, idf_oov=snap.idf_oov, stopwords=snap.stopwords,
    )
    cn = conciseness(response, stopwords=snap.stopwords)

    composite = (
        WEIGHT_RELEVANCE * r
        + WEIGHT_COHERENCE * co
        + WEIGHT_COMPLETENESS * cm
        + WEIGHT_CONCISENESS * cn
    )
    # Same one-ulp FP overshoot clamp as in _cosine. With non-negative
    # components in [0, 1] and weights summing to 1.0 the composite is in
    # [0, 1] mathematically; the clamp absorbs IEEE-754 rounding noise.
    if composite > 1.0:
        composite = 1.0
    elif composite < 0.0:
        composite = 0.0

    return VrtyScore(
        composite=composite,
        relevance=r,
        coherence=co,
        completeness=cm,
        conciseness=cn,
        explanations=build_explanations(
            relevance=r, coherence=co, completeness=cm, conciseness=cn,
        ),
        vrty_version=__version__,
        idf_sha256=snap.sha256,
    )
