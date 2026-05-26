"""Pure deterministic scoring functions for VRTY v1.0.

Each function takes the required data (IDF table, stopwords) as arguments and
performs no I/O. There is no module-level mutable state. All set/dict iteration
is sorted before reduction so floating-point accumulation order is identical
regardless of ``PYTHONHASHSEED``.

Token cap, OOV smoothing, and the empty/degenerate behavior of every function
are fixed by the v1.0 input contract; see the README "Known properties and
limitations" section for the deliberate-choice rationales.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Final

MAX_TOKENS: Final[int] = 2048

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")
_SENT_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")


def _tokenize(text: str) -> list[str]:
    """Lowercase ASCII tokens.

    Non-ASCII input is NFKD-normalized then stripped to ASCII, so accented
    Latin characters fold to their base letters and characters outside the
    Latin script are dropped. This is documented as a v1.0 caveat: quality
    outside English is not claimed.
    """
    folded = (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    return _TOKEN_RE.findall(folded)


def _tokens_capped(text: str) -> list[str]:
    """Tokenize and truncate at the v1.0 fixed token cap."""
    toks = _tokenize(text)
    if len(toks) > MAX_TOKENS:
        toks = toks[:MAX_TOKENS]
    return toks


def _split_sentences_capped(text: str) -> list[list[str]]:
    """Split into sentences and tokenize each, accumulating until the token cap.

    A sentence that would push the running total over ``MAX_TOKENS`` is dropped
    whole rather than included partially, so sentence boundaries remain exact.
    """
    raw = _SENT_SPLIT_RE.split(text)
    out: list[list[str]] = []
    total = 0
    for sent in raw:
        if not sent.strip():
            continue
        toks = _tokenize(sent)
        if not toks:
            continue
        if total + len(toks) > MAX_TOKENS:
            break
        out.append(toks)
        total += len(toks)
    return out


def _tfidf_vector(
    tokens: Iterable[str],
    idf: Mapping[str, float],
    idf_oov: float,
) -> dict[str, float]:
    """Build a TF*IDF weighted vector as a ``{token: weight}`` dict.

    OOV tokens (not found in ``idf``) receive the ``idf_oov`` weight. The
    bundled data file pins ``idf_oov`` at the maximum IDF observed in the
    corpus — a deliberate choice that treats unseen tokens as maximally
    informative, matching standard add-one (Laplace) IDF smoothing.
    """
    tf: dict[str, int] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return {t: c * idf.get(t, idf_oov) for t, c in tf.items()}


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Cosine similarity of two non-negative weight dicts.

    Uses the zero-vector convention ``cos(0, .) := 0`` to avoid a 0/0 NaN
    when either side has no weighted tokens (Manning & Schuetze, FSNLP, 6.4).
    Keys are sorted before every reduction so the floating-point accumulation
    order is identical across processes regardless of hash randomization.
    The final value is clamped to ``[0.0, 1.0]`` to absorb the IEEE-754
    rounding artifact that lets identical vectors produce a dot-over-norm
    ratio of 1.0 + 1 ulp; this is the same clamp ``sklearn`` applies in
    ``cosine_similarity`` for the same reason.
    """
    a_keys = sorted(a)
    b_keys = sorted(b)
    norm_a_sq = sum(a[k] * a[k] for k in a_keys)
    norm_b_sq = sum(b[k] * b[k] for k in b_keys)
    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0
    norm_a = math.sqrt(norm_a_sq)
    norm_b = math.sqrt(norm_b_sq)
    if len(a_keys) <= len(b_keys):
        shared = sorted(k for k in a_keys if k in b)
    else:
        shared = sorted(k for k in b_keys if k in a)
    dot = sum(a[k] * b[k] for k in shared)
    cos = dot / (norm_a * norm_b)
    if cos > 1.0:
        return 1.0
    if cos < 0.0:
        return 0.0
    return cos


def relevance(
    prompt: str,
    response: str,
    *,
    idf: Mapping[str, float],
    idf_oov: float,
) -> float:
    """TF*IDF weighted cosine similarity between prompt and response.

    Returns 0.0 when either side has no tokens (zero-vector convention).
    Output is bounded to [0.0, 1.0] because all TF and IDF weights are
    non-negative, so the cosine reduces to Cauchy-Schwarz on the positive
    orthant.
    """
    p_toks = _tokens_capped(prompt)
    r_toks = _tokens_capped(response)
    v_p = _tfidf_vector(p_toks, idf, idf_oov)
    v_r = _tfidf_vector(r_toks, idf, idf_oov)
    return _cosine(v_p, v_r)


def coherence(
    response: str,
    *,
    idf: Mapping[str, float],
    idf_oov: float,
) -> float:
    """Mean cosine similarity of adjacent-sentence TF*IDF vectors.

    Deliberate choice (v1.0): a response with fewer than two sentences
    returns 1.0, because there is no adjacent pair that can disagree;
    penalizing short responses on coherence would double-count what
    ``completeness`` already measures via prompt-term coverage.

    Output is bounded to [0.0, 1.0] because each pairwise cosine is in
    [0, 1] and the arithmetic mean of values in [0, 1] is in [0, 1].
    """
    sents = _split_sentences_capped(response)
    n = len(sents)
    if n < 2:
        return 1.0
    vectors = [_tfidf_vector(s, idf, idf_oov) for s in sents]
    pair_sims = [_cosine(vectors[i], vectors[i + 1]) for i in range(n - 1)]
    return sum(pair_sims) / (n - 1)


def completeness(
    prompt: str,
    response: str,
    *,
    idf: Mapping[str, float],
    idf_oov: float,
    stopwords: frozenset[str],
) -> float:
    """IDF-weighted fraction of prompt content terms that appear in the response.

    Returns 0.0 when the prompt has no content terms (empty prompt or
    all-stopwords prompt) since the natural ratio is 0/0; this matches the
    input-contract requirement that an empty prompt yields 0.0.

    Output is bounded to [0.0, 1.0] because ``covered`` is a subset sum of
    the same non-negative weights that form ``total``.
    """
    p_toks = _tokens_capped(prompt)
    r_toks = _tokens_capped(response)
    key_terms = sorted({t for t in p_toks if t not in stopwords})
    if not key_terms:
        return 0.0
    weights = [idf.get(t, idf_oov) for t in key_terms]
    total = sum(weights)
    if total == 0.0:
        return 0.0
    r_set = set(r_toks)
    covered = sum(w for t, w in zip(key_terms, weights) if t in r_set)
    return covered / total


def conciseness(
    response: str,
    *,
    stopwords: frozenset[str],
) -> float:
    """Content-word type-token ratio: |unique non-stopword tokens| / |all tokens|.

    Penalizes padding (repetition and stopword-heavy filler) by lowering the
    ratio; rewards information density by raising it.

    Output is bounded to [0.0, 1.0] because the unique-content-token count
    is at most the total token count.
    """
    toks = _tokens_capped(response)
    total = len(toks)
    if total == 0:
        return 0.0
    unique_content = {t for t in toks if t not in stopwords}
    return len(unique_content) / total
