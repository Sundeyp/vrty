"""Tests for the frozen IDF data loader and integrity check."""

from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from vrty.data_loader import (
    IDF_DATA_RESOURCE,
    IDF_DATA_SHA256,
    VrtyDataError,
    load_idf,
)
from vrty import data_loader


def test_sha256_matches_bundled_bytes():
    """The pinned IDF_DATA_SHA256 must match the bundled file's actual digest."""
    from importlib.resources import files

    raw = files("vrty.data").joinpath(IDF_DATA_RESOURCE).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    assert actual == IDF_DATA_SHA256


def test_load_idf_returns_snapshot():
    snap = load_idf()
    assert snap.schema_version == 1
    assert snap.vrty_version == "1.0.0"
    assert snap.doc_count > 0
    assert snap.vocab_size > 0
    assert snap.idf_oov > 0.0
    assert snap.sha256 == IDF_DATA_SHA256
    assert len(snap.idf) == snap.vocab_size


def test_load_idf_is_cached():
    a = load_idf()
    b = load_idf()
    assert a is b


def test_idf_snapshot_is_immutable():
    snap = load_idf()
    # idf is a MappingProxyType; mutation raises TypeError
    with pytest.raises(TypeError):
        snap.idf["new_token"] = 1.0  # type: ignore[index]
    # stopwords is a frozenset; .add raises AttributeError
    with pytest.raises(AttributeError):
        snap.stopwords.add("new_stop")  # type: ignore[attr-defined]


def test_idf_oov_is_maximum_observed_idf():
    """idf_oov is pinned at the maximum-IDF value (df=0 case under smoothing).
    No in-corpus token should have IDF strictly greater than idf_oov."""
    snap = load_idf()
    assert max(snap.idf.values()) <= snap.idf_oov


def test_common_english_words_have_low_idf():
    """Sanity: words like 'the' and 'and' should appear in the corpus with
    very low (near 1.0) IDF — they're in every pseudo-document."""
    snap = load_idf()
    for common in ("the", "and", "of"):
        assert common in snap.idf, f"{common!r} missing from IDF"
        # log((N+1)/(N+1)) + 1 = 1.0 for words in every document
        assert snap.idf[common] < 1.5, f"{common!r} IDF = {snap.idf[common]}"


def test_integrity_check_rejects_tampered_bytes(monkeypatch, tmp_path):
    """If the file bytes don't match the pinned digest, load_idf raises."""
    # Reset the module cache so load_idf re-reads
    monkeypatch.setattr(data_loader, "_cached", None)
    # Force a digest mismatch by monkey-patching the pinned constant
    monkeypatch.setattr(data_loader, "IDF_DATA_SHA256", "0" * 64)
    with pytest.raises(VrtyDataError, match="integrity check failed"):
        load_idf()


def test_corpus_manifest_round_trips():
    """The bundled file's corpus manifest is well-formed and exposes provenance."""
    from importlib.resources import files

    raw = files("vrty.data").joinpath(IDF_DATA_RESOURCE).read_bytes()
    payload = json.loads(gzip.decompress(raw).decode("ascii"))
    manifest = payload["corpus_manifest"]
    assert len(manifest) == 10
    for entry in manifest:
        assert {"title", "author", "gutenberg_id", "raw_sha256", "pseudo_documents"} <= set(entry)
        assert len(entry["raw_sha256"]) == 64
        assert entry["pseudo_documents"] > 0
