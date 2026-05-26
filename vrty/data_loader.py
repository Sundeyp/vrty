"""Load and integrity-check the bundled frozen IDF data file.

The IDF file ships at ``vrty/data/idf.json.gz``. Its SHA-256 is pinned in
``IDF_DATA_SHA256`` below. On first load, the bytes are checksummed; a
mismatch raises ``VrtyDataError``. This guarantees the runtime score
provenance: the only way to change scores is to ship a new IDF file with a
new pinned digest, which is then reflected in ``vrty_version``.

The loaded snapshot is cached in module state; subsequent calls return the
same object. The snapshot is a frozen ``dataclass`` so callers cannot
accidentally mutate the IDF dict at runtime.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType
from typing import Mapping

# SHA-256 of the gzipped bytes of ``vrty/data/idf.json.gz`` as built by
# ``tools/build_idf.py`` from the pinned corpus. Updating the corpus or the
# build script requires updating this constant in the same commit.
IDF_DATA_SHA256: str = "0e475bcaa5524d1e26cbb166bb5c138e37f87e1e47b75e6506c6460a94259fd2"

IDF_DATA_RESOURCE: str = "idf.json.gz"


class VrtyDataError(RuntimeError):
    """Raised when the bundled IDF data file fails its integrity check."""


@dataclass(frozen=True)
class IDFSnapshot:
    """Immutable view over the frozen IDF data file.

    ``idf`` is exposed as a ``MappingProxyType`` so callers cannot mutate the
    cached dict. ``stopwords`` is a ``frozenset`` for O(1) membership and
    immutability. All fields are populated from the bundled file and are
    invariant for the lifetime of the process.
    """

    schema_version: int
    vrty_version: str
    doc_count: int
    vocab_size: int
    idf_oov: float
    idf: Mapping[str, float]
    stopwords: frozenset[str]
    sha256: str

    def __post_init__(self) -> None:
        # Sanity: snapshot fields must agree with the bundle they came from.
        if len(self.idf) != self.vocab_size:
            raise VrtyDataError(
                f"vocab_size mismatch: header says {self.vocab_size}, "
                f"idf dict has {len(self.idf)}"
            )


_cached: IDFSnapshot | None = None


def load_idf() -> IDFSnapshot:
    """Return the cached frozen IDF snapshot.

    On the first call, reads the bundled gzipped JSON via
    ``importlib.resources``, verifies its SHA-256 against ``IDF_DATA_SHA256``,
    parses it, and freezes the result. On subsequent calls, returns the
    cached snapshot.

    Raises ``VrtyDataError`` if the bundled file's digest does not match.
    """
    global _cached
    if _cached is not None:
        return _cached

    resource = files("vrty.data").joinpath(IDF_DATA_RESOURCE)
    raw = resource.read_bytes()

    actual = hashlib.sha256(raw).hexdigest()
    if actual != IDF_DATA_SHA256:
        raise VrtyDataError(
            f"IDF data file integrity check failed.\n"
            f"  expected SHA-256: {IDF_DATA_SHA256}\n"
            f"  actual SHA-256:   {actual}\n"
            f"The bundled {IDF_DATA_RESOURCE} has been modified after build. "
            f"Rebuild via tools/build_idf.py and update IDF_DATA_SHA256."
        )

    payload = json.loads(gzip.decompress(raw).decode("ascii"))

    snapshot = IDFSnapshot(
        schema_version=payload["schema_version"],
        vrty_version=payload["vrty_version"],
        doc_count=payload["doc_count"],
        vocab_size=payload["vocab_size"],
        idf_oov=float(payload["idf_oov"]),
        idf=MappingProxyType(dict(payload["idf"])),
        stopwords=frozenset(payload["stopwords"]),
        sha256=actual,
    )
    _cached = snapshot
    return snapshot
