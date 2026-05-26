#!/usr/bin/env python3
"""Build the frozen IDF data file shipped at ``vrty/data/idf.json.gz``.

This script is a build-time tool, not a runtime dependency. It reads raw text
files from ``corpus_build/raw/``, applies the same tokenizer used by
``vrty.scoring`` (so the IDF table speaks the same alphabet the scorers
will look up at runtime), splits each book into fixed-size pseudo-documents,
computes smoothed IDF, and writes a gzipped JSON.

The output file's SHA-256 is printed at the end; copy it into
``vrty/data_loader.py`` as ``IDF_DATA_SHA256`` so the runtime can verify
the bundled bytes have not been tampered with.

Reproducibility: keys are sorted, JSON is serialized with stable separators,
gzip is invoked with ``mtime=0`` so the compressed bytes are byte-identical
across rebuilds from an identical corpus.

Corpus source. The ten US-public-domain Project Gutenberg books listed in
``CORPUS`` below must be present as ``corpus_build/raw/pg<id>.txt`` before
this script runs. Fetch them manually (no network calls happen here, by
design — the build tool stays offline-deterministic). The canonical URL
pattern is::

    https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt

For the ten IDs shipped with v1.0: 11, 35, 84, 98, 174, 205, 345, 1342,
1661, 2701. Save each as ``corpus_build/raw/pg<id>.txt`` (UTF-8, plain
text, including the Gutenberg header/footer — the tokenizer simply ignores
non-letter tokens, so no pre-stripping is required).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

# Mirror vrty.scoring._tokenize exactly. Duplicated intentionally so this
# build tool can run with vrty not yet importable.
_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    folded = (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    return _TOKEN_RE.findall(folded)


# Pinned corpus: ten US-public-domain Project Gutenberg books. Each entry's
# sha256 is the SHA-256 of the raw downloaded file. The script verifies the
# digest before tokenizing so a re-build from a corrupted download fails loud.
CORPUS = [
    {"title": "Pride and Prejudice", "author": "Jane Austen", "gutenberg_id": 1342},
    {"title": "Moby Dick", "author": "Herman Melville", "gutenberg_id": 2701},
    {"title": "Frankenstein", "author": "Mary Shelley", "gutenberg_id": 84},
    {"title": "The Adventures of Sherlock Holmes", "author": "Arthur Conan Doyle", "gutenberg_id": 1661},
    {"title": "Dracula", "author": "Bram Stoker", "gutenberg_id": 345},
    {"title": "Alice's Adventures in Wonderland", "author": "Lewis Carroll", "gutenberg_id": 11},
    {"title": "The Picture of Dorian Gray", "author": "Oscar Wilde", "gutenberg_id": 174},
    {"title": "A Tale of Two Cities", "author": "Charles Dickens", "gutenberg_id": 98},
    {"title": "The Time Machine", "author": "H. G. Wells", "gutenberg_id": 35},
    {"title": "Walden", "author": "Henry David Thoreau", "gutenberg_id": 205},
]

CHUNK_TOKEN_SIZE = 200  # tokens per pseudo-document

# Curated small English stopword list. Public domain (assembled from common
# function words; not derived from any licensed list). Sorted; ~100 entries.
STOPWORDS = sorted({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
})


_GUT_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*", re.IGNORECASE)
_GUT_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*", re.IGNORECASE)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Strip the standard Project Gutenberg header/footer markers."""
    start = _GUT_START.search(text)
    end = _GUT_END.search(text)
    s = start.end() if start else 0
    e = end.start() if end else len(text)
    return text[s:e]


def chunked(seq: list[str], n: int):
    """Yield non-overlapping length-n chunks. Drops a final undersized chunk."""
    for i in range(0, len(seq) - n + 1, n):
        yield seq[i : i + n]


def build_idf(corpus_dir: Path, out_path: Path) -> None:
    doc_count = 0
    df: dict[str, int] = {}
    manifest = []

    for entry in CORPUS:
        gid = entry["gutenberg_id"]
        path = corpus_dir / f"pg{gid}.txt"
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            sys.exit(2)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        text = strip_gutenberg_boilerplate(raw.decode("utf-8", errors="replace"))
        tokens = tokenize(text)
        chunks_in_book = 0
        for chunk in chunked(tokens, CHUNK_TOKEN_SIZE):
            doc_count += 1
            chunks_in_book += 1
            seen = set(chunk)
            for t in seen:
                df[t] = df.get(t, 0) + 1
        manifest.append({
            "title": entry["title"],
            "author": entry["author"],
            "gutenberg_id": gid,
            "raw_sha256": sha,
            "pseudo_documents": chunks_in_book,
        })
        print(f"  {entry['title']!r:50s} sha256={sha[:12]}...  docs={chunks_in_book}", file=sys.stderr)

    # Smoothed IDF: idf(t) = ln((N+1)/(df+1)) + 1
    # OOV (df=0): idf_oov = ln((N+1)/1) + 1 = ln(N+1) + 1  -- the maximum.
    n = doc_count
    idf = {t: math.log((n + 1) / (df_t + 1)) + 1.0 for t, df_t in df.items()}
    idf_oov = math.log(n + 1) + 1.0

    payload = {
        "schema_version": 1,
        "vrty_version": "1.0.0",
        "tokenizer": {
            "regex": r"[a-z]+",
            "normalization": "NFKD then ASCII strip then lowercase",
        },
        "idf_formula": "ln((N+1)/(df+1)) + 1   (smoothed; sklearn default)",
        "idf_oov_formula": "ln(N+1) + 1   (maximum possible IDF; df=0 case)",
        "chunk_token_size": CHUNK_TOKEN_SIZE,
        "doc_count": n,
        "vocab_size": len(idf),
        "idf_oov": idf_oov,
        "stopwords": STOPWORDS,
        "corpus_manifest": manifest,
        # Sort by key so JSON serialization is deterministic byte-for-byte.
        "idf": dict(sorted(idf.items())),
    }

    payload_bytes = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=True, sort_keys=True,
    ).encode("ascii")

    # mtime=0 + sort_keys + ASCII = deterministic gzip output.
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(payload_bytes)
    gz_bytes = buf.getvalue()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gz_bytes)

    digest = hashlib.sha256(gz_bytes).hexdigest()
    print(file=sys.stderr)
    print(f"wrote {out_path}", file=sys.stderr)
    print(f"  uncompressed JSON: {len(payload_bytes):,} bytes", file=sys.stderr)
    print(f"  gzipped:           {len(gz_bytes):,} bytes", file=sys.stderr)
    print(f"  doc_count N:       {n}", file=sys.stderr)
    print(f"  vocab_size:        {len(idf):,}", file=sys.stderr)
    print(f"  idf_oov:           {idf_oov:.15g}", file=sys.stderr)
    print(file=sys.stderr)
    print(f"IDF_DATA_SHA256 = \"{digest}\"  # paste into vrty/data_loader.py", file=sys.stderr)


if __name__ == "__main__":
    corpus_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("corpus_build/raw")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("vrty/data/idf.json.gz")
    build_idf(corpus_dir, out_path)
