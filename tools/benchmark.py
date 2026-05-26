#!/usr/bin/env python3
"""Latency benchmark: VRTY vs ROUGE on the same machine and same inputs.

Generates synthetic (prompt, response) pairs of varying lengths (50-2000
response tokens, drawn from the bundled IDF vocabulary so the test mirrors
realistic content). Times each scoring path and reports p50, p99, mean.

LLM-as-judge is intentionally excluded: it requires a paid API call and
introduces network variance that would make the comparison dishonest.
"""

from __future__ import annotations

import gzip
import json
import random
import statistics
import sys
import time
from importlib.resources import files
from pathlib import Path

import vrty


N_TRIALS = 1000
RESPONSE_TOKEN_SIZES = [50, 100, 200, 500, 1000, 2000]


def load_corpus_vocab() -> list[str]:
    """Pull the IDF vocabulary as a list so we can generate realistic text."""
    raw = files("vrty.data").joinpath("idf.json.gz").read_bytes()
    payload = json.loads(gzip.decompress(raw).decode("ascii"))
    return list(payload["idf"].keys())


def make_pairs(rng: random.Random, vocab: list[str], n: int, max_tokens: int) -> list[tuple[str, str]]:
    pairs = []
    for _ in range(n):
        prompt_len = rng.randint(5, 50)
        response_len = rng.randint(max(5, max_tokens // 2), max_tokens)
        prompt = " ".join(rng.choices(vocab, k=prompt_len)) + "?"
        response = " ".join(rng.choices(vocab, k=response_len)) + "."
        pairs.append((prompt, response))
    return pairs


def bench_vrty(pairs: list[tuple[str, str]]) -> list[float]:
    # Warm load_idf cache
    vrty.score("warm", "up")
    timings_ms = []
    for prompt, response in pairs:
        t0 = time.perf_counter_ns()
        vrty.score(prompt, response)
        t1 = time.perf_counter_ns()
        timings_ms.append((t1 - t0) / 1_000_000.0)
    return timings_ms


def bench_rouge(pairs: list[tuple[str, str]]) -> list[float]:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return []
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    timings_ms = []
    for prompt, response in pairs:
        t0 = time.perf_counter_ns()
        scorer.score(prompt, response)
        t1 = time.perf_counter_ns()
        timings_ms.append((t1 - t0) / 1_000_000.0)
    return timings_ms


def summarize(name: str, size: int, timings: list[float]) -> dict:
    if not timings:
        return {"name": name, "tokens": size, "p50_ms": None, "p99_ms": None, "mean_ms": None, "n": 0}
    timings_sorted = sorted(timings)
    return {
        "name": name,
        "tokens": size,
        "p50_ms": statistics.median(timings_sorted),
        "p99_ms": timings_sorted[int(len(timings_sorted) * 0.99)],
        "mean_ms": statistics.mean(timings_sorted),
        "n": len(timings),
    }


def main() -> None:
    rng = random.Random(42)
    vocab = load_corpus_vocab()
    print(f"vocab size: {len(vocab):,}")
    print(f"trials per response-size bucket: {N_TRIALS}")
    print()
    print(f"{'tool':<10} {'tokens':>8} {'n':>6} {'p50 ms':>10} {'p99 ms':>10} {'mean ms':>10}")
    print("-" * 60)

    for response_size in RESPONSE_TOKEN_SIZES:
        pairs = make_pairs(rng, vocab, N_TRIALS, response_size)
        for name, fn in [("vrty", bench_vrty), ("rouge", bench_rouge)]:
            timings = fn(pairs)
            s = summarize(name, response_size, timings)
            if s["n"] == 0:
                print(f"{name:<10} {response_size:>8} {'(skipped: rouge-score not installed)':>40}")
            else:
                print(f"{s['name']:<10} {s['tokens']:>8} {s['n']:>6} {s['p50_ms']:>10.3f} {s['p99_ms']:>10.3f} {s['mean_ms']:>10.3f}")


if __name__ == "__main__":
    main()
