# VERITAS v1.0 — Scope Lock

**Locked on:** 23 May 2026
**Rule:** Nothing in this document changes until v1.0 has shipped publicly and been installed by at least one stranger. If you want to change scope, you must first ship.

---

## The one sentence

> VERITAS gives any LLM output a reproducible 0.0–1.0 quality score in milliseconds, using only deterministic math — no AI judge in the loop.

If a feature cannot be justified by that sentence, it does not go in v1.0.

---

## What ships in v1.0

A `pip install`-able Python package that scores a (prompt, response) pair.

1. **Four scoring dimensions**, each a standard, auditable formula:
   - Relevance — TF-IDF weighted cosine similarity between prompt and response. IDF comes from a small, fixed corpus bundled in the repo as a frozen data file — never computed at runtime, never user-supplied.
   - Coherence — sentence-to-sentence similarity / flow measure.
   - Completeness — coverage of prompt key terms in the response.
   - Conciseness — length-vs-information penalty for padding.
2. **One composite score** — a fixed, version-locked weighted sum of the four. The weights are constants written in the README.
3. **Per-dimension breakdown** returned with every score, alongside a `vrty_version` field so any score is traceable to the exact scoring logic that produced it.
4. **One-line human-readable explanation per dimension** (templated text, not generated prose).
5. **Determinism guarantee** — identical input always returns identical output. Version-locked.
6. **A README** that shows, in the first 10 seconds: install command, a 4-line working example, and a benchmark table vs ROUGE and LLM-as-judge (reproducibility, cost, latency).
7. **A 60-second self-host path** — one Docker command to a running local scoring CLI.
8. **A GitHub Actions snippet** so a team can drop it into CI/CD.

That is the whole product. Eight items.

---

## What is FORBIDDEN in v1.0

This list is the real product. Each line is a known temptation.

- **No φ / golden ratio / φ-harmonic anything.** Not in the math, not in variable names, not in the docs.
- **No Vedic / Sanskrit naming.** No Bindu, no Spanda, no Drishti, no Dharma, no sūtra. The public surface uses plain English engineering terms only.
- **No Seven Gates, no constitutional governance, no immutable-threshold framing** in the public product. (It may live privately in your design notes. It does not appear to the user.)
- **No fifth, sixth, or "just one more" dimension.** Four. Locked.
- **No LLM call anywhere in the scoring path.** This is the whole promise. One API call and the product is dead.
- **No configurable / user-tunable weights in v1.0.** Fixed constants only. Configurability is a v1.1 conversation, not a v1.0 one.
- **No web dashboard, no UI, no hosted SaaS tier yet.** v1.0 is a library + CLI + Docker image. Nothing to log into.
- **No "universal" anything.** Not a cognitive architecture, not a unified framework. It scores text. That's it.
- **No support for non-text modalities** (images, audio, code execution). Text in, score out.
- **No new math research.** Every formula is a textbook formula a skeptic can verify in five minutes. Novelty is the *packaging and determinism*, not the equations.
- **No mystical, spiritual, or philosophical framing in commits, README, or marketing.** A developer who sees it closes the tab.

---

## Edge cases & input contract

These are part of v1.0. They are not new features — they are the small print that makes the determinism claim *true* instead of merely stated. Handling them is what stops a Hacker News skeptic from killing the launch in one comment.

**Determinism conditions.** "Identical input → identical output" holds only for a pinned dependency set and a fixed Python version. The package pins exact dependency versions. The test suite asserts byte-identical scores across three fresh processes. State this condition openly in the README — a hedged true claim beats an absolute false one.

**Latency claim.** State it as "<100ms p99 for responses under [N] tokens on [named reference hardware]." Pick N and the reference spec before the benchmark table is filled in. A latency number without input size and hardware is unfalsifiable, and a skeptic will say so.

**Input contract — defined behavior for degenerate inputs:**
- Empty response → 0.0 on every dimension and composite.
- Empty prompt → relevance and completeness are undefined and return 0.0; document this.
- Inputs above a fixed token cap → truncated at a fixed, documented boundary before scoring (truncation is deterministic).
- Non-English text → scored as-is, no special handling, documented caveat. Quality outside English is not claimed.
- Response identical to prompt, or a single word → scored normally; no special case.

**Dimension tension.** Conciseness and completeness intentionally pull against each other. This is correct behavior, not a bug. One README sentence: read the per-dimension breakdown, not just the composite. Naming the tension out loud builds trust; hiding it erodes it.



Before you add anything, it must pass both:

1. **The stranger test** — would an AI engineer who has never met you, and shares none of your beliefs, understand and want this in under 30 seconds?
2. **The one-sentence test** — does it serve the one sentence at the top of this page? If it's "nice to have," it's a v1.1 note, not a v1.0 commit.

---

## Definition of "done" for v1.0

v1.0 is done — and only done — when **all** of these are true:

- [ ] An open-source license is chosen and committed **before** the repo goes public (MIT vs copyleft vs open-core affects any future paid tier — decide once, early).
- [ ] `pip install` works from a clean machine.
- [ ] The 4-line example in the README runs and produces a score.
- [ ] The same input produces a byte-identical score on three separate fresh processes.
- [ ] Degenerate inputs (empty, oversized, non-English) behave per the input contract.
- [ ] The benchmark table has real measured numbers, not placeholders.
- [ ] The Docker self-host command works on a clean machine.
- [ ] The repo is public on GitHub.
- [ ] At least one person who is not you has installed it and gotten a score.

When the last box is checked, v1.0 has shipped. Only then may this scope lock be reopened.

---

## The parking lot (everything good that is NOT v1.0)

Write tempting ideas here instead of building them. This list is allowed to grow freely.

- Configurable weights / domain presets
- Hosted SaaS scoring API with usage tiers
- Web dashboard for score history
- Additional dimensions (factuality, safety, tone)
- Multi-language support
- Code-output scoring mode
- Regression tracking across model versions

None of these are wrong. They are simply not v1.0. The portfolio so far shows the failure mode is not a shortage of ideas — it is letting the parking lot leak into the build. Keep the leak sealed.
