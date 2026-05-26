"""Cross-process byte-identity determinism test.

This is the strong v1.0 determinism guarantee. The test spawns three fresh
OS-level Python subprocesses with three different ``PYTHONHASHSEED`` values
(``0``, ``12345``, and ``"random"`` — the CPython default), has each one
score the same set of (prompt, response) cases, serializes each score via
``json.dumps(score.to_dict(), sort_keys=True)``, and asserts the resulting
bytes are exactly equal across all three subprocesses.

``PYTHONHASHSEED`` randomization is the main source of dict/set iteration
non-determinism in CPython; running with three different seeds proves the
sort-before-reduction strategy in ``vrty.scoring`` actually neutralizes
hash randomization at the byte level, not just at the float-closeness level.

The test asserts byte-identity, not float closeness, on the full 9-key
``to_dict()`` output.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# Cases exercise the input contract: representative high-score case, perfect
# match, disjoint content, every degenerate input, oversized, non-English,
# accented Latin, all-stopwords prompt, OOV-only response, and pure padding.
SCORE_CASES: list[tuple[str, str]] = [
    ("What is the capital of France?", "Paris is the capital of France."),
    ("the cat runs fast", "the cat runs fast"),
    ("quantum mechanics", "kitchen recipe ingredient bowl"),
    ("", ""),
    ("anything", ""),
    ("", "anything"),
    ("hello", "..."),
    ("a the and of", "the the and the"),
    ("test", " ".join(["cat"] * 5000)),
    ("hello world", "Bonjour le monde comment allez vous"),
    ("hello", "你好世界"),
    ("cafe", "café"),
    ("zorgblat plimph quux", "plimph zorgblat quux"),
]

# Inline script run inside each subprocess. Reads JSON cases from the env,
# scores each, prints one JSON-serialized score per line to stdout.
_SUBPROCESS_SCRIPT = r"""
import json, os, sys
from vrty import score
cases = json.loads(os.environ["VRTY_TEST_CASES"])
out = sys.stdout.buffer
for prompt, response in cases:
    r = score(prompt, response)
    line = json.dumps(r.to_dict(), sort_keys=True, ensure_ascii=True)
    out.write(line.encode("ascii"))
    out.write(b"\n")
"""


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _run_subprocess(hashseed: str, cases: list[tuple[str, str]]) -> list[bytes]:
    """Run vrty scoring in a fresh subprocess with the given PYTHONHASHSEED.

    Returns a list of one bytes-line per case. Uses a minimal environment so
    no inherited variable can leak nondeterminism (other than PATH, which is
    needed to find the interpreter).
    """
    import json as _json

    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(_project_root()),
        "PYTHONHASHSEED": hashseed,
        # Suppress any user-site contribution; the subprocess must import
        # vrty only from PYTHONPATH=project_root. Note: do not use the
        # ``-I`` interpreter flag — it implies ``-E`` which strips both
        # ``PYTHONPATH`` and ``PYTHONHASHSEED``, defeating the test.
        "PYTHONNOUSERSITE": "1",
        "VRTY_TEST_CASES": _json.dumps(cases),
    }
    result = subprocess.run(
        [sys.executable, "-s", "-c", _SUBPROCESS_SCRIPT],
        env=env,
        capture_output=True,
        check=True,
    )
    lines = result.stdout.split(b"\n")
    # Final element is empty (trailing newline from the writer)
    if lines and lines[-1] == b"":
        lines = lines[:-1]
    return lines


class TestCrossProcessByteIdentity:
    def test_three_subprocesses_produce_byte_identical_output(self):
        """Three fresh OS processes, three different hash seeds, byte-equal."""
        out_a = _run_subprocess("0", SCORE_CASES)
        out_b = _run_subprocess("12345", SCORE_CASES)
        out_c = _run_subprocess("random", SCORE_CASES)

        assert len(out_a) == len(SCORE_CASES), f"subprocess A returned {len(out_a)} lines, expected {len(SCORE_CASES)}"
        assert len(out_b) == len(SCORE_CASES), f"subprocess B returned {len(out_b)} lines"
        assert len(out_c) == len(SCORE_CASES), f"subprocess C returned {len(out_c)} lines"

        # Byte-for-byte equality on each case's serialized 9-key dict.
        for i, (case, a, b, c) in enumerate(zip(SCORE_CASES, out_a, out_b, out_c)):
            assert a == b, (
                f"case {i} {case!r}: subprocess A (seed=0) and B (seed=12345) differ\n"
                f"  A: {a!r}\n  B: {b!r}"
            )
            assert b == c, (
                f"case {i} {case!r}: subprocess B (seed=12345) and C (seed=random) differ\n"
                f"  B: {b!r}\n  C: {c!r}"
            )

    def test_subprocesses_are_actually_separate(self):
        """Sanity check: each subprocess gets its own PID and starts fresh."""
        script = r"""
import os, sys
sys.stdout.write(str(os.getpid()))
"""
        env = {"PATH": os.environ.get("PATH", "")}
        pids = set()
        for _ in range(3):
            r = subprocess.run(
                [sys.executable, "-I", "-c", script],
                env=env,
                capture_output=True,
                check=True,
            )
            pids.add(int(r.stdout))
        assert len(pids) == 3, f"expected 3 distinct PIDs, got {pids}"

    def test_subprocess_python_version_matches_parent(self):
        """The subprocess interpreter is the same as the parent's.

        When pytest is invoked on Python 3.11.9 via uv, ``sys.executable`` is
        the 3.11.9 interpreter, and the subprocesses will inherit that. This
        test documents the chain: parent version == subprocess version.
        """
        script = r"""
import sys
sys.stdout.write(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
"""
        env = {"PATH": os.environ.get("PATH", "")}
        r = subprocess.run(
            [sys.executable, "-I", "-c", script],
            env=env,
            capture_output=True,
            check=True,
        )
        subprocess_version = r.stdout.decode("ascii")
        parent_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        assert subprocess_version == parent_version, (
            f"subprocess interpreter {subprocess_version} != parent {parent_version}"
        )


class TestRuntimeVersion:
    """Reports the Python version the suite ran under.

    Always passes; the version it reports is what counts. For the v1.0
    determinism guarantee to be considered verified, this test must show
    Python 3.11.9 in the report.
    """

    def test_report_python_version(self, capsys):
        version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        with capsys.disabled():
            print(f"\n[vrty] determinism suite ran on Python {version}", flush=True)
