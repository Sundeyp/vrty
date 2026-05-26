"""Tests for the VRTY CLI.

Covers: argument parsing, the literal / file / stdin input paths, mutual
exclusion, missing-argument errors, file-not-found errors, default and
``--pretty`` output formats, locked 9-key output shape, byte-identical
output across two CLI invocations, and the ``python -m vrty`` entry
point.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vrty import __version__
from vrty.cli import main
from vrty.explanations import DIMENSIONS


EXPECTED_KEYS = {
    "composite", "relevance", "coherence", "completeness", "conciseness",
    "explanations", "vrty_version", "idf_sha256", "weights",
}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
class TestArgumentParsing:
    def test_help_exits_zero(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "vrty" in out.lower()
        assert "--prompt" in out
        assert "--response" in out

    def test_version_flag(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert __version__ in out

    def test_missing_prompt_errors_with_code_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--response", "hello"])
        assert exc.value.code == 2

    def test_missing_response_errors_with_code_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--prompt", "hello"])
        assert exc.value.code == 2

    def test_prompt_and_prompt_file_mutually_exclusive(self, capsys, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("hi", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(["--prompt", "x", "--prompt-file", str(f),
                  "--response", "y"])
        assert exc.value.code == 2

    def test_response_and_response_file_mutually_exclusive(self, capsys, tmp_path):
        f = tmp_path / "r.txt"
        f.write_text("hi", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(["--prompt", "x",
                  "--response", "y", "--response-file", str(f)])
        assert exc.value.code == 2


# ---------------------------------------------------------------------------
# Successful runs - literal text args
# ---------------------------------------------------------------------------
class TestLiteralTextArgs:
    def test_literal_prompt_and_response(self, capsys):
        rc = main([
            "--prompt", "What is the capital of France?",
            "--response", "Paris is the capital of France.",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert set(payload.keys()) == EXPECTED_KEYS
        assert payload["vrty_version"] == __version__
        assert 0.0 <= payload["composite"] <= 1.0

    def test_default_output_is_one_line(self, capsys):
        rc = main(["--prompt", "cat", "--response", "dog"])
        assert rc == 0
        out = capsys.readouterr().out
        # Exactly one trailing newline; the JSON itself contains none.
        assert out.endswith("\n")
        assert out.count("\n") == 1
        # The JSON must parse cleanly to the locked 9-key shape; this is the
        # real "compact format" assertion. (We can't grep for ', ' or ': '
        # to verify compact separators because the explanation string values
        # legitimately contain both, e.g. "Relevance: 0.83 - response...")
        payload = json.loads(out)
        assert set(payload.keys()) == EXPECTED_KEYS

    def test_pretty_output_is_indented(self, capsys):
        rc = main(["--prompt", "cat", "--response", "dog", "--pretty"])
        assert rc == 0
        out = capsys.readouterr().out
        # Indented output spans multiple lines
        assert out.count("\n") > 5
        # And is still valid JSON parseable to the same payload
        payload = json.loads(out)
        assert set(payload.keys()) == EXPECTED_KEYS


# ---------------------------------------------------------------------------
# File-based input
# ---------------------------------------------------------------------------
class TestFileArgs:
    def test_prompt_file(self, tmp_path, capsys):
        p = tmp_path / "p.txt"
        p.write_text("the capital of France", encoding="utf-8")
        rc = main([
            "--prompt-file", str(p),
            # Response shares "capital", "of", "France" with the prompt
            "--response", "The capital of France is Paris.",
        ])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["relevance"] > 0.0

    def test_response_file(self, tmp_path, capsys):
        r = tmp_path / "r.txt"
        r.write_text("The capital of France is Paris.", encoding="utf-8")
        rc = main([
            "--prompt", "the capital of France",
            "--response-file", str(r),
        ])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["relevance"] > 0.0

    def test_both_files(self, tmp_path, capsys):
        p = tmp_path / "p.txt"
        r = tmp_path / "r.txt"
        p.write_text("hello world", encoding="utf-8")
        r.write_text("hello world", encoding="utf-8")
        rc = main(["--prompt-file", str(p), "--response-file", str(r)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["relevance"] == pytest.approx(1.0)

    def test_missing_file_returns_one(self, tmp_path, capsys):
        rc = main([
            "--prompt-file", str(tmp_path / "nope.txt"),
            "--response", "x",
        ])
        assert rc == 1
        err = capsys.readouterr().err
        assert "vrty:" in err

    def test_utf8_file_with_accented_characters(self, tmp_path, capsys):
        p = tmp_path / "p.txt"
        r = tmp_path / "r.txt"
        p.write_text("café", encoding="utf-8")
        r.write_text("cafe", encoding="utf-8")
        rc = main(["--prompt-file", str(p), "--response-file", str(r)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        # NFKD fold makes café == cafe
        assert payload["relevance"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Output shape (locked at 9 keys)
# ---------------------------------------------------------------------------
class TestOutputShape:
    def test_output_has_exactly_nine_keys(self, capsys):
        main(["--prompt", "cat", "--response", "dog"])
        payload = json.loads(capsys.readouterr().out)
        assert set(payload.keys()) == EXPECTED_KEYS
        assert len(payload) == 9

    def test_explanations_keys_match_dimensions(self, capsys):
        main(["--prompt", "cat", "--response", "dog"])
        payload = json.loads(capsys.readouterr().out)
        assert set(payload["explanations"].keys()) == set(DIMENSIONS)

    def test_weights_keys_match_dimensions(self, capsys):
        main(["--prompt", "cat", "--response", "dog"])
        payload = json.loads(capsys.readouterr().out)
        assert set(payload["weights"].keys()) == set(DIMENSIONS)


# ---------------------------------------------------------------------------
# Byte-identity of CLI output (sanity)
# ---------------------------------------------------------------------------
class TestCLIByteIdentity:
    def test_two_invocations_same_input_same_bytes(self, capsys):
        main(["--prompt", "the cat runs fast", "--response", "a dog jumps slow"])
        out_a = capsys.readouterr().out
        main(["--prompt", "the cat runs fast", "--response", "a dog jumps slow"])
        out_b = capsys.readouterr().out
        assert out_a == out_b


# ---------------------------------------------------------------------------
# End-to-end: `python -m vrty` via subprocess
# ---------------------------------------------------------------------------
class TestPythonMVrty:
    @staticmethod
    def _project_env() -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
            "PYTHONNOUSERSITE": "1",
        }

    def test_module_invocation_succeeds(self):
        r = subprocess.run(
            [sys.executable, "-m", "vrty",
             "--prompt", "cat", "--response", "dog"],
            env=self._project_env(),
            capture_output=True,
            check=True,
        )
        payload = json.loads(r.stdout)
        assert set(payload.keys()) == EXPECTED_KEYS

    def test_module_invocation_byte_identical_to_in_process(self, capsys):
        main(["--prompt", "the cat runs fast", "--response", "a dog jumps slow"])
        in_process = capsys.readouterr().out

        r = subprocess.run(
            [sys.executable, "-m", "vrty",
             "--prompt", "the cat runs fast",
             "--response", "a dog jumps slow"],
            env=self._project_env(),
            capture_output=True,
            check=True,
        )
        subprocess_out = r.stdout.decode("utf-8")
        assert in_process == subprocess_out

    def test_module_invocation_missing_required_arg_exit_2(self):
        r = subprocess.run(
            [sys.executable, "-m", "vrty", "--prompt", "x"],
            env=self._project_env(),
            capture_output=True,
        )
        assert r.returncode == 2
