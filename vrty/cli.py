"""Command-line interface for VRTY v1.0.

A single command that scores a (prompt, response) pair and prints the locked
9-key result as JSON. Pure stdlib (argparse + json + pathlib); no third-party
CLI library, no subcommands, no output-shape changes from the library API.

Default output is one compact JSON line with ``sort_keys=True`` so the bytes
are stable enough to diff or pipe into ``jq`` or another tool. ``--pretty``
indents the JSON for human reading.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vrty import __version__, score


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vrty",
        description=(
            "VRTY v1.0 - deterministic LLM output quality scoring. "
            "Returns a 0.0-1.0 composite plus per-dimension breakdown "
            "(relevance, coherence, completeness, conciseness) for a "
            "(prompt, response) pair. No LLM call; pure deterministic math."
        ),
        epilog=(
            "Examples:\n"
            "  vrty --prompt 'What is the capital of France?' "
            "--response 'Paris is the capital of France.'\n"
            "  vrty --prompt-file p.txt --response-file r.txt --pretty\n"
            "  vrty --prompt 'hello' --response-file /dev/stdin < response.txt"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"vrty {__version__}",
    )

    prompt_group = p.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument(
        "--prompt",
        metavar="TEXT",
        help="prompt text (literal string)",
    )
    prompt_group.add_argument(
        "--prompt-file",
        metavar="PATH",
        help="read prompt text from this UTF-8 file (use /dev/stdin for stdin)",
    )

    response_group = p.add_mutually_exclusive_group(required=True)
    response_group.add_argument(
        "--response",
        metavar="TEXT",
        help="response text (literal string)",
    )
    response_group.add_argument(
        "--response-file",
        metavar="PATH",
        help="read response text from this UTF-8 file (use /dev/stdin for stdin)",
    )

    p.add_argument(
        "--pretty",
        action="store_true",
        help="indent JSON output for readability (default: one compact line)",
    )
    return p


def _read_text_arg(literal: str | None, file_path: str | None) -> str:
    """Resolve a literal-or-file pair to a single string. argparse already
    guaranteed exactly one of the two is set via the mutually-exclusive group.
    """
    if literal is not None:
        return literal
    assert file_path is not None  # argparse contract
    return Path(file_path).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns the exit code; does not call sys.exit itself.

    Exit codes:
        0 - success, score printed to stdout
        1 - I/O error (e.g., --prompt-file does not exist or is unreadable)
        2 - argparse error (e.g., missing required argument). argparse prints
            its own usage message and calls sys.exit(2) before main() returns.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        prompt = _read_text_arg(args.prompt, args.prompt_file)
        response = _read_text_arg(args.response, args.response_file)
    except OSError as e:
        print(f"vrty: {e}", file=sys.stderr)
        return 1

    result = score(prompt, response)
    payload = result.to_dict()

    if args.pretty:
        output = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False)
    else:
        output = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )

    sys.stdout.write(output)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
