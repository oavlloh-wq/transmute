"""Command-line interface for transmute."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from . import __version__
from .core import ConversionError, to_anthropic, to_openai
from .selftest import run_selftest


def _load(path: str) -> Dict[str, Any]:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="transmute",
        description="Convert chat payloads between OpenAI and Anthropic formats.",
    )
    parser.add_argument("--version", action="version", version="transmute " + __version__)
    sub = parser.add_subparsers(dest="cmd")

    conv = sub.add_parser("convert", help="convert a JSON payload")
    conv.add_argument(
        "--to",
        required=True,
        choices=["anthropic", "openai"],
        help="target format",
    )
    conv.add_argument("file", nargs="?", default="-", help="input JSON file (default: stdin)")
    conv.add_argument("--indent", type=int, default=2, help="output indent (default: 2)")

    sub.add_parser("selftest", help="run the offline self-test (no key/network)")

    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        return run_selftest()

    if args.cmd == "convert":
        try:
            payload = _load(args.file)
        except (OSError, json.JSONDecodeError) as exc:
            print("error: could not read input: %s" % exc, file=sys.stderr)
            return 2
        try:
            fn = to_anthropic if args.to == "anthropic" else to_openai
            result = fn(payload)
        except ConversionError as exc:
            print("error: %s" % exc, file=sys.stderr)
            return 1
        print(json.dumps(result, indent=args.indent, ensure_ascii=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
