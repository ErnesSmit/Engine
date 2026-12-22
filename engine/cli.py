"""Engine CLI: version, identity, and one JSON ask."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.ask import AskError, failure_document, parse_ask, run_ask
from engine.identity import print_identity
from engine.version import PRODUCT, VERSION

HELP = f"""{PRODUCT} {VERSION}

Engine is a local backend. ADAPT is the orchestrator and the front door.
A caller asks Engine with JSON. Engine sanitizes with a local Ollama model,
oversees with a second local Ollama model, finishes easy work locally, and
sends only a sanitized remainder to the API provider named in Engine config
when the ask allows that send.

Engine is not the installer for Forge, Survey, or Ship.
Engine output is unverified advice.

Commands:
  engine --version
  engine --runtime-identity
  engine ask [--file PATH]

Ask JSON fields: caller, payload, allowApi.
"""


def _read_ask(path: str | None) -> object:
    if path:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    if not text.strip():
        raise AskError("Ask JSON was empty.", "invalid_ask", 2)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AskError(f"Ask JSON was invalid: {exc}", "invalid_ask", 2) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="engine", add_help=True, description=HELP)
    parser.add_argument("--version", action="store_true", help="Print the Engine version.")
    parser.add_argument(
        "--runtime-identity",
        action="store_true",
        help="Print the machine identity document.",
    )
    sub = parser.add_subparsers(dest="command")
    ask = sub.add_parser("ask", help="Run one JSON ask.")
    ask.add_argument("--file", help="Read the ask JSON from this file. Default is stdin.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"{PRODUCT} {VERSION}")
        return 0
    if args.runtime_identity:
        print_identity()
        return 0
    if args.command == "ask":
        caller = None
        try:
            raw = _read_ask(args.file)
            if isinstance(raw, dict) and isinstance(raw.get("caller"), str):
                caller = raw.get("caller")
            ask = parse_ask(raw)
            document = run_ask(ask)
            print(json.dumps(document, indent=2, sort_keys=True))
            return 0
        except AskError as exc:
            print(json.dumps(failure_document(caller, exc), indent=2, sort_keys=True))
            return exc.status
        except OSError as exc:
            error = AskError(str(exc), "invalid_ask", 2)
            print(json.dumps(failure_document(caller, error), indent=2, sort_keys=True))
            return 2
    parser.print_help()
    return 2
