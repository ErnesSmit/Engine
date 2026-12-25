"""Engine CLI: version, identity, setup, models, config, and one JSON ask."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.ask import AskError, failure_document, parse_ask, run_ask
from engine.config import ConfigError
from engine.identity import print_identity
from engine.learn import (
    LEARN_ASK_RESULT_SCHEMA,
    LEARN_RESULT_SCHEMA,
    learn_failure,
    parse_learn,
    parse_learn_ask,
    parse_notes,
    run_learn,
    run_learn_ask,
    run_notes,
)
from engine.setup import (
    PREVIEW_SCHEMA,
    WRITE_SCHEMA,
    failure_document as setup_failure,
    models_document,
    preview_document,
    status_document,
    write_document,
)
from engine.version import PRODUCT, VERSION

HELP = f"""{PRODUCT} {VERSION}

Engine is a local backend. ADAPT is the orchestrator and the front door.
A caller asks Engine with JSON. Engine sanitizes with a local Ollama model,
oversees with a second local Ollama model, finishes easy work locally, and
sends only a sanitized remainder to the API provider named in Engine config
when the ask allows that send.

Engine owns its config file. Setup reports status, lists loopback Ollama
models, previews a proposed config, and writes config after review. API keys
stay in the environment.

Engine is not the installer for Forge, Survey, or Ship.
Engine output is unverified advice.

Commands:
  engine --version
  engine --runtime-identity
  engine setup
  engine models
  engine config preview [--file PATH]
  engine config write [--file PATH]
  engine ask [--file PATH]
  engine learn [--file PATH]
  engine learn ask [--file PATH]
  engine notes [--file PATH]

Ask JSON fields: caller, payload, allowApi.
Learn JSON fields: caller, reviewed, pack, retryId. Learning stays local-only.
Notes actions: list, confirm, reject, correct, delete.
"""


def _read_text(path: str | None) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8")
    return sys.stdin.read()


def _read_json(path: str | None) -> object:
    text = _read_text(path)
    if not text.strip():
        raise ConfigError("Config JSON was empty.")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Config JSON was invalid: {exc}") from exc


def _read_ask(path: str | None) -> object:
    text = _read_text(path)
    if not text.strip():
        raise AskError("Ask JSON was empty.", "invalid_ask", 2)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AskError(f"Ask JSON was invalid: {exc}", "invalid_ask", 2) from exc


def _print(document: dict) -> None:
    print(json.dumps(document, indent=2, sort_keys=True))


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
    learn = sub.add_parser("learn", help="Learn from a reviewed evidence pack, or ask about X.")
    learn.add_argument("learn_command", nargs="?", choices=["ask"], help="Ask about X from stored notes.")
    learn.add_argument("--file", help="Read the learn JSON from this file. Default is stdin.")
    notes = sub.add_parser("notes", help="List, confirm, reject, correct, or delete cited learning notes.")
    notes.add_argument("--file", help="Read the notes JSON from this file. Default is stdin.")
    sub.add_parser("setup", help="Report whether Engine config needs setup.")
    sub.add_parser("models", help="List loopback Ollama models.")
    config = sub.add_parser("config", help="Preview or write Engine config.")
    config_sub = config.add_subparsers(dest="config_command")
    preview = config_sub.add_parser("preview", help="Preview a proposed config without writing.")
    preview.add_argument("--file", help="Read the proposed config JSON from this file. Default is stdin.")
    write = config_sub.add_parser("write", help="Write a reviewed config. Keys are refused.")
    write.add_argument("--file", help="Read the proposed config JSON from this file. Default is stdin.")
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
    if args.command == "setup":
        _print(status_document())
        return 0
    if args.command == "models":
        _print(models_document())
        return 0
    if args.command == "config":
        schema = PREVIEW_SCHEMA if args.config_command == "preview" else WRITE_SCHEMA
        if args.config_command not in {"preview", "write"}:
            parser.print_help()
            return 2
        try:
            raw = _read_json(args.file)
            document = preview_document(raw) if args.config_command == "preview" else write_document(raw)
            _print(document)
            return 0
        except ConfigError as exc:
            _print(setup_failure(schema, str(exc)))
            return 2
        except OSError as exc:
            _print(setup_failure(schema, str(exc)))
            return 2
    if args.command == "ask":
        caller = None
        try:
            raw = _read_ask(args.file)
            if isinstance(raw, dict) and isinstance(raw.get("caller"), str):
                caller = raw.get("caller")
            ask = parse_ask(raw)
            document = run_ask(ask)
            _print(document)
            return 0
        except AskError as exc:
            _print(failure_document(caller, exc))
            return exc.status
        except OSError as exc:
            error = AskError(str(exc), "invalid_ask", 2)
            _print(failure_document(caller, error))
            return 2
    if args.command == "learn":
        caller = None
        schema = LEARN_ASK_RESULT_SCHEMA if args.learn_command == "ask" else LEARN_RESULT_SCHEMA
        try:
            raw = _read_ask(args.file)
            if isinstance(raw, dict) and isinstance(raw.get("caller"), str):
                caller = raw.get("caller")
            if args.learn_command == "ask":
                document = run_learn_ask(parse_learn_ask(raw))
            else:
                document = run_learn(parse_learn(raw))
            _print(document)
            return 0
        except AskError as exc:
            _print(learn_failure(caller, exc, schema))
            return exc.status
        except OSError as exc:
            error = AskError(str(exc), "invalid_learn", 2)
            _print(learn_failure(caller, error, schema))
            return 2
    if args.command == "notes":
        caller = None
        try:
            raw = _read_ask(args.file)
            if isinstance(raw, dict) and isinstance(raw.get("caller"), str):
                caller = raw.get("caller")
            document = run_notes(parse_notes(raw))
            _print(document)
            return 0
        except AskError as exc:
            _print(learn_failure(caller, exc, "engine.notes.result.v1"))
            return exc.status
        except OSError as exc:
            error = AskError(str(exc), "invalid_learn", 2)
            _print(learn_failure(caller, error, "engine.notes.result.v1"))
            return 2
    parser.print_help()
    return 2
