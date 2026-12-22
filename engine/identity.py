"""Machine identity check for an installed Engine copy."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

from engine.config import default_config_path
from engine.version import PRODUCT, VERSION

IDENTITY_SCHEMA = "engine.identity.v1"


def _commit() -> str | None:
    env = os.environ.get("ENGINE_COMMIT", "").strip()
    if env:
        return env
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        head = parent / ".git" / "HEAD"
        if not head.is_file():
            continue
        text = head.read_text(encoding="utf-8").strip()
        if text.startswith("ref:"):
            ref = text.split(" ", 1)[1].strip()
            ref_path = parent / ".git" / ref
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
            packed = parent / ".git" / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.startswith("#") or " " not in line:
                        continue
                    sha, name = line.split(" ", 1)
                    if name.strip() == ref:
                        return sha.strip()
            return None
        return text
    return None


def identity_document() -> dict:
    commit = _commit()
    return {
        "schema": IDENTITY_SCHEMA,
        "tool": "engine",
        "product": PRODUCT,
        "version": VERSION,
        "commit": commit,
        "python": platform.python_version(),
        "executable": sys.executable,
        "package": str(Path(__file__).resolve().parent),
        "configPath": str(default_config_path()),
    }


def print_identity() -> None:
    print(json.dumps(identity_document(), indent=2, sort_keys=True))
