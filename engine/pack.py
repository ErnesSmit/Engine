"""Reviewed ADAPT evidence pack. Names, citations, and short facts only."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from engine.secrets import contains_secret, find_secret_values, redact

PACK_SCHEMA = "adapt.learning.pack.v1"
MAX_PACK_CHARS = 120_000
FORBIDDEN_KEYS = {
    "body",
    "bodies",
    "source",
    "sourceBody",
    "markdown",
    "ticketText",
    "note",
    "coaching",
    "profile",
    "secret",
    "apiKey",
    "password",
}


class PackError(Exception):
    def __init__(self, message: str, code: str = "invalid_learn"):
        super().__init__(message)
        self.code = code


def _text(value: Any, limit: int = 400) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _citation(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    path = _text(raw.get("path"), 240)
    line = raw.get("line")
    if not path or not isinstance(line, int) or line < 1:
        return None
    citation = {"path": path, "line": line}
    revision = _text(raw.get("revision"), 80)
    if revision:
        citation["revision"] = revision
    symbol = _text(raw.get("symbol"), 120)
    if symbol:
        citation["symbol"] = symbol
    return citation


def _citations(raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        one = _citation(raw)
        return [one] if one else []
    found: list[dict] = []
    for item in raw:
        citation = _citation(item)
        if citation:
            found.append(citation)
    return found[:12]


def _facts(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        text = _text(raw, 240)
        return [text] if text else []
    facts: list[str] = []
    for item in raw:
        text = _text(item, 240)
        if text:
            facts.append(text)
    return facts[:8]


def _walk_forbidden(value: Any, path: str = "pack") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key)
            if lowered in FORBIDDEN_KEYS or lowered.lower() in FORBIDDEN_KEYS:
                raise PackError(f"Evidence pack must not include {path}.{key}.")
            _walk_forbidden(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value[:200]):
            _walk_forbidden(item, f"{path}[{index}]")


def parse_pack(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise PackError("Evidence pack must be a JSON object.")
    schema = raw.get("schema")
    if schema not in {None, PACK_SCHEMA}:
        raise PackError(f"Evidence pack schema must be {PACK_SCHEMA}.")
    encoded = json.dumps(raw, ensure_ascii=True)
    if len(encoded) > MAX_PACK_CHARS:
        raise PackError("Evidence pack is larger than this learn allows.")
    _walk_forbidden(raw)
    project = _text(raw.get("project"), 80) or "Local project"
    revision = _text(raw.get("revision"), 80)
    if not revision:
        raise PackError("Evidence pack needs the current scan revision.")
    project_key = _text(raw.get("projectKey"), 80)
    if not project_key:
        project_key = hashlib.sha256(f"{project}\n{revision}".encode("utf-8")).hexdigest()[:16]

    entities = []
    for item in raw.get("entities") or []:
        if not isinstance(item, dict):
            continue
        name = _text(item.get("name"), 120)
        if not name:
            continue
        entities.append(
            {
                "name": name,
                "kind": _text(item.get("kind"), 40) or "entity",
                "area": _text(item.get("area"), 80),
                "facts": _facts(item.get("facts")),
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    links = []
    for item in raw.get("links") or []:
        if not isinstance(item, dict):
            continue
        source = _text(item.get("from"), 120)
        target = _text(item.get("to"), 120)
        if not source or not target:
            continue
        links.append(
            {
                "from": source,
                "to": target,
                "kind": _text(item.get("kind"), 40) or "link",
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    features = []
    for item in raw.get("features") or []:
        if not isinstance(item, dict):
            continue
        name = _text(item.get("name"), 120)
        if not name:
            continue
        features.append(
            {
                "name": name,
                "facts": _facts(item.get("facts")),
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    docs = []
    for item in raw.get("docs") or []:
        if not isinstance(item, dict):
            continue
        heading = _text(item.get("heading") or item.get("name"), 160)
        if not heading:
            continue
        docs.append(
            {
                "heading": heading,
                "facts": _facts(item.get("facts")),
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    domain = []
    for item in raw.get("domain") or []:
        if not isinstance(item, dict):
            continue
        domain.append(
            {
                "domain": _text(item.get("domain"), 120),
                "event": _text(item.get("event"), 120),
                "after": _text(item.get("after"), 120),
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    tickets = []
    for item in raw.get("tickets") or []:
        if not isinstance(item, dict):
            continue
        ticket_id = _text(item.get("id"), 40)
        title = _text(item.get("title"), 160)
        if not ticket_id and not title:
            continue
        tickets.append(
            {
                "id": ticket_id,
                "title": title,
                "citations": _citations(item.get("citations") or item.get("citation")),
            }
        )

    unknowns = [_text(item, 200) for item in (raw.get("unknowns") or []) if _text(item, 200)]
    scan_limits = [_text(item, 200) for item in (raw.get("scanLimits") or []) if _text(item, 200)]
    pack = {
        "schema": PACK_SCHEMA,
        "project": project,
        "projectKey": project_key,
        "revision": revision,
        "partial": bool(raw.get("partial")),
        "scanLimits": scan_limits[:20],
        "unknowns": unknowns[:40],
        "entities": entities[:64],
        "links": links[:64],
        "features": features[:32],
        "docs": docs[:32],
        "domain": domain[:32],
        "tickets": tickets[:24],
        "guides": [],
    }
    return pack


def citation_index(pack: dict) -> set[tuple[str, int]]:
    found: set[tuple[str, int]] = set()

    def take(items: list) -> None:
        for item in items:
            if not isinstance(item, dict):
                continue
            for citation in item.get("citations") or []:
                if isinstance(citation, dict) and citation.get("path") and isinstance(citation.get("line"), int):
                    found.add((str(citation["path"]), int(citation["line"])))

    for key in ("entities", "links", "features", "docs", "domain", "tickets"):
        take(pack.get(key) or [])
    return found


def citations_in_pack(citations: list[dict], pack: dict) -> bool:
    if not citations:
        return False
    index = citation_index(pack)
    for citation in citations:
        if not isinstance(citation, dict):
            return False
        path = str(citation.get("path") or "")
        line = citation.get("line")
        if not path or not isinstance(line, int) or (path, line) not in index:
            return False
    return True


def names_in_pack(pack: dict) -> set[str]:
    names: set[str] = set()
    for entity in pack.get("entities") or []:
        names.add(str(entity.get("name") or ""))
    for feature in pack.get("features") or []:
        names.add(str(feature.get("name") or ""))
    for ticket in pack.get("tickets") or []:
        names.add(str(ticket.get("id") or ""))
        names.add(str(ticket.get("title") or ""))
    for item in pack.get("domain") or []:
        names.add(str(item.get("event") or ""))
        names.add(str(item.get("domain") or ""))
    return {name for name in names if name}


def redact_pack(pack: dict) -> tuple[dict, list[str]]:
    encoded = json.dumps(pack, ensure_ascii=True)
    secrets = find_secret_values(encoded)
    cleaned = json.loads(redact(encoded, secrets))
    if contains_secret(json.dumps(cleaned), secrets):
        raise PackError("Evidence pack still contained secret material after sanitizing.", "sanitize_failed")
    return cleaned, secrets


def pack_brief(pack: dict) -> str:
    return json.dumps(pack, indent=2, sort_keys=True)
