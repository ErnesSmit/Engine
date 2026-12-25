"""Reviewed ADAPT evidence pack. Names, citations, and short facts only."""

from __future__ import annotations

import hashlib
import json
import re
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
        "surface": _surface(raw.get("surface")),
        "citedLines": _cited_lines(raw.get("citedLines")),
    }
    return pack


def _surface(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        text = _text(raw, 200)
        return [text] if text else []
    found: list[str] = []
    for item in raw:
        text = _text(item, 200)
        if text:
            found.append(text)
    return found[:12]


def _cited_lines(raw: Any) -> list[dict]:
    if not isinstance(raw, list):
        return []
    found: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        path = _text(item.get("path"), 240)
        line = item.get("line")
        text = _text(item.get("text"), 240)
        if not path or not isinstance(line, int) or line < 1 or not text:
            continue
        found.append({"path": path, "line": line, "text": text})
        if len(found) >= 200:
            break
    return found


DECLARATION_BLOCK_LINES = 16


def _citation_keys(citations: list[dict] | None) -> set[tuple[str, int]]:
    wanted: set[tuple[str, int]] = set()
    for citation in citations or []:
        if isinstance(citation, dict) and citation.get("path") and isinstance(citation.get("line"), int):
            wanted.add((str(citation["path"]), int(citation["line"])))
    return wanted


def _name_citation_keys(pack: dict, name: str) -> set[tuple[str, int]]:
    """Exact entity, feature, ticket, or link-end names only. No substring match."""
    wanted: set[tuple[str, int]] = set()
    wanted_name = (name or "").strip().lower()
    if not wanted_name:
        return wanted
    for entity in pack.get("entities") or []:
        if isinstance(entity, dict) and str(entity.get("name") or "").strip().lower() == wanted_name:
            wanted.update(_citation_keys(entity.get("citations") or []))
    for feature in pack.get("features") or []:
        if isinstance(feature, dict) and str(feature.get("name") or "").strip().lower() == wanted_name:
            wanted.update(_citation_keys(feature.get("citations") or []))
    for link in pack.get("links") or []:
        if not isinstance(link, dict):
            continue
        source = str(link.get("from") or "").strip().lower()
        target = str(link.get("to") or "").strip().lower()
        label = f"{link.get('from')} -> {link.get('to')}".strip().lower()
        if wanted_name in {source, target, label}:
            wanted.update(_citation_keys(link.get("citations") or []))
    for doc in pack.get("docs") or []:
        if isinstance(doc, dict) and str(doc.get("heading") or "").strip().lower() == wanted_name:
            wanted.update(_citation_keys(doc.get("citations") or []))
    for item in pack.get("domain") or []:
        if not isinstance(item, dict):
            continue
        labels = {
            str(item.get("domain") or "").strip().lower(),
            str(item.get("event") or "").strip().lower(),
        }
        if wanted_name in labels:
            wanted.update(_citation_keys(item.get("citations") or []))
    for ticket in pack.get("tickets") or []:
        if not isinstance(ticket, dict):
            continue
        labels = {
            str(ticket.get("id") or "").strip().lower(),
            str(ticket.get("title") or "").strip().lower(),
        }
        if wanted_name in labels:
            wanted.update(_citation_keys(ticket.get("citations") or []))
    return wanted


def _packed_lines_for_path(pack: dict, path: str) -> list[dict]:
    found: list[dict] = []
    for item in pack.get("citedLines") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("path") or "") != path:
            continue
        line = item.get("line")
        text = str(item.get("text") or "").strip()
        if isinstance(line, int) and line >= 1 and text:
            found.append({"path": path, "line": line, "text": text})
    found.sort(key=lambda item: int(item["line"]))
    return found


def _declaration_block_records(pack: dict, anchors: set[tuple[str, int]]) -> list[dict]:
    """Packed declaration lines for these citations. Empty anchors show nothing."""
    if not anchors:
        return []
    found: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for anchor_path, anchor_line in sorted(anchors):
        taken = 0
        for item in _packed_lines_for_path(pack, anchor_path):
            if int(item["line"]) < anchor_line:
                continue
            key = (item["path"], int(item["line"]))
            if key in seen:
                taken += 1
                if taken >= DECLARATION_BLOCK_LINES:
                    break
                continue
            seen.add(key)
            found.append(item)
            taken += 1
            if taken >= DECLARATION_BLOCK_LINES or len(found) >= DECLARATION_BLOCK_LINES:
                break
        if len(found) >= DECLARATION_BLOCK_LINES:
            break
    return found


def _in_declaration_block(path: str, line: int, anchors: set[tuple[str, int]]) -> bool:
    if not anchors:
        return False
    if (path, line) in anchors:
        return True
    for anchor_path, anchor_line in anchors:
        if path == anchor_path and line >= anchor_line:
            return True
    return False


def cited_line_excerpts(pack: dict, name: str = "", citations: list[dict] | None = None) -> list[str]:
    """Short redacted declaration-block excerpts already attached to the pack. Not a source body."""
    wanted = _citation_keys(citations)
    if name and not wanted:
        wanted.update(_name_citation_keys(pack, name))
    records = _declaration_block_records(pack, wanted)
    return [f"{item['path']}:{item['line']} {item['text']}" for item in records]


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
    for item in pack.get("citedLines") or []:
        if isinstance(item, dict) and item.get("path") and isinstance(item.get("line"), int):
            found.add((str(item["path"]), int(item["line"])))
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


_SUPPORT_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "as",
        "by",
        "with",
        "this",
        "that",
        "it",
        "its",
        "from",
        "into",
        "than",
        "then",
    }
)


def cited_line_records(pack: dict, citations: list[dict] | None = None) -> list[dict]:
    """Redacted declaration-block records already on the pack. Not a source body."""
    return _declaration_block_records(pack, _citation_keys(citations))


def shown_line_texts(records: list[dict] | None) -> list[str]:
    texts: list[str] = []
    for item in records or []:
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if text:
                texts.append(text)
        elif isinstance(item, str) and item.strip():
            texts.append(item.strip())
    return texts


def _support_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z0-9_]+", (text or "").lower())
        if token not in _SUPPORT_STOP
    ]


def claim_stays_inside_shown_lines(claim: str, lines: list | None) -> bool:
    """Deterministic support: the claim stays inside the shown redacted declaration block."""
    statement = (claim or "").strip()
    evidence = " ".join(shown_line_texts(lines)).strip()
    if not statement or not evidence:
        return False
    lowered = evidence.lower()
    tokens = _support_tokens(statement)
    if not tokens:
        return statement.lower() in lowered
    return all(token in lowered for token in tokens)


def citations_supported_by_shown_lines(claim: str, citations: list[dict], pack: dict) -> bool:
    """Membership is a first filter. The shown declaration block must support the claim."""
    if not citations_in_pack(citations, pack):
        return False
    records = cited_line_records(pack, citations)
    shown = {(item["path"], item["line"]) for item in records}
    for citation in citations:
        key = (str(citation.get("path") or ""), int(citation.get("line") or 0))
        if key not in shown:
            return False
    return claim_stays_inside_shown_lines(claim, shown_line_texts(records))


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


# Typical local Ollama slots are 4096 tokens. Stay well under that for one Learn request.
LEARN_CONTEXT_TOKENS = 4096
LEARN_PROMPT_TOKEN_LIMIT = 2800
LEARN_BRIEF_TOKEN_LIMIT = 1600


def estimate_tokens(text: str) -> int:
    """Conservative local token count. Engine does not bundle a tokenizer."""
    if not isinstance(text, str) or not text:
        return 0
    return max(len(text.split()), (len(text) + 2) // 3)


def clip_text(text: str, token_limit: int) -> str:
    if estimate_tokens(text) <= token_limit:
        return text
    note = "\n[brief truncated to stay inside a local context]"
    budget = max(1, token_limit - estimate_tokens(note))
    low = 0
    high = len(text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid]
        if estimate_tokens(candidate) <= budget:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best.rstrip() + note


def fit_learn_user(system: str, user: str) -> str:
    budget = LEARN_PROMPT_TOKEN_LIMIT - estimate_tokens(system)
    return clip_text(user, max(64, budget))


def learn_prompt_tokens(system: str, user: str) -> int:
    return estimate_tokens(system) + estimate_tokens(user)


def _cite_text(citations: Any) -> str:
    parts: list[str] = []
    if not isinstance(citations, list):
        return ""
    for citation in citations[:4]:
        if not isinstance(citation, dict):
            continue
        path = str(citation.get("path") or "").strip()
        line = citation.get("line")
        if path and isinstance(line, int):
            parts.append(f"{path}:{line}")
    return ", ".join(parts)


def _focus_names(focus: str | None) -> set[str]:
    if not focus:
        return set()
    names = {focus.strip()}
    if "->" in focus:
        left, right = focus.split("->", 1)
        names.add(left.strip())
        names.add(right.strip())
    return {name for name in names if name}


def _matches_focus(value: str, names: set[str]) -> bool:
    if not names:
        return False
    lowered = value.lower()
    return any(name.lower() == lowered or name.lower() in lowered for name in names)


def _header_lines(pack: dict) -> list[str]:
    lines = [
        f"Learning pack for {pack.get('project') or 'Local project'}",
        f"Key: {pack.get('projectKey') or ''}",
        f"Revision: {pack.get('revision') or ''}",
        f"Partial: {bool(pack.get('partial'))}",
        (
            "Counts: "
            f"entities {len(pack.get('entities') or [])}, "
            f"links {len(pack.get('links') or [])}, "
            f"features {len(pack.get('features') or [])}, "
            f"docs {len(pack.get('docs') or [])}, "
            f"domain {len(pack.get('domain') or [])}, "
            f"tickets {len(pack.get('tickets') or [])}"
        ),
    ]
    surface = [str(item) for item in (pack.get("surface") or []) if item][:8]
    if surface:
        lines.append("Surface:")
        lines.extend(f"- {item}" for item in surface)
    return lines


def _list_block(title: str, items: list[str], limit: int) -> list[str]:
    chosen = [item for item in items if item][:limit]
    if not chosen:
        return []
    return [title, *[f"- {item}" for item in chosen]]


def _entity_lines(entity: dict, detailed: bool) -> list[str]:
    name = str(entity.get("name") or "")
    kind = str(entity.get("kind") or "entity")
    area = str(entity.get("area") or "")
    label = f"- {name} ({kind}" + (f", {area}" if area else "") + ")"
    if not detailed:
        cites = _cite_text(entity.get("citations"))
        return [label + (f" cite {cites}" if cites else "")]
    lines = [label]
    facts = [str(item) for item in (entity.get("facts") or []) if item][:3]
    if facts:
        lines.append("  facts: " + "; ".join(facts))
    cites = _cite_text(entity.get("citations"))
    if cites:
        lines.append("  cite: " + cites)
    return lines


def _link_line(link: dict, detailed: bool) -> str:
    line = f"- {link.get('from')} -> {link.get('to')} ({link.get('kind') or 'link'})"
    if detailed:
        cites = _cite_text(link.get("citations"))
        if cites:
            line += f" cite {cites}"
    return line


def _named_item_lines(item: dict, title_key: str, detailed: bool) -> list[str]:
    title = str(item.get(title_key) or item.get("name") or item.get("id") or "")
    if not title:
        return []
    if not detailed:
        cites = _cite_text(item.get("citations"))
        return [f"- {title}" + (f" cite {cites}" if cites else "")]
    lines = [f"- {title}"]
    facts = [str(fact) for fact in (item.get("facts") or []) if fact][:2]
    if facts:
        lines.append("  facts: " + "; ".join(facts))
    cites = _cite_text(item.get("citations"))
    if cites:
        lines.append("  cite: " + cites)
    return lines


def _append_limited(lines: list[str], extra: list[str], token_limit: int) -> bool:
    candidate = "\n".join([*lines, *extra])
    if estimate_tokens(candidate) > token_limit:
        return False
    lines.extend(extra)
    return True


def pack_brief(pack: dict, focus: str | None = None) -> str:
    names = _focus_names(focus)
    lines = _header_lines(pack)
    _append_limited(lines, _list_block("Scan limits:", list(pack.get("scanLimits") or []), 6), LEARN_BRIEF_TOKEN_LIMIT)
    _append_limited(lines, _list_block("Unknowns:", list(pack.get("unknowns") or []), 8), LEARN_BRIEF_TOKEN_LIMIT)

    entities = [item for item in (pack.get("entities") or []) if isinstance(item, dict)]
    focused_entities = [item for item in entities if _matches_focus(str(item.get("name") or ""), names)]
    other_entities = [item for item in entities if item not in focused_entities]
    if focused_entities or other_entities:
        _append_limited(lines, ["Entities:"], LEARN_BRIEF_TOKEN_LIMIT)
    for entity in focused_entities:
        if not _append_limited(lines, _entity_lines(entity, True), LEARN_BRIEF_TOKEN_LIMIT):
            break
    remaining_detailed = 8 if not names else 3
    for entity in other_entities:
        detailed = remaining_detailed > 0
        if not _append_limited(lines, _entity_lines(entity, detailed), LEARN_BRIEF_TOKEN_LIMIT):
            break
        if detailed:
            remaining_detailed -= 1

    links = [item for item in (pack.get("links") or []) if isinstance(item, dict)]
    focused_links = [
        item
        for item in links
        if _matches_focus(str(item.get("from") or ""), names) or _matches_focus(str(item.get("to") or ""), names)
    ]
    other_links = [item for item in links if item not in focused_links]
    if focused_links or other_links:
        _append_limited(lines, ["Links:"], LEARN_BRIEF_TOKEN_LIMIT)
    for link in [*focused_links, *other_links]:
        detailed = link in focused_links or not names
        if not _append_limited(lines, [_link_line(link, detailed)], LEARN_BRIEF_TOKEN_LIMIT):
            break

    for title, key, title_key in (
        ("Features:", "features", "name"),
        ("Docs:", "docs", "heading"),
        ("Tickets:", "tickets", "title"),
    ):
        items = [item for item in (pack.get(key) or []) if isinstance(item, dict)]
        if not items:
            continue
        _append_limited(lines, [title], LEARN_BRIEF_TOKEN_LIMIT)
        for item in items:
            blob = json.dumps(item, ensure_ascii=True)
            detailed = (not names) or any(name.lower() in blob.lower() for name in names)
            if not _append_limited(lines, _named_item_lines(item, title_key, detailed), LEARN_BRIEF_TOKEN_LIMIT):
                break

    domain_items = [item for item in (pack.get("domain") or []) if isinstance(item, dict)]
    if domain_items:
        _append_limited(lines, ["Domain:"], LEARN_BRIEF_TOKEN_LIMIT)
        for item in domain_items:
            label = " / ".join(
                part for part in (str(item.get("domain") or ""), str(item.get("event") or ""), str(item.get("after") or "")) if part
            )
            cites = _cite_text(item.get("citations"))
            line = f"- {label}" + (f" cite {cites}" if cites else "")
            if not _append_limited(lines, [line], LEARN_BRIEF_TOKEN_LIMIT):
                break

    return clip_text("\n".join(lines), LEARN_BRIEF_TOKEN_LIMIT)


def _full_brief_sections(pack: dict) -> list[tuple[str, list[str]]]:
    return [
        ("Scan limits:", [f"- {item}" for item in (pack.get("scanLimits") or []) if item]),
        ("Unknowns:", [f"- {item}" for item in (pack.get("unknowns") or []) if item]),
        (
            "Entities:",
            [
                "\n".join(_entity_lines(item, True))
                for item in (pack.get("entities") or [])
                if isinstance(item, dict) and item.get("name")
            ],
        ),
        (
            "Links:",
            [_link_line(item, True) for item in (pack.get("links") or []) if isinstance(item, dict)],
        ),
        (
            "Features:",
            [
                "\n".join(_named_item_lines(item, "name", True))
                for item in (pack.get("features") or [])
                if isinstance(item, dict)
            ],
        ),
        (
            "Docs:",
            [
                "\n".join(_named_item_lines(item, "heading", True))
                for item in (pack.get("docs") or [])
                if isinstance(item, dict)
            ],
        ),
        (
            "Tickets:",
            [
                "\n".join(_named_item_lines(item, "title", True))
                for item in (pack.get("tickets") or [])
                if isinstance(item, dict)
            ],
        ),
        (
            "Domain:",
            [
                "- "
                + " / ".join(
                    part
                    for part in (
                        str(item.get("domain") or ""),
                        str(item.get("event") or ""),
                        str(item.get("after") or ""),
                    )
                    if part
                )
                + (f" cite {_cite_text(item.get('citations'))}" if _cite_text(item.get("citations")) else "")
                for item in (pack.get("domain") or [])
                if isinstance(item, dict)
            ],
        ),
    ]


def _complete_brief(pack: dict) -> str:
    lines = _header_lines(pack)
    for title, rows in _full_brief_sections(pack):
        if rows:
            lines.append(title)
            lines.extend(rows)
    return "\n".join(lines)


def pack_brief_chunks(pack: dict) -> list[str]:
    """Split a long pack into sanitizer-sized briefs. Each chunk stays under the brief budget."""
    complete = _complete_brief(pack)
    if estimate_tokens(complete) <= LEARN_BRIEF_TOKEN_LIMIT:
        return [complete]

    header = "\n".join(_header_lines(pack))
    chunks: list[str] = []
    current = [header, "Sanitizer slice:"]
    for title, rows in _full_brief_sections(pack):
        if not rows:
            continue
        pending = [title, *rows]
        for row in pending:
            trial = "\n".join([*current, row])
            if estimate_tokens(trial) > LEARN_BRIEF_TOKEN_LIMIT and len(current) > 2:
                chunks.append(clip_text("\n".join(current), LEARN_BRIEF_TOKEN_LIMIT))
                current = [header, "Sanitizer slice:", title, row] if row != title else [header, "Sanitizer slice:", row]
            else:
                current.append(row)
    if len(current) > 2:
        chunks.append(clip_text("\n".join(current), LEARN_BRIEF_TOKEN_LIMIT))
    return chunks or [clip_text(complete, LEARN_BRIEF_TOKEN_LIMIT)]
