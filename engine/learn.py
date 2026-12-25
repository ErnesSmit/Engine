"""Cited student-teacher learning. Model weights stay unchanged."""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from engine.api import ApiError, send_sanitized
from engine.ask import AskError, SANITIZE_SYSTEM, _model_object
from engine.config import ConfigError, EngineConfig, load_config
from engine.ollama import OllamaError, chat, list_models, require_model
from engine.pack import (
    PackError,
    cited_line_excerpts,
    cited_line_records,
    citations_in_pack,
    citations_supported_by_shown_lines,
    claim_stays_inside_shown_lines,
    fit_learn_user,
    names_in_pack,
    pack_brief,
    pack_brief_chunks,
    parse_pack,
    redact_pack,
    shown_line_texts,
)
from engine.secrets import contains_secret, find_secret_values, redact
from engine.store import (
    StoreError,
    confirm_note,
    correct_note,
    delete_note,
    delete_session_notes,
    find_notes,
    list_notes,
    load_store,
    mark_stale,
    note_id,
    reject_note,
    save_store,
    upsert_note,
)
from engine.version import VERSION

LEARN_SCHEMA = "engine.learn.v1"
LEARN_ASK_SCHEMA = "engine.learn.ask.v1"
NOTES_SCHEMA = "engine.notes.v1"
LEARN_RESULT_SCHEMA = "engine.learn.result.v1"
LEARN_ASK_RESULT_SCHEMA = "engine.learn.ask.result.v1"
LEARN_PROGRESS_SCHEMA = "engine.learn.progress.v1"
LEARN_PROGRESS_PREFIX = "engine.learn.progress "

MAX_ENTITIES = 32
MAX_LINKS = 32
MAX_QUESTIONS = 12
MAX_CANDIDATES = 80
MAX_RETRIES = 2

STUDENT_SYSTEM = """You are Engine's local student.
Read the cited evidence pack and the shown redacted declaration block.
Answer one narrow question about one named thing.
The claim must stay inside the shown declaration block. Use only those lines and the pack.
Return one JSON object with keys: claim, citations, hypothesis, unknown.
claim is a short cited statement, or an empty string.
citations is a list of objects with path and line from the pack.
hypothesis is true when the claim is a guess.
unknown is true when the shown block does not support a claim.
If rejected answers are listed, do not repeat them. Give a different reading of the shown lines.
Do not invent citations. Do not copy secrets. Static references are not runtime proof."""

TEACHER_SYSTEM = """You are Engine's local teacher.
Check the student's note against the cited pack and the shown redacted declaration block.
The claim must stay inside the shown declaration block. A path and line in the pack is only a first filter.
Return one JSON object with keys: keep, claim, citations, hypothesis, unknown, reason.
keep is a JSON boolean. You may reject. Your keep does not certify the claim.
The person confirms or rejects the shown answer. Do not blank a claim the person still needs to see.
Reject an uncited claim. Keep a missing fact as unknown.
Never treat a static reference as runtime proof.
Never treat this note as a Survey gate, a Ship pass, or a Forge sandbox match."""

QUESTION_SYSTEM = """You are Engine's local overseer answering one project question.
Use only the cited notes, the shown cited lines, and the evidence pack.
Return one JSON object with keys: answer, citations, unknowns, reused.
answer is unverified advice. citations is a list of path and line objects from the pack.
unknowns is a list of facts the evidence did not support.
Do not invent a product strategy the project never wrote down.
Do not claim runtime behavior the scan did not observe.
Future and improve answers stay grounded in cited tickets, docs, gaps, and unknowns."""


def _bool_flag(data: dict, *keys: str) -> bool:
    for key in keys:
        if key in data:
            value = data[key]
            if isinstance(value, bool):
                return value
            raise AskError(f"{key} must be a boolean.", "invalid_learn", 2)
    return False


def parse_learn(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise AskError("Learn must be a JSON object.", "invalid_learn", 2)
    schema = raw.get("schema")
    if schema is not None and schema != LEARN_SCHEMA:
        raise AskError(f"Learn schema must be {LEARN_SCHEMA}.", "invalid_learn", 2)
    caller = raw.get("caller")
    if not isinstance(caller, str) or not caller.strip():
        raise AskError("Learn field caller is required.", "invalid_learn", 2)
    if not raw.get("reviewed"):
        raise AskError("Learning starts only after the person reviews the pack.", "unreviewed_pack", 2)
    if _bool_flag(raw, "allowApi", "allow_api"):
        raise AskError("Learning stays local-only. API send is not allowed for a learn.", "api_not_allowed", 2)
    try:
        pack = parse_pack(raw.get("pack"))
    except PackError as exc:
        raise AskError(str(exc), exc.code, 2) from exc
    retry_id = str(raw.get("retryId") or raw.get("retry_id") or "").strip()
    session_id = str(raw.get("sessionId") or raw.get("session_id") or "").strip()
    return {
        "caller": caller.strip(),
        "pack": pack,
        "reviewed": True,
        "allowApi": False,
        "retryId": retry_id,
        "sessionId": session_id,
    }


def parse_learn_ask(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise AskError("Learn ask must be a JSON object.", "invalid_learn", 2)
    schema = raw.get("schema")
    if schema is not None and schema != LEARN_ASK_SCHEMA:
        raise AskError(f"Learn ask schema must be {LEARN_ASK_SCHEMA}.", "invalid_learn", 2)
    caller = raw.get("caller")
    question = raw.get("question")
    project_key = raw.get("projectKey")
    if not isinstance(caller, str) or not caller.strip():
        raise AskError("Learn ask field caller is required.", "invalid_learn", 2)
    if not isinstance(question, str) or not question.strip():
        raise AskError("Learn ask field question is required.", "invalid_learn", 2)
    if not isinstance(project_key, str) or not project_key.strip():
        raise AskError("Learn ask field projectKey is required.", "invalid_learn", 2)
    name = raw.get("name")
    kind = raw.get("kind")
    pack = None
    if raw.get("pack") is not None:
        try:
            pack = parse_pack(raw.get("pack"))
        except PackError as exc:
            raise AskError(str(exc), exc.code, 2) from exc
    return {
        "caller": caller.strip(),
        "question": question.strip(),
        "projectKey": project_key.strip(),
        "name": name.strip() if isinstance(name, str) else "",
        "kind": kind.strip().lower() if isinstance(kind, str) else "",
        "allowApi": _bool_flag(raw, "allowApi", "allow_api"),
        "pack": pack,
    }


def parse_notes(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise AskError("Notes request must be a JSON object.", "invalid_learn", 2)
    schema = raw.get("schema")
    if schema is not None and schema != NOTES_SCHEMA:
        raise AskError(f"Notes schema must be {NOTES_SCHEMA}.", "invalid_learn", 2)
    caller = raw.get("caller")
    project_key = raw.get("projectKey")
    action = str(raw.get("action") or "list").strip().lower()
    if not isinstance(caller, str) or not caller.strip():
        raise AskError("Notes field caller is required.", "invalid_learn", 2)
    if not isinstance(project_key, str) or not project_key.strip():
        raise AskError("Notes field projectKey is required.", "invalid_learn", 2)
    if action not in {"list", "correct", "delete", "confirm", "reject", "deletesession"}:
        raise AskError(
            "Notes action must be list, correct, delete, confirm, reject, or deleteSession.",
            "invalid_learn",
            2,
        )
    return {
        "caller": caller.strip(),
        "projectKey": project_key.strip(),
        "action": action,
        "id": str(raw.get("id") or "").strip(),
        "text": str(raw.get("text") or "").strip(),
        "sessionId": str(raw.get("sessionId") or raw.get("session_id") or "").strip(),
    }


def _load(config: EngineConfig | None) -> EngineConfig:
    try:
        return config or load_config()
    except ConfigError as exc:
        raise AskError(str(exc), "config_error", 1) from exc


def _hardware(config: EngineConfig) -> dict:
    try:
        models = list_models(config.ollama_url)
    except OllamaError:
        models = []
    return {
        "ollamaUrl": config.ollama_url,
        "models": [{"name": item.get("name"), "size": item.get("size")} for item in models],
    }


def _require_local(config: EngineConfig) -> None:
    try:
        require_model(config, config.sanitizer_model)
        require_model(config, config.overseer_model)
    except OllamaError as exc:
        raise AskError(str(exc), exc.code) from exc


class _LearnProgress:
    """Machine-readable Learn progress on stderr. Stdout stays the final JSON."""

    def __init__(self, total: int):
        self.total = max(0, int(total))
        self.completed = 0
        self.step = 0

    def begin(self, label: str) -> None:
        self.step = min(self.total, self.completed + 1) if self.total else 0
        self._emit(label)

    def finish_unit(self) -> None:
        if self.completed < self.total:
            self.completed += 1

    def done(self, label: str = "Learn finished") -> None:
        self.completed = self.total
        self.step = self.total
        self._emit(label)

    def _emit(self, label: str) -> None:
        document = {
            "schema": LEARN_PROGRESS_SCHEMA,
            "step": self.step,
            "completed": self.completed,
            "total": self.total,
            "label": label,
        }
        line = LEARN_PROGRESS_PREFIX + json.dumps(document, sort_keys=True, separators=(",", ":"))
        print(line, file=sys.stderr, flush=True)


LEARN_FATAL_CODES = frozenset({"ollama_unreachable", "missing_local_model", "config_error"})

REASON_CHAT_FAILED = "chat failed after retry"
REASON_STUDENT_JSON = "student JSON unusable"
REASON_CITATIONS = "citations not in pack"
REASON_SUPPORT = "cited line does not support the claim"
REASON_STUDENT_UNKNOWN = "student unknown"
REASON_TEACHER_KEEP = "teacher keep false"
REASON_TEACHER_JSON = "teacher JSON unusable"
REASON_REJECTED = "person rejected the shown answer"
REASON_RETRY_BOUND = "retry bound reached"
REASON_REPEAT = "same rejected answer was not offered again"
REASON_RESTATE = "claim restates the question"


def _error_code(exc: BaseException) -> str:
    return str(getattr(exc, "code", "") or "")


def _is_fatal_learn_error(exc: BaseException) -> bool:
    """Failures that mean learning cannot proceed, even after a retry."""
    if _error_code(exc) in LEARN_FATAL_CODES:
        return True
    text = str(exc).lower()
    return "could not reach" in text or "ollama is not reachable" in text


def _is_retryable_learn_chat_error(exc: BaseException) -> bool:
    if _is_fatal_learn_error(exc):
        return False
    return _error_code(exc) == "ollama_error"


def _mentions_name(text: str, name: str) -> bool:
    if not text or not name:
        return False
    return name.lower() in text.lower()


def _item_mentions(item: dict, name: str) -> bool:
    return _mentions_name(json.dumps(item, ensure_ascii=True), name)


def _visible_gap(pack: dict, name: str) -> bool:
    for item in list(pack.get("unknowns") or []) + list(pack.get("scanLimits") or []):
        if _mentions_name(str(item), name):
            return True
    return False


def _pack_citations_for_name(pack: dict, name: str) -> list[dict]:
    found: list[dict] = []
    for entity in pack.get("entities") or []:
        if str(entity.get("name") or "") == name:
            found.extend(item for item in (entity.get("citations") or []) if isinstance(item, dict))
    for link in pack.get("links") or []:
        label = f"{link.get('from')} -> {link.get('to')}"
        if label == name or str(link.get("from") or "") == name or str(link.get("to") or "") == name:
            found.extend(item for item in (link.get("citations") or []) if isinstance(item, dict))
    return found[:4]


def _shown_block_text(pack: dict, citations: list | None) -> str:
    records = cited_line_records(pack, [cite for cite in (citations or []) if isinstance(cite, dict)])
    return " ".join(str(item.get("text") or "") for item in records)


def _citations_showing_name(pack: dict, name: str) -> list[dict]:
    wanted = (name or "").strip().lower()
    if not wanted:
        return []
    found: list[dict] = []
    for item in pack.get("citedLines") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "")
        if wanted not in text.lower():
            continue
        path = str(item.get("path") or "")
        line = item.get("line")
        if path and isinstance(line, int):
            found.append({"path": path, "line": line})
            break
    return found


def _method_throws_or_stays_empty(block: str) -> bool:
    text = block or ""
    lowered = text.lower()
    if "throw" in lowered or "notimplemented" in lowered:
        return True
    if re.search(r"\)\s*\{\s*\}", text):
        return True
    lines = [part.strip() for part in re.split(r"[\n;]", text) if part.strip()]
    # cited excerpts are joined with spaces; also split on packed line texts already joined.
    packed = [part.strip() for part in text.split("  ") if part.strip()]
    candidates = lines if len(lines) > 1 else packed
    for index, line in enumerate(candidates):
        if "(" in line and ")" in line and line.endswith("{"):
            nxt = candidates[index + 1] if index + 1 < len(candidates) else ""
            if nxt == "}":
                return True
        if "(" in line and ")" in line and line.endswith("{}"):
            return True
    # Packed declaration blocks are joined with spaces. Look for "method(...) {" then "}".
    if re.search(r"\([^)]*\)\s*\{\s*\}", text):
        return True
    return False


def build_learn_questions(pack: dict) -> tuple[list[dict], list[str]]:
    """Build Learn questions the shown declaration block can settle."""
    planned: list[dict] = []
    not_yet: list[str] = []
    seen_questions: set[str] = set()

    def add(name: str, question: str, kind: str, citations: list | None = None) -> None:
        key = " ".join(question.lower().split())
        if key in seen_questions:
            return
        item = {
            "name": name,
            "question": question,
            "kind": kind,
            "citations": [cite for cite in (citations or []) if isinstance(cite, dict)],
        }
        if len(planned) >= MAX_CANDIDATES:
            not_yet.append(f"{name}: {question}")
            return
        seen_questions.add(key)
        planned.append(item)

    project = str(pack.get("project") or "Local project")
    project_citations = _citations_showing_name(pack, project)
    if project_citations and project.lower() in _shown_block_text(pack, project_citations).lower():
        add(project, f"What is the shown name of {project}?", "does", project_citations)
    surface = [str(item) for item in (pack.get("surface") or []) if item]
    if surface:
        surface_citations = _pack_citations_for_name(pack, project) or project_citations
        shown_surface = _shown_block_text(pack, surface_citations).lower()
        surface_names = []
        for hint in surface:
            surface_names.extend(part.strip() for part in hint.replace("HTTP controllers:", "").replace("Entry files:", "").split(","))
        if any(name and name.lower() in shown_surface for name in surface_names):
            add(project, f"What HTTP controllers or entry files are shown for {project}?", "does", surface_citations)

    entities = list(pack.get("entities") or [])
    for entity in entities[MAX_ENTITIES:]:
        not_yet.append(str(entity.get("name") or "entity"))
    asked_links: set[str] = set()
    for entity in entities[:MAX_ENTITIES]:
        name = str(entity.get("name") or "")
        if not name:
            continue
        citations = list(entity.get("citations") or [])
        add(name, f"What does the shown declaration list for {name}?", "does", citations)
        block = _shown_block_text(pack, citations)
        if _method_throws_or_stays_empty(block):
            add(name, f"Does a cited method on {name} throw or stay empty?", "does", citations)
        for link in pack.get("links") or []:
            source = str(link.get("from") or "")
            target = str(link.get("to") or "")
            if name not in {source, target}:
                continue
            other = target if source == name else source
            link_citations = list(link.get("citations") or citations)
            shown = _shown_block_text(pack, link_citations).lower()
            if name.lower() in shown and other.lower() in shown:
                question = f"How does {source} link to {target}?"
                add(f"{source} -> {target}", question, "link", link_citations)
                asked_links.add(question.lower())
        mentioned = False
        for key in ("docs", "tickets", "domain"):
            if any(_item_mentions(item, name) for item in (pack.get(key) or []) if isinstance(item, dict)):
                mentioned = True
                break
        if mentioned:
            add(name, f"What do the shown docs, tickets, or domain lines say about {name}?", "does", citations)
        if _visible_gap(pack, name):
            add(name, f"What cited gap is visible for {name}?", "improve", citations)

    links = list(pack.get("links") or [])
    for link in links[MAX_LINKS:]:
        not_yet.append(f"{link.get('from')} -> {link.get('to')}")
    for link in links[:MAX_LINKS]:
        source = str(link.get("from") or "")
        target = str(link.get("to") or "")
        question = f"How does {source} link to {target}?"
        if question.lower() in asked_links or question.lower() in seen_questions:
            continue
        citations = list(link.get("citations") or [])
        shown = _shown_block_text(pack, citations).lower()
        if source.lower() in shown and target.lower() in shown:
            add(f"{source} -> {target}", question, "link", citations)

    return planned, not_yet


def _session_questions(pack: dict, store: dict, project_key: str, revision: str) -> tuple[list[dict], list[str]]:
    planned, not_yet = build_learn_questions(pack)
    pending: list[dict] = []
    for item in planned:
        name = str(item.get("name") or "")
        question = str(item.get("question") or "")
        if _skip_learned_question(store, project_key, name, question, revision):
            continue
        pending.append(item)
    batch = pending[:MAX_QUESTIONS]
    leftover = pending[MAX_QUESTIONS:]
    extra = [f"{item.get('name')}: {item.get('question')}" for item in leftover]
    return batch, list(dict.fromkeys([*not_yet, *extra]))


def _learn_question_count(pack: dict) -> int:
    planned, _not_yet = build_learn_questions(pack)
    return min(MAX_QUESTIONS, len(planned))


def _learn_chat(config: EngineConfig, model: str, system: str, user: str) -> str:
    last: OllamaError | None = None
    for attempt in range(2):
        try:
            return chat(
                config,
                model,
                system,
                fit_learn_user(system, user),
                json_mode=True,
                think=False,
            )
        except OllamaError as exc:
            last = exc
            if attempt == 0 and _is_retryable_learn_chat_error(exc):
                continue
            raise AskError(str(exc), exc.code) from exc
    assert last is not None
    raise AskError(str(last), last.code) from last


def _model_citation_line(value: Any) -> int | None:
    """Learn citations accept a JSON integer or a digit string, stored as int."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            line = int(text)
            return line if line >= 1 else None
    return None


def _model_citations(raw: Any) -> list[dict]:
    cleaned: list[dict] = []
    if not isinstance(raw, list):
        return cleaned
    for item in raw:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        line = _model_citation_line(item.get("line"))
        if line is None:
            continue
        cleaned.append({"path": str(item["path"]), "line": line})
    return cleaned


def _unknown_checked(secret_values: list[str], reason: str = REASON_CHAT_FAILED) -> dict:
    return {
        "keep": False,
        "claim": "",
        "citations": [],
        "citedLines": [],
        "hypothesis": False,
        "unknown": True,
        "reason": redact(reason, secret_values),
    }


def _reject_reason(
    *,
    student_json_unusable: bool,
    teacher_json_unusable: bool,
    cited: bool,
    supported: bool,
    teacher_keep: bool,
    student_unknown: bool,
) -> str:
    if student_json_unusable:
        return REASON_STUDENT_JSON
    if teacher_json_unusable:
        return REASON_TEACHER_JSON
    if not cited:
        return REASON_CITATIONS
    if student_unknown:
        return REASON_STUDENT_UNKNOWN
    if not teacher_keep:
        return REASON_TEACHER_KEEP
    if not supported:
        return REASON_SUPPORT
    return REASON_TEACHER_KEEP


def _thin_keep(name: str, claim: str) -> bool:
    text = (claim or "").strip()
    if not text:
        return True
    lowered = text.lower()
    named = (name or "").lower()
    if len(text) < 48:
        return True
    if "is cited" in lowered or "in the pack" in lowered:
        return True
    if named and lowered in {named, f"{named} is a class", f"{named} is an entity"}:
        return True
    return False


def _learn_checked_for_question(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
    *,
    followup: bool = False,
    rejected: list[str] | None = None,
    citations: list[dict] | None = None,
) -> dict:
    """Student then teacher. A timeout or other chat error becomes an unknown note."""
    try:
        proposed = _student_note(
            config,
            pack,
            name,
            question,
            secret_values,
            followup=followup,
            rejected=rejected,
            citations=citations,
        )
    except AskError as exc:
        if _is_retryable_learn_chat_error(exc):
            return _unknown_checked(secret_values)
        raise
    try:
        return _teacher_check(
            config,
            pack,
            name,
            question,
            proposed,
            secret_values,
            followup=followup,
            rejected=rejected,
            planned_citations=citations,
        )
    except AskError as exc:
        if _is_retryable_learn_chat_error(exc):
            checked = _unknown_checked(secret_values)
            if str(proposed.get("claim") or "").strip():
                checked["claim"] = proposed.get("claim") or ""
                checked["citations"] = list(proposed.get("citations") or [])
                checked["citedLines"] = _redacted_cited_lines(
                    cited_line_records(pack, checked["citations"] or citations or []),
                    secret_values,
                )
                checked["show"] = True
                checked["unknown"] = False
            return checked
        raise


def _learn_checked_with_followup(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
    rejected: list[str] | None = None,
    citations: list[dict] | None = None,
) -> dict:
    first = _learn_checked_for_question(
        config, pack, name, question, secret_values, rejected=rejected, citations=citations
    )
    if first.get("reason") == REASON_CHAT_FAILED and not first.get("claim"):
        return first
    claim = str(first.get("claim") or "")
    blocked = list(rejected or [])
    if claim and _claim_was_rejected(claim, blocked):
        first["claim"] = ""
        first["show"] = False
        first["reason"] = REASON_REPEAT
    needs_followup = (not str(first.get("claim") or "").strip()) or _thin_keep(name, str(first.get("claim") or ""))
    if rejected:
        needs_followup = True
    if not needs_followup:
        return first
    second = _learn_checked_for_question(
        config, pack, name, question, secret_values, followup=True, rejected=blocked, citations=citations
    )
    second_claim = str(second.get("claim") or "")
    if second_claim and not _claim_was_rejected(second_claim, blocked):
        return second
    if str(first.get("claim") or "").strip() and not _claim_was_rejected(str(first.get("claim") or ""), blocked):
        return first
    if second_claim and _claim_was_rejected(second_claim, blocked):
        second["claim"] = ""
        second["show"] = False
        second["reason"] = REASON_REPEAT
        second["citedLines"] = list(second.get("citedLines") or first.get("citedLines") or [])
        second["citations"] = list(second.get("citations") or first.get("citations") or [])
    return second if second.get("citedLines") or first.get("citedLines") else first


def _sanitize_pack(
    config: EngineConfig,
    pack: dict,
    progress: _LearnProgress | None = None,
) -> tuple[dict, str, list[str]]:
    encoded = json.dumps(pack, ensure_ascii=True)
    secret_values = find_secret_values(encoded)
    chunks = pack_brief_chunks(pack)
    filtered_parts: list[str] = []
    chunk_total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        if progress is not None:
            progress.begin(f"Sanitize chunk {index} of {chunk_total}")
        sanitize_text = _learn_chat(config, config.sanitizer_model, SANITIZE_SYSTEM, chunk)
        sanitized = _model_object(sanitize_text, "sanitize_failed")
        filtered = sanitized.get("filteredBrief")
        if not isinstance(filtered, str) or not filtered.strip():
            filtered = chunk
        filtered_parts.append(filtered)
        if progress is not None:
            progress.finish_unit()
    brief = pack_brief(pack)
    cleaned_text = redact("\n".join(filtered_parts) if filtered_parts else brief, secret_values)
    if contains_secret(cleaned_text, secret_values):
        cleaned_text = redact(brief, secret_values)
    cleaned_pack, extra = redact_pack(pack)
    secret_values = list({*secret_values, *extra})
    return cleaned_pack, redact(cleaned_text or pack_brief(cleaned_pack), secret_values), secret_values


def _question_kind(question: str, named: str) -> str:
    if named in {"does", "future", "improve"}:
        return named
    lowered = question.lower()
    if "future" in lowered:
        return "future"
    if "improve" in lowered:
        return "improve"
    return "does"


def _shown_excerpts(
    pack: dict,
    name: str,
    secret_values: list[str],
    citations: list[dict] | None = None,
) -> list[str]:
    wanted = list(citations or [])
    if not wanted:
        wanted = _pack_citations_for_name(pack, name)
    excerpts = [redact(item, secret_values) for item in cited_line_excerpts(pack, name, wanted)]
    return [item for item in excerpts if item.strip()]


def _normalized_text(text: str) -> str:
    return " ".join((text or "").lower().split()).rstrip("?.!")


def _claim_restates_question(claim: str, question: str) -> bool:
    claim_text = _normalized_text(claim)
    question_text = _normalized_text(question)
    if not claim_text or not question_text:
        return False
    if claim_text == question_text:
        return True
    return (claim or "").strip().endswith("?")


def _claim_answers_question(claim: str, question: str, name: str, shown_lines: list[str]) -> bool:
    if not (claim or "").strip() or _claim_restates_question(claim, question):
        return False
    if not claim_stays_inside_shown_lines(claim, shown_lines):
        return False
    lowered = (question or "").lower()
    claim_text = (claim or "").lower()
    if " link to " in lowered:
        parts = lowered.split("how does ", 1)[-1].split(" link to ", 1)
        if len(parts) == 2:
            left = parts[0].strip()
            right = parts[1].strip().rstrip("?")
            if left and left not in claim_text:
                return False
            if right and right not in claim_text:
                return False
    named = (name or "").strip().lower()
    if named and "->" not in named and named not in claim_text and named not in lowered:
        return False
    return True


def _redacted_cited_lines(records: list[dict], secret_values: list[str]) -> list[dict]:
    cleaned: list[dict] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        line = item.get("line")
        text = redact(str(item.get("text") or "").strip(), secret_values)
        if path and isinstance(line, int) and text:
            cleaned.append({"path": path, "line": line, "text": text})
    return cleaned


def _note_cited_lines(note: dict, pack: dict | None, secret_values: list[str]) -> list[dict]:
    stored = note.get("citedLines") if isinstance(note.get("citedLines"), list) else []
    records = _redacted_cited_lines(stored, secret_values)
    if records:
        return records
    if pack:
        return _redacted_cited_lines(cited_line_records(pack, list(note.get("citations") or [])), secret_values)
    return []


def _note_supported(note: dict, pack: dict | None, secret_values: list[str] | None = None) -> bool:
    if _correction_text(note):
        return True
    claim = str(note.get("claim") or "")
    citations = [item for item in (note.get("citations") or []) if isinstance(item, dict)]
    secrets = secret_values or []
    records = _note_cited_lines(note, pack, secrets)
    if pack and citations and citations_supported_by_shown_lines(claim, citations, pack):
        return True
    return claim_stays_inside_shown_lines(claim, shown_line_texts(records))


def _rejected_answers(note: dict | None) -> list[str]:
    if not note:
        return []
    found: list[str] = []
    for item in note.get("rejectedAnswers") or []:
        text = str(item).strip()
        if text and text not in found:
            found.append(text)
    return found


def _same_answer(left: str, right: str) -> bool:
    return " ".join((left or "").lower().split()) == " ".join((right or "").lower().split())


def _claim_was_rejected(claim: str, rejected: list[str]) -> bool:
    return any(_same_answer(claim, item) for item in rejected)


def _question_user(
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
    *,
    followup: bool = False,
    student_note: dict | None = None,
    rejected: list[str] | None = None,
    citations: list[dict] | None = None,
) -> str:
    lines = [f"Name: {name}", f"Question: {question}"]
    if student_note is not None:
        lines.append(f"Student note:\n{json.dumps(student_note, sort_keys=True)}")
    if followup:
        lines.append("Follow-up: yes")
        lines.append("Look at the cited lines again. Give a different reading of those lines.")
    blocked = [item for item in (rejected or []) if item]
    if blocked:
        lines.append("Rejected answers:")
        lines.extend(f"- {item}" for item in blocked)
        lines.append("Do not repeat a rejected answer.")
    shown_citations = [item for item in (citations or []) if isinstance(item, dict)]
    if student_note is not None:
        student_citations = [item for item in (student_note.get("citations") or []) if isinstance(item, dict)]
        if student_citations:
            shown_citations = student_citations
    excerpts = _shown_excerpts(pack, name, secret_values, shown_citations)
    if excerpts:
        lines.append("Cited lines:")
        lines.extend(excerpts)
    lines.append(f"Pack:\n{pack_brief(pack, focus=name)}")
    return "\n".join(lines)


def _student_note(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
    *,
    followup: bool = False,
    rejected: list[str] | None = None,
    citations: list[dict] | None = None,
) -> dict:
    user = _question_user(
        pack, name, question, secret_values, followup=followup, rejected=rejected, citations=citations
    )
    text = _learn_chat(config, config.sanitizer_model, STUDENT_SYSTEM, user)
    json_unusable = False
    try:
        proposed = _model_object(text, "learn_failed")
    except AskError:
        json_unusable = True
        proposed = {"claim": "", "citations": [], "hypothesis": False, "unknown": True}
    claim = proposed.get("claim") if isinstance(proposed.get("claim"), str) else ""
    return {
        "claim": redact(claim, secret_values),
        "citations": _model_citations(proposed.get("citations")),
        "hypothesis": bool(proposed.get("hypothesis")),
        "unknown": bool(proposed.get("unknown")) or not claim.strip(),
        "jsonUnusable": json_unusable,
    }


def _teacher_keep_flag(checked: dict) -> bool:
    """Teacher keep counts only when the model returned a JSON boolean true."""
    return checked.get("keep") is True


def _teacher_check(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    proposed: dict,
    secret_values: list[str],
    *,
    followup: bool = False,
    rejected: list[str] | None = None,
    planned_citations: list[dict] | None = None,
) -> dict:
    planned = [item for item in (planned_citations or []) if isinstance(item, dict)]
    user = _question_user(
        pack,
        name,
        question,
        secret_values,
        followup=followup,
        student_note=proposed,
        rejected=rejected,
        citations=planned,
    )
    text = _learn_chat(config, config.overseer_model, TEACHER_SYSTEM, user)
    teacher_json_unusable = False
    try:
        checked = _model_object(text, "learn_failed")
    except AskError:
        teacher_json_unusable = True
        checked = {}
    if isinstance(checked.get("citations"), list) and checked.get("citations"):
        citations = checked.get("citations")
    else:
        citations = proposed.get("citations")
    cleaned_citations = _model_citations(citations)
    if not cleaned_citations:
        cleaned_citations = _model_citations(proposed.get("citations"))
    if not cleaned_citations:
        cleaned_citations = _model_citations(planned)
    cited = citations_in_pack(cleaned_citations, pack)
    teacher_keep = _teacher_keep_flag(checked)
    claim = checked.get("claim") if isinstance(checked.get("claim"), str) else ""
    if not str(claim).strip():
        claim = proposed.get("claim") or ""
    claim = redact(str(claim), secret_values)
    cited_lines = _redacted_cited_lines(cited_line_records(pack, cleaned_citations), secret_values)
    shown_texts = shown_line_texts(cited_lines)
    supported = bool(claim) and cited and claim_stays_inside_shown_lines(claim, shown_texts)
    if supported and cleaned_citations:
        supported = citations_supported_by_shown_lines(claim, cleaned_citations, pack) or supported
    answers = _claim_answers_question(claim, question, name, shown_texts)
    show = bool(claim.strip()) and supported and answers
    reason = str(checked.get("reason") or "")
    if not show:
        if claim.strip() and _claim_restates_question(claim, question):
            reason = REASON_RESTATE
        elif claim.strip() and not supported:
            reason = REASON_SUPPORT if cited else REASON_CITATIONS
        else:
            reason = _reject_reason(
                student_json_unusable=bool(proposed.get("jsonUnusable")),
                teacher_json_unusable=teacher_json_unusable,
                cited=cited,
                supported=supported,
                teacher_keep=teacher_keep,
                student_unknown=bool(proposed.get("unknown")) or not claim.strip(),
            )
    elif bool(proposed.get("jsonUnusable")):
        reason = REASON_STUDENT_JSON
    elif teacher_json_unusable:
        reason = REASON_TEACHER_JSON
    elif not teacher_keep:
        reason = REASON_TEACHER_KEEP
    elif bool(proposed.get("unknown")):
        reason = REASON_STUDENT_UNKNOWN
    return {
        "keep": False,
        "show": show,
        "supported": supported,
        "claim": claim if show else "",
        "citations": cleaned_citations,
        "citedLines": cited_lines,
        "hypothesis": bool(checked.get("hypothesis") or proposed.get("hypothesis")),
        "unknown": not show,
        "reason": redact(reason, secret_values),
        "teacherKeep": teacher_keep,
    }


def _kind_for_question(question: str) -> str:
    lowered = question.lower()
    if "future" in lowered:
        return "future"
    if "improve" in lowered or "gap" in lowered:
        return "improve"
    if "link" in lowered:
        return "link"
    return "does"


def _correction_text(note: dict) -> str:
    return str(note.get("correction") or "").strip()


def _saved_correction(store: dict, project_key: str, name: str, question: str, revision: str) -> dict | None:
    wanted_id = note_id(project_key, name, question, revision)
    for note in list_notes(store):
        if not _correction_text(note):
            continue
        if note.get("id") == wanted_id:
            return note
        if (
            note.get("name") == name
            and note.get("question") == question
            and note.get("evidenceRevision") == revision
        ):
            return note
    return None


def _skip_learned_question(store: dict, project_key: str, name: str, question: str, revision: str) -> dict | None:
    saved = _saved_correction(store, project_key, name, question, revision)
    if saved:
        return saved
    wanted_id = note_id(project_key, name, question, revision)
    for note in list_notes(store):
        if note.get("stale"):
            continue
        if note.get("id") != wanted_id and not (
            note.get("name") == name
            and note.get("question") == question
            and note.get("evidenceRevision") == revision
        ):
            continue
        if note.get("status") == "accepted" and (note.get("confirmed") or note.get("citations")):
            return note
        if note.get("status") == "proposed" and str(note.get("claim") or "").strip():
            return note
        if note.get("status") in {"unknown", "rejected"}:
            return note
    return None


def _prediction_note(
    cleaned: dict,
    item: dict,
    checked: dict,
    secret_values: list[str],
    previous: dict | None = None,
    session_id: str = "",
) -> dict:
    name = str(item.get("name") or "")
    question = str(item.get("question") or "")
    citations = [cite for cite in (checked.get("citations") or item.get("citations") or []) if isinstance(cite, dict)]
    if not citations:
        citations = [cite for cite in (item.get("citations") or []) if isinstance(cite, dict)]
    cited_lines = list(checked.get("citedLines") or [])
    if not cited_lines:
        cited_lines = _redacted_cited_lines(cited_line_records(cleaned, citations), secret_values)
    claim = str(checked.get("claim") or "")
    rejected = _rejected_answers(previous)
    if claim and _claim_was_rejected(claim, rejected):
        claim = ""
        checked = dict(checked)
        checked["reason"] = REASON_REPEAT
    shown_texts = shown_line_texts(cited_lines)
    show = bool(claim.strip()) and _claim_answers_question(claim, question, name, shown_texts)
    if claim.strip() and not show and not checked.get("reason"):
        checked = dict(checked)
        checked["reason"] = REASON_RESTATE if _claim_restates_question(claim, question) else REASON_SUPPORT
    if not show:
        claim = ""
    retry_count = int((previous or {}).get("retryCount") or 0)
    status = "proposed" if show else "unknown"
    if previous and previous.get("status") == "rejected" and retry_count > MAX_RETRIES and not show:
        status = "unknown"
    note = {
        "id": note_id(cleaned["projectKey"], name, question, cleaned["revision"]),
        "name": name,
        "kind": str(item.get("kind") or _kind_for_question(question)),
        "question": question,
        "claim": claim,
        "citations": citations if (show or cited_lines) else citations,
        "citedLines": cited_lines,
        "hypothesis": bool(checked.get("hypothesis")),
        "unknown": not show,
        "status": status,
        "reason": checked.get("reason") or "",
        "evidenceRevision": cleaned["revision"],
        "pinned": False,
        "stale": False,
        "retryCount": retry_count,
        "rejectedAnswers": rejected,
        "confirmed": False,
        "supported": bool(show),
        "sessionId": session_id or str((previous or {}).get("sessionId") or ""),
    }
    if previous:
        note["id"] = previous.get("id") or note["id"]
        if previous.get("createdAt"):
            note["createdAt"] = previous.get("createdAt")
        if previous.get("sessionId") and not session_id:
            note["sessionId"] = previous.get("sessionId")
    return note


def _retry_prediction(
    loaded: EngineConfig,
    cleaned: dict,
    store: dict,
    retry_id: str,
    secret_values: list[str],
    progress: _LearnProgress,
) -> dict:
    note = next((item for item in list_notes(store) if item.get("id") == retry_id), None)
    if note is None:
        raise AskError("No note matched that id.", "missing_note", 2)
    retry_count = int(note.get("retryCount") or 0)
    if retry_count > MAX_RETRIES:
        note["status"] = "unknown"
        note["unknown"] = True
        note["reason"] = REASON_RETRY_BOUND
        upsert_note(store, note)
        return note
    item = {
        "name": note.get("name") or "",
        "question": note.get("question") or "",
        "kind": note.get("kind") or "does",
        "citations": list(note.get("citations") or []),
    }
    progress.begin(f"Retry {retry_count} of {MAX_RETRIES}: {item['name']}")
    checked = _learn_checked_with_followup(
        loaded,
        cleaned,
        str(item["name"]),
        str(item["question"]),
        secret_values,
        rejected=_rejected_answers(note),
        citations=list(item.get("citations") or []),
    )
    progress.finish_unit()
    updated = _prediction_note(
        cleaned, item, checked, secret_values, previous=note, session_id=str(note.get("sessionId") or "")
    )
    if not str(updated.get("claim") or "").strip():
        if retry_count >= MAX_RETRIES:
            updated["status"] = "unknown"
            updated["reason"] = updated.get("reason") or REASON_RETRY_BOUND
        else:
            updated["status"] = "unknown"
    upsert_note(store, updated)
    return updated


def run_learn(request: dict, config: EngineConfig | None = None) -> dict:
    loaded = _load(config)
    _require_local(loaded)
    pack = request["pack"]
    retry_id = str(request.get("retryId") or "").strip()
    session_id = str(request.get("sessionId") or "").strip()
    store = load_store(pack["projectKey"])
    chunk_count = 0 if retry_id else len(pack_brief_chunks(pack))
    if retry_id:
        planned, not_yet = [], []
        question_total = 1
    else:
        planned, not_yet = _session_questions(pack, store, pack["projectKey"], pack["revision"])
        question_total = len(planned)
    progress = _LearnProgress(chunk_count + question_total)
    if retry_id:
        cleaned, extra = redact_pack(pack)
        secret_values = extra
        brief = pack_brief(cleaned)
    else:
        cleaned, brief, secret_values = _sanitize_pack(loaded, pack, progress)
    store = load_store(cleaned["projectKey"])
    store["project"] = cleaned["project"]
    if not retry_id:
        mark_stale(store, cleaned["revision"])
        planned, not_yet = _session_questions(cleaned, store, cleaned["projectKey"], cleaned["revision"])
        question_total = len(planned)
        progress.total = chunk_count + question_total
    store["evidenceRevision"] = cleaned["revision"]

    asked = 0
    covered: list[str] = []
    unknowns = list(cleaned.get("unknowns") or [])
    if cleaned.get("partial"):
        unknowns.append("The current scan is partial.")

    if retry_id:
        asked = 1
        _retry_prediction(loaded, cleaned, store, retry_id, secret_values, progress)
    else:
        for item in planned:
            name = str(item.get("name") or "")
            question = str(item.get("question") or "")
            asked += 1
            progress.begin(f"Question {asked} of {question_total}: {name}")
            previous = None
            wanted_id = note_id(cleaned["projectKey"], name, question, cleaned["revision"])
            for existing in list_notes(store):
                if existing.get("id") == wanted_id or (
                    existing.get("name") == name
                    and existing.get("question") == question
                    and existing.get("evidenceRevision") == cleaned["revision"]
                ):
                    previous = existing
                    break
            checked = _learn_checked_with_followup(
                loaded,
                cleaned,
                name,
                question,
                secret_values,
                rejected=_rejected_answers(previous),
                citations=list(item.get("citations") or []),
            )
            progress.finish_unit()
            note = _prediction_note(
                cleaned, item, checked, secret_values, previous=previous, session_id=session_id
            )
            upsert_note(store, note)
            if note.get("status") == "proposed":
                covered.append(name)
            else:
                unknowns.append(f"{name}: {question}")

    store["unknowns"] = list(dict.fromkeys(unknowns))[:80]
    store["notYetAsked"] = list(dict.fromkeys(not_yet))[:80]
    store["openQuestions"] = store["notYetAsked"]
    learn_record = {
        "brief": brief,
        "route": "local",
        "revision": cleaned["revision"],
        "asked": asked,
        "sanitizerLabels": ["filtered"],
    }
    learns = [item for item in store.get("learns") or [] if isinstance(item, dict)]
    learns.append(learn_record)
    store["learns"] = learns[-8:]
    path = save_store(store, secret_values)
    accepted = [
        note
        for note in list_notes(store)
        if note.get("status") == "accepted" and note.get("evidenceRevision") == cleaned["revision"]
    ]
    proposed = [
        note
        for note in list_notes(store)
        if note.get("status") == "proposed" and note.get("evidenceRevision") == cleaned["revision"]
    ]
    document = {
        "schema": LEARN_RESULT_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "caller": request["caller"],
        "verified": False,
        "advice": True,
        "route": "local",
        "allowApi": False,
        "project": cleaned["project"],
        "projectKey": cleaned["projectKey"],
        "evidenceRevision": cleaned["revision"],
        "covered": list(dict.fromkeys(covered)),
        "unknowns": store["unknowns"],
        "notYetAsked": store["notYetAsked"],
        "notes": len(accepted),
        "proposed": len(proposed),
        "sessionId": session_id,
        "asked": asked,
        "storePath": str(path),
        "hardware": _hardware(loaded),
        "result": (
            f"Showed {len(proposed)} predictions for {cleaned['project']}. "
            f"{len(accepted)} cited notes are confirmed. "
            f"{len(store['unknowns'])} items stayed unknown."
        ),
    }
    encoded = json.dumps(document)
    if contains_secret(encoded, secret_values):
        raise AskError("Learn result still contained secret material.", "sanitize_failed")
    progress.done()
    return document


def _resolve_name(question: str, named: str, pack: dict | None, store: dict) -> tuple[str, list[str]]:
    if named:
        return named, [named]
    names = set()
    if pack:
        names.update(names_in_pack(pack))
    for note in list_notes(store):
        if note.get("name"):
            names.add(str(note["name"]))
    hits = [name for name in sorted(names) if name and name.lower() in question.lower()]
    if len(hits) == 1:
        return hits[0], hits
    if len(hits) > 1:
        exact = [name for name in hits if name.lower() == question.lower()]
        if len(exact) == 1:
            return exact[0], hits
        return "", hits
    tokens = [part.strip(" ?.,") for part in question.replace("?", " ").split() if part[:1].isupper()]
    if len(tokens) == 1:
        return tokens[0], tokens
    return "", hits


def _notes_for_kind(notes: list[dict], kind: str) -> list[dict]:
    wanted = {
        "does": {"does", "link"},
        "future": {"future"},
        "improve": {"improve"},
    }.get(kind, {"does", "link", "future", "improve"})
    current = []
    for note in notes:
        if note.get("stale"):
            continue
        correction = _correction_text(note)
        if correction:
            current.append(note)
            continue
        if note.get("status") == "accepted" and note.get("kind") in wanted:
            current.append(note)
        elif note.get("confirmed") and note.get("kind") in wanted:
            current.append(note)
    current.sort(key=lambda item: 0 if _correction_text(item) else 1)
    return current


def run_learn_ask(request: dict, config: EngineConfig | None = None) -> dict:
    loaded = _load(config)
    _require_local(loaded)
    store = load_store(request["projectKey"])
    pack = request.get("pack")
    if pack:
        pack, secrets = redact_pack(pack)
    else:
        secrets = []
        pack = {
            "schema": "adapt.learning.pack.v1",
            "project": store.get("project") or "",
            "projectKey": request["projectKey"],
            "revision": store.get("evidenceRevision") or "unknown",
            "entities": [],
            "links": [],
            "features": [],
            "docs": [],
            "domain": [],
            "tickets": [],
            "unknowns": store.get("unknowns") or [],
            "scanLimits": [],
            "partial": False,
            "citedLines": [],
        }
    if store.get("evidenceRevision") and pack.get("revision") and store.get("evidenceRevision") != pack.get("revision"):
        mark_stale(store, pack["revision"])

    kind = _question_kind(request["question"], request.get("kind") or "")
    name, matches = _resolve_name(request["question"], request.get("name") or "", pack, store)
    if len(matches) > 1 and not request.get("name"):
        return {
            "schema": LEARN_ASK_RESULT_SCHEMA,
            "ok": True,
            "engineVersion": VERSION,
            "caller": request["caller"],
            "verified": False,
            "advice": True,
            "route": "local",
            "kind": kind,
            "matches": matches,
            "result": "More than one name matched. Choose one.",
            "citations": [],
            "citedLines": [],
            "unknowns": [],
            "reused": False,
        }
    known = names_in_pack(pack)
    known.update(str(note.get("name") or "") for note in list_notes(store))
    known_lower = {item.lower() for item in known if item}
    if not name or name.lower() not in known_lower:
        return {
            "schema": LEARN_ASK_RESULT_SCHEMA,
            "ok": True,
            "engineVersion": VERSION,
            "caller": request["caller"],
            "verified": False,
            "advice": True,
            "route": "local",
            "kind": kind,
            "name": name,
            "result": "The scan never found that name. It stayed unknown.",
            "citations": [],
            "citedLines": [],
            "unknowns": ["The scan never found X."],
            "reused": False,
        }

    related = find_notes(store, name, revision=pack.get("revision"))
    usable = _notes_for_kind(related, kind)
    reused = False
    citations: list[dict] = []
    cited_lines: list[dict] = []
    unknowns: list[str] = []
    answer = ""
    route = "local"
    api_answer = None
    api_provider = None
    secret_values_early = list(secrets)

    corrections = [note for note in usable if _correction_text(note)]
    supported_notes = [
        note
        for note in usable
        if not _correction_text(note)
        and note.get("status") == "accepted"
        and (note.get("confirmed") or _note_supported(note, pack, secret_values_early))
    ]
    chosen_notes = corrections or supported_notes

    if chosen_notes:
        reused = True
        answers: list[str] = []
        seen_citations: set[tuple[str, int]] = set()
        seen_lines: set[tuple[str, int]] = set()
        for chosen in chosen_notes:
            text = _correction_text(chosen) or str(chosen.get("claim") or "")
            if text and text not in answers:
                answers.append(text)
            for citation in chosen.get("citations") or []:
                if not isinstance(citation, dict):
                    continue
                path = str(citation.get("path") or "")
                line = citation.get("line")
                if path and isinstance(line, int) and (path, line) not in seen_citations:
                    seen_citations.add((path, line))
                    citations.append({"path": path, "line": line})
            for record in _note_cited_lines(chosen, pack, secret_values_early):
                key = (record["path"], record["line"])
                if key not in seen_lines:
                    seen_lines.add(key)
                    cited_lines.append(record)
            chosen["reused"] = True
        answer = "\n".join(answers)
        if not cited_lines:
            cited_lines = _redacted_cited_lines(cited_line_records(pack, citations), secret_values_early)
    else:
        question = {
            "does": f"What does {name} do? What can a person already do with it in this project?",
            "future": f"What future does the project already name for {name}?",
            "improve": f"What cited gap would improve {name}?",
        }[kind]
        if pack.get("entities") or pack.get("links") or related:
            proposed = _student_note(loaded, pack, name, question, secrets)
            checked = _teacher_check(loaded, pack, name, question, proposed, secrets)
            if str(checked.get("claim") or "").strip():
                note = {
                    "id": note_id(request["projectKey"], name, question, pack.get("revision") or ""),
                    "name": name,
                    "kind": kind,
                    "question": question,
                    "claim": checked["claim"],
                    "citations": checked["citations"],
                    "citedLines": list(checked.get("citedLines") or []),
                    "hypothesis": checked["hypothesis"],
                    "unknown": False,
                    "status": "proposed",
                    "evidenceRevision": pack.get("revision") or store.get("evidenceRevision") or "",
                    "pinned": False,
                    "stale": False,
                    "confirmed": False,
                }
                upsert_note(store, note)
                answer = checked["claim"]
                citations = checked["citations"]
                cited_lines = list(checked.get("citedLines") or [])
            else:
                unknowns.append(f"No cited note answered {kind} for {name}.")
        else:
            unknowns.append("Nothing has been learned for this project yet.")
        if not cited_lines:
            cited_lines = _redacted_cited_lines(
                cited_line_records(pack, citations or _pack_citations_for_name(pack, name)),
                secret_values_early,
            )

    if not answer:
        if kind == "future":
            ticket_bits = [
                f"{item.get('id')} {item.get('title')}".strip()
                for item in pack.get("tickets") or []
                if name.lower() in json.dumps(item).lower()
            ]
            if ticket_bits:
                answer = "The project already names this future work: " + "; ".join(ticket_bits[:4])
                for item in pack.get("tickets") or []:
                    citations.extend(item.get("citations") or [])
                if not cited_lines:
                    cited_lines = _redacted_cited_lines(cited_line_records(pack, citations), secret_values_early)
            else:
                unknowns.append("The project recorded no ticket, roadmap, or next event for this name.")
                answer = "The future of this name stayed unknown. The project did not write a vision for it."
        elif kind == "improve":
            gaps = [item for item in (pack.get("unknowns") or []) + (store.get("unknowns") or []) if name.lower() in str(item).lower()]
            if gaps:
                answer = "Cited gaps: " + "; ".join(str(item) for item in gaps[:4])
            else:
                unknowns.append("No cited gap, unrun test, or open ticket named this improvement.")
                answer = "How to improve this name stayed unknown from the current evidence."
        else:
            unknowns.append("The scan or the learning store had no cited answer for what this name does.")
            answer = "What this name does stayed unknown."

    secret_values = find_secret_values(request["question"] + json.dumps(pack))
    secret_values.extend(secrets)
    answer = redact(answer, secret_values)

    if request["allowApi"] and (not citations or unknowns):
        remainder = redact(
            f"Question: {request['question']}\nAnswer so far: {answer}\nUnknowns: {unknowns}",
            secret_values,
        )
        try:
            api_provider, api_answer = send_sanitized(loaded, remainder, secret_values)
            route = "split"
            api_answer = redact(api_answer, secret_values)
            answer = f"{answer}\n\nAPI ({api_provider}): {api_answer}".strip()
        except ApiError as exc:
            raise AskError(str(exc), exc.code) from exc

    save_store(store, secret_values)
    document = {
        "schema": LEARN_ASK_RESULT_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "caller": request["caller"],
        "verified": False,
        "advice": True,
        "route": route,
        "kind": kind,
        "name": name,
        "result": answer,
        "citations": citations,
        "citedLines": cited_lines,
        "unknowns": list(dict.fromkeys(unknowns)),
        "reused": reused,
        "apiAnswer": api_answer,
        "apiProvider": api_provider,
        "allowApi": request["allowApi"],
    }
    if contains_secret(json.dumps(document), secret_values):
        raise AskError("Learn ask result still contained secret material.", "sanitize_failed")
    return document


def run_notes(request: dict) -> dict:
    try:
        store = load_store(request["projectKey"])
        if request["action"] == "list":
            notes = list_notes(store, request.get("sessionId") or "")
        elif request["action"] == "correct":
            if not request["id"] or not request["text"]:
                raise AskError("Correct needs a note id and the correction text.", "invalid_learn", 2)
            secrets = find_secret_values(request["text"])
            text = redact(request["text"], secrets)
            notes = [correct_note(store, request["id"], text)]
            save_store(store, secrets)
        elif request["action"] == "confirm":
            if not request["id"]:
                raise AskError("Confirm needs a note id.", "invalid_learn", 2)
            notes = [confirm_note(store, request["id"])]
            save_store(store)
        elif request["action"] == "reject":
            if not request["id"]:
                raise AskError("Reject needs a note id.", "invalid_learn", 2)
            rejected = reject_note(store, request["id"])
            if request.get("text"):
                secrets = find_secret_values(request["text"])
                text = redact(request["text"], secrets)
                rejected = correct_note(store, request["id"], text)
            else:
                secrets = []
            if int(rejected.get("retryCount") or 0) > MAX_RETRIES and not rejected.get("correction"):
                rejected["status"] = "unknown"
                rejected["reason"] = REASON_RETRY_BOUND
            save_store(store, secrets)
            notes = [rejected]
        elif request["action"] == "deletesession":
            if not request.get("sessionId"):
                raise AskError("Delete session needs a session id.", "invalid_learn", 2)
            delete_session_notes(store, request["sessionId"])
            save_store(store)
            notes = list_notes(store)
        else:
            if not request["id"]:
                raise AskError("Delete needs a note id.", "invalid_learn", 2)
            delete_note(store, request["id"])
            save_store(store)
            notes = list_notes(store)
    except StoreError as exc:
        raise AskError(str(exc), exc.code, 2) from exc
    return {
        "schema": "engine.notes.result.v1",
        "ok": True,
        "engineVersion": VERSION,
        "caller": request["caller"],
        "projectKey": request["projectKey"],
        "action": request["action"],
        "notes": notes,
        "verified": False,
    }


def learn_failure(caller: str | None, error: AskError, schema: str) -> dict:
    return {
        "schema": schema,
        "ok": False,
        "engineVersion": VERSION,
        "caller": caller,
        "verified": False,
        "advice": True,
        "error": str(error),
        "code": error.code,
    }
