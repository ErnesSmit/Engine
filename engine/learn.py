"""Cited student-teacher learning. Model weights stay unchanged."""

from __future__ import annotations

import json
import sys
from typing import Any

from engine.api import ApiError, send_sanitized
from engine.ask import AskError, SANITIZE_SYSTEM, _model_object
from engine.config import ConfigError, EngineConfig, load_config
from engine.ollama import OllamaError, chat, list_models, require_model
from engine.pack import (
    PackError,
    citations_in_pack,
    fit_learn_user,
    names_in_pack,
    pack_brief,
    pack_brief_chunks,
    parse_pack,
    redact_pack,
)
from engine.secrets import contains_secret, find_secret_values, redact
from engine.store import (
    StoreError,
    correct_note,
    delete_note,
    find_notes,
    list_notes,
    load_store,
    mark_stale,
    note_id,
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

MAX_ENTITIES = 8
MAX_LINKS = 8
MAX_QUESTIONS = 36

ENTITY_QUESTIONS = [
    "What is this entity, area, or feature?",
    "What does it declare or expose?",
    "What does it use, and what uses it?",
    "How does it link to the next named thing?",
    "What do the docs, tickets, or domain labels already say?",
    "What stayed unknown, partial, unresolved, or not run?",
    "What can a person already do with it in this project?",
    "What future does the project already name for it?",
    "What cited gap would improve it?",
]

LINK_QUESTIONS = [
    "How does this link connect the two named things?",
    "What stayed unknown about this link?",
]

STUDENT_SYSTEM = """You are Engine's local student.
Read the cited evidence pack. Answer one narrow question about one named thing.
Return one JSON object with keys: claim, citations, hypothesis, unknown.
claim is a short cited statement, or an empty string.
citations is a list of objects with path and line from the pack.
hypothesis is true when the claim is a guess.
unknown is true when the pack does not support a claim.
Do not invent citations. Do not copy secrets. Static references are not runtime proof."""

TEACHER_SYSTEM = """You are Engine's local teacher.
Check the student's note against the cited pack.
Return one JSON object with keys: keep, claim, citations, hypothesis, unknown, reason.
keep is true only when every citation is in the pack and the claim stays inside those citations.
Reject an uncited claim. Keep a missing fact as unknown.
Never treat a static reference as runtime proof.
Never treat this note as a Survey gate, a Ship pass, or a Forge sandbox match."""

QUESTION_SYSTEM = """You are Engine's local overseer answering one project question.
Use only the cited notes and the evidence pack.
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
    return {"caller": caller.strip(), "pack": pack, "reviewed": True, "allowApi": False}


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
    if action not in {"list", "correct", "delete"}:
        raise AskError("Notes action must be list, correct, or delete.", "invalid_learn", 2)
    return {
        "caller": caller.strip(),
        "projectKey": project_key.strip(),
        "action": action,
        "id": str(raw.get("id") or "").strip(),
        "text": str(raw.get("text") or "").strip(),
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
REASON_STUDENT_UNKNOWN = "student unknown"
REASON_TEACHER_KEEP = "teacher keep false"
REASON_TEACHER_JSON = "teacher JSON unusable"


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


def _learn_question_count(pack: dict) -> int:
    asked = 0
    for _entity in list(pack.get("entities") or [])[:MAX_ENTITIES]:
        for _question in ENTITY_QUESTIONS:
            if asked >= MAX_QUESTIONS:
                return asked
            asked += 1
    for _link in list(pack.get("links") or [])[:MAX_LINKS]:
        for _question in LINK_QUESTIONS:
            if asked >= MAX_QUESTIONS:
                return asked
            asked += 1
    return asked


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
        "hypothesis": False,
        "unknown": True,
        "reason": redact(reason, secret_values),
    }


def _reject_reason(
    *,
    student_json_unusable: bool,
    teacher_json_unusable: bool,
    cited: bool,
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
    return REASON_TEACHER_KEEP


def _learn_checked_for_question(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
) -> dict:
    """Student then teacher. A timeout or other chat error becomes an unknown note."""
    try:
        proposed = _student_note(config, pack, name, question, secret_values)
    except AskError as exc:
        if _is_retryable_learn_chat_error(exc):
            return _unknown_checked(secret_values)
        raise
    try:
        return _teacher_check(config, pack, name, question, proposed, secret_values)
    except AskError as exc:
        if _is_retryable_learn_chat_error(exc):
            return _unknown_checked(secret_values)
        raise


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


def _student_note(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    secret_values: list[str],
) -> dict:
    user = (
        f"Name: {name}\n"
        f"Question: {question}\n"
        f"Pack:\n{pack_brief(pack, focus=name)}"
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


def _teacher_check(
    config: EngineConfig,
    pack: dict,
    name: str,
    question: str,
    proposed: dict,
    secret_values: list[str],
) -> dict:
    user = (
        f"Name: {name}\n"
        f"Question: {question}\n"
        f"Student note:\n{json.dumps(proposed, sort_keys=True)}\n"
        f"Pack:\n{pack_brief(pack, focus=name)}"
    )
    text = _learn_chat(config, config.overseer_model, TEACHER_SYSTEM, user)
    teacher_json_unusable = False
    try:
        checked = _model_object(text, "learn_failed")
    except AskError:
        teacher_json_unusable = True
        checked = {}
    if isinstance(checked.get("citations"), list):
        citations = checked.get("citations")
    else:
        citations = proposed.get("citations")
    cleaned_citations = _model_citations(citations)
    cited = citations_in_pack(cleaned_citations, pack)
    teacher_keep = bool(checked.get("keep"))
    # Teacher keep plus pack citations is enough. A student unknown flag does not veto that.
    keep = (
        teacher_keep
        and cited
        and not teacher_json_unusable
        and not bool(proposed.get("jsonUnusable"))
    )
    claim = checked.get("claim") if isinstance(checked.get("claim"), str) else proposed.get("claim") or ""
    reason = str(checked.get("reason") or "")
    if not keep:
        reason = _reject_reason(
            student_json_unusable=bool(proposed.get("jsonUnusable")),
            teacher_json_unusable=teacher_json_unusable,
            cited=cited,
            teacher_keep=teacher_keep,
            student_unknown=bool(proposed.get("unknown")),
        )
        claim = ""
        cleaned_citations = []
    return {
        "keep": keep,
        "claim": redact(str(claim), secret_values),
        "citations": cleaned_citations if keep else [],
        "hypothesis": bool(checked.get("hypothesis") or proposed.get("hypothesis")),
        "unknown": not keep,
        "reason": redact(reason, secret_values),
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


def run_learn(request: dict, config: EngineConfig | None = None) -> dict:
    loaded = _load(config)
    _require_local(loaded)
    pack = request["pack"]
    chunk_count = len(pack_brief_chunks(pack))
    question_total = _learn_question_count(pack)
    progress = _LearnProgress(chunk_count + question_total)
    cleaned, brief, secret_values = _sanitize_pack(loaded, pack, progress)
    store = load_store(cleaned["projectKey"])
    store["project"] = cleaned["project"]
    mark_stale(store, cleaned["revision"])
    store["evidenceRevision"] = cleaned["revision"]

    asked = 0
    covered: list[str] = []
    not_yet: list[str] = []
    unknowns = list(cleaned.get("unknowns") or [])
    if cleaned.get("partial"):
        unknowns.append("The current scan is partial.")

    entities = list(cleaned.get("entities") or [])
    for entity in entities[MAX_ENTITIES:]:
        not_yet.append(str(entity.get("name") or "entity"))
    for entity in entities[:MAX_ENTITIES]:
        name = str(entity.get("name") or "")
        citations = entity.get("citations") or []
        for question in ENTITY_QUESTIONS:
            if asked >= MAX_QUESTIONS:
                not_yet.append(f"{name}: {question}")
                continue
            asked += 1
            progress.begin(f"Question {asked} of {question_total}: {name}")
            if _saved_correction(store, cleaned["projectKey"], name, question, cleaned["revision"]):
                progress.finish_unit()
                covered.append(name)
                continue
            checked = _learn_checked_for_question(loaded, cleaned, name, question, secret_values)
            progress.finish_unit()
            note = {
                "id": note_id(cleaned["projectKey"], name, question, cleaned["revision"]),
                "name": name,
                "kind": _kind_for_question(question),
                "question": question,
                "claim": checked["claim"],
                "citations": checked["citations"] or (citations if checked["keep"] else []),
                "hypothesis": checked["hypothesis"],
                "unknown": checked["unknown"],
                "status": "accepted" if checked["keep"] else "unknown",
                "reason": checked.get("reason") or "",
                "evidenceRevision": cleaned["revision"],
                "pinned": False,
                "stale": False,
            }
            if checked["keep"] and citations_in_pack(note["citations"], cleaned):
                upsert_note(store, note)
                covered.append(name)
            else:
                unknowns.append(f"{name}: {question}")
                note["claim"] = ""
                note["citations"] = []
                note["status"] = "unknown"
                note["reason"] = checked.get("reason") or note.get("reason") or REASON_TEACHER_KEEP
                upsert_note(store, note)

    links = list(cleaned.get("links") or [])
    for link in links[MAX_LINKS:]:
        not_yet.append(f"{link.get('from')} -> {link.get('to')}")
    for link in links[:MAX_LINKS]:
        name = f"{link.get('from')} -> {link.get('to')}"
        for question in LINK_QUESTIONS:
            if asked >= MAX_QUESTIONS:
                not_yet.append(f"{name}: {question}")
                continue
            asked += 1
            progress.begin(f"Question {asked} of {question_total}: {name}")
            if _saved_correction(store, cleaned["projectKey"], name, question, cleaned["revision"]):
                progress.finish_unit()
                covered.append(name)
                continue
            checked = _learn_checked_for_question(loaded, cleaned, name, question, secret_values)
            progress.finish_unit()
            note = {
                "id": note_id(cleaned["projectKey"], name, question, cleaned["revision"]),
                "name": name,
                "kind": "link",
                "question": question,
                "claim": checked["claim"],
                "citations": checked["citations"] or (link.get("citations") if checked["keep"] else []),
                "hypothesis": checked["hypothesis"],
                "unknown": checked["unknown"],
                "status": "accepted" if checked["keep"] else "unknown",
                "reason": checked.get("reason") or "",
                "evidenceRevision": cleaned["revision"],
                "pinned": False,
                "stale": False,
            }
            if checked["keep"] and citations_in_pack(note["citations"] or [], cleaned):
                upsert_note(store, note)
                covered.append(name)
            else:
                unknowns.append(f"{name}: {question}")
                note["claim"] = ""
                note["citations"] = []
                note["status"] = "unknown"
                note["reason"] = checked.get("reason") or note.get("reason") or REASON_TEACHER_KEEP
                upsert_note(store, note)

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
        "storePath": str(path),
        "hardware": _hardware(loaded),
        "result": (
            f"Learned {len(accepted)} cited notes for {cleaned['project']}. "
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
            "unknowns": ["The scan never found X."],
            "reused": False,
        }

    related = find_notes(store, name, revision=pack.get("revision"))
    usable = _notes_for_kind(related, kind)
    reused = False
    citations: list[dict] = []
    unknowns: list[str] = []
    answer = ""
    route = "local"
    api_answer = None
    api_provider = None

    if usable:
        reused = True
        chosen = usable[0]
        if chosen.get("correction"):
            answer = str(chosen["correction"])
        else:
            answer = str(chosen.get("claim") or "")
        citations = list(chosen.get("citations") or [])
        store_note = chosen
        store_note["reused"] = True
    else:
        question = {
            "does": f"What does {name} do? What can a person already do with it in this project?",
            "future": f"What future does the project already name for {name}?",
            "improve": f"What cited gap would improve {name}?",
        }[kind]
        if pack.get("entities") or pack.get("links") or related:
            proposed = _student_note(loaded, pack, name, question, secrets)
            checked = _teacher_check(loaded, pack, name, question, proposed, secrets)
            if checked["keep"]:
                note = {
                    "id": note_id(request["projectKey"], name, question, pack.get("revision") or ""),
                    "name": name,
                    "kind": kind,
                    "question": question,
                    "claim": checked["claim"],
                    "citations": checked["citations"],
                    "hypothesis": checked["hypothesis"],
                    "unknown": False,
                    "status": "accepted",
                    "evidenceRevision": pack.get("revision") or store.get("evidenceRevision") or "",
                    "pinned": False,
                    "stale": False,
                }
                upsert_note(store, note)
                answer = checked["claim"]
                citations = checked["citations"]
            else:
                unknowns.append(f"No cited note answered {kind} for {name}.")
        else:
            unknowns.append("Nothing has been learned for this project yet.")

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
            notes = list_notes(store)
        elif request["action"] == "correct":
            if not request["id"] or not request["text"]:
                raise AskError("Correct needs a note id and the correction text.", "invalid_learn", 2)
            secrets = find_secret_values(request["text"])
            text = redact(request["text"], secrets)
            notes = [correct_note(store, request["id"], text)]
            save_store(store, secrets)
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
