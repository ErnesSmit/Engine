"""Project learning store. Lives beside Engine config, outside the project and Git."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from engine.config import default_config_path
from engine.secrets import contains_secret, redact

STORE_SCHEMA = "engine.learning.store.v1"
NOTE_LIMIT = 80
PROJECT_KEY = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


class StoreError(Exception):
    def __init__(self, message: str, code: str = "store_error"):
        super().__init__(message)
        self.code = code


def learning_root() -> Path:
    override = os.environ.get("ENGINE_LEARNING", "").strip()
    if override:
        return Path(override)
    return default_config_path().parent / "learning"


def project_dir(project_key: str) -> Path:
    key = (project_key or "").strip()
    if not PROJECT_KEY.match(key):
        raise StoreError("Project key is missing or not a safe local name.", "invalid_learn")
    return learning_root() / key


def store_path(project_key: str) -> Path:
    return project_dir(project_key) / "store.json"


def empty_store(project_key: str, project: str = "") -> dict:
    return {
        "schema": STORE_SCHEMA,
        "projectKey": project_key,
        "project": project,
        "evidenceRevision": "",
        "notes": [],
        "openQuestions": [],
        "unknowns": [],
        "notYetAsked": [],
        "learns": [],
    }


def load_store(project_key: str) -> dict:
    path = store_path(project_key)
    if not path.is_file():
        return empty_store(project_key)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"Learning store could not be read: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != STORE_SCHEMA:
        raise StoreError("Learning store schema is not usable.", "store_error")
    raw.setdefault("notes", [])
    raw.setdefault("openQuestions", [])
    raw.setdefault("unknowns", [])
    raw.setdefault("notYetAsked", [])
    raw.setdefault("learns", [])
    return raw


def save_store(store: dict, secret_values: list[str] | None = None) -> Path:
    project_key = str(store.get("projectKey") or "")
    path = store_path(project_key)
    encoded = json.dumps(store, indent=2, sort_keys=True) + "\n"
    encoded = redact(encoded, secret_values)
    if contains_secret(encoded, secret_values or []):
        raise StoreError("Learning store still contained secret material.", "sanitize_failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path


def note_id(project_key: str, name: str, question: str, revision: str) -> str:
    payload = f"{project_key}\n{name}\n{question}\n{revision}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def mark_stale(store: dict, revision: str) -> None:
    if not revision:
        return
    current = str(store.get("evidenceRevision") or "")
    if current and current != revision:
        for note in store.get("notes") or []:
            if isinstance(note, dict) and not note.get("pinned") and not note.get("correction"):
                note["stale"] = True
                note["status"] = "stale"


def bound_notes(store: dict) -> None:
    notes = [note for note in store.get("notes") or [] if isinstance(note, dict)]
    if len(notes) <= NOTE_LIMIT:
        store["notes"] = notes
        return
    pinned = [
        note
        for note in notes
        if note.get("pinned") or note.get("correction") or note.get("rejectedAnswers")
    ]
    others = [
        note
        for note in notes
        if not (note.get("pinned") or note.get("correction") or note.get("rejectedAnswers"))
    ]
    others.sort(key=lambda item: float(item.get("updatedAt") or item.get("createdAt") or 0))
    keep_others = max(0, NOTE_LIMIT - len(pinned))
    kept = pinned + others[-keep_others:] if keep_others else pinned[:NOTE_LIMIT]
    store["notes"] = kept


def upsert_note(store: dict, note: dict) -> dict:
    notes = [item for item in store.get("notes") or [] if isinstance(item, dict)]
    existing = None
    for item in notes:
        if item.get("id") == note.get("id"):
            existing = item
            break
        if (
            item.get("name") == note.get("name")
            and item.get("question") == note.get("question")
            and item.get("evidenceRevision") == note.get("evidenceRevision")
            and not item.get("correction")
        ):
            existing = item
            break
    now = time.time()
    if existing is None:
        note.setdefault("createdAt", now)
        note["updatedAt"] = now
        notes.append(note)
        store["notes"] = notes
        bound_notes(store)
        return note
    if existing.get("correction") or existing.get("pinned"):
        existing["updatedAt"] = now
        return existing
    if (
        existing.get("status") == "accepted"
        and existing.get("citations")
        and note.get("status") != "accepted"
        and existing.get("evidenceRevision") == note.get("evidenceRevision")
    ):
        existing["updatedAt"] = now
        return existing
    existing.update(note)
    existing["updatedAt"] = now
    store["notes"] = notes
    bound_notes(store)
    return existing


def find_notes(store: dict, name: str, kind: str | None = None, revision: str | None = None) -> list[dict]:
    wanted = (name or "").strip().lower()
    found: list[dict] = []
    for note in store.get("notes") or []:
        if not isinstance(note, dict):
            continue
        note_name = str(note.get("name") or "").strip().lower()
        if wanted and note_name != wanted and wanted not in note_name:
            continue
        if kind and note.get("kind") != kind:
            continue
        if revision and note.get("evidenceRevision") not in {None, "", revision} and not note.get("correction"):
            if note.get("stale"):
                continue
        found.append(note)
    return found


def list_notes(store: dict, session_id: str = "") -> list[dict]:
    notes = [note for note in store.get("notes") or [] if isinstance(note, dict)]
    wanted = (session_id or "").strip()
    if not wanted:
        return notes
    return [note for note in notes if str(note.get("sessionId") or "") == wanted]


def correct_note(store: dict, note_id_value: str, text: str) -> dict:
    for note in store.get("notes") or []:
        if isinstance(note, dict) and note.get("id") == note_id_value:
            note["correction"] = text
            note["pinned"] = True
            note["updatedAt"] = time.time()
            return note
    raise StoreError("No note matched that id.", "missing_note")


def confirm_note(store: dict, note_id_value: str) -> dict:
    for note in store.get("notes") or []:
        if isinstance(note, dict) and note.get("id") == note_id_value:
            claim = str(note.get("claim") or "").strip()
            if not claim:
                raise StoreError("Confirm needs the shown answer.", "invalid_learn")
            note["status"] = "accepted"
            note["unknown"] = False
            note["confirmed"] = True
            note["updatedAt"] = time.time()
            return note
    raise StoreError("No note matched that id.", "missing_note")


def reject_note(store: dict, note_id_value: str) -> dict:
    for note in store.get("notes") or []:
        if isinstance(note, dict) and note.get("id") == note_id_value:
            claim = str(note.get("claim") or "").strip()
            rejected = [str(item).strip() for item in (note.get("rejectedAnswers") or []) if str(item).strip()]
            if claim and claim not in rejected:
                rejected.append(claim)
            note["rejectedAnswers"] = rejected
            note["retryCount"] = int(note.get("retryCount") or 0) + 1
            note["status"] = "rejected"
            note["unknown"] = True
            note["confirmed"] = False
            note["updatedAt"] = time.time()
            return note
    raise StoreError("No note matched that id.", "missing_note")


def delete_note(store: dict, note_id_value: str) -> None:
    notes = [note for note in store.get("notes") or [] if isinstance(note, dict)]
    kept = [note for note in notes if note.get("id") != note_id_value]
    if len(kept) == len(notes):
        raise StoreError("No note matched that id.", "missing_note")
    store["notes"] = kept


def delete_session_notes(store: dict, session_id: str) -> int:
    wanted = (session_id or "").strip()
    if not wanted:
        raise StoreError("Delete session needs a session id.", "invalid_learn")
    notes = [note for note in store.get("notes") or [] if isinstance(note, dict)]
    kept = [note for note in notes if str(note.get("sessionId") or "") != wanted]
    removed = len(notes) - len(kept)
    store["notes"] = kept
    return removed
