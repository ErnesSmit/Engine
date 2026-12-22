"""One Engine ask: sanitize, oversee, local or API, combine, return."""

from __future__ import annotations

from typing import Any

from engine.api import ApiError, send_sanitized
from engine.config import ConfigError, EngineConfig, load_config
from engine.jsonutil import parse_object
from engine.ollama import OllamaError, chat
from engine.secrets import contains_secret, find_secret_values, redact
from engine.version import VERSION

ASK_SCHEMA = "engine.ask.v1"
RESULT_SCHEMA = "engine.result.v1"

SANITIZE_SYSTEM = """You are Engine's local sanitizer.
Read the caller payload. Return one JSON object with keys:
asked, private, secrets, filteredBrief, missing.
asked is a short statement of the request.
private is true when the work should stay on this machine.
secrets is a list of labels only, never secret values.
filteredBrief is the payload rewritten without secret values.
missing is a list of facts the caller did not supply.
Do not copy passwords, tokens, or keys into the JSON."""

ROUTE_SYSTEM = """You are Engine's local overseer.
Read the sanitized brief. Return one JSON object with keys:
route, reason, localTask, apiRemainder.
route is local, api, or split.
Use local for short, mechanical, private, or already clear work.
Use api only when a larger model is needed and the remainder has no secrets.
Use split when part of the work is private and a filtered remainder still needs a larger model.
localTask is the work that stays on this machine.
apiRemainder is the filtered text that may leave, or an empty string."""

LOCAL_SYSTEM = """You are Engine's local overseer finishing work on this machine.
Use only the sanitized brief. Do not invent secrets. Reply with the answer text."""

COMBINE_SYSTEM = """You are Engine's local overseer combining answers for one ask.
Return one JSON object with keys: result, disagreement.
result is the combined answer for the caller.
disagreement is null when the sides agree or only one side answered.
If both a local answer and an API answer exist, name both and any disagreement.
The result is unverified advice."""


class AskError(Exception):
    def __init__(self, message: str, code: str, status: int = 1):
        super().__init__(message)
        self.code = code
        self.status = status


def _bool_flag(data: dict, *keys: str) -> bool:
    for key in keys:
        if key in data:
            value = data[key]
            if isinstance(value, bool):
                return value
            raise AskError(f"{key} must be a boolean.", "invalid_ask", 2)
    return False


def parse_ask(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise AskError("Ask must be a JSON object.", "invalid_ask", 2)
    schema = raw.get("schema")
    if schema is not None and schema != ASK_SCHEMA:
        raise AskError(f"Ask schema must be {ASK_SCHEMA}.", "invalid_ask", 2)
    caller = raw.get("caller")
    payload = raw.get("payload")
    if not isinstance(caller, str) or not caller.strip():
        raise AskError("Ask field caller is required.", "invalid_ask", 2)
    if not isinstance(payload, str) or not payload.strip():
        raise AskError("Ask field payload is required.", "invalid_ask", 2)
    return {
        "caller": caller.strip(),
        "payload": payload,
        "allowApi": _bool_flag(raw, "allowApi", "allow_api"),
    }


def _result(
    *,
    ok: bool,
    caller: str | None,
    error: str | None = None,
    code: str | None = None,
    route: str | None = None,
    result: str | None = None,
    local_answer: str | None = None,
    api_answer: str | None = None,
    api_provider: str | None = None,
    disagreement: str | None = None,
    brief: str | None = None,
) -> dict:
    document = {
        "schema": RESULT_SCHEMA,
        "ok": ok,
        "engineVersion": VERSION,
        "caller": caller,
        "verified": False,
        "advice": True,
        "route": route,
        "result": result,
        "localAnswer": local_answer,
        "apiAnswer": api_answer,
        "apiProvider": api_provider,
        "disagreement": disagreement,
        "brief": brief,
        "error": error,
        "code": code,
    }
    return document


def _model_object(text: str, code: str) -> dict:
    try:
        return parse_object(text)
    except (ValueError, Exception) as exc:
        raise AskError("Local model did not return usable JSON.", code) from exc


def run_ask(ask: dict, config: EngineConfig | None = None) -> dict:
    caller = ask["caller"]
    payload = ask["payload"]
    allow_api = ask["allowApi"]
    try:
        loaded = config or load_config()
    except ConfigError as exc:
        raise AskError(str(exc), "config_error", 1) from exc

    secret_values = find_secret_values(payload)

    try:
        sanitize_text = chat(
            loaded,
            loaded.sanitizer_model,
            SANITIZE_SYSTEM,
            payload,
            json_mode=True,
        )
    except OllamaError as exc:
        raise AskError(str(exc), exc.code) from exc

    sanitized = _model_object(sanitize_text, "sanitize_failed")
    filtered = sanitized.get("filteredBrief")
    if not isinstance(filtered, str) or not filtered.strip():
        filtered = payload
    brief = redact(filtered, secret_values)
    brief = redact(brief, secret_values)
    if contains_secret(brief, secret_values):
        brief = redact(payload, secret_values)
    asked = sanitized.get("asked") if isinstance(sanitized.get("asked"), str) else brief
    asked = redact(asked, secret_values)
    private = bool(sanitized.get("private"))

    route_user = (
        f"Caller: {caller}\n"
        f"API send allowed: {str(allow_api).lower()}\n"
        f"Private: {str(private).lower()}\n"
        f"Asked: {asked}\n"
        f"Brief:\n{brief}"
    )
    try:
        route_text = chat(
            loaded,
            loaded.overseer_model,
            ROUTE_SYSTEM,
            route_user,
            json_mode=True,
        )
    except OllamaError as exc:
        raise AskError(str(exc), exc.code) from exc

    routed = _model_object(route_text, "oversee_failed")
    route = str(routed.get("route") or "local").strip().lower()
    if route not in {"local", "api", "split"}:
        route = "local"
    local_task = routed.get("localTask") if isinstance(routed.get("localTask"), str) else brief
    remainder = routed.get("apiRemainder") if isinstance(routed.get("apiRemainder"), str) else brief
    local_task = redact(local_task, secret_values)
    remainder = redact(remainder or brief, secret_values)
    if not allow_api:
        route = "local"
    elif private and route == "api":
        # Private work stays on the machine. A split may still send a filtered remainder.
        route = "split" if remainder.strip() else "local"

    local_answer = None
    api_answer = None
    api_provider = None

    if route in {"local", "split"}:
        try:
            local_answer = chat(
                loaded,
                loaded.overseer_model,
                LOCAL_SYSTEM,
                f"Task:\n{local_task}\n\nBrief:\n{brief}",
                json_mode=False,
            )
        except OllamaError as exc:
            raise AskError(str(exc), exc.code) from exc
        local_answer = redact(local_answer, secret_values)

    if route in {"api", "split"}:
        if not allow_api:
            raise AskError("API send was not allowed for this ask.", "api_not_allowed")
        try:
            api_provider, api_answer = send_sanitized(loaded, remainder, secret_values)
        except ApiError as exc:
            raise AskError(str(exc), exc.code) from exc
        api_answer = redact(api_answer, secret_values)

    combine_user = (
        f"Route: {route}\n"
        f"Brief:\n{brief}\n\n"
        f"Local answer:\n{local_answer or ''}\n\n"
        f"API provider: {api_provider or ''}\n"
        f"API answer:\n{api_answer or ''}"
    )
    try:
        combine_text = chat(
            loaded,
            loaded.overseer_model,
            COMBINE_SYSTEM,
            combine_user,
            json_mode=True,
        )
    except OllamaError as exc:
        raise AskError(str(exc), exc.code) from exc
    combined = _model_object(combine_text, "combine_failed")
    result_text = combined.get("result")
    if not isinstance(result_text, str) or not result_text.strip():
        result_text = local_answer or api_answer or ""
    result_text = redact(result_text, secret_values)
    disagreement = combined.get("disagreement")
    if disagreement is not None and not isinstance(disagreement, str):
        disagreement = str(disagreement)
    if local_answer and api_answer and not disagreement and local_answer.strip() != api_answer.strip():
        disagreement = "Local and API answers differed."
    if local_answer and api_answer:
        if local_answer.strip() not in result_text or api_answer.strip() not in result_text:
            result_text = (
                f"{result_text}\n\nLocal: {local_answer}\nAPI ({api_provider}): {api_answer}"
            ).strip()

    return _result(
        ok=True,
        caller=caller,
        route=route,
        result=result_text,
        local_answer=local_answer,
        api_answer=api_answer,
        api_provider=api_provider,
        disagreement=disagreement,
        brief=brief,
    )


def failure_document(caller: str | None, error: AskError) -> dict:
    return _result(ok=False, caller=caller, error=str(error), code=error.code)
