"""Ollama client for the user-chosen sanitizer and overseer. Loopback only."""

from __future__ import annotations

from engine.config import EngineConfig
from engine.httpjson import HttpError, get_json, post_json

# Per /api/chat wait. 120s ended a slow local Qwen Learn chat on Windows
# (qwen3:0.6b sanitizer, qwen3.5:2b overseer, Ollama 0.40.25). 300s covers
# cold load plus JSON generation on a 0.6B/2B tag while still bounding a stuck call.
CHAT_TIMEOUT = 300.0


class OllamaError(Exception):
    def __init__(self, message: str, code: str = "ollama_error"):
        super().__init__(message)
        self.code = code


def _model_names(tags: dict) -> set[str]:
    names: set[str] = set()
    for item in tags.get("models") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        model = str(item.get("model") or "").strip()
        if name:
            names.add(name)
            names.add(name.split(":")[0])
        if model:
            names.add(model)
            names.add(model.split(":")[0])
    return names


def _installed(tags: dict, model: str) -> bool:
    names = _model_names(tags)
    if model in names or f"{model}:latest" in names:
        return True
    if model.endswith(":latest") and model[: -len(":latest")] in names:
        return True
    if ":" not in model:
        return any(name == model or name.startswith(f"{model}:") for name in names)
    return False


def list_models(ollama_url: str) -> list[dict]:
    url = f"{ollama_url.rstrip('/')}/api/tags"
    try:
        tags = get_json(url)
    except HttpError as exc:
        raise OllamaError(
            f"Ollama is not reachable at {ollama_url}.",
            code="ollama_unreachable",
        ) from exc
    models: list[dict] = []
    seen: set[str] = set()
    for item in tags.get("models") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        size = item.get("size")
        models.append(
            {
                "name": name,
                "size": size if isinstance(size, int) else None,
            }
        )
    return models


def model_installed(ollama_url: str, model: str) -> bool:
    url = f"{ollama_url.rstrip('/')}/api/tags"
    try:
        tags = get_json(url)
    except HttpError as exc:
        raise OllamaError(
            f"Ollama is not reachable at {ollama_url}.",
            code="ollama_unreachable",
        ) from exc
    return _installed(tags, model)


def require_model(config: EngineConfig, model: str) -> None:
    url = f"{config.ollama_url}/api/tags"
    try:
        tags = get_json(url)
    except HttpError as exc:
        raise OllamaError(
            f"Ollama is not reachable at {config.ollama_url}.",
            code="ollama_unreachable",
        ) from exc
    if not _installed(tags, model):
        raise OllamaError(
            f"Local Ollama model {model} is missing. Engine does not fall back to an API model.",
            code="missing_local_model",
        )


def _ollama_error_message(exc: HttpError) -> str:
    message = str(exc)
    detail = (exc.body or "").strip()
    if detail:
        return f"{message}: {detail}"
    return message


def chat(
    config: EngineConfig,
    model: str,
    system: str,
    user: str,
    json_mode: bool = False,
    think: bool | None = None,
) -> str:
    require_model(config, model)
    payload: dict = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        payload["format"] = "json"
    if think is not None:
        payload["think"] = bool(think)
    try:
        response = post_json(f"{config.ollama_url}/api/chat", payload, timeout=CHAT_TIMEOUT)
    except HttpError as exc:
        body = (exc.body or "").lower()
        if exc.status == 404 or "not found" in body:
            raise OllamaError(
                f"Local Ollama model {model} is missing. Engine does not fall back to an API model.",
                code="missing_local_model",
            ) from exc
        raise OllamaError(_ollama_error_message(exc), code="ollama_error") from exc
    message = response.get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise OllamaError("Ollama returned an empty answer.", code="ollama_error")
    return content
