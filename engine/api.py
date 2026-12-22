"""API send to the provider named in Engine config. No hardcoded destination."""

from __future__ import annotations

from engine.config import ApiConfig, EngineConfig
from engine.httpjson import HttpError, post_json
from engine.secrets import contains_secret, redact


class ApiError(Exception):
    def __init__(self, message: str, code: str = "api_error"):
        super().__init__(message)
        self.code = code


def _headers(api: ApiConfig) -> dict[str, str]:
    headers: dict[str, str] = {}
    credential = api.credential()
    if api.api_key_env and not credential:
        raise ApiError(
            f"API credential {api.api_key_env} is missing. Engine does not invent another provider.",
            code="missing_api_credential",
        )
    if api.protocol == "openai-chat":
        if credential:
            headers["Authorization"] = f"Bearer {credential}"
    elif api.protocol == "anthropic-messages":
        headers["anthropic-version"] = "2023-06-01"
        if credential:
            headers["x-api-key"] = credential
    return headers


def _payload(api: ApiConfig, prompt: str) -> dict:
    if api.protocol == "openai-chat":
        return {
            "model": api.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer the sanitized brief. Do not ask for secrets.",
                },
                {"role": "user", "content": prompt},
            ],
        }
    return {
        "model": api.model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }


def _read_answer(api: ApiConfig, response: dict) -> str:
    if api.protocol == "openai-chat":
        choices = response.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str) and content.strip():
                return content
    content = response.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            return first["text"]
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    raise ApiError("API response did not contain an answer.", code="api_error")


def send_sanitized(
    config: EngineConfig,
    remainder: str,
    secret_values: list[str],
) -> tuple[str, str]:
    api = config.api
    if api is None:
        raise ApiError(
            "No API provider is named in Engine config. Engine does not pick a provider.",
            code="missing_api_config",
        )
    cleaned = redact(remainder, secret_values)
    if contains_secret(cleaned, secret_values):
        raise ApiError(
            "Sanitized remainder still contained secret material. The API send was refused.",
            code="sanitize_failed",
        )
    try:
        response = post_json(api.url, _payload(api, cleaned), headers=_headers(api), timeout=120.0)
    except ApiError:
        raise
    except HttpError as exc:
        raise ApiError(
            f"API provider {api.provider} failed. Engine does not fall back to another provider.",
            code="api_error",
        ) from exc
    return api.provider, _read_answer(api, response)
