"""Engine setup status, model list, preview, and config write. Keys stay out."""

from __future__ import annotations

import json
from pathlib import Path

from engine.config import (
    DEFAULT_OLLAMA_URL,
    ConfigError,
    EngineConfig,
    config_to_document,
    default_config_path,
    load_config,
    parse_config_document,
    read_config_text,
    write_config,
)
from engine.ollama import OllamaError, list_models, model_installed
from engine.version import VERSION

SETUP_SCHEMA = "engine.setup.v1"
MODELS_SCHEMA = "engine.models.v1"
PREVIEW_SCHEMA = "engine.config.preview.v1"
WRITE_SCHEMA = "engine.config.write.v1"


def _loopback_url(raw_url: str | None) -> str:
    url = (raw_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    return url or DEFAULT_OLLAMA_URL


def _ollama_status(ollama_url: str) -> dict:
    try:
        models = list_models(ollama_url)
        return {"url": ollama_url, "reachable": True, "models": models}
    except OllamaError:
        return {"url": ollama_url, "reachable": False, "models": []}


def _public_config(config: EngineConfig) -> dict:
    return config_to_document(config)


def _api_key_present(config: EngineConfig | None) -> tuple[str | None, bool]:
    if config is None or config.api is None or not config.api.api_key_env:
        return None, False
    return config.api.api_key_env, bool(config.api.credential())


def _strategy_needs_api(config: EngineConfig) -> bool:
    if config.strategy == "hybrid":
        return True
    if config.strategy == "multi-model" and config.api is not None:
        return True
    return config.api is not None and config.strategy != "local-only"


def status_document() -> dict:
    path = default_config_path()
    reasons: list[str] = []
    config: EngineConfig | None = None
    raw_text = None
    try:
        raw_text = read_config_text(path)
    except OSError as exc:
        reasons.append("invalid_config")
        raw_text = None
        _ = exc

    if raw_text is None and not path.is_file():
        reasons.append("missing_config")
    elif raw_text is not None and not raw_text.strip():
        reasons.append("empty_config")
    elif raw_text is not None:
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError:
            reasons.append("invalid_config")
            raw = None
        if raw is not None:
            if not isinstance(raw, dict):
                reasons.append("invalid_config")
            else:
                if not str(raw.get("sanitizerModel") or "").strip():
                    reasons.append("missing_sanitizer")
                if not str(raw.get("overseerModel") or "").strip():
                    reasons.append("missing_overseer")
                if "ollamaUrl" not in raw or not str(raw.get("ollamaUrl") or "").strip():
                    reasons.append("ollama_url_missing")
                try:
                    config = parse_config_document(raw, path)
                except ConfigError as exc:
                    message = str(exc).lower()
                    if "loopback" in message:
                        reasons.append("ollama_not_loopback")
                    elif "secret" in message or "environment variable" in message:
                        reasons.append("invalid_config")
                    elif "api" in message:
                        reasons.append("incomplete_api")
                    elif "sanitizermodel" in message.replace(" ", ""):
                        if "missing_sanitizer" not in reasons:
                            reasons.append("missing_sanitizer")
                    elif "overseermodel" in message.replace(" ", ""):
                        if "missing_overseer" not in reasons:
                            reasons.append("missing_overseer")
                    else:
                        reasons.append("invalid_config")

    ollama_url = _loopback_url(config.ollama_url if config else None)
    ollama = _ollama_status(ollama_url)
    if config is not None:
        named = [config.sanitizer_model, config.overseer_model, *config.worker_models]
        if not ollama["reachable"]:
            reasons.append("ollama_unreachable")
        else:
            for tag in named:
                try:
                    if not model_installed(ollama_url, tag):
                        reasons.append("missing_local_model")
                        break
                except OllamaError:
                    reasons.append("ollama_unreachable")
                    break
        if _strategy_needs_api(config):
            if config.api is None:
                reasons.append("incomplete_api")
            elif not config.api.api_key_env:
                reasons.append("incomplete_api")
            elif not config.api.credential():
                reasons.append("missing_api_key")

    env_name, present = _api_key_present(config)
    unique_reasons = list(dict.fromkeys(reasons))
    return {
        "schema": SETUP_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "needed": bool(unique_reasons),
        "reasons": unique_reasons,
        "configPath": str(path),
        "config": _public_config(config) if config is not None else None,
        "ollama": ollama,
        "apiKeyEnv": env_name,
        "apiKeyPresent": present,
    }


def models_document() -> dict:
    path = default_config_path()
    ollama_url = DEFAULT_OLLAMA_URL
    if path.is_file():
        try:
            config = load_config(path)
            ollama_url = config.ollama_url
        except (ConfigError, OSError, json.JSONDecodeError):
            ollama_url = DEFAULT_OLLAMA_URL
    ollama = _ollama_status(ollama_url)
    named: set[str] = set()
    if path.is_file():
        try:
            config = load_config(path)
            named = {config.sanitizer_model, config.overseer_model, *config.worker_models}
        except (ConfigError, OSError, json.JSONDecodeError):
            named = set()
    models = []
    for item in ollama["models"]:
        models.append(
            {
                "name": item["name"],
                "size": item["size"],
                "namedInConfig": item["name"] in named or item["name"].split(":")[0] in named,
            }
        )
    return {
        "schema": MODELS_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "ollamaUrl": ollama_url,
        "reachable": ollama["reachable"],
        "models": models,
    }


def _parse_proposed(raw: object) -> EngineConfig:
    return parse_config_document(raw, default_config_path())


def preview_document(raw: object) -> dict:
    config = _parse_proposed(raw)
    env_name, present = _api_key_present(config)
    return {
        "schema": PREVIEW_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "configPath": str(config.path),
        "config": _public_config(config),
        "apiKeyEnv": env_name,
        "apiKeyPresent": present,
        "wrote": False,
    }


def write_document(raw: object) -> dict:
    config = _parse_proposed(raw)
    write_config(config)
    env_name, present = _api_key_present(config)
    return {
        "schema": WRITE_SCHEMA,
        "ok": True,
        "engineVersion": VERSION,
        "configPath": str(config.path),
        "config": _public_config(config),
        "apiKeyEnv": env_name,
        "apiKeyPresent": present,
        "wrote": True,
    }


def failure_document(schema: str, message: str, code: str = "config_error") -> dict:
    return {
        "schema": schema,
        "ok": False,
        "engineVersion": VERSION,
        "code": code,
        "error": message,
    }
