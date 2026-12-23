"""Engine config. The user names local models and the API provider."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from engine.secrets import contains_secret


class ConfigError(Exception):
    """Config is missing or cannot be used."""


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_API_PROTOCOLS = {"openai-chat", "anthropic-messages"}
ALLOWED_STRATEGIES = {"local-only", "hybrid", "multi-model"}
SECRET_FIELD_NAMES = {
    "apikey",
    "api_key",
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "authorization",
    "bearer",
}
ALLOWED_CONFIG_FIELDS = {
    "ollamaUrl",
    "sanitizerModel",
    "overseerModel",
    "api",
    "strategy",
    "workerModels",
}
ALLOWED_API_FIELDS = {"provider", "url", "model", "protocol", "apiKeyEnv"}


def default_config_path() -> Path:
    override = os.environ.get("ENGINE_CONFIG", "").strip()
    if override:
        return Path(override)
    home = os.environ.get("ENGINE_HOME", "").strip()
    if home:
        return Path(home) / "config.json"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Engine" / "config.json"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / "engine" / "config.json"
    return Path.home() / ".config" / "engine" / "config.json"


def _host_is_loopback(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def _reject_remote_ollama_model(name: str, field: str) -> None:
    lowered = name.lower()
    if "://" in name or lowered.endswith(":cloud") or ":cloud:" in lowered:
        raise ConfigError(
            f"{field} must be a local Ollama tag. Remote or cloud-named tags are refused."
        )


@dataclass(frozen=True)
class ApiConfig:
    provider: str
    url: str
    model: str
    api_key_env: str
    protocol: str

    def credential(self) -> str | None:
        if not self.api_key_env:
            return None
        value = os.environ.get(self.api_key_env, "")
        return value if value else None


@dataclass(frozen=True)
class EngineConfig:
    path: Path
    ollama_url: str
    sanitizer_model: str
    overseer_model: str
    api: ApiConfig | None
    strategy: str | None = None
    worker_models: tuple[str, ...] = ()


def _require_text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Config field {key} is required.")
    return value.strip()


def _field_looks_secret(name: str) -> bool:
    lowered = name.replace("-", "").replace("_", "").lower()
    return lowered in SECRET_FIELD_NAMES or name.lower() in SECRET_FIELD_NAMES


def _reject_secret_fields(data: dict, where: str) -> None:
    for key, value in data.items():
        if _field_looks_secret(str(key)):
            raise ConfigError(
                f"{where} must not include {key}. Put the API credential in an environment variable."
            )
        if isinstance(value, str) and contains_secret(value, []):
            raise ConfigError(
                f"{where} must not store a secret value. Put the API credential in an environment variable."
            )
        if isinstance(value, dict):
            _reject_secret_fields(value, f"{where}.{key}")


def _parse_workers(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("Config field workerModels must be a list of local Ollama tags.")
    workers: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"workerModels[{index}] must be a local Ollama tag.")
        tag = item.strip()
        _reject_remote_ollama_model(tag, "workerModels")
        if tag in seen:
            continue
        seen.add(tag)
        workers.append(tag)
    return tuple(workers)


def parse_config_document(raw: object, path: Path) -> EngineConfig:
    if not isinstance(raw, dict):
        raise ConfigError("Engine config must be a JSON object.")
    _reject_secret_fields(raw, "Engine config")

    ollama_raw = raw.get("ollamaUrl")
    ollama_url = str(ollama_raw or DEFAULT_OLLAMA_URL).strip()
    if not _host_is_loopback(ollama_url):
        raise ConfigError("ollamaUrl must stay on loopback. Engine local models run on this machine.")

    sanitizer = _require_text(raw, "sanitizerModel")
    overseer = _require_text(raw, "overseerModel")
    _reject_remote_ollama_model(sanitizer, "sanitizerModel")
    _reject_remote_ollama_model(overseer, "overseerModel")

    strategy = None
    if "strategy" in raw and raw.get("strategy") not in (None, ""):
        strategy_value = raw.get("strategy")
        if not isinstance(strategy_value, str) or strategy_value.strip() not in ALLOWED_STRATEGIES:
            raise ConfigError("strategy must be local-only, hybrid, or multi-model.")
        strategy = strategy_value.strip()

    workers = _parse_workers(raw.get("workerModels"))

    api = None
    api_raw = raw.get("api")
    if api_raw is not None:
        if not isinstance(api_raw, dict):
            raise ConfigError("Config field api must be an object.")
        unknown = [key for key in api_raw if key not in ALLOWED_API_FIELDS]
        if unknown:
            raise ConfigError(
                "Config field api may name provider, url, model, protocol, and apiKeyEnv only."
            )
        provider = _require_text(api_raw, "provider")
        url = _require_text(api_raw, "url")
        model = _require_text(api_raw, "model")
        protocol = _require_text(api_raw, "protocol")
        if protocol not in ALLOWED_API_PROTOCOLS:
            raise ConfigError(
                "api.protocol must be openai-chat or anthropic-messages. "
                "Those names are wire formats. The destination is api.url."
            )
        api_key_env = str(api_raw.get("apiKeyEnv") or "").strip()
        api = ApiConfig(
            provider=provider,
            url=url,
            model=model,
            api_key_env=api_key_env,
            protocol=protocol,
        )

    return EngineConfig(
        path=path,
        ollama_url=ollama_url.rstrip("/"),
        sanitizer_model=sanitizer,
        overseer_model=overseer,
        api=api,
        strategy=strategy,
        worker_models=workers,
    )


def config_to_document(config: EngineConfig) -> dict:
    document: dict = {
        "ollamaUrl": config.ollama_url,
        "sanitizerModel": config.sanitizer_model,
        "overseerModel": config.overseer_model,
    }
    if config.strategy:
        document["strategy"] = config.strategy
    if config.worker_models:
        document["workerModels"] = list(config.worker_models)
    if config.api is not None:
        document["api"] = {
            "provider": config.api.provider,
            "url": config.api.url,
            "model": config.api.model,
            "protocol": config.api.protocol,
            "apiKeyEnv": config.api.api_key_env,
        }
    return document


def read_config_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def load_config(path: Path | None = None) -> EngineConfig:
    config_path = path or default_config_path()
    if not config_path.is_file():
        raise ConfigError(
            f"Engine config was not found at {config_path}. "
            "Name the sanitizer model, overseer model, and API provider in that file."
        )
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Engine config is not valid JSON: {exc}") from exc
    return parse_config_document(raw, config_path)


def write_config(config: EngineConfig) -> None:
    document = config_to_document(config)
    encoded = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if contains_secret(encoded, []):
        raise ConfigError("Engine config must not store a secret value.")
    config.path.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.path.with_suffix(config.path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(config.path)
