"""Engine config. The user names local models and the API provider."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class ConfigError(Exception):
    """Config is missing or cannot be used."""


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
ALLOWED_API_PROTOCOLS = {"openai-chat", "anthropic-messages"}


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


def _require_text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Config field {key} is required.")
    return value.strip()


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
    if not isinstance(raw, dict):
        raise ConfigError("Engine config must be a JSON object.")

    ollama_url = str(raw.get("ollamaUrl") or DEFAULT_OLLAMA_URL).strip()
    if not _host_is_loopback(ollama_url):
        raise ConfigError("ollamaUrl must stay on loopback. Engine local models run on this machine.")

    sanitizer = _require_text(raw, "sanitizerModel")
    overseer = _require_text(raw, "overseerModel")
    _reject_remote_ollama_model(sanitizer, "sanitizerModel")
    _reject_remote_ollama_model(overseer, "overseerModel")

    api = None
    api_raw = raw.get("api")
    if api_raw is not None:
        if not isinstance(api_raw, dict):
            raise ConfigError("Config field api must be an object.")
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
        path=config_path,
        ollama_url=ollama_url.rstrip("/"),
        sanitizer_model=sanitizer,
        overseer_model=overseer,
        api=api,
    )
