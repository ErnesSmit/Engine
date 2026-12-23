"""Small JSON HTTP helper. Stdlib only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class HttpError(Exception):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise HttpError(f"HTTP {exc.code} from {url}", status=exc.code, body=err_body) from exc
    except urllib.error.URLError as exc:
        raise HttpError(f"Could not reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise HttpError(f"Timed out waiting for {url}") from exc
    if not body.strip():
        return {}
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HttpError(f"Response from {url} was not JSON") from exc
    if not isinstance(parsed, dict):
        raise HttpError(f"Response from {url} was not a JSON object")
    return parsed


def get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise HttpError(f"HTTP {exc.code} from {url}", status=exc.code, body=err_body) from exc
    except urllib.error.URLError as exc:
        raise HttpError(f"Could not reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise HttpError(f"Timed out waiting for {url}") from exc
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HttpError(f"Response from {url} was not JSON") from exc
    if not isinstance(parsed, dict):
        raise HttpError(f"Response from {url} was not a JSON object")
    return parsed
