"""Local secret marking and redaction. Raw secrets stay on the machine."""

from __future__ import annotations

import re

REDACTED = "[redacted]"

_VALUE_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
]

_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|passwd|authorization|bearer)\b\s*[:=]\s*['\"]?([^\s'\"]+)"
)


def find_secret_values(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = value.strip()
        if len(value) < 6 or value in seen or value == REDACTED:
            return
        seen.add(value)
        found.append(value)

    for pattern in _VALUE_PATTERNS:
        for match in pattern.finditer(text):
            add(match.group(0))
    for match in _ASSIGNMENT.finditer(text):
        add(match.group(2))
    return found


def redact(text: str, extra_values: list[str] | None = None) -> str:
    values = find_secret_values(text)
    if extra_values:
        values.extend(extra_values)
    # Longest first so a shorter token cannot leave a remainder of a longer secret.
    unique = sorted({value for value in values if value}, key=len, reverse=True)
    redacted = text
    for value in unique:
        redacted = redacted.replace(value, REDACTED)
    for pattern in _VALUE_PATTERNS:
        redacted = pattern.sub(REDACTED, redacted)
    redacted = _ASSIGNMENT.sub(lambda match: f"{match.group(1)}={REDACTED}", redacted)
    return redacted


def contains_secret(text: str, secret_values: list[str]) -> bool:
    if find_secret_values(text):
        return True
    return any(value and value in text for value in secret_values)
