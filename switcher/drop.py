from __future__ import annotations

import shlex
from pathlib import Path
from urllib.parse import unquote, urlparse

MODEL_SUFFIXES = {".gguf"}

_WINDOWS_DRIVE = (":",)


def _from_file_uri(text: str) -> str | None:
    try:
        parsed = urlparse(text)
    except ValueError:
        return None
    if parsed.scheme.lower() != "file":
        return None
    path = unquote(parsed.path)
    if parsed.netloc:
        path = f"//{parsed.netloc}{path}"
    if path[:1] == "/" and len(path) > 2 and path[2] == ":":
        path = path[1:]
    return path or None


def _split_line(line: str) -> list[str]:
    if line[:1] in "\"'":
        try:
            return shlex.split(line, posix=False)
        except ValueError:
            return [line]
    if Path(line).expanduser().exists():
        return [line]
    try:
        parts = shlex.split(line, posix=False)
    except ValueError:
        return [line]
    return parts or [line]


def _clean_token(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        token = token[1:-1]
    return token


def parse_dropped_paths(text: str) -> list[Path]:
    """Turn terminal drag-and-drop payloads into filesystem paths."""
    paths: list[Path] = []
    seen: set[str] = set()
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for raw in normalized.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line:
            continue
        if line.startswith("&"):
            line = line[1:].strip()
        if line.lower().startswith("file:"):
            candidate = _from_file_uri(line)
            tokens = [candidate] if candidate else []
        else:
            tokens = _split_line(line)
        for token in tokens:
            cleaned = _clean_token(token)
            if not cleaned:
                continue
            path = Path(cleaned).expanduser()
            key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            paths.append(path)
    return paths


def existing_paths(paths: list[Path]) -> list[Path]:
    return [p for p in paths if p.exists()]


def is_model_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
