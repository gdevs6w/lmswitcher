from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

MODEL_SUFFIXES = {".gguf"}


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


@dataclass
class ParsedCommand:
    """A pasted command line, split into the executable and the engine arguments."""

    executable: str
    args: list[str]

    @property
    def executable_path(self) -> Path:
        return Path(self.executable).expanduser()


#: Executable names without an extension (POSIX llama.cpp builds, strata).
_KNOWN_STEMS = {"llama-server", "llama-cli", "strata", "strata-poly", "server"}


def _looks_like_executable(token: str) -> bool:
    """True for `llama-server.exe`, `./build/bin/llama-server`, `C:\\x\\y.exe`.

    A path with no extension (`C:\\some\\folder`) is NOT an executable: that is
    what a plain folder drop looks like, and it has no flags anyway. Only a
    known engine name without an extension is accepted.
    """
    if token.startswith("-"):
        return False
    name = Path(token.replace("\\", "/")).name
    if not name:
        return False
    suffix = Path(name).suffix.lower()
    if suffix in (".exe", ".com", ".bin"):
        return True
    return suffix == "" and name.lower() in _KNOWN_STEMS


def is_command_paste(text: str) -> bool:
    """Does this paste look like a full command line rather than a path?

    A path drop is one token; a command has a leading executable AND at least
    one flag (`-m`, `--ctx-size`). Requiring both keeps plain model paths and
    folder drops on their existing handling.
    """
    parsed = parse_command(text)
    if parsed is None:
        return False
    has_flag = any(token.startswith("-") and token not in ("-", "--") for token in parsed.args)
    return bool(parsed.executable) and has_flag


def parse_command(text: str) -> ParsedCommand | None:
    """Split a pasted command line into `(executable, args)`.

    Accepts the shapes people actually paste from a terminal or a run script:

        llama-server.exe -m model.gguf -c 8192
        "C:\\llama\\llama-server.exe" --model "C:\\my models\\a.gguf" -ngl 99
        ./build/bin/llama-server -m /models/a.gguf --port 8080
        & 'C:\\llama\\llama-server.exe' -m 'C:\\m\\a.gguf'

    A leading `&` (PowerShell call operator) and wrapping quotes are stripped.
    Returns None when the first token is not an executable name, so a bare path
    is never mistaken for a command.
    """
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return None
    # Only the first line: a pasted log block is not a command.
    line = normalized.splitlines()[0].strip().lstrip("\ufeff")
    if line.startswith("&"):
        line = line[1:].strip()
    try:
        tokens = shlex.split(line, posix=False)
    except ValueError:
        return None
    if not tokens:
        return None
    executable = _clean_token(tokens[0])
    if not _looks_like_executable(executable):
        return None
    args = [_clean_token(token) for token in tokens[1:] if token.strip()]
    return ParsedCommand(executable=executable, args=args)


def is_model_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
