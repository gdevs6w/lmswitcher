"""Log/ready/temp file paths and incremental readers shared by every surface."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path


def temp_dir() -> Path:
    return Path(tempfile.gettempdir()) / "switcher"


def _slug(family: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", family or "engine") or "engine"


def ready_file_path(family: str, port: int) -> Path:
    """Where a wrapper publishes its instance record."""
    return temp_dir() / f"{family}-{port or 0}.ready.json"


def capture_log_path(family: str, port: int) -> Path:
    """Where a directly-started engine's stdout/stderr are captured."""
    return temp_dir() / "logs" / f"{_slug(family)}-{port or 0}.stdout.log"


def engine_log_path(family: str, port: int) -> Path:
    """The stable `--log-file` target a TUI restart can reattach to."""
    return temp_dir() / "logs" / f"{_slug(family)}-{port or 0}.log"


def file_size(path: str | Path | None) -> int:
    if not path:
        return 0
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def read_tail(path: str, lines: int = 200) -> tuple[list[str], int]:
    """The last `lines` lines of a file and the offset just after them."""
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as handle:
            start = max(0, size - 64_000)
            handle.seek(start)
            data = handle.read()
        text = data.decode("utf-8", "replace")
        rows = text.splitlines()
        if start > 0 and rows:
            rows = rows[1:]
        return rows[-lines:], size
    except OSError:
        return [], 0


def read_since(path: str, offset: int, *, final: bool = False) -> tuple[list[str], int]:
    """New lines written after `offset` (the incomplete last one is held back)."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset
    if not data:
        return [], offset
    end = offset + len(data)
    text = data.decode("utf-8", "replace")
    if not final and text and not text.endswith("\n"):
        cut = text.rfind("\n")
        if cut == -1:
            return [], offset
        text = text[: cut + 1]
        end = offset + len(text.encode("utf-8"))
    return text.splitlines(), end
