from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

MODEL_SUFFIXES = (".gguf", ".ggml")

MAX_ENTRIES = 50_000
MAX_DEPTH = 8

#: Scanning a large model tree walks tens of thousands of entries. The folder
#: list rarely changes while the UI is open, so results are reused briefly and
#: invalidated by the roots' mtimes (manual rescan passes force=True).
_CACHE_TTL = 5.0
_SCAN_CACHE: dict[tuple, tuple[float, tuple[int, ...], list[ModelFile]]] = {}


@dataclass(frozen=True)
class ModelFile:
    path: str
    root: str
    rel: str
    size: int

    @property
    def name(self) -> str:
        return Path(self.rel).name

    def label(self) -> str:
        return f"{self.name}  ({human_size(self.size)})"


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def _is_model(name: str) -> bool:
    return name.lower().endswith(MODEL_SUFFIXES)


def scan_dir(root: str, budget: int = MAX_ENTRIES) -> list[ModelFile]:
    base = Path(root).expanduser()
    if not base.is_dir():
        return []

    found: list[ModelFile] = []
    remaining = budget
    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack:
        directory, depth = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    remaining -= 1
                    if remaining <= 0:
                        return _sorted(found, base)
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth < MAX_DEPTH and not entry.name.startswith("."):
                                stack.append((Path(entry.path), depth + 1))
                        elif _is_model(entry.name):
                            stat = entry.stat()
                            path = Path(entry.path)
                            found.append(
                                ModelFile(
                                    path=str(path),
                                    root=str(base),
                                    rel=str(path.relative_to(base)),
                                    size=stat.st_size,
                                )
                            )
                    except OSError:
                        continue
        except OSError:
            continue
    return _sorted(found, base)


def _sorted(found: list[ModelFile], base: Path) -> list[ModelFile]:
    return sorted(found, key=lambda m: str(m.rel).lower())


def scan_all(roots: list[str], *, force: bool = False) -> list[ModelFile]:
    key = tuple(roots)
    stamps = tuple(_root_mtime(root) for root in roots)
    now = time.monotonic()
    cached = _SCAN_CACHE.get(key)
    if (
        not force
        and cached is not None
        and cached[0] == stamps
        and now - cached[1] < _CACHE_TTL
    ):
        return list(cached[2])
    seen: set[str] = set()
    models: list[ModelFile] = []
    for root in roots:
        for model in scan_dir(root):
            item = model.path.lower()
            if item in seen:
                continue
            seen.add(item)
            models.append(model)
    _SCAN_CACHE[key] = (stamps, time.monotonic(), models)
    return list(models)


def _root_mtime(root: str) -> int:
    try:
        return Path(root).expanduser().stat().st_mtime_ns
    except OSError:
        return 0
