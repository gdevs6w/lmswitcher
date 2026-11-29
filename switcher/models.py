from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MODEL_SUFFIXES = (".gguf", ".ggml")

MAX_ENTRIES = 50_000
MAX_DEPTH = 8


@dataclass(frozen=True)
class ModelFile:
    path: str
    root: str
    rel: str
    size: int

    @property
    def name(self) -> str:
        return Path(self.rel).name

    @property
    def stem(self) -> str:
        return Path(self.rel).stem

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


def scan_all(roots: list[str]) -> list[ModelFile]:
    seen: set[str] = set()
    models: list[ModelFile] = []
    for root in roots:
        for model in scan_dir(root):
            key = model.path.lower()
            if key in seen:
                continue
            seen.add(key)
            models.append(model)
    return models


def relative_display(model: ModelFile, roots: list[str]) -> str:
    for root in roots:
        try:
            return str(Path(root).name / Path(model.rel))
        except OSError:
            continue
    return model.rel
