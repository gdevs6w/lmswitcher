from __future__ import annotations

from pathlib import Path

BINARY_NAMES = ("llama-server", "llama-server.exe")


def resolve_binary(path: str, binary: str = "llama-server") -> Path | None:
    root = Path(path).expanduser()
    if root.is_file():
        return root
    if not root.is_dir():
        return None

    names = (binary, f"{binary}.exe") if not binary.endswith(".exe") else (binary,)
    for name in names:
        candidate = root / name
        if candidate.is_file():
            return candidate

    for candidate in sorted(root.rglob("*")):
        if candidate.is_file() and candidate.name in names:
            return candidate
    return None


def discover(path: str) -> tuple[str, str] | None:
    root = Path(path).expanduser()
    if root.is_file():
        return str(root.parent), root.name
    if not root.is_dir():
        return None

    for sub in ("", "build/bin", "build/Release", "bin", "build"):
        directory = root / sub if sub else root
        found = resolve_binary(str(directory))
        if found is not None:
            return str(found.parent), found.name
    return None
