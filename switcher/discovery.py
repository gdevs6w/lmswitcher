from __future__ import annotations

import os
import sys
import time
from pathlib import Path

SEARCH_SUBDIRS = ("", "build/bin", "build/Release", "bin", "build")

MAX_SCAN_ENTRIES = 20_000

#: Short-lived memo for directory lookups. `find_binary`/`detect_info`/process
#: scans re-ask the same question on every tick; a full BFS per candidate is the
#: most expensive part of a scan when a binary is missing or nested.
_CACHE_TTL = 5.0
_CACHE: dict[tuple, tuple[float, int | None, object]] = {}

#: Files that look like an engine but are launcher scripts or docs. A shell
#: script named `strata` in terminal/bin is not an executable engine.
NOT_EXECUTABLE_SUFFIXES = {"", ".sh", ".ps1", ".bat", ".cmd", ".py", ".txt", ".md"}
EXECUTABLE_SUFFIXES = {".exe", ".com", ".bin"}
EXECUTABLE_PERMISSION = 0o111


def is_executable(path: Path) -> bool:
    """Would Windows (or POSIX) actually run this file?"""
    suffix = path.suffix.lower()
    if sys.platform == "win32":
        # Windows only starts what PE images/certain extensions declare; a
        # `.bat` is run by cmd.exe, not as the process image we spawn.
        return suffix in EXECUTABLE_SUFFIXES
    if suffix in NOT_EXECUTABLE_SUFFIXES:
        return False
    try:
        return bool(path.stat().st_mode & EXECUTABLE_PERMISSION)
    except OSError:
        return False


def _names(binary: str) -> tuple[str, ...]:
    if binary.lower().endswith(".exe"):
        return (binary, binary[:-4])
    return (binary, f"{binary}.exe")


def _pick(directory: Path, names: tuple[str, ...]) -> Path | None:
    """First `names` entry in `directory` that is a real executable."""
    for name in names:
        candidate = directory / name
        if candidate.is_file() and is_executable(candidate):
            return candidate
    return None


def _with_exe(candidate: Path) -> list[Path]:
    if candidate.suffix.lower() == ".exe":
        return [candidate]
    return [candidate, candidate.with_name(candidate.name + ".exe")]


def _resolve_relative(root: Path, binary: str) -> Path | None:
    """`binary` as a path inside the engine folder (`build/bin/llama-server`)."""
    rel = Path(binary.replace("\\", "/"))
    for candidate in _with_exe(root / rel):
        if candidate.is_file() and is_executable(candidate):
            return candidate
    return None


def _root_stamp(root: Path) -> int | None:
    try:
        return root.stat().st_mtime_ns
    except OSError:
        return None


def _cached(key: tuple, root: Path, compute):
    stamp = _root_stamp(root)
    now = time.monotonic()
    entry = _CACHE.get(key)
    if entry is not None and entry[0] == stamp and now - entry[1] < _CACHE_TTL:
        return entry[2]
    value = compute()
    _CACHE[key] = (stamp, time.monotonic(), value)
    return value


def clear_caches() -> None:
    _CACHE.clear()


def resolve_binary(path: str, binary: str) -> Path | None:
    """Locate a build's server executable.

    `binary` may be a bare name (`llama-server`) or, in the "engine is a folder"
    layout, a path relative to that folder (`build/bin/llama-server.exe`). An
    absolute path is honoured too. A bare name still falls back to the recursive
    search, so configs written before the folder layout keep working.
    """
    root = Path(path).expanduser()
    if not binary:
        return root if root.is_file() else None
    if root.is_file():
        return root
    key = ("resolve", os.path.normcase(os.path.abspath(str(root))), binary.lower())
    return _cached(key, root, lambda: _resolve_binary(root, binary))


def _resolve_binary(root: Path, binary: str) -> Path | None:
    raw = Path(binary.replace("\\", "/")).expanduser()
    if raw.is_absolute():
        for candidate in _with_exe(raw):
            if candidate.is_file() and is_executable(candidate):
                return candidate
        return None
    if raw.parent != Path("."):
        found = _resolve_relative(root, binary)
        if found is not None:
            return found
        # Not where the config said: still allow finding the same basename.
        binary = raw.name

    if not root.is_dir():
        return None

    names = _names(binary)
    found = _pick(root, names)
    if found is not None:
        return found

    return _scan(root, names)


def _scan(root: Path, names: tuple[str, ...]) -> Path | None:
    """Breadth-first, depth- and entry-limited search for the binary."""
    budget = MAX_SCAN_ENTRIES
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        directory, depth = queue.pop(0)
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    budget -= 1
                    if budget <= 0:
                        return None
                    if entry.is_file(follow_symlinks=False) and entry.name in names:
                        candidate = Path(entry.path)
                        if is_executable(candidate):
                            return candidate
                    if depth < 4 and entry.is_dir(follow_symlinks=False):
                        queue.append((Path(entry.path), depth + 1))
        except OSError:
            continue
    return None


def list_binaries(path: str) -> list[str]:
    """Every executable a build could start, for the build form's picker.

    A build folder may hold several programs (`strata.exe`, `strata-vision.exe`,
    `strata-q4-lite.exe`), and which one is the server is not something a name
    heuristic can decide. Listing the real files lets the user choose instead
    of silently taking the first match.

    Results are paths relative to the build folder: a flat folder yields bare
    names (`llama-server.exe`), a CMake checkout yields `build/bin/...`.
    """
    root = Path(path).expanduser()
    if root.is_file():
        return [root.name] if is_executable(root) else []
    if not root.is_dir():
        return []
    key = ("list", os.path.normcase(os.path.abspath(str(root))))
    return list(_cached(key, root, lambda: _list_binaries(root)))


def _list_binaries(root: Path) -> list[str]:
    found: set[str] = set()
    scanned: set[Path] = set()
    budget = MAX_SCAN_ENTRIES
    queue: list[tuple[Path, int]] = []
    for sub in SEARCH_SUBDIRS:
        directory = root / sub if sub else root
        if directory.is_dir() and directory not in scanned:
            queue.append((directory, 0))
    while queue and budget > 0:
        directory, depth = queue.pop(0)
        if directory in scanned:
            continue
        scanned.add(directory)
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    budget -= 1
                    if budget <= 0:
                        break
                    if entry.is_file(follow_symlinks=False) and is_executable(
                        Path(entry.path)
                    ):
                        try:
                            found.add(str(Path(entry.path).relative_to(root)))
                        except ValueError:
                            found.add(entry.name)
                    elif depth < 2 and entry.is_dir(follow_symlinks=False):
                        child = Path(entry.path)
                        if child not in scanned:
                            queue.append((child, depth + 1))
        except OSError:
            continue
    return sorted(found, key=str.lower)


def discover(path: str) -> tuple[str, str] | None:
    from .engines import default_binary

    return discover_with(path, (default_binary(),))


def engine_and_relative(root: Path, found: Path) -> tuple[str, str]:
    """The engine folder and the executable's path relative to it.

    A build is a folder. `root` is that folder as the user gave it; `found` is
    the executable inside it. When the two are unrelated (an absolute binary
    outside the folder) fall back to the binary's own folder, so the pair still
    describes a runnable build.
    """
    root = root.expanduser()
    if root.is_file():
        root = root.parent
    try:
        rel = found.relative_to(root)
        return str(root), str(rel)
    except ValueError:
        return str(found.parent), found.name


def _relative_to_root(root: Path, found: Path) -> str:
    try:
        return str(found.relative_to(root))
    except ValueError:
        return found.name


def discover_with(path: str, binary_names: tuple[str, ...]) -> tuple[str, str] | None:
    """Find the first of `binary_names` (in order) under `path`.

    Returns the engine folder (the root the user gave) and the executable's
    path relative to it, so a CMake checkout keeps `build/bin/llama-server.exe`
    and a flat release folder stays `llama-server.exe`.
    """
    root = Path(path).expanduser()
    if root.is_file():
        return str(root.parent), root.name
    if not root.is_dir():
        return None
    key = (
        "discover",
        os.path.normcase(os.path.abspath(str(root))),
        tuple(binary_names),
    )
    return _cached(key, root, lambda: _discover_with(root, binary_names))


def _discover_with(
    root: Path, binary_names: tuple[str, ...]
) -> tuple[str, str] | None:
    all_names: list[str] = []
    for binary in binary_names:
        for name in _names(binary):
            if name not in all_names:
                all_names.append(name)
    names = tuple(all_names)

    for sub in SEARCH_SUBDIRS:
        directory = root / sub if sub else root
        if not directory.is_dir():
            continue
        found = _pick(directory, names)
        if found is not None:
            return str(root), _relative_to_root(root, found)

    hit = _scan(root, names)
    if hit is not None:
        return str(root), _relative_to_root(root, hit)
    return None
