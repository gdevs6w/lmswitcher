"""Engine filesystem resolution: project root, launcher, run configs, venv."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engines import Engine, EngineSpec

def workdir_for(path: str) -> str:
    root = Path(path).expanduser()
    return str(root.parent if root.is_file() else root)


def _fill_root(pattern: str, root: Path) -> Path:
    return Path(pattern.replace("{root}", str(root)).replace("/", os.sep))


def find_project_root(start: Path | str, launcher: str) -> Path | None:
    """Walk up from a build path to the directory the launcher pattern fits.

    A build may point at `terminal/bin` or `terminal/engine-poly`; the wrapper
    lives at the repository root above them.
    """
    if not launcher:
        return None
    base = Path(start).expanduser()
    if base.is_file():
        base = base.parent
    for candidate in [base, *base.parents]:
        try:
            if _fill_root(launcher, candidate).is_file():
                return candidate
        except OSError:
            continue
    return None


def find_launcher_for(build_path: str | Path, spec: EngineSpec) -> tuple[Path, Path] | None:
    """The wrapper script and the project root for a build directory."""
    if not spec.launcher:
        return None
    base = Path(build_path).expanduser()
    if base.is_file():
        base = base.parent
    for root in (base, find_project_root(base, spec.launcher)):
        if root is None:
            continue
        path = _fill_root(spec.launcher, root)
        if path.is_file():
            return path, root
    return None


def find_launcher(engine: Engine) -> Path | None:
    """The wrapper script that starts the HTTP server, if this engine has one."""
    if not engine.launcher or engine.root is None:
        return None
    for root in (engine.root, find_project_root(engine.root, engine.launcher)):
        if root is None:
            continue
        path = _fill_root(engine.launcher, root)
        if path.is_file():
            return path
    return None


def find_configs(root: Path | str, spec: EngineSpec) -> list[Path]:
    """Run configs the user can pick for this engine (e.g. strata-*.json)."""
    if not spec.config_glob:
        return []
    base = Path(root).expanduser()
    roots = [base, find_project_root(base, spec.launcher)]
    for candidate in roots:
        if candidate is None:
            continue
        pattern = _fill_root(spec.config_glob, candidate)
        directory = pattern.parent
        if directory.is_dir():
            return sorted(directory.glob("*" + (pattern.suffix or ".json")))
    return []


#: (path, mtime_ns, size) -> parsed run config. `config_port`/`describe_config`
#: sit on the 1 s status tick, and re-reading the same JSON from disk there was
#: pure waste: the file only changes when the user or setup rewrites it.
_RUN_CONFIG_CACHE: dict[str, tuple[int, int, dict]] = {}


def read_run_config(path: Path) -> dict:
    """Read a run config's few fields switcher needs; never raises."""
    key = str(path)
    try:
        stat = path.stat()
    except OSError:
        _RUN_CONFIG_CACHE.pop(key, None)
        return {}
    cached = _RUN_CONFIG_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = {}
    result = data if isinstance(data, dict) else {}
    _RUN_CONFIG_CACHE[key] = (stat.st_mtime_ns, stat.st_size, result)
    return result


def describe_config(path: Path) -> str:
    """A one-line label for a run config: display name, model, and port."""
    data = read_run_config(path)
    name = data.get("display_name") or data.get("model_name") or path.stem
    port = data.get("port")
    port_text = f"  :{port}" if isinstance(port, int) and port else ""
    return f"{name}{port_text}"


def config_port(path: Path) -> int | None:
    port = read_run_config(path).get("port")
    return port if isinstance(port, int) and port > 0 else None


def find_python(root: Path) -> Path | None:
    """The project's own venv interpreter, which setup.py creates."""
    for candidate in (
        root / "terminal" / ".venv" / "Scripts" / "python.exe",
        root / "terminal" / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
        root / "python" / "python.exe",
    ):
        if candidate.is_file():
            return candidate
    return None
