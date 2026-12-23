"""Engine descriptions loaded from data, not code.

`switcher/data/engines.toml` is the single source of truth: binary names,
fallback flag seeds, which flags prove an engine's identity, how the engine is
started (a command template), where its version is reported, and which
processes belong to it. A user file (``%APPDATA%/switcher/engines.toml``) is
merged on top, so adding an engine or fixing a fork needs no Python changes.

What stays in code is what is genuinely logic, not data: parsing ``--help``,
merging it over a seed, and expanding the launch template.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import resolve_binary
from .engine_paths import (
    config_port,
    describe_config,
    find_configs,
    find_launcher,
    find_launcher_for,
    find_project_root,
    find_python,
    read_run_config,
    workdir_for,
)
from .flags import FlagSpec, merge_specs, normalize, parse_help
from .paths import user_config_file

# Compatibility re-exports: callers historically import path helpers here.
__all__ = [
    "config_port",
    "describe_config",
    "find_configs",
    "find_launcher",
    "find_launcher_for",
    "find_project_root",
    "find_python",
    "read_run_config",
    "workdir_for",
]

DATA_DIR = Path(__file__).parent / "data"
AUTO_ENGINE = "auto"
DEFAULT_COMMAND = "{binary} {args}"
#: How to tell the engine is up: HTTP, the wrapper's ready file, or just "alive".
HEALTH_MODES = ("http", "ready-file", "none")


@dataclass
class EngineSpec:
    """One engine description, straight from engines.toml."""

    family: str
    label: str
    binaries: tuple[str, ...]
    seed: str = ""
    markers: tuple[str, ...] = ()
    path_markers: tuple[str, ...] = ()
    version_files: tuple[str, ...] = ("--version",)
    health_path: str = "/health"
    process_names: tuple[str, ...] = ()
    #: How to start the engine. `{binary}` is the executable and `{args}` is the
    #: profile's own argument string; `{port}`/`{host}`/`{root}` also work.
    command: str = DEFAULT_COMMAND
    #: Used instead of `command` when the wrapper script is present. Its extra
    #: placeholders are `{python}`, `{launcher}`, `{config}` and `{ready}`.
    wrapper_command: str = ""
    #: Flag that redirects the engine's output to a file (e.g. "log-file").
    #: The starter adds it automatically so the console can reattach after a
    #: TUI restart; wrapper engines keep their log path in the run config.
    log_flag: str = ""
    #: Key in a wrapper's run config that names the log file (e.g. "log").
    log_config_key: str = ""
    #: Whether this engine must be started with a run config file.
    needs_config: bool = False
    #: Whether the wrapper passes `{args}` on to the engine (false: config only).
    takes_engine_args: bool = True
    #: Flags the wrapper parses itself, so they stay on its command line.
    wrapper_flags: tuple[str, ...] = ()
    #: "http", "ready-file" or "none"; see HEALTH_MODES.
    health: str = "http"
    #: Optional regex for one `--help` line; groups `flags` and `desc`.
    help_regex: str = ""
    #: Example arguments shown in the profile form.
    command_hint: str = ""
    #: Default port shown in the profile form; "" means the engine has no port.
    port_hint: str = ""
    #: Path pattern of the wrapper script, when the engine has one.
    launcher: str = ""
    #: Directory, relative to the engine root, holding run configs to choose from.
    config_glob: str = ""

    @property
    def has_wrapper(self) -> bool:
        return bool(self.wrapper_command)

    def seed_specs(self) -> dict[str, FlagSpec]:
        return load_seed(self.seed)


@dataclass
class Engine:
    family: str
    binary: Path | None = None
    specs: dict[str, FlagSpec] = field(default_factory=dict)
    version: str | None = None
    #: False when `--help` could not be read and `specs` is only the static
    #: seed. Such a result must never be cached: it would pin the build to an
    #: incomplete flag list, and every flag it lacks would look unsupported.
    complete: bool = True
    health_path: str = "/health"
    command: str = DEFAULT_COMMAND
    wrapper_command: str = ""
    #: Flag that redirects the engine's output to a file (e.g. "log-file").
    log_flag: str = ""
    #: Key in a wrapper's run config that names the log file (e.g. "log").
    log_config_key: str = ""
    #: Whether this engine must be started with a run config file.
    needs_config: bool = False
    #: Whether the wrapper passes `{args}` on to the engine.
    takes_engine_args: bool = True
    #: Flags the wrapper parses itself, so they stay on its command line.
    wrapper_flags: tuple[str, ...] = ()
    #: "http", "ready-file" or "none".
    health: str = "http"
    #: Root the build's paths are relative to (the engine checkout).
    root: Path | None = None
    #: Path pattern of the wrapper script, when the engine has one.
    launcher: str = ""

    def spec(self, name: str) -> FlagSpec | None:
        return self.specs.get(name)

    def canonical(self, name: str) -> str | None:
        """Resolve a flag name or any alias (`-m`, `--n-gpu-layers`) to canonical."""
        bare = name.strip().lstrip("-").lower()
        if bare in self.specs:
            return bare
        for canonical_name, spec in self.specs.items():
            for alias in spec.aliases:
                if alias.lstrip("-").lower() == bare:
                    return canonical_name
        return None

    def supports(self, name: str) -> bool:
        return self.canonical(name) is not None


# --------------------------------------------------------------------------- #
# loading engines from TOML
# --------------------------------------------------------------------------- #

_SEEDS: dict[str, dict[str, FlagSpec]] = {}
_ENGINES: list[EngineSpec] = []
_LOADED_STAMP: tuple | None = None


def _user_config_path() -> Path | None:
    path = user_config_file("engines.toml")
    return path if path.is_file() else None


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read {path}: {exc}") from exc


def _flag_from_table(name: str, table: dict) -> FlagSpec:
    return FlagSpec(
        name=normalize(name),
        aliases=tuple(table.get("aliases", ())),
        kind="bool" if table.get("bool") else "value",
        value_type=table.get("type", "str"),
        default=table.get("default"),
        optional_value=bool(table.get("optional_value", False)),
        help=table.get("help", ""),
    )


def _check_templates(table: dict) -> None:
    from .spec import unknown_placeholders

    for key in ("command", "wrapper_command"):
        template = table.get(key, "")
        unknown = unknown_placeholders(template)
        if unknown:
            raise RuntimeError(
                f"engine {table.get('family')!r}: unknown placeholder(s) "
                f"{', '.join('{' + name + '}' for name in unknown)} in {key}"
            )


def _spec_from_table(table: dict) -> EngineSpec:
    family = table["family"]
    _check_templates(table)
    health = table.get("health", "http")
    if health not in HEALTH_MODES:
        raise RuntimeError(
            f"engine {family!r}: health must be one of {', '.join(HEALTH_MODES)}, got {health!r}"
        )
    return EngineSpec(
        family=family,
        label=table.get("label", family),
        binaries=tuple(table.get("binaries", (family,))),
        seed=table.get("seed", ""),
        markers=tuple(table.get("markers", ())),
        path_markers=tuple(table.get("path_markers", ())),
        version_files=tuple(table.get("version_files", ("--version",))),
        health_path=table.get("health_path", "/health"),
        process_names=tuple(table.get("process_names", ())),
        command=table.get("command", DEFAULT_COMMAND),
        wrapper_command=table.get("wrapper_command", ""),
        log_flag=table.get("log_flag", ""),
        log_config_key=table.get("log_config_key", ""),
        needs_config=bool(table.get("needs_config", False)),
        takes_engine_args=bool(table.get("takes_engine_args", True)),
        wrapper_flags=tuple(table.get("wrapper_flags", ())),
        health=health,
        help_regex=table.get("help_regex", ""),
        command_hint=table.get("command_hint", ""),
        port_hint=str(table.get("port_hint", "")),
        launcher=table.get("launcher", ""),
        config_glob=table.get("config_glob", ""),
    )


def _merge_user(data: dict, user: dict) -> dict:
    """User overrides: same `family` replaces, new ones extend."""
    merged = {
        "engine": list(data.get("engine", [])),
        "seeds": {name: dict(flags) for name, flags in data.get("seeds", {}).items()},
    }
    user_engines = user.get("engine", [])
    if isinstance(user_engines, dict):
        user_engines = list(user_engines.values())
    by_family = {table["family"]: table for table in merged["engine"]}
    order = [table["family"] for table in merged["engine"]]
    for table in user_engines:
        family = table.get("family")
        if not family:
            continue
        if family not in by_family:
            order.append(family)
        by_family[family] = table
    merged["engine"] = [by_family[family] for family in order]

    for seed_name, flags in user.get("seeds", {}).items():
        merged["seeds"].setdefault(seed_name, {}).update(flags)
    return merged


def _file_stamp(path: Path | None) -> tuple | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path), stat.st_mtime_ns, stat.st_size)


def _data_stamp() -> tuple:
    return (
        _file_stamp(DATA_DIR / "engines.toml"),
        _file_stamp(_user_config_path()),
    )


def _load_all() -> None:
    global _SEEDS, _ENGINES, _LOADED_STAMP
    data = _read_toml(DATA_DIR / "engines.toml")
    user_path = _user_config_path()
    if user_path is not None:
        data = _merge_user(data, _read_toml(user_path))
    _LOADED_STAMP = _data_stamp()

    _SEEDS = {
        seed_name: {normalize(flag): _flag_from_table(flag, table) for flag, table in flags.items()}
        for seed_name, flags in data.get("seeds", {}).items()
    }
    _ENGINES = [_spec_from_table(table) for table in data.get("engine", [])]


def _ensure_loaded() -> None:
    if not _ENGINES or _data_stamp() != _LOADED_STAMP:
        _load_all()


def reload_engines() -> None:
    """Drop cached data so a changed engines.toml is picked up."""
    global _SEEDS, _ENGINES, _LOADED_STAMP
    _SEEDS, _ENGINES, _LOADED_STAMP = {}, [], None
    all_engines()


def all_engines() -> list[EngineSpec]:
    _ensure_loaded()
    return _ENGINES


def load_seed(name: str) -> dict[str, FlagSpec]:
    _ensure_loaded()
    return dict(_SEEDS.get(name, {}))


def engine_spec(family: str) -> EngineSpec | None:
    for spec in all_engines():
        if spec.family == family:
            return spec
    return None


def detect_engine(path: str, binary: str | None = None) -> EngineSpec | None:
    """Best engine guess: the install path wins over the binary name.

    Two passes matter because a strata build may ship a binary literally called
    `llama-server`; the folder name is the stronger signal and must be checked
    before any binary-name match.
    """
    haystack = path.lower()
    for spec in all_engines():
        if any(marker in haystack for marker in spec.path_markers):
            return spec
    if binary:
        name = Path(binary).name.lower()
        for spec in all_engines():
            if any(name.startswith(b.lower()) for b in spec.binaries):
                return spec
    return None


def engine_choices() -> tuple[tuple[str, str], ...]:
    choices: list[tuple[str, str]] = [("auto (detect)", AUTO_ENGINE)]
    for spec in all_engines():
        choices.append((spec.label, spec.family))
    return tuple(choices)


def process_names() -> set[str]:
    names: set[str] = set()
    for spec in all_engines():
        names.update(spec.process_names)
    return names


def launcher_names() -> set[str]:
    """Basenames of wrapper scripts across engines (`server.py` for strata)."""
    names: set[str] = set()
    for spec in all_engines():
        if spec.launcher:
            names.add(Path(spec.launcher.replace("\\", "/")).name.lower())
    return names


def default_binary() -> str:
    for spec in all_engines():
        if spec.binaries:
            return spec.binaries[0]
    return "llama-server"


# --------------------------------------------------------------------------- #
# probing a concrete binary
# --------------------------------------------------------------------------- #


def _run(binary: Path, workdir: str, flag: str) -> str:
    try:
        result = subprocess.run(
            [str(binary), flag],
            cwd=workdir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    text = result.stdout or ""
    if len(text) < 200:
        text = f"{text}\n{result.stderr or ''}"
    return text


def detect_version(text: str) -> str | None:
    match = re.search(r"version:\s*(\d+)", text)
    return match.group(1) if match else None


def _version_from_files(
    found: Path, spec: EngineSpec, help_text: str = ""
) -> str | None:
    directory = found.parent
    help_version = detect_version(help_text) if help_text else None
    if help_version:
        return help_version
    for name in spec.version_files:
        if name == "--version":
            version = detect_version(_run(found, str(directory), "--version"))
            if version:
                return version
            continue
        path = directory / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if name.lower().endswith(".json"):
            try:
                data = json.loads(text)
            except ValueError:
                continue
            version = data.get("version")
            if version:
                return str(version)
            continue
        match = re.search(r"LLAMA_BUILD_NUMBER\s*=\s*(\d+)|LLAMA_BUILD_NUMBER:INTERNAL=(\d+)", text)
        if match:
            return match.group(1) or match.group(2)
    return None


def find_binary(spec: EngineSpec, path: str, binary: str | None) -> Path | None:
    candidates = ([binary] if binary else []) + list(spec.binaries)
    for candidate in candidates:
        found = resolve_binary(path, candidate)
        if found is not None:
            return found
    return None


def _looks_like(spec: EngineSpec, found: Path, path: str) -> bool:
    """Is this binary plausibly the described engine?"""
    name = found.name.lower()
    for binary in spec.binaries:
        if name == binary.lower() or name == f"{binary.lower()}.exe":
            return True
    haystack = f"{path} {name}".lower()
    return any(marker in haystack for marker in spec.path_markers)


def _root_for(path: str, found: Path | None) -> Path:
    base = Path(path).expanduser()
    if base.is_dir():
        return base
    return found.parent if found is not None else base


def _engine_from_spec(
    spec: EngineSpec,
    binary: Path | None,
    root: Path,
    specs: dict[str, FlagSpec],
    *,
    version: str | None = None,
    complete: bool = True,
) -> Engine:
    return Engine(
        family=spec.family,
        binary=binary,
        specs=specs,
        version=version,
        complete=complete,
        health_path=spec.health_path,
        command=spec.command,
        wrapper_command=spec.wrapper_command,
        log_flag=spec.log_flag,
        log_config_key=spec.log_config_key,
        needs_config=spec.needs_config,
        takes_engine_args=spec.takes_engine_args,
        wrapper_flags=spec.wrapper_flags,
        health=spec.health,
        root=root,
        launcher=spec.launcher,
    )


def _build_engine(
    spec: EngineSpec,
    path: str,
    binary: str | None,
    explicit: bool,
    found: Path | None,
    launcher: tuple[Path, Path] | None = None,
) -> Engine | None:
    if launcher is None:
        launcher = find_launcher_for(path, spec)
    if found is None:
        # A wrapper engine (strata) is started by its Python script; the engine
        # binary may live in a subfolder we were not pointed at.
        if launcher is None or not explicit:
            return None
        _script, root = launcher
        return _engine_from_spec(spec, None, root, spec.seed_specs(), complete=False)

    workdir = workdir_for(path)
    text = _run(found, workdir, "--help")
    parsed = parse_help(text, spec.help_regex) if text else {}
    seed = spec.seed_specs()
    recognized = explicit or _looks_like(spec, found, path)

    if parsed and any(marker in parsed for marker in spec.markers):
        specs = merge_specs(seed, parsed)
        complete = True
    elif recognized and seed:
        # Recognizable engine whose help layout we don't understand: trust the
        # seed for now. Mark it incomplete when `--help` produced nothing, so the
        # next attempt re-probes instead of caching a truncated flag list.
        specs = merge_specs(seed, parsed) if parsed else seed
        complete = bool(parsed)
    else:
        # Unknown binary: do not pretend it is this engine.
        return None

    root = launcher[1] if launcher is not None else _root_for(path, found)
    return _engine_from_spec(
        spec,
        found,
        root,
        specs,
        version=_version_from_files(found, spec, text),
        complete=complete,
    )


def load_engine(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    found = find_binary(spec, path, binary)
    return _build_engine(spec, path, binary, explicit, found)


def preview_engine(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    """Seed-only engine for the first paint; no `--help`/`--version` probe."""
    found = find_binary(spec, path, binary)
    launcher = find_launcher_for(path, spec)
    if found is None:
        if launcher is None or not explicit:
            return None
        _script, root = launcher
        return _engine_from_spec(spec, None, root, spec.seed_specs(), complete=False)
    root = launcher[1] if launcher is not None else _root_for(path, found)
    return _engine_from_spec(spec, found, root, spec.seed_specs(), complete=False)


# --------------------------------------------------------------------------- #
# on-disk cache (probing --help is not free)
# --------------------------------------------------------------------------- #

CACHE_VERSION = 9


def cache_path() -> Path:
    override = os.environ.get("SWITCHER_CACHE_DIR")
    if override:
        return Path(override) / "engines.json"
    return Path.home() / ".cache" / "switcher" / "engines.json"


#: The cache file is read once per process; probing is expensive, stat-ing the
#: JSON on every profile/build click is not free either.
_CACHE_DATA: dict[str, dict] | None = None


def _cache_load() -> dict[str, dict]:
    global _CACHE_DATA
    if _CACHE_DATA is not None:
        return _CACHE_DATA
    path = cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if data.get("__version__") != CACHE_VERSION:
        data = {}
    entries = data.get("engines", {})
    _CACHE_DATA = entries if isinstance(entries, dict) else {}
    return _CACHE_DATA


def _cache_save(data: dict[str, dict]) -> None:
    global _CACHE_DATA
    _CACHE_DATA = data
    path = cache_path()
    tmp_name = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"__version__": CACHE_VERSION, "engines": data}
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(json.dumps(payload, indent=2))
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError:
        pass
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def _cache_key(binary: Path) -> str:
    try:
        stat = binary.stat()
        return f"{binary.resolve()}|{int(stat.st_mtime)}|{stat.st_size}"
    except OSError:
        return str(binary)


def _spec_to_table(spec: FlagSpec) -> dict:
    return {
        "name": spec.name,
        "aliases": list(spec.aliases),
        "kind": spec.kind,
        "value_type": spec.value_type,
        "default": spec.default,
        "optional_value": spec.optional_value,
        "help": spec.help,
        "raw_help": spec.raw_help,
    }


def load_engine_cached(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    found = find_binary(spec, path, binary)
    if found is None:
        return load_engine(spec, path, binary, explicit)

    launcher = find_launcher_for(path, spec)
    key = _cache_key(found) + f"|{spec.family}|{int(explicit)}"
    cache = _cache_load()
    entry = cache.get(key)
    root = launcher[1] if launcher is not None else _root_for(path, found)
    if entry:
        return _engine_from_spec(
            spec,
            found,
            root,
            {name: FlagSpec(**table) for name, table in entry["specs"].items()},
            version=entry.get("version"),
        )
    engine = _build_engine(spec, path, binary, explicit, found, launcher)
    # Only a full flag list is worth reusing. A seed-only result (help failed)
    # is served for this call but not persisted, so the next run probes again.
    if engine is not None and engine.complete:
        cache[key] = {
            "specs": {name: _spec_to_table(s) for name, s in engine.specs.items()},
            "version": engine.version,
        }
        _cache_save(cache)
    return engine
