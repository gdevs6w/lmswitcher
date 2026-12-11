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

import json
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import resolve_binary
from .flags import FlagSpec, merge_specs, normalize, parse_help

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


def _user_config_path() -> Path | None:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = base / "switcher" / "engines.toml"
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


def _load_all() -> None:
    global _SEEDS, _ENGINES
    data = _read_toml(DATA_DIR / "engines.toml")
    user_path = _user_config_path()
    if user_path is not None:
        data = _merge_user(data, _read_toml(user_path))

    _SEEDS = {
        seed_name: {normalize(flag): _flag_from_table(flag, table) for flag, table in flags.items()}
        for seed_name, flags in data.get("seeds", {}).items()
    }
    _ENGINES = [_spec_from_table(table) for table in data.get("engine", [])]


def reload_engines() -> None:
    """Drop cached data so a changed engines.toml is picked up."""
    global _SEEDS, _ENGINES
    _SEEDS, _ENGINES = {}, []
    all_engines()


def all_engines() -> list[EngineSpec]:
    if not _ENGINES:
        _load_all()
    return _ENGINES


def load_seed(name: str) -> dict[str, FlagSpec]:
    if not _SEEDS:
        _load_all()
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
# paths: root, wrapper script, run configs
# --------------------------------------------------------------------------- #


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
            timeout=10,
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


def _version_from_files(found: Path, spec: EngineSpec) -> str | None:
    directory = found.parent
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


def load_engine(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    found = find_binary(spec, path, binary)
    launcher = find_launcher_for(path, spec)
    if found is None:
        # A wrapper engine (strata) is started by its Python script; the engine
        # binary may live in a subfolder we were not pointed at.
        if launcher is None or not explicit:
            return None
        script, root = launcher
        return _engine_from_spec(spec, None, root, spec.seed_specs())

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
        version=_version_from_files(found, spec),
        complete=complete,
    )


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
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"__version__": CACHE_VERSION, "engines": data}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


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
    engine = load_engine(spec, path, binary, explicit)
    # Only a full flag list is worth reusing. A seed-only result (help failed)
    # is served for this call but not persisted, so the next run probes again.
    if engine is not None and engine.complete:
        cache[key] = {
            "specs": {name: _spec_to_table(s) for name, s in engine.specs.items()},
            "version": engine.version,
        }
        _cache_save(cache)
    return engine
