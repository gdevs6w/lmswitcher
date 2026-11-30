"""Engine descriptions loaded from data, not code.

`switcher/data/engines.toml` is the single source of truth: binary names,
fallback flag seeds, which flags prove an engine's identity, whether it has a
port concept, how its version is reported, and which processes belong to it.
A user file (``%APPDATA%/switcher/engines.toml``) is merged on top, so adding
an engine or fixing a fork needs no Python changes.

What stays in code is what is genuinely logic, not data: parsing ``--help``,
merging it over a seed, and rendering flags back into argv.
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


@dataclass
class EngineSpec:
    """One engine description, straight from engines.toml."""

    family: str
    label: str
    binaries: tuple[str, ...]
    seed: str = ""
    markers: tuple[str, ...] = ()
    path_markers: tuple[str, ...] = ()
    needs_host_port: bool = True
    server_flag: str = ""
    version_files: tuple[str, ...] = ("--version",)
    health_path: str = "/health"
    process_names: tuple[str, ...] = ()
    #: Example arguments for the profile form (engine-specific flag names).
    args_hint: str = ""
    #: Default port shown in the profile form; "" means the engine has no port.
    port_hint: str = ""
    #: Some engines are started through a wrapper script that takes a JSON run
    #: config (strata: `python serve/server.py --engine strata --config X.json`).
    #: Empty means the binary itself is the server.
    launcher: str = ""
    #: Directory, relative to the engine root, holding run configs to choose from.
    config_glob: str = ""

    @property
    def has_port(self) -> bool:
        return bool(self.port_hint)

    @property
    def uses_config(self) -> bool:
        return bool(self.launcher)

    def seed_specs(self) -> dict[str, FlagSpec]:
        return load_seed(self.seed)


@dataclass
class Engine:
    family: str
    binary: Path
    specs: dict[str, FlagSpec] = field(default_factory=dict)
    version: str | None = None
    source: str = "seed"
    needs_host_port: bool = True
    server_flag: str = ""
    health_path: str = "/health"
    args_hint: str = ""
    port_hint: str = ""
    #: Root the build's paths are relative to (the engine checkout).
    root: Path | None = None
    #: Wrapper script that starts the HTTP server (strata). Empty = binary is the server.
    launcher: str = ""
    #: Glob for run configs the user can pick from.
    config_glob: str = ""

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
_PRESETS: dict[str, dict[str, dict[str, object]]] = {}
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


def _spec_from_table(table: dict) -> EngineSpec:
    family = table["family"]
    return EngineSpec(
        family=family,
        label=table.get("label", family),
        binaries=tuple(table.get("binaries", (family,))),
        seed=table.get("seed", ""),
        markers=tuple(table.get("markers", ())),
        path_markers=tuple(table.get("path_markers", ())),
        needs_host_port=bool(table.get("needs_host_port", True)),
        server_flag=table.get("server_flag", ""),
        version_files=tuple(table.get("version_files", ("--version",))),
        health_path=table.get("health_path", "/health"),
        process_names=tuple(table.get("process_names", ())),
        args_hint=table.get("args_hint", ""),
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
    global _SEEDS, _PRESETS, _ENGINES
    data = _read_toml(DATA_DIR / "engines.toml")
    user_path = _user_config_path()
    if user_path is not None:
        data = _merge_user(data, _read_toml(user_path))

    _SEEDS = {
        seed_name: {normalize(flag): _flag_from_table(flag, table) for flag, table in flags.items()}
        for seed_name, flags in data.get("seeds", {}).items()
    }
    _PRESETS = {
        family: {name: dict(values) for name, values in presets.items()}
        for family, presets in data.get("presets", {}).items()
    }
    _ENGINES = [_spec_from_table(table) for table in data.get("engine", [])]


def reload_engines() -> None:
    """Drop cached data so a changed engines.toml is picked up."""
    global _SEEDS, _PRESETS, _ENGINES
    _SEEDS, _PRESETS, _ENGINES = {}, {}, []
    all_engines()


def load_presets(family: str) -> dict[str, dict[str, object]]:
    """Presets for an engine family, falling back to its seed name."""
    if not _SEEDS:
        _load_all()
    if family in _PRESETS:
        return dict(_PRESETS[family])
    spec = engine_spec(family) if family else None
    if spec is not None and spec.seed in _PRESETS:
        return dict(_PRESETS[spec.seed])
    return {}


def find_preset(name: str) -> dict[str, object] | None:
    """A preset by name from any engine (first match)."""
    if not _SEEDS:
        _load_all()
    for presets in _PRESETS.values():
        if name in presets:
            return dict(presets[name])
    return None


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


def default_binary() -> str:
    for spec in all_engines():
        if spec.binaries:
            return spec.binaries[0]
    return "llama-server"


# --------------------------------------------------------------------------- #
# probing a concrete binary
# --------------------------------------------------------------------------- #


def workdir_for(path: str) -> str:
    root = Path(path).expanduser()
    return str(root.parent if root.is_file() else root)


def _fill_root(pattern: str, root: Path) -> Path:
    return Path(pattern.replace("{root}", str(root)).replace("/", os.sep))


def find_project_root(start: Path | str) -> Path | None:
    """Walk up from a build path to the directory a `{root}/...` pattern fits.

    A build may point at `terminal/bin` or `terminal/engine-poly`; the wrapper
    and the run configs live at the repository root above them.
    """
    base = Path(start).expanduser()
    if base.is_file():
        base = base.parent
    for candidate in [base, *base.parents]:
        if (candidate / "terminal" / "serve" / "server.py").is_file():
            return candidate
        if list(candidate.glob("terminal/strata-*.json")):
            return candidate
    return None


def find_launcher(engine: Engine) -> Path | None:
    """The wrapper script that starts the HTTP server, if this engine has one."""
    if not engine.launcher or engine.root is None:
        return None
    for root in (engine.root, find_project_root(engine.root)):
        if root is None:
            continue
        path = _fill_root(engine.launcher, root)
        if path.is_file():
            return path
    return None


def find_launcher_for(build_path: str | Path, spec: EngineSpec) -> tuple[Path, Path] | None:
    """The wrapper script and the project root for a build directory."""
    if not spec.launcher:
        return None
    base = Path(build_path).expanduser()
    roots = [base, find_project_root(base)]
    for root in roots:
        if root is None:
            continue
        path = _fill_root(spec.launcher, root)
        if path.is_file():
            return path, root
    return None


def uses_config(engine: Engine | None) -> bool:
    """True when the engine can only be started through its wrapper script."""
    return engine is not None and find_launcher(engine) is not None


def find_configs(root: Path | str, spec: EngineSpec) -> list[Path]:
    """Run configs the user can pick for this engine (e.g. strata-*.json)."""
    if not spec.config_glob:
        return []
    base = Path(root).expanduser()
    for candidate in (base, find_project_root(base)):
        if candidate is None:
            continue
        pattern = _fill_root(spec.config_glob, candidate)
        directory = pattern.parent
        if directory.is_dir():
            return sorted(directory.glob("*" + (pattern.suffix or ".json")))
    return []


def read_run_config(path: Path) -> dict:
    """Read a run config's few fields switcher needs; never raises."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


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


def load_engine(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    found = find_binary(spec, path, binary)
    if found is None:
        return None
    workdir = workdir_for(path)
    text = _run(found, workdir, "--help")
    parsed = parse_help(text) if text else {}
    seed = spec.seed_specs()
    recognized = explicit or _looks_like(spec, found, path)

    if parsed and any(marker in parsed for marker in spec.markers):
        specs, source = merge_specs(seed, parsed), "help"
    elif recognized and seed:
        # Recognizable engine whose help layout we don't understand: trust the seed.
        specs, source = (merge_specs(seed, parsed), "help") if parsed else (seed, "seed")
    else:
        # Unknown binary: do not pretend it is this engine.
        return None

    return Engine(
        family=spec.family,
        binary=found,
        specs=specs,
        version=_version_from_files(found, spec),
        source=source,
        needs_host_port=spec.needs_host_port,
        server_flag=spec.server_flag,
        health_path=spec.health_path,
        args_hint=spec.args_hint,
        port_hint=spec.port_hint,
        root=Path(path).expanduser() if Path(path).expanduser().is_dir() else found.parent,
        launcher=spec.launcher,
        config_glob=spec.config_glob,
    )


# --------------------------------------------------------------------------- #
# on-disk cache (probing --help is not free)
# --------------------------------------------------------------------------- #

CACHE_VERSION = 4


def cache_path() -> Path:
    override = os.environ.get("SWITCHER_CACHE_DIR")
    if override:
        return Path(override) / "engines.json"
    return Path.home() / ".cache" / "switcher" / "engines.json"


def _cache_load() -> dict[str, dict]:
    path = cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if data.get("__version__") != CACHE_VERSION:
        return {}
    entries = data.get("engines", {})
    return entries if isinstance(entries, dict) else {}


def _cache_save(data: dict[str, dict]) -> None:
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
    }


def load_engine_cached(
    spec: EngineSpec, path: str, binary: str | None, explicit: bool = False
) -> Engine | None:
    found = find_binary(spec, path, binary)
    if found is None:
        # Wrapper engines (strata) are started by their Python script; the
        # engine binary may live in a subfolder we were not pointed at.
        root = find_project_root(path)
        if not explicit or root is None or find_launcher_for(root, spec) is None:
            return None
        return Engine(
            family=spec.family,
            binary=Path(root),
            specs=spec.seed_specs(),
            source="seed",
            needs_host_port=spec.needs_host_port,
            server_flag=spec.server_flag,
            health_path=spec.health_path,
            args_hint=spec.args_hint,
            port_hint=spec.port_hint,
            root=root,
            launcher=spec.launcher,
            config_glob=spec.config_glob,
        )
    key = _cache_key(found) + f"|{spec.family}|{int(explicit)}"
    cache = _cache_load()
    entry = cache.get(key)
    if entry:
        return Engine(
            family=spec.family,
            binary=found,
            specs={name: FlagSpec(**table) for name, table in entry["specs"].items()},
            version=entry.get("version"),
            source=entry.get("source", "cache"),
            needs_host_port=spec.needs_host_port,
            server_flag=spec.server_flag,
            health_path=spec.health_path,
            args_hint=spec.args_hint,
            port_hint=spec.port_hint,
            root=Path(path).expanduser() if Path(path).expanduser().is_dir() else found.parent,
            launcher=spec.launcher,
            config_glob=spec.config_glob,
        )
    engine = load_engine(spec, path, binary, explicit)
    if engine is not None:
        cache[key] = {
            "specs": {name: _spec_to_table(s) for name, s in engine.specs.items()},
            "version": engine.version,
            "source": engine.source,
        }
        _cache_save(cache)
    return engine


def load_engine_for_family(family: str, path: str, binary: str | None) -> Engine | None:
    spec = engine_spec(family)
    if spec is None:
        return None
    return load_engine_cached(spec, path, binary)
