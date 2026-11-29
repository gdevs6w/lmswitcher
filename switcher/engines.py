"""Engine adapters: how a concrete binary differs from its siblings.

An adapter answers three questions the rest of the app needs:

* which binary should be launched and how does it spell its flags;
* which flags does *this* binary actually accept (parsed from `--help`);
* how do we know it finished booting (health endpoint, log marker).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import resolve_binary
from .flags import SEED_SPECS, FlagSpec, merge_specs, parse_help


@dataclass
class Engine:
    family: str
    binary: Path
    specs: dict[str, FlagSpec] = field(default_factory=dict)
    version: str | None = None
    source: str = "seed"

    def spec(self, name: str) -> FlagSpec | None:
        return self.specs.get(name)

    def canonical(self, name: str) -> str | None:
        """Resolve a flag name or any alias (`-m`, `--n-gpu-layers`) to canonical."""
        key = name.strip()
        bare = key.lstrip("-").lower()
        if bare in self.specs:
            return bare
        for canonical_name, spec in self.specs.items():
            for alias in spec.aliases:
                if alias.lstrip("-").lower() == bare:
                    return canonical_name
        return None

    def supports(self, name: str) -> bool:
        return self.canonical(name) is not None


class EngineAdapter:
    family = "generic"
    binary_names: tuple[str, ...] = ("llama-server",)
    long_options = True
    health_path = "/health"
    ready_marker: re.Pattern[str] | None = None

    def find_binary(self, path: str, binary: str | None) -> Path | None:
        for candidate in ([binary] if binary else []) + list(self.binary_names):
            if not candidate:
                continue
            found = resolve_binary(path, candidate)
            if found is not None:
                return found
        return None

    def read_specs(self, binary: Path, workdir: str) -> tuple[dict[str, FlagSpec], str]:
        text = _run_help(binary, workdir, "--help")
        parsed = parse_help(text) if text else {}
        if not looks_like_llama(parsed):
            return {}, "unknown"
        return merge_specs(SEED_SPECS, parsed), ("help" if parsed else "seed")


#: Flags whose presence in `--help` means "this really is a llama.cpp-style server".
ENGINE_MARKERS = ("ctx-size", "gpu-layers", "n-gpu-layers", "flash-attn", "model")


def looks_like_llama(parsed: dict[str, FlagSpec]) -> bool:
    return sum(1 for name in ENGINE_MARKERS if name in parsed) >= 2


class LlamaCppAdapter(EngineAdapter):
    family = "llama.cpp"
    binary_names = ("llama-server", "server")


class StrataAdapter(EngineAdapter):
    family = "strata"
    binary_names = ("llama-server", "strata", "strata-server")
    health_path = "/health"
    ready_marker = re.compile(r"listening on|server is listening", re.IGNORECASE)


ADAPTERS: list[EngineAdapter] = [StrataAdapter(), LlamaCppAdapter()]

#: Families offered in the "Add build" picker. `auto` lets detection decide.
AUTO_ENGINE = "auto"
ENGINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto (detect)", AUTO_ENGINE),
    ("llama.cpp", "llama.cpp"),
    ("strata", "strata"),
)


def adapter_by_family(family: str | None) -> EngineAdapter | None:
    for adapter in ADAPTERS:
        if adapter.family == family:
            return adapter
    return None


def adapter_for(
    tags: list[str], binary: str | None = None, engine: str = AUTO_ENGINE
) -> EngineAdapter:
    if engine and engine != AUTO_ENGINE:
        explicit = adapter_by_family(engine)
        if explicit is not None:
            return explicit
    blob = " ".join(tags + ([binary] if binary else [])).lower()
    if "strata" in blob:
        return ADAPTERS[0]
    return ADAPTERS[1]


def workdir_for(path: str) -> str:
    root = Path(path).expanduser()
    return str(root.parent if root.is_file() else root)


def _run_help(binary: Path, workdir: str, flag: str) -> str:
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


def load_engine(
    adapter: EngineAdapter, path: str, binary: str | None, family: str | None = None
) -> Engine | None:
    found = adapter.find_binary(path, binary)
    if found is None:
        return None
    workdir = workdir_for(path)
    specs, source = adapter.read_specs(found, workdir)
    if not specs:
        # An explicitly chosen family must still be launchable; fall back to the
        # seed so validation uses the known llama.cpp flag set.
        if family in ("llama.cpp", "strata"):
            specs, source = SEED_SPECS, "seed-forced"
        else:
            return None
    version = detect_version(_run_help(found, workdir, "--version"))
    return Engine(
        family=family or adapter.family,
        binary=found,
        specs=specs,
        version=version,
        source=source,
    )


#: Bump when the meaning of a cache entry changes (e.g. engine validation rules),
#: so entries written by older versions are ignored instead of trusted.
CACHE_VERSION = 2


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


def load_engine_cached(
    adapter: EngineAdapter, path: str, binary: str | None, family: str | None = None
) -> Engine | None:
    found = adapter.find_binary(path, binary)
    if found is None:
        return None
    key = _cache_key(found) + f"|{family or adapter.family}"
    cache = _cache_load()
    entry = cache.get(key)
    if entry:
        specs = {name: FlagSpec(**spec) for name, spec in entry["specs"].items()}
        return Engine(
            family=family or adapter.family,
            binary=found,
            specs=specs,
            version=entry.get("version"),
            source=entry.get("source", "cache"),
        )
    engine = load_engine(adapter, path, binary, family)
    if engine is not None:
        cache[key] = {
            "specs": {
                name: {
                    "name": spec.name,
                    "aliases": list(spec.aliases),
                    "kind": spec.kind,
                    "value_type": spec.value_type,
                    "default": spec.default,
                    "optional_value": spec.optional_value,
                    "help": spec.help,
                }
                for name, spec in engine.specs.items()
            },
            "version": engine.version,
            "source": engine.source,
        }
        _cache_save(cache)
    return engine
