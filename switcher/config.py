from __future__ import annotations

import contextlib
import os
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

from .paths import user_config_file


def config_path() -> Path:
    # Explicit override first: tests and portable installs must never touch the
    # user's real config.
    override = os.environ.get("SWITCHER_CONFIG")
    if override:
        return Path(override)
    return user_config_file("config.toml")


@dataclass
class Profile:
    name: str
    #: The engine's own arguments, with `{placeholders}` filled from the run.
    command: str = ""
    port: int = 8080
    env: dict[str, str] = field(default_factory=dict)
    #: Run config a wrapper-script engine starts from (strata's strata-*.json).
    config: str = ""


@dataclass
class Build:
    name: str
    #: The engine folder (the root the user added). Everything else is inside it.
    path: str
    #: Executable path *relative* to `path` ("" = let the engine description
    #: decide). Stored as `exe` in config v2; older files called it `binary`.
    binary: str = ""
    env: dict[str, str] = field(default_factory=dict)
    profiles: list[Profile] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    #: Explicit engine family chosen when the build was added ("auto" = detect).
    engine: str = "auto"


@dataclass
class ProxySettings:
    """The stable front port and the servers behind it.

    `auto_port` makes every launch pick a free port, so a new server can start
    while the old one still holds the profile's own port. `route` decides how a
    request picks its upstream: "model" honours the JSON `model` field and falls
    back to the active server, "active" always uses the active one.
    """

    enabled: bool = False
    listen_host: str = "127.0.0.1"
    listen_port: int = 8080
    auto_port: bool = True
    route: str = "model"
    stop_old_on_swap: bool = True
    startup_timeout: float = 120.0


@dataclass
class Config:
    builds: list[Build] = field(default_factory=list)
    model_dirs: list[str] = field(default_factory=list)
    #: Favorite flags per engine family, shown above the rest in the editor.
    favorites: dict[str, list[str]] = field(default_factory=dict)
    proxy: ProxySettings = field(default_factory=ProxySettings)


#: Current on-disk shape. v2 made a build "an engine folder + an exe inside it";
#: v1 files (no `version`, `binary` instead of `exe`) still load and are upgraded
#: on the next save.
CONFIG_VERSION = 2


def _legacy_command(raw: dict) -> str:
    """Older profiles stored `args`/`flags`; fold them into one command line."""
    from .spec import join_command

    if "command" in raw:
        return str(raw["command"])
    tokens = [str(token) for token in raw.get("args", [])]
    tokens += [str(token) for token in raw.get("extra_args", [])]
    flags = raw.get("flags") or {}
    if flags:
        tokens = []
        for name, value in flags.items():
            tokens.append(f"--{name}")
            if isinstance(value, bool):
                if not value:
                    tokens.pop()
            elif value is not None:
                tokens.append(str(value))
    return join_command(tokens)


def _profile_from_dict(raw: dict) -> Profile:
    return Profile(
        name=raw["name"],
        command=_legacy_command(raw),
        port=int(raw.get("port", 8080)),
        env=dict(raw.get("env", {})),
        config=raw.get("config", ""),
    )


def _build_from_dict(raw: dict) -> Build:
    # v2 calls the executable `exe`; v1 called it `binary` and meant the same
    # thing (a name inside the build folder). Either key fills the same field.
    exe = raw.get("exe", raw.get("binary", ""))
    return Build(
        name=raw["name"],
        path=raw["path"],
        binary=exe,
        env=dict(raw.get("env", {})),
        profiles=[_profile_from_dict(p) for p in raw.get("profile", [])],
        tags=list(raw.get("tags", [])),
        engine=raw.get("engine", "auto"),
    )


def _proxy_from_dict(raw: object) -> ProxySettings:
    """A `[proxy]` table with per-key fallbacks, so old files keep loading."""
    defaults = ProxySettings()
    if not isinstance(raw, dict):
        return defaults

    def boolean(name: str) -> bool:
        value = raw.get(name, getattr(defaults, name))
        return value if isinstance(value, bool) else getattr(defaults, name)

    def integer(name: str) -> int:
        try:
            value = int(raw.get(name, getattr(defaults, name)))
        except (TypeError, ValueError):
            return getattr(defaults, name)
        return value if 0 < value < 65536 else getattr(defaults, name)

    def number(name: str) -> float:
        try:
            value = float(raw.get(name, getattr(defaults, name)))
        except (TypeError, ValueError):
            return getattr(defaults, name)
        return value if value > 0 else getattr(defaults, name)

    host = raw.get("listen_host", defaults.listen_host)
    if not isinstance(host, str) or not host.strip():
        host = defaults.listen_host
    route = raw.get("route", defaults.route)
    if route not in ("model", "active"):
        route = defaults.route
    return ProxySettings(
        enabled=boolean("enabled"),
        listen_host=host.strip(),
        listen_port=integer("listen_port"),
        auto_port=boolean("auto_port"),
        route=route,
        stop_old_on_swap=boolean("stop_old_on_swap"),
        startup_timeout=number("startup_timeout"),
    )


#: (path, mtime_ns, size) -> parsed TOML. The proxy daemon reloads config every
#: couple of seconds; parsing the same unchanged file there was pure overhead.
_RAW_CACHE: dict[str, tuple[int, int, dict]] = {}


def _raw_config(path: Path) -> dict:
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = str(path)
    cached = _RAW_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    _RAW_CACHE[key] = (stat.st_mtime_ns, stat.st_size, raw)
    return raw


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    raw = _raw_config(path)
    if not raw:
        return Config()
    favorites = raw.get("favorites", {})
    return Config(
        builds=[_build_from_dict(b) for b in raw.get("build", [])],
        model_dirs=[str(d) for d in raw.get("model_dirs", [])],
        favorites={
            str(family): [str(flag) for flag in flags]
            for family, flags in favorites.items()
            if isinstance(flags, list)
        }
        if isinstance(favorites, dict)
        else {},
        proxy=_proxy_from_dict(raw.get("proxy", {})),
    )


def save_config(config: Config, path: Path | None = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": CONFIG_VERSION,
        "build": [
            {
                "name": build.name,
                # `path` is the engine folder; `exe` is the executable inside it.
                "path": build.path,
                "exe": build.binary,
                "env": build.env,
                "tags": build.tags,
                "engine": build.engine,
                "profile": [
                    {
                        "name": p.name,
                        "command": p.command,
                        "port": p.port,
                        "env": p.env,
                        "config": p.config,
                    }
                    for p in build.profiles
                ],
            }
            for build in config.builds
        ],
        "model_dirs": config.model_dirs,
        "favorites": {
            family: list(flags) for family, flags in config.favorites.items() if flags
        },
        "proxy": {
            "enabled": config.proxy.enabled,
            "listen_host": config.proxy.listen_host,
            "listen_port": config.proxy.listen_port,
            "auto_port": config.proxy.auto_port,
            "route": config.proxy.route,
            "stop_old_on_swap": config.proxy.stop_old_on_swap,
            "startup_timeout": config.proxy.startup_timeout,
        },
    }
    payload = tomli_w.dumps(data)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(payload)
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
    try:
        stat = path.stat()
        _RAW_CACHE[str(path)] = (stat.st_mtime_ns, stat.st_size, data)
    except OSError:
        pass
    return path


def find_build(config: Config, name: str) -> Build:
    for build in config.builds:
        if build.name == name:
            return build
    raise KeyError(f"build not found: {name}")


def find_profile(build: Build, name: str) -> Profile:
    for profile in build.profiles:
        if profile.name == name:
            return profile
    raise KeyError(f"profile not found: {name}")
