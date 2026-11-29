from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w


def config_path() -> Path:
    # Explicit override first: tests and portable installs must never touch the
    # user's real config.
    override = os.environ.get("SWITCHER_CONFIG")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "switcher" / "config.toml"


@dataclass
class Profile:
    name: str
    args: list[str] = field(default_factory=list)
    port: int = 8080
    env: dict[str, str] = field(default_factory=dict)
    flags: dict[str, object] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    #: Run config a wrapper-script engine starts from (strata's strata-*.json).
    config: str = ""


@dataclass
class Build:
    name: str
    path: str
    #: Empty means "let the engine description decide" (data/engines.toml).
    binary: str = ""
    env: dict[str, str] = field(default_factory=dict)
    profiles: list[Profile] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    #: Explicit engine family chosen when the build was added ("auto" = detect).
    engine: str = "auto"


@dataclass
class Config:
    builds: list[Build] = field(default_factory=list)
    model_dirs: list[str] = field(default_factory=list)


def _profile_from_dict(raw: dict) -> Profile:
    return Profile(
        name=raw["name"],
        args=list(raw.get("args", [])),
        port=int(raw.get("port", 8080)),
        env=dict(raw.get("env", {})),
        flags=dict(raw.get("flags", {})),
        extra_args=list(raw.get("extra_args", [])),
        config=raw.get("config", ""),
    )


def _build_from_dict(raw: dict) -> Build:
    return Build(
        name=raw["name"],
        path=raw["path"],
        binary=raw.get("binary", ""),
        env=dict(raw.get("env", {})),
        profiles=[_profile_from_dict(p) for p in raw.get("profile", [])],
        tags=list(raw.get("tags", [])),
        engine=raw.get("engine", "auto"),
    )


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    if not path.is_file():
        return Config()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Config(
        builds=[_build_from_dict(b) for b in raw.get("build", [])],
        model_dirs=[str(d) for d in raw.get("model_dirs", [])],
    )


def save_config(config: Config, path: Path | None = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "build": [
            {
                "name": build.name,
                "path": build.path,
                "binary": build.binary,
                "env": build.env,
                "tags": build.tags,
                "engine": build.engine,
                "profile": [
                    {
                        "name": p.name,
                        "args": p.args,
                        "port": p.port,
                        "env": p.env,
                        "flags": p.flags,
                        "extra_args": p.extra_args,
                        "config": p.config,
                    }
                    for p in build.profiles
                ],
            }
            for build in config.builds
        ],
        "model_dirs": config.model_dirs,
    }
    path.write_text(tomli_w.dumps(data), encoding="utf-8")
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
