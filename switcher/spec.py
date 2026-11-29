"""Launch specification: layered flags -> argv.

A profile stores *named* flags, not a raw argv list. Layers are merged in a
fixed order, so a preset can be overridden per profile, and CLI overrides
everything. Rendering and validation live here so `runner` stays dumb.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

from .engines import Engine
from .flags import FlagSpec, normalize


@dataclass
class Problem:
    level: str  # "error" | "warning"
    flag: str
    message: str
    suggestion: str | None = None

    def render(self) -> str:
        text = f"{self.flag}: {self.message}"
        if self.suggestion:
            text += f" (did you mean --{self.suggestion}?)"
        return text


@dataclass
class LaunchSpec:
    flags: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)

    def get(self, name: str, default: Any = None) -> Any:
        return self.flags.get(normalize(name), default)


def _layer(layer: dict[str, Any] | None) -> dict[str, Any]:
    return {normalize(k): v for k, v in (layer or {}).items()}


def resolve(
    engine_defaults: dict[str, Any] | None = None,
    preset: str | None = None,
    model_defaults: dict[str, Any] | None = None,
    profile_flags: dict[str, Any] | None = None,
    cli_flags: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    engine: Engine | None = None,
) -> LaunchSpec:
    """Merge layers low -> high priority. `None` removes an inherited flag.

    Presets come from the engine description (data), not from code, because
    which flags a preset makes sense for is engine-specific.
    """
    from .engines import find_preset, load_presets

    def key(name: str) -> str:
        if engine is not None:
            canonical = engine.canonical(name)
            if canonical is not None:
                return canonical
        return normalize(name)

    preset_layer = None
    if preset:
        if engine is not None:
            preset_layer = load_presets(engine.family).get(preset)
        if preset_layer is None:
            # No engine (or the engine has no such preset): use the preset by
            # name from whichever engine defines it.
            preset_layer = find_preset(preset)

    flags: dict[str, Any] = {}
    layers = [
        engine_defaults,
        preset_layer,
        model_defaults,
        profile_flags,
        cli_flags,
    ]
    for layer in layers:
        for raw_name, value in (layer or {}).items():
            name = key(raw_name)
            if value is None:
                flags.pop(name, None)
            else:
                flags[name] = value
    return LaunchSpec(flags=flags, env=dict(env or {}), extra_args=list(extra_args or []))


def _spec_for(engine: Engine, name: str) -> FlagSpec:
    spec = engine.spec(name)
    if spec is not None:
        return spec
    return FlagSpec(name=name)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render_flags(engine: Engine, spec: LaunchSpec) -> list[str]:
    """Render merged flags into argv fragments, in a stable order."""
    argv: list[str] = []
    for name in _order(engine, spec):
        value = spec.flags[name]
        fspec = _spec_for(engine, name)
        if isinstance(value, bool) or fspec.kind == "bool":
            if bool(value):
                argv.append("--" + fspec.name)
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                argv.extend(["--" + fspec.name, _fmt(item)])
            continue
        argv.extend(["--" + fspec.name, _fmt(value)])
    return argv


def _order(engine: Engine, spec: LaunchSpec) -> list[str]:
    priority = ["model", "alias", "host", "port", "ctx-size"]
    rest = [name for name in spec.flags if name not in priority]
    rest.sort()
    return [name for name in priority if name in spec.flags] + rest


def build_argv(engine: Engine, spec: LaunchSpec) -> list[str]:
    return [str(engine.binary), *render_flags(engine, spec), *spec.extra_args]


def check(engine: Engine, spec: LaunchSpec) -> list[Problem]:
    problems: list[Problem] = []
    known = list(engine.specs)
    for name in spec.flags:
        if name in engine.specs:
            continue
        match = difflib.get_close_matches(name, known, n=1, cutoff=0.7)
        problems.append(
            Problem(
                level="error",
                flag="--" + name,
                message=f"not supported by {engine.family} ({engine.binary.name})",
                suggestion=match[0] if match else None,
            )
        )
    for name, value in spec.flags.items():
        fspec = engine.spec(name)
        if fspec is None or fspec.kind == "bool":
            continue
        if value is None:
            problems.append(Problem("error", "--" + name, "value is required"))
        elif fspec.value_type == "int" and not isinstance(value, int):
            problems.append(Problem("error", "--" + name, f"expected int, got {value!r}"))
        elif fspec.value_type == "float" and not isinstance(value, (int, float)):
            problems.append(Problem("error", "--" + name, f"expected number, got {value!r}"))
        elif fspec.value_type == "int" and isinstance(value, bool):
            problems.append(Problem("error", "--" + name, "expected int, got a bool"))
    return problems


def errors(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.level == "error"]
