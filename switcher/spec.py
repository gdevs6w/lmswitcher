"""Launch templates: a profile's command + engine placeholders -> argv.

A profile stores its command as *engine arguments* (`--model {model} -c 8192`),
and the engine stores how to start itself (`{binary} {args}`, or a wrapper
template). Splitting, quoting and validation live here so `runner` stays dumb.

Quoting is ours, not `shlex`'s: `shlex.split` is POSIX-only and eats the
backslashes in `C:\\models\\qwen.gguf`.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from .engines import Engine

#: Placeholders the command templates may use.
PLACEHOLDERS = ("binary", "args", "port", "host", "root", "python", "launcher", "config", "ready")

_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')
_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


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
    """The engine arguments a profile describes, after alias canonicalisation."""

    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def split_command(text: str) -> list[str]:
    """Split a command string into tokens, keeping Windows paths intact."""
    return [_unquote(match.group(0)) for match in _TOKEN_RE.finditer(text or "")]


def quote(token: str) -> str:
    """Quote a token for display if it contains whitespace or quotes."""
    if not token or re.search(r'[\s"]', token):
        return '"' + token.replace('"', '\\"') + '"'
    return token


def join_command(args: list[str]) -> str:
    return " ".join(quote(token) for token in args)


def unknown_placeholders(template: str) -> list[str]:
    return [name for name in _PLACEHOLDER_RE.findall(template) if name not in PLACEHOLDERS]


def render_template(template: str, values: dict[str, Any]) -> list[str]:
    """Expand `{placeholder}`s in a template into argv tokens.

    A placeholder that fills a whole token and has a non-string value (the argv
    list in `{args}`) is spliced in; inside a token it becomes text.
    """
    argv: list[str] = []
    for token in split_command(template):
        match = _PLACEHOLDER_RE.fullmatch(token)
        if match is not None:
            value = values.get(match.group(1))
            if value is None or value == "":
                continue
            if isinstance(value, (list, tuple)):
                argv.extend(str(item) for item in value)
            else:
                argv.append(str(value))
            continue
        argv.append(_PLACEHOLDER_RE.sub(lambda m: str(values.get(m.group(1)) or ""), token))
    return argv


def resolve(
    profile_args: list[str],
    env: dict[str, str] | None = None,
    engine: Engine | None = None,
) -> LaunchSpec:
    """Canonicalise flag aliases to long names (`-c` -> `--ctx-size`)."""
    args = list(profile_args)
    if engine is not None:
        canonical: list[str] = []
        for token in args:
            if token.startswith("-") and token not in ("-", "--"):
                name = engine.canonical(token)
                if name is not None:
                    canonical.append("--" + name)
                    continue
            canonical.append(token)
        args = canonical
    return LaunchSpec(args=args, env=dict(env or {}))


def iter_flags(args: list[str]) -> list[tuple[str, str | None]]:
    """Pair each `--flag` token with its value, or None for a bare flag."""
    pairs: list[tuple[str, str | None]] = []
    index = 0
    while index < len(args):
        token = args[index]
        if not token.startswith("-") or token in ("-", "--"):
            index += 1
            continue
        name = token.lstrip("-")
        if "=" in name:
            name, _, value = name.partition("=")
            pairs.append((name.lower(), value))
            index += 1
            continue
        has_value = index + 1 < len(args) and not args[index + 1].startswith("--")
        pairs.append((name.lower(), args[index + 1] if has_value else None))
        index += 2 if has_value else 1
    return pairs


def check(engine: Engine, spec: LaunchSpec) -> list[Problem]:
    """Flag names must exist for this engine; typed values must parse."""
    problems: list[Problem] = []
    known = list(engine.specs)
    binary = engine.binary.name if engine.binary is not None else engine.family
    for name, value in iter_flags(spec.args):
        fspec = engine.spec(name)
        if fspec is None:
            match = difflib.get_close_matches(name, known, n=1, cutoff=0.7)
            problems.append(
                Problem(
                    level="error",
                    flag="--" + name,
                    message=f"not supported by {engine.family} ({binary})",
                    suggestion=match[0] if match else None,
                )
            )
            continue
        if fspec.kind == "bool":
            continue
        if value is None:
            problems.append(Problem("error", "--" + name, "value is required"))
        elif fspec.value_type == "int":
            try:
                int(value)
            except ValueError:
                problems.append(Problem("error", "--" + name, f"expected int, got {value!r}"))
        elif fspec.value_type == "float":
            try:
                float(value)
            except ValueError:
                problems.append(Problem("error", "--" + name, f"expected number, got {value!r}"))
    return problems


def errors(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.level == "error"]
