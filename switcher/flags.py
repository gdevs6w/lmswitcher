"""Declarative flag specifications.

A `FlagSpec` describes a single command-line flag: its canonical long name,
aliases, how its value should be rendered and what type it holds. Specs come
from two places:

* a static seed (`SEED_SPECS`) covering the flags llama.cpp has had for a long
  time -- used as rendering metadata and as a fallback when `--help` is
  unavailable;
* `parse_help()` -- the authoritative list for one concrete binary, which is
  how different engines/forks/versions are handled without code changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["bool", "value"]
ValueType = Literal["int", "float", "str", "path"]


@dataclass(frozen=True)
class FlagSpec:
    name: str
    aliases: tuple[str, ...] = ()
    kind: Kind = "value"
    value_type: ValueType = "str"
    default: object = None
    optional_value: bool = False
    help: str = ""

    def forms(self) -> tuple[str, ...]:
        return ("--" + self.name, *self.aliases)


def normalize(name: str) -> str:
    """`--ctx-size`, `-c` -> canonical lookup key (dashes stripped, lower)."""
    return name.strip().lstrip("-").lower()


_OPTION_RE = re.compile(r"^-{1,2}[A-Za-z0-9][\w.-]*$")
_PLACEHOLDER_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_BRACKET_RE = re.compile(r"^\[[^\]]*\]$")

_INT_PLACEHOLDERS = {"N", "SIZE", "COUNT", "NUM", "MAX", "MIN", "LEVEL", "PORT", "SEED"}
_PATH_MARKERS = ("FNAME", "PATH", "FILE", "DIR", "NAME")


def _value_type(placeholders: list[str]) -> ValueType:
    if not placeholders:
        return "str"
    token = placeholders[0].upper()
    if token in _INT_PLACEHOLDERS:
        return "int"
    if token in {"F", "P", "T", "TEMP"}:
        return "float"
    if any(marker in token for marker in _PATH_MARKERS):
        return "path"
    return "str"


def _classify(head: list[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    shorts: list[str] = []
    longs: list[str] = []
    placeholders: list[str] = []
    brackets: list[str] = []
    for raw in head:
        token = raw.rstrip(",")
        if not token:
            continue
        if _BRACKET_RE.match(token):
            brackets.append(token[1:-1])
            continue
        if _OPTION_RE.match(token):
            option, sep, value = token.partition("=")
            target = longs if option.startswith("--") else shorts
            target.append(option)
            if sep and value:
                placeholders.append(value)
            continue
        if _PLACEHOLDER_RE.match(token):
            placeholders.append(token)
    return shorts, longs, placeholders, brackets


def _build_spec(head: list[str], description: str) -> FlagSpec | None:
    shorts, longs, placeholders, brackets = _classify(head)
    if not longs and not shorts:
        return None
    if longs:
        name = longs[0][2:]
        aliases = tuple([*shorts, *longs[1:]])
    else:
        name = shorts[0].lstrip("-")
        aliases = tuple(shorts[1:])

    if brackets:
        kind: Kind = "bool"
        optional = True
        placeholders = placeholders or []
    elif placeholders:
        kind = "value"
        optional = False
    else:
        kind = "bool"
        optional = False

    return FlagSpec(
        name=normalize(name),
        aliases=aliases,
        kind=kind,
        value_type=_value_type(placeholders) if kind == "value" else "str",
        optional_value=optional,
        help=description.strip(),
    )


def _head_token(token: str) -> bool:
    stripped = token.rstrip(",")
    return bool(
        stripped
        and (
            _OPTION_RE.match(stripped)
            or _PLACEHOLDER_RE.match(stripped)
            or _BRACKET_RE.match(stripped)
        )
    )


def parse_help(text: str) -> dict[str, FlagSpec]:
    """Parse `llama-server --help` output into specs keyed by canonical name."""
    specs: dict[str, FlagSpec] = {}
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped.startswith("-"):
            continue
        tokens = stripped.split()
        head: list[str] = []
        index = 0
        while index < len(tokens) and _head_token(tokens[index]):
            head.append(tokens[index])
            index += 1
        spec = _build_spec(head, " ".join(tokens[index:]))
        if spec is not None:
            specs[spec.name] = spec
    return specs


def _seed(name: str, *aliases: str, **kwargs: object) -> FlagSpec:
    return FlagSpec(name=normalize(name), aliases=aliases, **kwargs)  # type: ignore[arg-type]


SEED_SPECS: dict[str, FlagSpec] = {
    spec.name: spec
    for spec in [
        _seed("model", "-m", value_type="path"),
        _seed("ctx-size", "-c", value_type="int", default=4096),
        _seed("predict", "-n", "--n-predict", value_type="int", default=-1),
        _seed("gpu-layers", "-ngl", "--n-gpu-layers", value_type="int", default=0),
        _seed("batch-size", "-b", value_type="int", default=2048),
        _seed("ubatch-size", "-ub", value_type="int", default=512),
        _seed("threads", "-t", value_type="int"),
        _seed("threads-batch", "-tb", value_type="int"),
        _seed("parallel", "-np", value_type="int", default=1),
        _seed("flash-attn", kind="bool", optional_value=True),
        _seed("jinja", kind="bool"),
        _seed("cont-batching", "-cb", kind="bool"),
        _seed("embedding", kind="bool"),
        _seed("no-mmap", kind="bool"),
        _seed("mlock", kind="bool"),
        _seed("no-warmup", kind="bool"),
        _seed("metrics", kind="bool"),
        _seed("slots", kind="bool"),
        _seed("alias", "-a"),
        _seed("host", value_type="str", default="127.0.0.1"),
        _seed("port", "-p", value_type="int", default=8080),
        _seed("api-key", value_type="str"),
        _seed("chat-template", value_type="str"),
        _seed("reasoning-format", value_type="str"),
        _seed("cache-type-k", "-ctk", value_type="str"),
        _seed("cache-type-v", "-ctv", value_type="str"),
        _seed("rope-freq-base", value_type="float"),
        _seed("rope-freq-scale", value_type="float"),
        _seed("split-mode", "-sm", value_type="str"),
        _seed("main-gpu", "-mg", value_type="int"),
        _seed("tensor-split", "-ts", value_type="str"),
        _seed("draft-model", "-md", value_type="path"),
        _seed("draft-max", "-cd", "--draft", value_type="int"),
        _seed("temp", value_type="float"),
        _seed("top-k", value_type="int"),
        _seed("top-p", value_type="float"),
        _seed("min-p", value_type="float"),
        _seed("repeat-penalty", value_type="float"),
    ]
}


def merge_specs(base: dict[str, FlagSpec], override: dict[str, FlagSpec]) -> dict[str, FlagSpec]:
    """Merge parsed `--help` specs over the seed.

    The seed is authoritative for *rendering metadata* (kind, value type,
    defaults, canonical aliases): `--help` placeholders are ambiguous
    (`--temp N` looks like an int but is a float). The help text is
    authoritative for *existence* -- it is the only complete list for a given
    binary -- and for descriptions.
    """
    merged = dict(base)
    for name, parsed in override.items():
        known = merged.get(name)
        if known is None:
            merged[name] = parsed
            continue
        merged[name] = FlagSpec(
            name=known.name,
            aliases=known.aliases or parsed.aliases,
            kind=known.kind if known.kind == "bool" else parsed.kind,
            value_type=known.value_type,
            default=known.default,
            optional_value=known.optional_value or parsed.optional_value,
            help=parsed.help or known.help,
        )
    return merged
