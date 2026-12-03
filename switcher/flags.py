"""Declarative flag specifications.

A `FlagSpec` describes a single command-line flag: its canonical long name,
aliases, whether it takes a value and what type it holds. Specs come from two
places:

* a static seed (`SEED_SPECS`) covering the flags llama.cpp has had for a long
  time -- used as metadata for validation and as a fallback when `--help` is
  unavailable;
* `parse_help()` -- the authoritative list for one concrete binary, which is
  how different engines/forks/versions are handled without code changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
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
    #: The whole `--help` line, kept for the info box when parsing is unsure.
    raw_help: str = ""


def normalize(name: str) -> str:
    """`--ctx-size`, `-c` -> canonical lookup key (dashes stripped, lower)."""
    return name.strip().lstrip("-").lower()


_OPTION_RE = re.compile(r"^-{1,2}[A-Za-z0-9][\w.-]*$")
_PLACEHOLDER_RE = re.compile(r"^[A-Za-z][\w,.<>|/-]*$")
_BRACKET_RE = re.compile(r"^\[[^\]]*\]$")
_COLUMN_SPLIT_RE = re.compile(r"\s{2,}")


def _is_option(token: str) -> bool:
    """`--flag`, `--flag=value`, `-c,` are options; descriptions are not."""
    return bool(_OPTION_RE.match(token.rstrip(",").partition("=")[0]))

# Parsing heuristics, not engine data: `--help` only gives a placeholder name.
_INT_PLACEHOLDERS = {"N", "SIZE", "COUNT", "NUM", "MAX", "MIN", "LEVEL", "PORT", "SEED", "K", "ID"}
_PATH_MARKERS = ("FNAME", "PATH", "FILE", "DIR", "NAME")


def _value_type(placeholders: list[str]) -> ValueType:
    if not placeholders:
        return "str"
    token = placeholders[0].upper()
    head = token.split(",")[0]
    if head in _INT_PLACEHOLDERS:
        return "int"
    if head in {"F", "P", "T", "TEMP"}:
        return "float"
    if any(marker in head for marker in _PATH_MARKERS):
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
        if _is_option(token):
            option, sep, value = token.partition("=")
            target = longs if option.startswith("--") else shorts
            target.append(option)
            if sep and value:
                placeholders.append(value)
            continue
        placeholders.append(token)
    return shorts, longs, placeholders, brackets


def _build_spec(head: list[str], description: str) -> FlagSpec | None:
    shorts, longs, placeholders, brackets = _classify(head)
    if not longs and not shorts:
        return None
    if longs:
        name = longs[0][2:]
        aliases = tuple([*shorts, *longs[1:]])
    elif shorts:
        # A line that documents only a short form (`-m`) still names a flag;
        # using the bare letter as the canonical name would shadow the real
        # long name parsed elsewhere.
        name = shorts[0].lstrip("-")
        aliases = tuple(shorts[1:])
    else:
        return None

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


def _split_columns(line: str) -> list[str]:
    """Split a help line into the flag column and the description.

    `-c, --ctx-size N    size of the prompt context` -> ["-c,", "--ctx-size", "N",
    "   size of ..."]  (runs of 2+ spaces are the column separator).
    """
    parts: list[str] = []
    last = 0
    for match in _COLUMN_SPLIT_RE.finditer(line):
        parts.append(line[last : match.start()])
        last = match.end()
    parts.append(line[last:])
    return [part for part in parts if part]


def _split_grouped_flags(tokens: list[str]) -> list[list[str]]:
    """Split a flag column into one group per option.

    `-c, --ctx-size N`                    -> one group (short + long + value)
    `--temperature F --top-k N --seed N`  -> three groups
    A new group starts at an option token once the previous group already saw
    a value placeholder.
    """
    groups: list[list[str]] = []
    head: list[str] = []
    has_value = False
    for token in tokens:
        is_option = _is_option(token.rstrip(","))
        if is_option and head and has_value:
            groups.append(head)
            head, has_value = [], False
        head.append(token)
        if not is_option and not _BRACKET_RE.match(token):
            has_value = True
    if head:
        groups.append(head)
    return groups


def parse_help(text: str, pattern: str | None = None) -> dict[str, FlagSpec]:
    """Parse `--help` output into specs keyed by canonical name.

    Handles both llama.cpp (one flag per line) and strata (several flags per
    line, mixed placeholders) layouts. A family may override the column split
    with `help_regex`, which must expose named groups `flags` and `desc`.

    Descriptions that wrap onto following indented lines are folded back in, so
    the info box can show the whole text rather than its first line.
    """
    compiled = re.compile(pattern) if pattern else None
    specs: dict[str, FlagSpec] = {}
    #: Specs created by the last flag line; a wrapped description continues them.
    last: list[str] = []

    def add(raw_line: str, head_parts: list[list[str]], description: str) -> None:
        nonlocal last
        last = []
        for head_part in head_parts:
            spec = _build_spec(head_part, description)
            if spec is not None and spec.name not in specs:
                specs[spec.name] = replace(spec, raw_help=raw_line)
                last.append(spec.name)

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            last = []
            continue
        if not stripped.startswith("-"):
            # Indented continuation of the previous description.
            if last:
                for name in last:
                    spec = specs[name]
                    text_so_far = f"{spec.help} {stripped}".strip()
                    specs[name] = replace(
                        spec, help=text_so_far, raw_help=spec.raw_help + "\n" + raw.strip()
                    )
            continue
        if compiled is not None:
            match = compiled.match(stripped)
            if match is None:
                last = []
                continue
            groups = match.groupdict()
            head = groups.get("flags") or ""
            description = (groups.get("desc") or "").strip()
            add(stripped, _split_grouped_flags(head.split()), description)
            continue
        parts = _split_columns(stripped)
        # A flag is only defined when its column starts with the option itself.
        # Description continuations are indented and may mention `--flag 0 ...`
        # in prose; those must not redefine an already parsed flag.
        if not parts or not _is_option(parts[0].split()[0]):
            last = []
            continue
        # llama.cpp sometimes splits one flag across columns:
        #   `-c,    --ctx-size N    size of the prompt context`
        # Keep merging columns while they still start with an option.
        head = parts[0]
        index = 1
        while index < len(parts):
            token = parts[index].split()[0] if parts[index].split() else ""
            if not _is_option(token):
                break
            head += " " + parts[index]
            index += 1
        description = " ".join(parts[index:])
        add(stripped, _split_grouped_flags(head.split()), description)
    return specs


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
            raw_help=parsed.raw_help or known.raw_help,
        )
    return merged
