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
_PLACEHOLDER_RE = re.compile(r"^[A-Za-z][\w,.<>|/-]*$")
_BRACKET_RE = re.compile(r"^\[[^\]]*\]$")
_COLUMN_SPLIT_RE = re.compile(r"\s{2,}")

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
        if _OPTION_RE.match(token):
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
        is_option = bool(_OPTION_RE.match(token.rstrip(",")))
        if is_option and head and has_value:
            groups.append(head)
            head, has_value = [], False
        head.append(token)
        if not is_option and not _BRACKET_RE.match(token):
            has_value = True
    if head:
        groups.append(head)
    return groups


def parse_help(text: str) -> dict[str, FlagSpec]:
    """Parse `--help` output into specs keyed by canonical name.

    Handles both llama.cpp (one flag per line) and strata (several flags per
    line, mixed placeholders) layouts.
    """
    specs: dict[str, FlagSpec] = {}
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped.startswith("-"):
            continue
        parts = _split_columns(stripped)
        # A flag is only defined when its column starts with the option itself.
        # Description continuations are indented and may mention `--flag 0 ...`
        # in prose; those must not redefine an already parsed flag.
        if not parts or not _OPTION_RE.match(parts[0].split()[0].rstrip(",")):
            continue
        description = " ".join(parts[1:])
        for head in _split_grouped_flags(parts[0].split()):
            spec = _build_spec(head, description)
            if spec is not None and spec.name not in specs:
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


def _strata(name: str, **kwargs: object) -> FlagSpec:
    return FlagSpec(name=normalize(name), **kwargs)  # type: ignore[arg-type]


#: Strata is a different CLI from llama.cpp: it has no ``-c``/``--ctx-size``,
#: no ``--port``/``--host``, and a server mode toggled by ``--serve``.
STRATA_SPECS: dict[str, FlagSpec] = {
    spec.name: spec
    for spec in [
        _strata("model", value_type="path"),
        _strata("serve", kind="bool"),
        _strata("tokens", value_type="str"),
        _strata("max-new", value_type="int"),
        _strata("max-context", value_type="int", default=8192),
        _strata("threads", value_type="int"),
        _strata("vram-reserve-mib", value_type="int"),
        _strata("vram-pool", kind="bool"),
        _strata("layer-split", value_type="str"),
        _strata("expert-gpu", value_type="int"),
        _strata("expert-gpu-reserve-mib", value_type="int"),
        _strata("expert-profile", value_type="path"),
        _strata("no-gpu-experts", kind="bool"),
        _strata("any-node", kind="bool"),
        _strata("window", value_type="int"),
        _strata("lookup", value_type="int"),
        _strata("no-draft", kind="bool"),
        _strata("draft-model", value_type="path"),
        _strata("draft-vocab", value_type="int"),
        _strata("no-graphs", kind="bool"),
        _strata("kv-whole", kind="bool"),
        _strata("kv-resident", value_type="int"),
        _strata("kv", value_type="str"),
        _strata("expert-swaps", value_type="int"),
        _strata("ram-experts-mib", value_type="int"),
        _strata("lock-experts", kind="bool"),
        _strata("prompt-batch", value_type="int"),
        _strata("stage-mib", value_type="int"),
        _strata("stage-ahead", value_type="int"),
        _strata("stage-read-mib", value_type="int"),
        _strata("cpu-share", value_type="float"),
        _strata("prompt-cache", value_type="int"),
        _strata("prompt-cache-every", value_type="int"),
        _strata("conversation-cache-mib", value_type="int"),
        _strata("conversation-cache-slots", value_type="int"),
        _strata("conversation-cache-min-tokens", value_type="int"),
        _strata("conversation-cache-min-free-mib", value_type="int"),
        _strata("pinned-session", value_type="path"),
        _strata("pin-dir", value_type="path"),
        _strata("pin-cache-mib", value_type="int"),
        _strata("batch", value_type="int"),
        _strata("slots", value_type="int"),
        _strata("batch-mtp", kind="bool"),
        _strata("check-batch", value_type="int"),
        _strata("check-stagger", kind="bool"),
        _strata("eos-ids", value_type="str"),
        _strata("temperature", value_type="float"),
        _strata("top-k", value_type="int"),
        _strata("top-p", value_type="float"),
        _strata("min-p", value_type="float"),
        _strata("seed", value_type="int"),
        _strata("images", value_type="path"),
        _strata("image-pad", value_type="str"),
        _strata("dump-layers", kind="bool"),
        _strata("top-probs", value_type="int"),
        _strata("follow", value_type="str"),
        _strata("tail-skip", value_type="int"),
        _strata("route-top", value_type="int"),
        _strata("attn-requant", value_type="str"),
        _strata("loop-bf16", kind="bool"),
        _strata("loopcd-hidden", value_type="float"),
        _strata("prompt-int8", kind="bool"),
        _strata("skip-weight", value_type="float"),
        _strata("cache-bias", value_type="float"),
    ]
}
