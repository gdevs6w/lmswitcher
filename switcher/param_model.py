"""Pure helpers for profile commands and parameter rows (no widgets/disk)."""

from __future__ import annotations

from pathlib import Path

from .config import Profile
from .flags import FlagSpec
from .processes import arg_value

#: Values that mean a bool flag is switched off.
OFF_VALUES = ("off", "false", "0", "no")


def row_tokens(
    flag: str, spec: FlagSpec, value: str | None, setting: bool = False
) -> list[str]:
    """The argv tokens one parameter contributes; shared by rows and the pool.

    A bool flag with an optional value (`--flash-attn [on|off|auto]`) is not a
    plain switch: the value must be emitted explicitly. A bare `--flash-attn`
    makes the engine's parser swallow the *next* token as its value, and
    dropping `off` would silently fall back to the default (`auto`). So an
    optional-value bool always keeps the value the user typed.
    """
    if setting:
        return []
    if spec.kind == "bool":
        if spec.optional_value:
            if not value:
                return []
            return ["--" + flag, value]
        if not value or value.lower() in OFF_VALUES:
            return []
        return ["--" + flag]
    if not value:
        return []
    return ["--" + flag, value]


def values_from(
    desired: list[tuple[str, FlagSpec, str | None, bool, bool]],
) -> dict[str, str]:
    """The value every desired flag starts with, in editor-display form."""
    values: dict[str, str] = {}
    for name, spec, value, present, _setting in desired:
        if spec.kind == "bool":
            if spec.optional_value:
                values[name] = value or ("on" if present else "")
            elif not present or (value and value.lower() in OFF_VALUES):
                values[name] = ""
            else:
                values[name] = value or "on"
        else:
            values[name] = value or ""
    return values


def port_from_args(args: list[str]) -> int | None:
    """The `--port`/`-p` a pasted command carries, if any."""
    raw = arg_value(args, "--port", "-p")
    if raw is None:
        return None
    try:
        port = int(raw)
    except ValueError:
        return None
    return port if 0 < port < 65536 else None


def profile_name_from_args(args: list[str]) -> str:
    """A starting name from the pasted command: the model file, else `pasted`."""
    model = arg_value(args, "--model", "-m", "--hf-file", "-hf")
    if not model:
        return ""
    return Path(model).stem


def without_port(args: list[str]) -> list[str]:
    """Drop `--port N`, `--port=N`, `-p N` and `-pN` (the profile stores it)."""
    out: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token in ("--port", "-p"):
            index += 2
            continue
        if token.startswith("--port=") or (token.startswith("-p") and token[2:].isdigit()):
            index += 1
            continue
        out.append(token)
        index += 1
    return out


def profile_identity(profile: Profile) -> str:
    """Stable identity of a profile row (the object, not its position)."""
    return str(id(profile))
