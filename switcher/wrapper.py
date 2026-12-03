"""Engine flags a wrapper-script engine cannot take on its command line.

A wrapper (strata's `serve/server.py`) parses its own argv strictly and starts
the engine from its JSON run config, so `--max-context` belongs *in the config*,
not on the wrapper's command line. Their own mechanism for options a person
sets by hand is the config's `user_args`: applied over `args` at every start
and never overwritten by setup.
"""

from __future__ import annotations

import json
from pathlib import Path

from .engines import Engine
from .spec import iter_flags


def engine_flags(engine: Engine, args: list[str]) -> list[str]:
    """The argv tokens a wrapper cannot take: engine options it does not know."""
    groups: list[list[str]] = []
    for token in args:
        if token.startswith("--") or not groups:
            groups.append([token])
        else:
            groups[-1].append(token)
    out: list[str] = []
    for group in groups:
        flag = group[0].lstrip("-") if group[0].startswith("--") else ""
        if not flag:
            continue
        known_to_engine = engine.canonical(group[0]) is not None
        if known_to_engine and flag not in engine.wrapper_flags:
            out.extend(group)
    return out


def read_config(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _groups(tokens: list[str]) -> list[list[str]]:
    out: list[list[str]] = []
    for token in tokens:
        if token.startswith("--") or not out:
            out.append([token])
        else:
            out[-1].append(token)
    return out


def merge_user_args(existing: object, extra: list[str]) -> list[str]:
    """`existing` user_args with `extra` replacing the options with the same flag."""
    old = [str(item) for item in existing] if isinstance(existing, list) else []
    new_groups = _groups(extra)
    replaced = {group[0] for group in new_groups}
    kept = [group for group in _groups(old) if group[0] not in replaced]
    return [token for group in [*kept, *new_groups] for token in group]


def set_engine_args(path: Path, tokens: list[str]) -> bool:
    """Write engine options into a run config's `user_args`.

    Returns False when the file is missing or is not a JSON object, so a caller
    can tell the user instead of silently losing the flag.
    """
    config = read_config(path)
    if not config:
        return False
    config["user_args"] = merge_user_args(config.get("user_args"), tokens)
    try:
        path.write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        return False
    return True


def unapplied_flags(engine: Engine, args: list[str]) -> list[str]:
    """Flags that will not reach the engine if the wrapper starts it."""
    return [flag for flag, _ in iter_flags(engine_flags(engine, args))]
