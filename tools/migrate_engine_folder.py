"""One-time migration of switcher configs to the "engine is a folder" layout.

Old builds stored:
    path   = the folder where the executable was found (already a folder)
    binary = bare executable name ("llama-server.exe")

New builds store:
    path   = the engine root the user added (unchanged)
    binary = the executable path *relative* to that root
             ("llama-server.exe" for a flat folder,
              "build/bin/llama-server.exe" for a CMake checkout,
              and any subfolder in between)

The migration only rewrites `binary` when it is a bare name and the executable
really exists under the build folder; it never invents paths for a folder that
is missing on disk (the field is normalised to forward slashes only). Profiles,
env, tags and favourites are left exactly as they are.

Run with --write to persist, otherwise it prints a diff and exits.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import tomli_w

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from switcher.config import CONFIG_VERSION, config_path, load_config, save_config  # noqa: E402
from switcher.discovery import resolve_binary  # noqa: E402


def plan_changes(config) -> list[str]:
    """Return human-readable migration notes and mutate the config in place."""
    notes: list[str] = []
    for build in config.builds:
        old = build.binary
        if not old:
            continue
        root = Path(build.path) if build.path else None

        # Already a relative path with subfolders: normalise separators only.
        if "/" in old or "\\" in old:
            new = old.replace("/", "\\")
            if new != old:
                build.binary = new
                notes.append(f"{build.name}: binary {old!r} -> {new!r} (separators)")
            continue

        # Bare name: keep it as-is unless a subfolder layout needs a path.
        if root is None or not root.exists():
            notes.append(f"{build.name}: folder missing, kept bare {old!r}")
            continue
        found = resolve_binary(build.path, old)
        if found is None:
            notes.append(f"{build.name}: {old!r} not found under folder, kept as-is")
            continue
        try:
            rel = str(found.relative_to(root))
        except ValueError:
            rel = found.name
        if rel != old:
            build.binary = rel
            notes.append(f"{build.name}: binary {old!r} -> {rel!r}")
        else:
            notes.append(f"{build.name}: unchanged ({old!r})")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default=None, help="config file (default: real config)")
    parser.add_argument("--write", action="store_true", help="persist the result")
    ns = parser.parse_args()

    path = Path(ns.path) if ns.path else config_path()
    if not path.is_file():
        print(f"no config at {path}")
        return 1

    config = load_config(path)

    def snapshot(version: int, key: str) -> str:
        return tomli_w.dumps(
            {
                "version": version,
                "build": [
                    {
                        "name": b.name,
                        "path": b.path,
                        key: b.binary,
                        "engine": b.engine,
                    }
                    for b in config.builds
                ],
            }
        )

    before = snapshot(1, "binary")
    notes = plan_changes(config)
    after = snapshot(1, "binary")  # compare build data, not the key name
    layout_changed = before != after
    print(f"config: {path}")
    for note in notes:
        print("  " + note)
    print()

    raw = path.read_text(encoding="utf-8-sig")
    try:
        current_version = int(tomllib.loads(raw).get("version", 1))
    except (ValueError, TypeError):
        current_version = 1
    needs_format_upgrade = current_version < CONFIG_VERSION
    needs_change = needs_format_upgrade or layout_changed
    if not needs_change:
        print(f"already at v{CONFIG_VERSION}; nothing to change")
        return 0

    detail = "exe paths re-anchored to their folder" if layout_changed else "key/version only"
    print(f"format v{current_version} -> v{CONFIG_VERSION}: {detail}")
    if not ns.write:
        print("dry run; pass --write to persist")
        return 0

    backup = path.with_name(path.stem + ".pre-folder-migration.toml")
    backup.write_text(raw, encoding="utf-8")
    save_config(config, path)
    print(f"wrote {path}")
    print(f"backup {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
