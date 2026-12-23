"""Pure row/filter model for the compact quick-pick menu."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Build, Profile
from .formatting import profile_detail


@dataclass
class Row:
    kind: str  # "header" | "item"
    text: str
    build: Build | None = None
    profile: Profile | None = None


def running_by_profile(builds: list[Build], servers) -> dict[int, object]:
    """Map each live server to the profile it belongs to.

    Reuses the TUI's own resolution (run config, then model, then a unique
    port), so the compact picker and the full TUI never disagree.
    """
    from .processes import profile_for_server

    by_build = {build.name: build for build in builds}
    mapping: dict[int, object] = {}
    for server in servers:
        build = by_build.get(getattr(server, "build_name", None) or "")
        if build is None:
            continue
        profile = profile_for_server(build, server)
        if profile is not None:
            mapping[id(profile)] = server
    return mapping


def rows(
    builds: list[Build], query: str = "", running: dict[int, object] | None = None
) -> list[Row]:
    """Flatten builds into selectable rows, grouped by build.

    A build header is kept when the build itself matches the query (all its
    profiles show) or when at least one of its profiles matches. Builds with
    no visible rows are skipped entirely. `running` (id(profile) -> server)
    marks the profiles whose server is already up.
    """
    needle = query.strip().lower()
    out: list[Row] = []
    for build in builds:
        build_hit = not needle or needle in build.name.lower()
        profiles = [
            p for p in build.profiles if build_hit or needle in p.name.lower()
        ]
        if not profiles:
            continue
        tags = f"  [{', '.join(build.tags)}]" if build.tags else ""
        out.append(Row("header", f"{build.name}{tags}"))
        for profile in profiles:
            detail = profile_detail(profile)
            marker = ""
            if running and id(profile) in running:
                status = getattr(running[id(profile)], "status", "running")
                marker = f"  ● {status}"
            out.append(Row("item", f"{profile.name}  {detail}{marker}", build, profile))
    return out


def _first_item(rows: list[Row]) -> int:
    for i, row in enumerate(rows):
        if row.kind == "item":
            return i
    return 0


def _move(rows: list[Row], cursor: int, step: int) -> int:
    if not rows:
        return 0
    i = cursor
    while True:
        i = (i + step) % len(rows)
        if rows[i].kind == "item":
            return i
