"""Shared row/status formatting for the TUI and the compact picker."""

from __future__ import annotations

from pathlib import Path

from rich.markup import escape

from .config import Build, Profile
from .status import BuildStatus, status_dot


def plural(count: int, one: str, many: str | None = None) -> str:
    """`3 builds` / `1 build`, used by status and log lines."""
    word = one if count == 1 else (many or one + "s")
    return f"{count} {word}"


def profile_detail(profile: Profile) -> str:
    """What a profile will actually run, for the second line of its row."""
    parts = [f":{profile.port}"]
    if profile.config:
        parts.append(Path(profile.config).name)
    if profile.command:
        parts.append(profile.command)
    return "  ".join(parts)


def profile_markup(profile: Profile, build_name: str | None = None) -> str:
    """The profile row, laid out like a build row: name on top, details below."""
    detail = profile_detail(profile)
    if build_name:
        detail = f"{build_name} · {detail}"
    if len(detail) > 80:
        detail = detail[:77] + "..."
    return f"[bold]{escape(profile.name)}[/]\n[#8b949e]{escape(detail)}[/]"


TAG_COLOURS = {
    "llama.cpp": "#4dd0e1",
    "strata": "#e07bd0",
    "win": "#9e9e9e",
    "linux": "#9e9e9e",
    "mac": "#9e9e9e",
    "cuda": "#7ee787",
    "rocm": "#ff7b72",
    "vulkan": "#e3b341",
    "metal": "#79c0ff",
    "cpu": "#8b949e",
}
TAG_FALLBACK = "#8b949e"
TAG_VERSION = "#7ee787"

#: How much darker a tag's background is relative to its text colour.
TAG_BG_FACTOR = 0.22


def tag_colour(tag: str) -> str:
    colour = TAG_COLOURS.get(tag)
    if colour is not None:
        return colour
    if tag.startswith("b") and tag[1:].isdigit():
        return TAG_VERSION
    return TAG_FALLBACK


def shade(hex_colour: str, factor: float) -> str:
    """Mix a colour towards black; 0.0 keeps it, 1.0 is black."""
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    scale = 1.0 - factor
    return f"#{int(red * scale):02x}{int(green * scale):02x}{int(blue * scale):02x}"


def tag_markup(tag: str) -> str:
    colour = tag_colour(tag)
    background = shade(colour, TAG_BG_FACTOR)
    return f"[{colour} on {background}] {escape(tag)} [/]"


def build_markup(build: Build, status: BuildStatus | None = None) -> str:
    status = status or BuildStatus()
    head = f"{status_dot(status)} [bold]{escape(build.name)}[/]"
    if status.running and status.port:
        head += f"  [#8b949e]:{status.port}[/]"
        if status.extra:
            head += f"[#6e7681]+{status.extra}[/]"
    lines = [head]
    if build.tags:
        lines.append(" ".join(tag_markup(tag) for tag in build.tags))
    return "\n".join(lines)
