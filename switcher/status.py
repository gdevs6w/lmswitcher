"""The single source of truth for how a build's state is drawn.

The build list and the console tabs both render this dot, so a tab can never
claim more than the build pane knows.

    ○  idle / no process
    ●  yellow: process is up, its HTTP API does not answer yet
    ●  green: process is up and the API health check passes
    ✗  the process exited on its own
"""

from __future__ import annotations

from dataclasses import dataclass

IDLE = "[#6e7681]○[/]"
BUSY = "[#e3b341]●[/]"
HEALTHY = "[#7ee787]●[/]"
EXITED = "[#ff7b72]✗[/]"


@dataclass
class BuildStatus:
    """What a build is doing right now, for the left pane and the tabs."""

    running: bool = False
    port: int | None = None
    healthy: bool = False
    extra: int = 0
    #: The process died on its own; a crash must never look idle.
    exited: bool = False


def status_dot(status: BuildStatus | None) -> str:
    """Markup for the state dot."""
    if status is None:
        return IDLE
    if status.exited:
        return EXITED
    if not status.running:
        return IDLE
    return HEALTHY if status.healthy else BUSY
