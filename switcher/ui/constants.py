"""Shared layout constants and list keys for the TUI."""

from __future__ import annotations

#: Rows mounted per tick when expanding a big engine.
FILL_BATCH = 30
#: Below this many rows, mount everything at once (small engines stay instant).
FILL_SYNC_LIMIT = 100
#: Above this many expanded rows, use the windowed pool instead of a widget per flag.
POOL_MIN_ROWS = 60
#: Widgets the pool keeps mounted (comfortably taller than any viewport).
POOL_ROWS = 48

#: Key of the "all" entry at the top of the build list; it is not a build.
ALL_ROW_KEY = "\0all"
#: Selection memory key for the flat, all-builds profile list.
ALL_SELECTION = "\0all-profiles"
