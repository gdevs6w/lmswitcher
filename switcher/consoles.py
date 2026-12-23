"""Bottom pane: one console tab per running build, switched by clicking.

Tabs are rebuilt from the live process scan (which runs off the UI thread), so
a build started from another terminal shows up on its own.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rich.markup import escape
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, RichLog

from .logio import file_size, read_since, read_tail
from .status import BuildStatus, status_dot

#: Lines kept per tab, so switching back does not lose the recent output.
BUFFER_LINES = 400

#: Longest line kept for display. `RichLog.write` wraps every line it is given
#: and the cost grows faster than the text size: 4000-character lines (strata's
#: `--help`-style output) cost ~900 ms for a 400-line repaint, 500-character
#: lines cost ~90 ms. The log file itself is untouched; only the pane is capped.
LINE_CAP = 500

#: Marker appended to a line that was shortened for the pane.
ELLIPSIS = "…"

APP_KEY = "app"
APP_LABEL = "switcher"


def shorten(line: str) -> str:
    """Trim a line to what the pane can show without wrapping itself to death."""
    return line if len(line) <= LINE_CAP else line[:LINE_CAP] + ELLIPSIS


def write_lines(log: RichLog, lines: list[str]) -> None:
    """Append many lines to a `RichLog` in one render.

    `RichLog.write` measures, wraps and repaints the whole widget per call, so
    400 individual writes cost ~40 ms on the UI thread. One joined write keeps
    the same lines in memory but pays that cost once. Over-long lines are cut
    first: wrapping is where that cost actually explodes.
    """
    if not lines:
        return
    capped = [shorten(line) for line in lines]
    # Follow the end only if the view was already there: `RichLog` otherwise
    # yanks the viewport back to the last line on every write, so scrolling
    # up to read older output was useless while the server kept writing.
    # (A fresh `clear()` leaves the view at the end, so a tab switch still
    # shows the last line.)
    follow = log.is_vertical_scroll_end
    log.write(
        Text("\n".join(capped)) if len(capped) > 1 else capped[0], scroll_end=follow
    )


@dataclass
class ConsoleTab:
    key: str
    label: str
    path: str | None = None
    offset: int = 0
    lines: list[str] = field(default_factory=list)
    #: The same status the build pane draws next to the build name.
    status: BuildStatus | None = None

    def tab_text(self) -> str:
        """Tab caption: the state dot, then the name (one line)."""
        return f"{status_dot(self.status)} {escape(self.label)}"


class ConsolePanel(Vertical):
    """A one-line tab bar over a shared log body."""

    def __init__(self, **kwargs) -> None:
        super().__init__(id="console-panel", **kwargs)
        self.tabs: dict[str, ConsoleTab] = {}
        self.active: str = APP_KEY
        self.tabs[APP_KEY] = ConsoleTab(key=APP_KEY, label=APP_LABEL)
        #: Tabs with a log read in flight. The periodic poll and the
        #: catch-up on tab switch used to read the same offset concurrently
        #: and append the same lines twice.
        self._reading: set[str] = set()

    def compose(self) -> ComposeResult:
        yield Horizontal(id="console-tabs")
        yield RichLog(
            id="console-log", wrap=True, markup=False, highlight=False, auto_scroll=False
        )

    def on_mount(self) -> None:
        self._render_bar()
        self._show_active()
        self.set_interval(1.0, self._poll_active)

    # ------------------------------------------------------------------ tabs

    def sync(
        self, entries: list[tuple[str, str, str | None, list[str], BuildStatus | None]]
    ) -> None:
        """Reconcile tabs with the live processes.

        `entries` is `(key, label, log path, initial lines, status per build)`.
        The status is the build pane's own, so the dot here is never invented.
        """
        changed = False
        #: The active tab's own body changed, so it must be repainted. Changing
        #: another tab's status must not repaint (and re-wrap) the visible log.
        active_changed = False
        seen: set[str] = set()
        for key, label, path, initial, status in entries:
            seen.add(key)
            tab = self.tabs.get(key)
            if tab is None:
                tab = ConsoleTab(
                    key=key,
                    label=label,
                    path=path,
                    lines=[shorten(line) for line in initial],
                    status=status,
                )
                if initial:
                    tab.offset = self._offset_now(path)
                self.tabs[key] = tab
                changed = True
                active_changed |= key == self.active
                continue
            if tab.label != label:
                tab.label = label
                changed = True
            if tab.status != status:
                tab.status = status
                changed = True
            # Follow the log as soon as it exists (the file may appear a moment
            # after the process), switch to a different one, and notice a
            # restart that truncated it. All of these *append* the fresh tail:
            # an already-visible tab never loses what it showed, because the app
            # writes there too (`$ starting`, the command, the exit line).
            attached = bool(path) and (
                path != tab.path or self._offset_now(path) < tab.offset
            )
            if attached:
                tab.path = path
                tab.lines.extend(shorten(line) for line in initial)
                del tab.lines[:-BUFFER_LINES]
                tab.offset = self._offset_now(path)
                changed = True
                active_changed |= key == self.active
        for key in list(self.tabs):
            if key != APP_KEY and key not in seen:
                del self.tabs[key]
                changed = True
                active_changed |= key == self.active
        if self.active not in self.tabs:
            self.active = APP_KEY
            changed = True
            active_changed = True
        if changed:
            self._render_bar()
        if active_changed:
            self._show_active()

    @staticmethod
    def _offset_now(path: str | None) -> int:
        return file_size(path)

    def ensure(self, key: str, label: str) -> None:
        if key not in self.tabs:
            self.tabs[key] = ConsoleTab(key=key, label=label)
            self._render_bar()

    def set_status(self, key: str, status: BuildStatus | None) -> None:
        """Update just the dot on a tab, without touching its buffer."""
        tab = self.tabs.get(key)
        if tab is None or tab.status == status:
            return
        tab.status = status
        self._render_bar()

    def select(self, key: str) -> None:
        if key not in self.tabs:
            return
        self.active = key
        self._render_bar()
        self._show_active()
        tab = self.tabs[key]
        if tab.path:
            self._catch_up(key)

    # ------------------------------------------------------------------ body

    def append(self, key: str, lines: list[str]) -> None:
        if not lines:
            return
        tab = self.tabs.get(key)
        if tab is None:
            tab = ConsoleTab(key=key, label=key)
            self.tabs[key] = tab
            self._render_bar()
        # The buffer keeps what the pane shows: a capped line, so switching back
        # to the tab costs the same as the live append did.
        lines = [shorten(line) for line in lines]
        tab.lines.extend(lines)
        del tab.lines[:-BUFFER_LINES]
        if key == self.active:
            write_lines(self._body(), lines)

    def write(self, key: str, line: str) -> None:
        self.append(key, [line])

    def _body(self) -> RichLog:
        return self.query_one("#console-log", RichLog)

    def _render_bar(self) -> None:
        """Reconcile the tab bar in place.

        Tearing every button down and mounting new ones (what this used to do)
        costs ~3.5 ms and loses keyboard focus every 2 s, because a focused
        button that is removed cannot keep focus. Only the delta is touched.
        """
        bar = self.query_one("#console-tabs", Horizontal)
        existing: dict[str, Button] = {}
        for child in list(bar.children):
            key = getattr(child, "tab_key", None)
            if key is None:
                child.remove()
                continue
            existing[key] = child  # type: ignore[assignment]

        for key in [key for key in existing if key not in self.tabs]:
            existing.pop(key).remove()

        for tab in self.tabs.values():
            label = tab.tab_text()
            button = existing.get(tab.key)
            if button is None:
                button = Button(
                    label,
                    classes="console-tab",
                    compact=True,
                    flat=True,
                )
                button.tab_key = tab.key  # type: ignore[attr-defined]
                bar.mount(button)
            elif str(button.label) != label:
                button.label = label
            button.set_class(tab.key == self.active, "-active")

    def _running_tabs(self) -> list[ConsoleTab]:
        return [t for k, t in self.tabs.items() if k != APP_KEY]

    def _show_active(self) -> None:
        log = self._body()
        log.clear()
        tab = self.tabs.get(self.active)
        if tab is not None:
            write_lines(log, tab.lines[-BUFFER_LINES:])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        key = getattr(event.button, "tab_key", None)
        if key is None:
            return
        event.stop()
        self.select(key)

    # ---------------------------------------------------------------- polling

    def _poll_active(self) -> None:
        if not self._running_tabs():
            return
        self._poll_once()

    @work(exclusive=True, group="console-poll")
    async def _poll_once(self) -> None:
        await self._read_tab(self.active)

    @work(exclusive=True, group="console-catchup")
    async def _catch_up(self, key: str) -> None:
        await self._read_tab(key)

    async def _read_tab(self, key: str) -> None:
        tab = self.tabs.get(key)
        if tab is None or not tab.path or key in self._reading:
            return
        self._reading.add(key)
        try:
            path, offset = tab.path, tab.offset
            lines, new_offset = await asyncio.to_thread(read_since, path, offset)
            # `sync` (a rotation/attach) may have moved the tab while the read
            # was in flight; never replay lines from its previous offset.
            if tab.path != path or tab.offset != offset:
                return
            tab.offset = new_offset
            self.append(key, lines)
        finally:
            self._reading.discard(key)


def initial_tail(path: str | None) -> list[str]:
    """Recent lines of a log file, tolerant of a missing file."""
    if not path:
        return []
    lines, _size = read_tail(path)
    return lines
