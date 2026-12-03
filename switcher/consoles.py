"""Bottom pane: one console tab per running build, switched by clicking.

Tabs are rebuilt from the live process scan (which runs off the UI thread), so
a build started from another terminal shows up on its own.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rich.markup import escape
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, RichLog

from .processes import read_since, read_tail
from .status import BuildStatus, status_dot

#: Lines kept per tab, so switching back does not lose the recent output.
BUFFER_LINES = 400

APP_KEY = "app"
APP_LABEL = "switcher"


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

    def compose(self) -> ComposeResult:
        yield Horizontal(id="console-tabs")
        yield RichLog(id="console-log", wrap=True, markup=False, highlight=False)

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
        seen: set[str] = set()
        for key, label, path, initial, status in entries:
            seen.add(key)
            tab = self.tabs.get(key)
            if tab is None:
                tab = ConsoleTab(
                    key=key, label=label, path=path, lines=list(initial), status=status
                )
                if initial:
                    tab.offset = self._offset_now(path)
                self.tabs[key] = tab
                changed = True
                continue
            if tab.label != label:
                tab.label = label
                changed = True
            if tab.status != status:
                tab.status = status
                changed = True
            # Follow the log as soon as it exists (the file may appear a moment
            # after the process) and notice a restart that truncated it.
            rotated = bool(path and self._offset_now(path) < tab.offset)
            if path != tab.path or rotated:
                tab.path = path
                tab.lines = list(initial)
                tab.offset = self._offset_now(path)
                changed = True
        for key in list(self.tabs):
            if key != APP_KEY and key not in seen:
                del self.tabs[key]
                changed = True
        if self.active not in self.tabs:
            self.active = APP_KEY
            changed = True
        if changed:
            self._render_bar()
            self._show_active()

    @staticmethod
    def _offset_now(path: str | None) -> int:
        if not path:
            return 0
        from pathlib import Path

        try:
            return Path(path).stat().st_size
        except OSError:
            return 0

    def ensure(self, key: str, label: str) -> None:
        if key not in self.tabs:
            self.tabs[key] = ConsoleTab(key=key, label=label)
            self._render_bar()

    def clear_tab(self, key: str) -> None:
        tab = self.tabs.get(key)
        if tab is None:
            return
        tab.lines.clear()
        tab.offset = self._offset_now(tab.path)
        if key == self.active:
            self._body().clear()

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
        tab.lines.extend(lines)
        del tab.lines[:-BUFFER_LINES]
        if key == self.active:
            log = self._body()
            for line in lines:
                log.write(line)

    def write(self, key: str, line: str) -> None:
        self.append(key, [line])

    def _body(self) -> RichLog:
        return self.query_one("#console-log", RichLog)

    def _render_bar(self) -> None:
        bar = self.query_one("#console-tabs", Horizontal)
        # Removal is asynchronous; strip the old marker so two renders can
        # never leave two active tabs in the DOM at once.
        for child in bar.children:
            child.remove_class("-active")
        bar.remove_children()
        for tab in self.tabs.values():
            button = Button(
                tab.tab_text(),
                classes="console-tab" + (" -active" if tab.key == self.active else ""),
                compact=True,
                flat=True,
            )
            button.tab_key = tab.key  # type: ignore[attr-defined]
            bar.mount(button)

    def _running_tabs(self) -> list[ConsoleTab]:
        return [t for k, t in self.tabs.items() if k != APP_KEY]

    def _show_active(self) -> None:
        log = self._body()
        log.clear()
        tab = self.tabs.get(self.active)
        if tab is not None:
            for line in tab.lines[-BUFFER_LINES:]:
                log.write(line)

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
        tab = self.tabs.get(self.active)
        if tab is None or not tab.path:
            return
        path, offset = tab.path, tab.offset
        lines, offset = await asyncio.to_thread(read_since, path, offset)
        if tab.path != path:
            return
        tab.offset = offset
        self.append(tab.key, lines)

    @work(exclusive=True, group="console-catchup")
    async def _catch_up(self, key: str) -> None:
        tab = self.tabs.get(key)
        if tab is None or not tab.path:
            return
        path, offset = tab.path, tab.offset
        lines, offset = await asyncio.to_thread(read_since, path, offset)
        if tab.path != path:
            return
        tab.offset = offset
        self.append(key, lines)


def initial_tail(path: str | None) -> list[str]:
    """Recent lines of a log file, tolerant of a missing file."""
    if not path:
        return []
    lines, _size = read_tail(path)
    return lines
