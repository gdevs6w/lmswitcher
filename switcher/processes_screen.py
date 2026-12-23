"""Live view of tracked builds and the engine processes they spawned."""

from __future__ import annotations

import asyncio

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Label, RichLog, Static

from . import snapshot
from .config import Config
from .consoles import write_lines
from .formatting import plural
from .keynav import ArrowFormMixin
from .processes import (
    RunningServer,
    ScannedBuild,
    list_servers,
    read_since,
    read_tail,
    scan_builds,
    stop_process,
)


class ProcessesScreen(ArrowFormMixin, ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("r", "refresh", "Refresh"),
        Binding("k", "kill", "Kill selected"),
        Binding("c", "toggle_console", "Console"),
    ]

    CSS = """
    #proc-summary { color: $text-muted; padding-bottom: 1; }
    #proc-table { height: 1fr; background: transparent; }
    #console-title { color: $text-muted; padding: 1 1 0 1; height: auto; }
    #console { height: 12; background: transparent; }
    #console-cmd { color: $text-muted; padding: 0 1; height: auto; }
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.servers: list[RunningServer] = []
        self.builds: list[ScannedBuild] = []
        self._done = False
        #: The server whose log the console is reading.
        self._console_pid: int | None = None
        self._console_path: str | None = None
        self._console_offset = 0
        self._console_shown = False

    def compose(self) -> ComposeResult:
        with Vertical(id="proc-box", classes="dialog dialog-wide"):
            yield Label("builds & running servers", id="proc-title", classes="dialog-title")
            yield Static("", id="proc-summary")
            yield DataTable(id="proc-table")
            yield Label("", id="console-title")
            yield Static("", id="console-cmd")
            yield RichLog(
                id="console", wrap=True, markup=False, highlight=False, auto_scroll=False
            )
            yield Static(
                "↑↓/Tab — move · r — refresh · c — console · k — kill · Esc — close",
                classes="dialog-hint",
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Refresh", id="refresh")
                yield Button("Console", id="console-toggle")
                yield Button("Close", id="close")

    def on_mount(self) -> None:
        self.call_after_refresh(self._init)

    def _init(self) -> None:
        table = self.query_one("#proc-table", DataTable)
        table.add_columns("kind", "name / pid", "engine", "port", "status", "log")
        table.cursor_type = "row"
        self.query_one("#console").display = False
        self.query_one("#console-title").display = False
        self.query_one("#console-cmd").display = False
        self.refresh_view()

    def action_refresh(self) -> None:
        self.refresh_view(force=True)

    @work(exclusive=True, group="procscan")
    async def refresh_view(self, force: bool = False) -> None:
        summary = self.query_one("#proc-summary", Static)
        builds, servers = await asyncio.gather(
            asyncio.to_thread(scan_builds, self.config),
            asyncio.to_thread(
                snapshot.servers, self.config, list_servers, force=force
            ),
        )
        self.builds, self.servers = builds, servers
        self._render_rows(builds, servers)
        missing = sum(1 for b in builds if not b.found)
        summary.update(
            f"{plural(len(builds), 'build')} tracked, {missing} missing binary  ·  "
            f"{plural(len(servers), 'server process', 'server processes')}"
        )
        self._sync_console()

    def _render_rows(self, builds: list[ScannedBuild], servers: list[RunningServer]) -> None:
        table = self.query_one("#proc-table", DataTable)
        table.clear()
        for build in builds:
            table.add_row(
                "build",
                build.name,
                build.engine or "?",
                "",
                "✓ present" if build.found else "✗ missing",
                "",
            )
        for server in servers:
            status = f"{'●' if server.port else '○'} {server.status}"
            table.add_row(
                "server",
                f"{server.name}  pid {server.pid}",
                server.build_name or "?",
                str(server.port or "—"),
                status,
                "log" if server.log_path else "—",
            )

    def _selected_pid(self) -> int | None:
        table = self.query_one("#proc-table", DataTable)
        if table.cursor_row < 0:
            return None
        try:
            row = table.get_row_at(table.cursor_row)
        except Exception:
            return None
        if row[0] != "server":
            return None
        text = str(row[1])
        if "pid " not in text:
            return None
        try:
            return int(text.rsplit("pid ", 1)[1].strip())
        except ValueError:
            return None

    def _selected_server(self) -> RunningServer | None:
        pid = self._selected_pid()
        if pid is None:
            return None
        for server in self.servers:
            if server.pid == pid:
                return server
        return None

    # ---------------------------------------------------------------- console

    def _sync_console(self) -> None:
        """Keep the console pointed at the selected server while it is open."""
        if not self._console_shown:
            return
        server = self._selected_server()
        if server is None:
            self._console_pid = None
            self._console_path = None
            self._set_console_note("select a server row to follow its output")
            return
        if server.log_path is None:
            self._console_pid = server.pid
            self._console_path = None
            self._set_console_note(
                f"pid {server.pid} writes no log file — its output went to the "
                "terminal it was started from"
            )
            return
        if server.pid != self._console_pid or server.log_path != self._console_path:
            self._open_console(server.pid, server.log_path)

    def _open_console(self, pid: int, path: str) -> None:
        self._console_pid = pid
        self._console_path = path
        log = self.query_one("#console", RichLog)
        log.clear()
        self._set_console_note(f"following pid {pid}")
        self.query_one("#console-cmd", Static).update(path)
        self._open_console_async(pid, path)

    @work(exclusive=True, group="consoletail")
    async def _open_console_async(self, pid: int, path: str) -> None:
        lines, offset = await asyncio.to_thread(read_tail, path)
        if path != self._console_path:
            return
        self._console_offset = offset
        log = self.query_one("#console", RichLog)
        log.clear()
        write_lines(log, lines)
        await self._poll_console(path)

    def _set_console_note(self, text: str) -> None:
        self.query_one("#console-title", Label).update(text)

    def action_toggle_console(self) -> None:
        self._console_shown = not self._console_shown
        for widget_id in ("#console", "#console-title", "#console-cmd"):
            self.query_one(widget_id).display = self._console_shown
        if self._console_shown:
            self._sync_console()

    async def _poll_console(self, path: str) -> None:
        """Append whatever the server wrote since the last look."""
        while not self._done and self._console_path == path:
            if not self._console_shown:
                await asyncio.sleep(0.5)
                continue
            offset = self._console_offset
            lines, new_offset = await asyncio.to_thread(read_since, path, offset)
            if path != self._console_path:
                return
            self._console_offset = new_offset
            if lines:
                log = self.query_one("#console", RichLog)
                write_lines(log, lines)
            await asyncio.sleep(1.0)

    # ----------------------------------------------------------------- action

    def action_kill(self) -> None:
        pid = self._selected_pid()
        if pid is None:
            self.notify("Select a server row first", severity="warning")
            return
        self._kill_selected(pid)

    @work(exclusive=True, group="kill")
    async def _kill_selected(self, pid: int) -> None:
        stopped = await asyncio.to_thread(stop_process, pid)
        if stopped:
            self.notify(f"Stopped pid {pid}")
            self.refresh_view(force=True)
        else:
            self.notify(f"Could not stop pid {pid}", severity="error")

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._sync_console()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "refresh":
            self.refresh_view()
        elif event.button.id == "console-toggle":
            self.action_toggle_console()
        elif event.button.id == "close":
            self.action_close()

    def action_close(self) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self._console_path = None
        self.dismiss(None)
