"""Live view of tracked builds and the engine processes they spawned."""

from __future__ import annotations

import asyncio

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Label, RichLog, Static

from .config import Config
from .processes import (
    RunningServer,
    ScannedBuild,
    list_servers,
    read_since,
    read_tail,
    scan_builds,
    stop_process,
)


class ProcessesScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("r", "refresh", "Refresh"),
        Binding("k", "kill", "Kill selected"),
        Binding("c", "toggle_console", "Console"),
    ]

    CSS = """
    #proc-box { width: 95%; height: 90%; padding: 1 2; background: $surface; }
    #proc-title { text-style: bold; padding-bottom: 1; }
    #proc-summary { color: $text-muted; padding-bottom: 1; }
    #proc-table { height: 1fr; background: transparent; }
    #console-title { color: $text-muted; padding: 1 1 0 1; height: auto; }
    #console { height: 14; background: transparent; }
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
        with Vertical(id="proc-box"):
            yield Label("builds & running servers", id="proc-title")
            yield Static("scanning...", id="proc-summary")
            yield DataTable(id="proc-table")
            yield Label("", id="console-title")
            yield Static("", id="console-cmd")
            yield RichLog(id="console", wrap=True, markup=False, highlight=False)
            with Vertical(classes="dialog-buttons"):
                yield Button("Refresh", id="refresh")
                yield Button("Console", id="console-toggle")
                yield Button("Close", id="close")
        yield Footer()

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
        self.refresh_view()

    @work(exclusive=True, group="procscan")
    async def refresh_view(self) -> None:
        summary = self.query_one("#proc-summary", Static)
        summary.update("scanning builds and processes...")
        builds = await asyncio.to_thread(scan_builds, self.config)
        servers = await asyncio.to_thread(list_servers, self.config)
        self.builds, self.servers = builds, servers
        self._render_rows(builds, servers)
        missing = sum(1 for b in builds if not b.found)
        summary.update(
            f"{len(builds)} build(s) tracked, {missing} missing binary  ·  "
            f"{len(servers)} server process(es)"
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
                "ok" if build.found else "missing",
                "",
            )
        for server in servers:
            table.add_row(
                "server",
                f"{server.name}  pid {server.pid}",
                server.build_name or "?",
                str(server.port or "?"),
                server.status,
                "yes" if server.log_path else "-",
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
        lines, self._console_offset = read_tail(path)
        for line in lines:
            log.write(line)
        self._set_console_note(f"following pid {pid}")
        self.query_one("#console-cmd", Static).update(path)
        self._poll_console()

    def _set_console_note(self, text: str) -> None:
        self.query_one("#console-title", Label).update(text)

    def action_toggle_console(self) -> None:
        self._console_shown = not self._console_shown
        for widget_id in ("#console", "#console-title", "#console-cmd"):
            self.query_one(widget_id).display = self._console_shown
        if self._console_shown:
            self._sync_console()

    @work(exclusive=True, group="consoletail")
    async def _poll_console(self) -> None:
        """Append whatever the server wrote since the last look."""
        while self._console_shown and self._console_path is not None:
            path, offset = self._console_path, self._console_offset
            lines, offset = await asyncio.to_thread(read_since, path, offset)
            if path != self._console_path:
                return
            self._console_offset = offset
            if lines:
                log = self.query_one("#console", RichLog)
                for line in lines:
                    log.write(line)
            await asyncio.sleep(1.0)

    # ----------------------------------------------------------------- action

    def action_kill(self) -> None:
        pid = self._selected_pid()
        if pid is None:
            self.notify("Select a server row first", severity="warning")
            return
        if stop_process(pid):
            self.notify(f"Stopped pid {pid}")
            self.refresh_view()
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
        if self._done:
            return
        self._done = True
        self._console_path = None
        self.dismiss(None)
