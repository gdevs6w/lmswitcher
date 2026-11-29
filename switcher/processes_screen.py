"""Live view of tracked builds and the engine processes they spawned."""

from __future__ import annotations

import asyncio

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Label, Static

from .config import Config
from .processes import RunningServer, ScannedBuild, list_servers, scan_builds, stop_process


class ProcessesScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("r", "refresh", "Refresh"),
        Binding("k", "kill", "Kill selected"),
    ]

    CSS = """
    #proc-box { width: 95%; height: 85%; padding: 1 2; background: $surface; }
    #proc-title { text-style: bold; padding-bottom: 1; }
    #proc-summary { color: $text-muted; padding-bottom: 1; }
    DataTable { height: 1fr; background: transparent; }
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.servers: list[RunningServer] = []
        self.builds: list[ScannedBuild] = []
        self._done = False

    def compose(self) -> ComposeResult:
        with Vertical(id="proc-box"):
            yield Label("builds & running servers", id="proc-title")
            yield Static("scanning...", id="proc-summary")
            yield DataTable(id="proc-table")
            with Vertical(classes="dialog-buttons"):
                yield Button("Refresh", id="refresh")
                yield Button("Close", id="close")
        yield Footer()

    def on_mount(self) -> None:
        self.call_after_refresh(self._init)

    def _init(self) -> None:
        table = self.query_one("#proc-table", DataTable)
        table.add_columns("kind", "name / pid", "engine", "port", "status", "path")
        table.cursor_type = "row"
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
                build.path,
            )
        for server in servers:
            table.add_row(
                "server",
                f"{server.name}  pid {server.pid}",
                server.build_name or "?",
                str(server.port or "?"),
                server.status,
                server.exe,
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

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "refresh":
            self.refresh_view()
        elif event.button.id == "close":
            self.action_close()

    def action_close(self) -> None:
        if self._done:
            return
        self._done = True
        self.dismiss(None)
