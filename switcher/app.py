from __future__ import annotations

import asyncio
import contextlib
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from rich.markup import escape
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    OptionList,
    Static,
)

from . import proxy, snapshot
from . import runner as runner_module
from .config import Build, Config, Profile, ProxySettings, load_config, save_config
from .consoles import APP_KEY, ConsolePanel, initial_tail
from .drop import (
    existing_paths,
    is_command_paste,
    is_model_file,
    parse_command,
    parse_dropped_paths,
)
from .engines import AUTO_ENGINE
from .formatting import (
    build_markup as _build_markup,
)
from .formatting import (
    plural,
)
from .formatting import (
    profile_markup as _profile_markup,
)
from .formatting import (
    shade as _shade,
)
from .formatting import (
    tag_markup as _tag_markup,
)
from .models import ModelFile, scan_all
from .models_screen import ModelsScreen
from .param_model import (
    port_from_args as _port_from_args,
)
from .param_model import (
    profile_identity as _profile_key,
)
from .param_model import (
    profile_name_from_args as _profile_name_from_args,
)
from .param_model import (
    without_port as _without_port,
)
from .processes import (
    RunningServer,
    check_engine_health,
    list_servers,
    profile_for_server,
    profile_port,
    read_tail,
    stop_process,
)
from .processes_screen import ProcessesScreen
from .quickpick import rows as quick_rows
from .runner import (
    ServerProcess,
    describe_command,
    plan,
    port_of,
    resolve_engine_spec,
)
from .spec import iter_flags, join_command, quote
from .status import BuildStatus
from .tags import detect_info
from .ui import (
    ALL_ROW_KEY,
    ALL_SELECTION,
    BuildForm,
    ParamPool,
    ParamRow,
    PathPicker,
    ProfileDetail,
    ProfileForm,
    SelectableList,
    SettingsScreen,
)
from .wrapper import engine_flags, merge_user_args, set_engine_args

# Test-facing re-exports kept on this module's historical import path.
__all__ = [
    "ALL_ROW_KEY",
    "ALL_SELECTION",
    "BuildForm",
    "ParamPool",
    "ParamRow",
    "PathPicker",
    "ProfileDetail",
    "ProfileForm",
    "SelectableList",
    "SettingsScreen",
    "SwitcherApp",
    "_build_markup",
    "_shade",
    "_tag_markup",
]

class SwitcherApp(App):
    CSS = """
    Screen { layout: vertical; background: $background; }
    #main { height: 1fr; }
    #main > Horizontal { height: 1fr; }
    #builds { width: 30%; margin-right: 1; }
    #profiles { width: 20%; margin-right: 1; }
    #build-filter, #profile-filter { height: 1; margin-bottom: 1; }
    #detail { width: 1fr; padding: 0 1; }
    #detail-status { color: $text-muted; padding: 0 1; height: 1; }
    #detail-help {
        height: auto; padding: 0 1; color: $text-muted;
        text-wrap: wrap;
    }
    #detail-actions { height: 1; padding: 0 1; }
    #detail-actions Button {
        height: 1; min-height: 1; min-width: 9; border: none; padding: 0 1;
        margin-right: 1;
    }
    .detail-label { color: $text-muted; padding: 1 1 0 1; height: 1; }
    #detail-config-box { height: auto; }
    #detail-config { width: 1fr; }
    #detail-build-row { height: 2; padding: 1 1 0 1; }
    #detail-build-row .detail-label { width: auto; padding: 0 1 0 0; height: 1; }
    #detail-build { width: 1fr; }
    #detail-params { height: 1fr; }
    #detail-pool { height: 1fr; }
    #detail-param-filter { height: 1; margin: 0 1; }
    #pool-top, #pool-bottom { height: 0; }
    .param-row { height: 1; }
    .param-row:focus-within { background: $primary 30%; }
    .param-row:focus-within .param-name { color: $text; }
    .param-name {
        width: 30; padding: 0 1; content-align: left middle;
        text-wrap: nowrap; text-overflow: ellipsis; overflow: hidden;
    }
    .param-input { width: 1fr; min-width: 0; height: 1; }
    .param-pick {
        width: 3; min-width: 3; height: 1; min-height: 1; border: none;
        padding: 0; background: $surface; color: $text-muted;
    }
    .param-pick:hover { background: $primary; color: $text; }
    .param-fav-slot { width: 3; min-width: 3; height: 1; }
    .param-fav {
        width: 3; min-width: 3; height: 1; min-height: 1; border: none;
        padding: 0; background: transparent; color: $text-muted;
    }
    .param-fav:hover { background: $primary; color: $text; }
    #detail-param-header { height: 2; padding: 1 1 0 1; }
    #detail-param-header .detail-label { width: 1fr; padding: 0; height: 1; }
    #detail-toggle, #detail-sort, #detail-copy {
        height: 1; min-height: 1; border: none; padding: 0 1;
        background: $surface; color: $text-muted;
    }
    #detail-toggle:hover, #detail-sort:hover, #detail-copy:hover {
        background: $primary; color: $text;
    }
    #detail-command-header { height: 2; padding: 1 1 0 1; }
    #detail-command-header .detail-label { width: 1fr; padding: 0; height: 1; }
    #detail-command {
        height: 6; margin: 0 1; border: none; background: $surface;
    }
    #detail-command:focus { border: none; }
    #detail-add-row { height: 1; padding-top: 1; }
    #detail-add { width: 1fr; }
    #detail-add-btn { width: 5; min-width: 5; height: 1; min-height: 1; }
    #detail-buttons { height: 2; padding: 1 1 0 1; align: right middle; }
    #detail-buttons Button { margin-left: 1; height: 1; min-height: 1; border: none; }
    .pane-header { height: auto; min-height: 1; }
    .pane-title { width: 1fr; color: $text-muted; padding: 0 1; }
    #proxy-state { width: auto; color: $text-muted; padding: 0 1; text-wrap: wrap; }
    .pane-add {
        width: auto; min-width: 7; height: 1; border: none;
        padding: 0 1; background: $surface; color: $text-muted;
    }
    .pane-add:hover { background: $primary; color: $text; }
    BuildForm { align: center middle; }
    ProfileForm { align: center middle; }
    SettingsScreen { align: center middle; }
    PathPicker { align: center middle; }
    ModelsScreen { align: center middle; }
    ProcessesScreen { align: center middle; }
    .dialog { width: 70; height: auto; padding: 1 2; background: $surface; }
    .dialog-wide { width: 90%; height: 85%; }
    .dialog-title { text-style: bold; padding-bottom: 1; }
    .dialog-label { color: $text-muted; padding: 1 1 0 1; }
    .dialog-hint { color: $text-muted; padding: 0 1; height: auto; }
    .dialog-buttons { height: auto; align: right middle; padding-top: 1; }
    .dialog-buttons Button { margin-left: 1; }
    ListView { height: 1fr; background: transparent; }
    ListView > ListItem { padding: 0 1; }
    ListView > ListItem.profile-item { height: 2; }
    ListView > ListItem.build-group-item { height: 1; padding: 0 1; }
    .build-group { color: $text-muted; text-style: bold; }
    .profile-row { width: 1fr; height: 2; }
    #console-panel { height: 12; }
    #console-tabs { height: 1; background: transparent; }
    .console-tab {
        height: 1; min-height: 1; min-width: 6; width: auto;
        border: none; padding: 0 1; margin: 0 1 0 0;
        background: $surface; color: $text-muted;
    }
    .console-tab.-active { background: $primary 30%; color: $text; text-style: bold; }
    #console-log { height: 1fr; padding: 0 1; background: transparent; }
    ListView > ListItem.-highlight {
        background: $primary; color: $text; text-style: bold;
    }
    """

    #: The command palette ships Textual's "Maximize"/"Screenshot" system
    #: commands; this tool wants neither, and a palette in a launcher is noise.
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("a", "add_build", "Add build"),
        Binding("e", "edit_build", "Edit build"),
        Binding("n", "add_profile", "New profile"),
        Binding("c", "clone_profile", "Clone profile"),
        Binding("enter", "start", "Start"),
        Binding("s", "stop", "Stop"),
        Binding("r", "restart", "Restart"),
        Binding("d", "delete", "Delete"),
        Binding("t", "refresh_tags", "Tags"),
        Binding("m", "models", "Models"),
        Binding("p", "processes", "Processes"),
        Binding("w", "apply_flags", "Flags->config"),
        Binding("x", "toggle_proxy", "Proxy"),
        Binding("v", "activate_proxy", "Proxy target"),
        Binding("H", "hotswap", "Hot swap"),
        Binding("f2", "settings", "Settings"),
        Binding("slash", "focus_filter", "Filter"),
        Binding("escape", "clear_filter", "Clear filter"),
        Binding("1", "focus_builds", "Builds", key_display="1 / Alt+1"),
        Binding("2", "focus_profiles", "Profiles", key_display="2 / Alt+2"),
        Binding("3", "focus_detail", "Detail", key_display="3 / Alt+3"),
        Binding("alt+1,ctrl+1", "focus_builds", "Builds", show=False),
        Binding("alt+2,ctrl+2", "focus_profiles", "Profiles", show=False),
        Binding("alt+3,ctrl+3", "focus_detail", "Detail", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.config: Config = load_config()
        self.server: ServerProcess | None = None
        self.current_build: Build | None = None
        self.models: list[ModelFile] = []
        self._stopped_by_user = True
        #: True while a spawn is in flight, so "not running yet" is not "exited".
        self._starting = False
        self._last_log_tail: list[str] = []
        self._log_lines = 0
        #: Per-build profile identity, so switching builds does not jump to the
        #: same numeric row in another build's list.
        self._profile_selection: dict[str, str] = {}
        #: Live processes from the last scan, including ones this app did not spawn.
        self._servers: list[RunningServer] = []
        #: Maps build-list row index -> Build (group headers have None).
        self._build_rows: list[Build | None] = []
        #: (build, profile) for every visible profile row; the flat list in
        #: "all" mode, or one build's profiles otherwise.
        self._profile_rows: list[tuple[Build, Profile]] = []
        #: Current filter text in the profiles pane (same matching as `-s`).
        self._profile_query = ""
        #: Current filter text in the builds pane.
        self._build_query = ""
        #: A build to select after the next rebuild (e.g. the one that took a
        #: deleted build's place). Consumed once by `_render_build_list`.
        self._pending_build_select: str | None = None
        #: Running build names, so grouping only rebuilds when the set changes.
        self._running_names: set[str] = set()
        #: Selected profile key currently shown in the right-hand editor.
        self._detail_key: tuple[str | None, str | None] | None = None
        #: Signature of the profile list last rendered, so an unchanged one is kept.
        self._profiles_shown: tuple[str, tuple[tuple, ...]] | None = None
        #: Coalesces profile-highlight events while the user is navigating.
        self._detail_timer = None
        #: Health of the currently selected server: None = not known yet.
        self._health: bool | None = None
        #: The server exited on its own (as opposed to being stopped by us).
        self._exited = False
        #: Per-build live status, keyed by build name.
        self._build_status: dict[str, BuildStatus] = {}
        self._build_labels: dict[str, Label] = {}
        #: Last markup written per build, so the 1 s tick does not repaint
        #: unchanged labels (each update dirties the whole row).
        self._build_markup_text: dict[str, str] = {}
        #: The newcomer during a zero-downtime swap, before it becomes `server`.
        self._swap: ServerProcess | None = None
        #: Last proxy markup written to the builds header.
        self._proxy_markup: str | None = None
        #: Builds whose full engine probe was already requested this session.
        self._warmed_builds: set[str] = set()

    def compose(self) -> ComposeResult:
        with Vertical(id="main"):
            with Horizontal():
                with Vertical(id="builds"):
                    with Horizontal(classes="pane-header"):
                        yield Static("builds", classes="pane-title")
                        yield Static("", id="proxy-state")
                        yield Button("+ add", id="add-build", classes="pane-add")
                    yield Input(
                        placeholder="filter builds (enter opens)",
                        id="build-filter",
                        compact=True,
                    )
                    yield SelectableList(id="build-list")
                with Vertical(id="profiles"):
                    with Horizontal(classes="pane-header"):
                        yield Static("profiles", classes="pane-title")
                        yield Button("+ add", id="add-profile", classes="pane-add")
                        yield Button("clone", id="clone-profile", classes="pane-add")
                    yield Input(
                        placeholder="filter profiles (enter runs)",
                        id="profile-filter",
                        compact=True,
                    )
                    yield SelectableList(id="profile-list")
                yield ProfileDetail()
            yield ConsolePanel()
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self._reload_builds()
        self._set_status()
        self.set_interval(1.0, self._refresh_status)
        self.set_interval(2.0, self.refresh_build_health)
        self.set_interval(0.2, self._drain_log)
        self.refresh_tags()
        self.load_models()
        self.refresh_build_health()
        if self.config.proxy.enabled:
            self._ensure_proxy()
        # Header buttons are mouse shortcuts: the hotkeys (a/n/c) are the
        # keyboard way, so Tab moves straight between the panes.
        for button_id in ("#add-build", "#add-profile", "#clone-profile"):
            with contextlib.suppress(NoMatches):
                self.query_one(button_id, Button).can_focus = False
        self.query_one("#build-list", ListView).focus()
        self.call_after_refresh(self._sync_detail)

    @work(exclusive=True, group="models")
    async def load_models(self) -> None:
        self.models = await asyncio.to_thread(scan_all, list(self.config.model_dirs))
        # The `…` picker reads `app.models` when it opens, so the scan result is
        # used the moment it is needed. Rebuilding the detail pane here only threw
        # away whatever the user had already typed in the first seconds of startup.

    def action_models(self) -> None:
        def refresh() -> None:
            save_config(self.config)
            self.load_models()

        self.push_screen(ModelsScreen(self.config, refresh), lambda _: self.load_models())

    def action_processes(self) -> None:
        self.push_screen(ProcessesScreen(self.config))

    @work(exclusive=True, group="tags")
    async def refresh_tags(self, only_name: str | None = None, *, force: bool = False) -> None:
        builds = [
            build
            for build in list(self.config.builds)
            if (only_name is None or build.name == only_name)
            and (force or only_name is not None or not build.tags)
        ]
        if not builds:
            return
        infos = await asyncio.gather(
            *(
                asyncio.to_thread(detect_info, build.path, build.binary, force=force)
                for build in builds
            )
        )
        changed = False
        for build, info in zip(builds, infos, strict=True):
            tags = info.tags()
            if getattr(build, "engine", AUTO_ENGINE) not in (AUTO_ENGINE, None):
                tags = [build.engine, *[t for t in tags if t not in ("llama.cpp", "strata")]]
            if tags and tags != build.tags:
                build.tags = tags
                changed = True
        if changed:
            await asyncio.to_thread(save_config, self.config)
            # Only the build labels changed; re-rendering them in place keeps
            # the profile rows (and the button under the mouse) alive.
            self._render_build_rows()

    def _set_status(self) -> None:
        """Re-render every place a state dot appears, from one computation."""
        with contextlib.suppress(NoMatches):
            self._maybe_regroup_builds()
            self._render_build_rows()
            self._set_proxy_state()
            console = self._console()
            for build in self.config.builds:
                console.set_status(f"build:{build.name}", self._status_for(build))
            self._refresh_detail_state()

    def _set_proxy_state(self) -> None:
        """The header line: the stable port and where it currently points."""
        settings = self.config.proxy
        if not settings.enabled:
            markup = "proxy off"
        else:
            active = proxy.active_upstream()
            target = f"{active.build}/{active.profile}" if active is not None else "—"
            markup = f"proxy :{settings.listen_port} · {target}"
        if markup == self._proxy_markup:
            return
        self._proxy_markup = markup
        with contextlib.suppress(NoMatches):
            self.query_one("#proxy-state", Static).update(escape(markup))

    def _status_for(self, build: Build) -> BuildStatus | None:
        return self._status_for_map(build, self._build_status)

    def _status_for_map(
        self, build: Build, statuses: dict[str, BuildStatus]
    ) -> BuildStatus | None:
        """The honest state of one build, shared by the pane and the tabs.

        The process scan is the normal source. While this app owns a server it
        knows better: it can be spawning (no API yet) or have just crashed.
        """
        if self.server is not None and self.current_build is build:
            # A spawned server that is no longer running and no longer
            # starting has exited, whether or not `_exited` has been noticed
            # yet (the 1 s `_check_for_early_exit` tick). Falling through to
            # the process scan here -- which finds nothing after a crash --
            # dropped the build from `_plan_consoles` and `sync` deleted its
            # tab, losing everything before `[process exited with code ...]`.
            if self._exited or (not self.server.running and not self._starting):
                return BuildStatus(running=False, exited=True)
            if self.server.running:
                return BuildStatus(
                    running=True,
                    port=self.server.port,
                    healthy=bool(self._health),
                )
            if self._starting:
                return BuildStatus(running=True, port=self.server.port, healthy=False)
        return statuses.get(build.name)

    def _refresh_status(self) -> None:
        self._check_for_early_exit()
        if self.server and self.server.running:
            self._check_health()
        else:
            self._set_status()

    @work(exclusive=True, group="health")
    async def _check_health(self) -> None:
        server = self.server
        if server is None:
            return
        spec = server.engine
        key = (
            "health",
            spec.family if spec is not None else None,
            server.port,
            server.pid,
        )
        ok = await asyncio.to_thread(snapshot.health, key, server.health)
        if self.server is not server or not server.running:
            return
        if ok != self._health:
            self._health = ok
            self._set_status()

    def _console(self) -> ConsolePanel:
        return self.query_one(ConsolePanel)

    def _log(self, line: str) -> None:
        """Write to the console tab, tolerating a worker that outlives the app."""
        with contextlib.suppress(NoMatches):
            self._console().write(self._log_tab(), line)

    def _log_tab(self) -> str:
        """Which tab app output belongs to: the running build's, else `switcher`."""
        if self.server is not None and self.current_build is not None:
            return f"build:{self.current_build.name}"
        return APP_KEY

    def _drain_log(self) -> None:
        if not self.server:
            return
        with contextlib.suppress(NoMatches):
            lines = self.server.drain()
            if not lines:
                return
            # One write for the whole batch: per-line writes of long engine
            # output cost a full wrap+repaint each (~1 ms per 4 KB line), which
            # is exactly how a chatty server stalls the UI thread.
            self._console().append(self._log_tab(), lines)
            self._log_lines += len(lines)
            self._last_log_tail.extend(lines)
            del self._last_log_tail[:-8]

    def _reload_builds(self) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one(ProfileDetail).clear_caches()
        self._warmed_builds.clear()
        self._render_build_list()
        # An explicit reload (startup, config change) must leave the pane in
        # step; only rapid list navigation uses the debounce.
        self._sync_detail()

    def _visible_builds(self) -> list[Build]:
        """Builds matching the builds-pane filter (name, tags, engine, path)."""
        needle = self._build_query.strip().lower()
        if not needle:
            return list(self.config.builds)

        def matches(build: Build) -> bool:
            haystack = " ".join(
                [build.name, getattr(build, "engine", "") or "", build.path, *build.tags]
            ).lower()
            return needle in haystack

        return [build for build in self.config.builds if matches(build)]

    def _render_build_list(self) -> None:
        """Running builds first, then the rest in their stable config order."""
        selected = self._selected_build()
        # A delete sets `_pending_build_select` to the build that took the removed
        # one's place; prefer it so focus does not jump back to the first row.
        selected_name = self._pending_build_select or (
            selected.name if selected is not None else None
        )
        self._pending_build_select = None
        was_all = self._all_selected()
        filter_active = bool(self._build_query.strip())
        view = self.query_one("#build-list", SelectableList)
        self._build_labels = {}
        self._build_markup_text = {}
        self._build_rows = []
        builds = self._visible_builds()
        running = [
            build
            for build in builds
            if (status := self._status_for(build)) is not None and status.running
        ]
        rest = [build for build in builds if build not in running]

        # (key, factory) rows, in display order. Keys are unique per row so a
        # rebuild reuses the mounted rows instead of mounting a second set.
        rows: list[tuple[str, object]] = []

        def header(title: str) -> None:
            def factory() -> ListItem:
                return ListItem(
                    Label(title, classes="build-group"),
                    classes="build-group-item",
                    disabled=True,
                )

            rows.append(("\0header:" + title, factory))
            self._build_rows.append(None)

        def build_row(build: Build) -> None:
            markup = _build_markup(build, self._status_for(build))

            def factory(build: Build = build, markup: str = markup) -> ListItem:
                item = ListItem(Label(markup))
                item.item_key = build.name  # type: ignore[attr-defined]
                return item

            rows.append((build.name, factory))
            self._build_rows.append(build)

        def all_row() -> None:
            def factory() -> ListItem:
                item = ListItem(Label("all", classes="build-group"))
                item.item_key = ALL_ROW_KEY  # type: ignore[attr-defined]
                return item

            rows.append((ALL_ROW_KEY, factory))
            self._build_rows.append(None)

        all_row()
        if running:
            header("running")
            for build in running:
                build_row(build)
            if rest:
                header("other")
        for build in rest:
            build_row(build)

        items = view.reconcile(rows)
        # Reused rows keep their original Label (the fresh one made in the factory
        # was discarded), so repaint the live Label to the current markup. Without
        # this, a row that stayed across a regroup would show its old dot.
        for item, row in zip(items, self._build_rows, strict=False):
            if row is None:
                continue
            label = next((c for c in item.children if isinstance(c, Label)), None)
            if label is None:
                continue
            markup = _build_markup(row, self._status_for(row))
            if str(label.render()) != markup:
                label.update(markup)
            self._build_labels[row.name] = label
            self._build_markup_text[row.name] = markup

        if not self._build_rows:
            view.index = None
            view.select_key(None)
            self._reload_profiles()
            return
        if was_all and not filter_active:
            index = 0
        else:
            target = selected_name or (builds[0].name if builds else None)
            index = next(
                (
                    position
                    for position, build in enumerate(self._build_rows)
                    if build is not None and build.name == target
                ),
                None,
            )
            if index is None:
                index = next(
                    (
                        position
                        for position, build in enumerate(self._build_rows)
                        if build is not None
                    ),
                    0,
                )
        view.index = index
        selected_build = self._build_rows[index]
        view.select_key(
            ALL_ROW_KEY if selected_build is None else selected_build.name
        )
        self._reload_profiles()

    def _maybe_regroup_builds(self) -> None:
        running = {
            build.name
            for build in self._visible_builds()
            if (status := self._status_for(build)) is not None and status.running
        }
        if running == self._running_names:
            return
        self._running_names = running
        with contextlib.suppress(NoMatches):
            self._render_build_list()

    def _render_build_rows(self) -> None:
        """Refresh the left pane in place, so the selection is not lost."""
        for build in self.config.builds:
            label = self._build_labels.get(build.name)
            if label is None:
                continue
            markup = _build_markup(build, self._status_for(build))
            if self._build_markup_text.get(build.name) == markup:
                continue
            self._build_markup_text[build.name] = markup
            label.update(markup)

    @work(exclusive=True, group="buildhealth")
    async def refresh_build_health(self) -> None:
        servers = await asyncio.to_thread(snapshot.servers, self.config, list_servers)
        if not self.is_mounted:
            return
        self._servers = servers
        # One logical server can show up as several processes: a venv launcher
        # re-execs the real interpreter with the same command line. Group by
        # port, so `+N` means extra servers, not extra pids.
        by_build: dict[str, dict[int, list]] = {}
        for server in servers:
            if server.build_name and server.port:
                by_build.setdefault(server.build_name, {}).setdefault(server.port, []).append(
                    server
                )

        checks: list[tuple[str, int, int, tuple, object, int | None]] = []
        for build in self.config.builds:
            ports = by_build.get(build.name)
            if not ports:
                continue
            # Prefer a port that is actually accepting connections.
            port = next(
                (p for p, group in ports.items() if any(s.listening for s in group)),
                next(iter(ports)),
            )
            spec = resolve_engine_spec(build)
            group = ports[port]
            pid = group[0].pid if len(group) == 1 else None
            key = (
                "health",
                spec.family if spec is not None else None,
                port,
                pid,
            )
            checks.append((build.name, port, len(ports) - 1, key, spec, pid))

        async def probe(
            key: tuple, spec, port: int, pid: int | None
        ) -> bool:
            def run() -> bool:
                return check_engine_health(spec, port, pid)

            return await asyncio.to_thread(snapshot.health, key, run)

        results = await asyncio.gather(
            *(
                probe(key, spec, port, pid)
                for _name, port, _extra, key, spec, pid in checks
            )
        )
        statuses: dict[str, BuildStatus] = {}
        for (name, port, extra, _key, _spec, _pid), healthy in zip(
            checks, results, strict=True
        ):
            statuses[name] = BuildStatus(
                running=True,
                port=port,
                healthy=healthy,
                extra=extra,
            )
        # Sync consoles before publishing `_build_status`: tests wait on the
        # status map as the "scan finished" signal, and the tail read is now
        # done off the UI thread inside `_sync_consoles_async`.
        await self._sync_consoles_async(servers, statuses)
        if not self.is_mounted:
            return
        self._build_status = statuses
        self._maybe_regroup_builds()
        self._render_build_rows()
        self._refresh_detail_state()

    def _plan_consoles(self, servers, statuses):
        console = self._console()
        status_map = self._build_status if statuses is None else statuses
        # The build this app spawned stays ours even after it exits: its output
        # is already in the tab (pump + drain). Keying this off `running` let a
        # process scan re-tail the same log during the crash race and replace the
        # app's own `$ starting` lines with its tail.
        planned: list[list] = []
        for build in self.config.builds:
            owned_build = (
                self.server is not None
                and self.current_build is not None
                and self.current_build is build
            )
            status = self._status_for_map(build, status_map)
            # Defence in depth: an owned build's tab must survive the scan
            # even if its status somehow came back empty (a crash race).
            if status is None and owned_build:
                status = BuildStatus(running=False, exited=True)
            if status is None:
                continue
            log_path = None
            if not owned_build:
                for server in servers:
                    if server.build_name == build.name and server.log_path:
                        log_path = server.log_path
                        break
            if owned_build:
                planned.append([f"build:{build.name}", build.name, None, status, False])
                continue
            label = build.name
            if status.extra:
                label = f"{build.name} +{status.extra}"
            # Only a new or truncated file needs its tail loaded; the rest is
            # caught up by the console.
            key = f"build:{build.name}"
            tab = console.tabs.get(key)
            rotated = False
            if tab is not None and log_path:
                try:
                    rotated = Path(log_path).stat().st_size < tab.offset
                except OSError:
                    rotated = False
            need_tail = tab is None or tab.path != log_path or rotated
            planned.append([key, label, log_path, status, need_tail])
        return console, planned

    def _apply_consoles(self, console, planned, tails: list[list[str]]) -> None:
        tail_iter = iter(tails)
        entries: list[tuple[str, str, str | None, list[str], BuildStatus | None]] = []
        for key, label, log_path, status, need_tail in planned:
            initial = next(tail_iter) if need_tail else []
            entries.append((key, label, log_path, initial, status))
        console.sync(entries)
        if (
            self.server is not None
            and self.current_build is not None
            and console.active == APP_KEY
        ):
            console.select(f"build:{self.current_build.name}")

    def _sync_consoles(self, servers, statuses=None) -> None:
        """Synchronous console reconcile, for direct callers/tests."""
        with contextlib.suppress(NoMatches):
            console, planned = self._plan_consoles(servers, statuses)
            tails = [
                initial_tail(log_path) if need_tail else []
                for _key, _label, log_path, _status, need_tail in planned
            ]
            self._apply_consoles(console, planned, tails)

    async def _sync_consoles_async(self, servers, statuses=None) -> None:
        """One console tab per running build, discovered from live processes."""
        try:
            console, planned = self._plan_consoles(servers, statuses)
        except NoMatches:
            return
        tail_jobs = [
            asyncio.to_thread(initial_tail, log_path) if need_tail else None
            for _key, _label, log_path, _status, need_tail in planned
        ]
        results = await asyncio.gather(
            *(job for job in tail_jobs if job is not None)
        )
        it = iter(results)
        tails = [
            next(it) if need_tail else [] for *_, need_tail in planned
        ]
        with contextlib.suppress(NoMatches):
            self._apply_consoles(console, planned, tails)

    def _selected_build(self) -> Build | None:
        view = self.query_one("#build-list", ListView)
        if view.index is None or view.index < 0 or view.index >= len(self._build_rows):
            return None
        return self._build_rows[view.index]

    def _all_selected(self) -> bool:
        """True while the "all" entry at the top of the build list is selected."""
        if not self._build_rows:
            return False
        return self.query_one("#build-list", ListView).index == 0

    def _selected_entry(self) -> tuple[Build | None, Profile | None]:
        """The build and profile under the cursor, in either list mode."""
        view = self.query_one("#profile-list", ListView)
        index = view.index
        if index is not None and 0 <= index < len(self._profile_rows):
            return self._profile_rows[index]
        if self._all_selected():
            return None, None
        return self._selected_build(), None

    def _selected_profile(self) -> Profile | None:
        return self._selected_entry()[1]

    # --------------------------------------------------------- live processes

    def _servers_for(self, build: Build) -> list[RunningServer]:
        return [server for server in self._servers if server.build_name == build.name]

    def _profile_for_server(self, build: Build, server: RunningServer) -> Profile | None:
        """Which profile of `build` this process is running, if it can be told."""
        return profile_for_server(build, server)

    def _profile_running(self, build: Build, profile: Profile) -> bool:
        if (
            self.server is not None
            and self.current_build is build
            and self.server.running
            and self.server.profile is profile
        ):
            return True
        return any(
            self._profile_for_server(build, server) is profile
            for server in self._servers_for(build)
        )

    def _profile_server(self, build: Build, profile: Profile) -> RunningServer | None:
        for server in self._servers_for(build):
            if self._profile_for_server(build, server) is profile:
                return server
        return None

    def _running_profile(self, build: Build) -> Profile | None:
        for server in self._servers_for(build):
            profile = self._profile_for_server(build, server)
            if profile is not None:
                return profile
        return None

    def _schedule_detail(self) -> None:
        """Coalesce rapid selection changes into one right-panel load."""
        if self._detail_timer is not None:
            self._detail_timer.stop()
        self._detail_timer = self.set_timer(0.03, self._sync_detail)

    def _sync_detail(self) -> None:
        """Point the right-hand editor at the selected build/profile."""
        with contextlib.suppress(NoMatches):
            detail = self.query_one(ProfileDetail)
            build, profile = self._selected_entry()
            key = (
                build.name if build is not None else None,
                _profile_key(profile) if profile is not None else None,
            )
            if key != self._detail_key:
                self._detail_key = key
                detail.load(build, profile, preview=True)
                self._warm_detail_engine(build)
            self._refresh_detail_state()

    def _warm_detail_engine(self, build: Build | None) -> None:
        if build is None or build.name in self._warmed_builds:
            return
        with contextlib.suppress(NoMatches):
            detail = self.query_one(ProfileDetail)
            if detail._profile is None:
                return
            engine = detail._engine_cache.get(build.name)
            if engine is not None and getattr(engine, "complete", False):
                return
            self._warmed_builds.add(build.name)
            self._prepare_detail(build)

    @work(exclusive=True, group="detail-preview")
    async def _prepare_detail(self, build: Build) -> None:
        """Probe the engine off the UI thread, then apply the full flag set."""
        engine = await asyncio.to_thread(runner_module.engine_for, build)
        if engine is None or not self.is_mounted:
            return
        with contextlib.suppress(NoMatches):
            detail = self.query_one(ProfileDetail)
            detail._engine_cache[build.name] = engine
            if (
                detail._build is build
                and detail._profile is not None
                and not detail.has_unsaved_edits()
            ):
                detail.load(build, detail._profile)

    def _refresh_detail_state(self) -> None:
        with contextlib.suppress(NoMatches):
            detail = self.query_one(ProfileDetail)
            build, profile = self._selected_entry()
            if build is None or profile is None:
                detail.set_state(False, "select a profile", can_start=False)
                return
            if (
                self.server is not None
                and self.current_build is build
                and self.server.running
                and self.server.profile is profile
            ):
                health = (
                    "healthy"
                    if self._health
                    else ("starting" if self._starting else "no api")
                )
                detail.set_state(
                    True,
                    f"running · pid {self.server.pid} · :{self.server.port} · {health}",
                )
                return
            server = self._profile_server(build, profile)
            if server is not None:
                status = self._status_for(build)
                health = "healthy" if status is not None and status.healthy else "no api"
                port = server.port or profile_port(profile)
                detail.set_state(
                    True,
                    f"running · pid {server.pid} · :{port} · {health}",
                )
                return
            if (
                self.server is not None
                and self.current_build is build
                and self.server.running
            ):
                detail.set_state(
                    False,
                    f"build runs: {self.server.profile.name}",
                    can_start=False,
                )
                return
            other = self._running_profile(build)
            if other is not None:
                detail.set_state(False, f"build runs: {other.name}", can_start=False)
            else:
                detail.set_state(False, "stopped")

    def _reload_profiles(self) -> None:
        try:
            view = self.query_one("#profile-list", SelectableList)
        except NoMatches:
            return
        build = self._selected_build()
        all_mode = self._all_selected()
        source = self._visible_builds() if all_mode else ([build] if build else [])
        entries = [
            (row.build, row.profile)
            for row in quick_rows(source, self._profile_query)
            if row.kind == "item" and row.build is not None and row.profile is not None
        ]
        memory = (
            ALL_SELECTION if all_mode else (build.name if build is not None else "")
        )
        signature = (
            (
                memory,
                self._profile_query,
                tuple(
                    (b.name, id(p), p.name, p.port, p.command, p.config)
                    for b, p in entries
                ),
            )
            if all_mode or build is not None
            else None
        )
        if signature is not None and signature == self._profiles_shown and view.children:
            self._schedule_detail()
            return
        self._profiles_shown = signature
        self._profile_rows = entries
        if not entries:
            self._reconcile_profiles(view, [])
            view.index = None
            view.select_key(None)
            self._schedule_detail()
            return
        self._reconcile_profiles(view, entries)
        remembered = self._profile_selection.get(memory)
        selected = next(
            ((b, p) for b, p in entries if _profile_key(p) == remembered),
            entries[0],
        )
        view.index = entries.index(selected)
        key = _profile_key(selected[1])
        view.select_key(key)
        self._profile_selection[memory] = key
        self._schedule_detail()

    def _reconcile_profiles(
        self, view: SelectableList, entries: list[tuple[Build, Profile]]
    ) -> None:
        """Update the profile rows in place instead of tearing them down.

        `clear()` + `append()` per profile made Textual mount brand-new widgets
        on every build switch, and each fresh widget re-runs the whole CSS
        matcher: the profile showed 166 `Stylesheet.apply` calls and ~80 ms on a
        single switch. Reusing the mounted `ListItem`s (only their label text and
        key change) drops that to the handful that are genuinely new.
        """
        rows: list[tuple[object, object]] = []
        for build, profile in entries:
            markup = _profile_markup(profile, self._build_label(build))

            def factory(
                build: Build = build,
                profile: Profile = profile,
                markup: str = markup,
            ) -> ListItem:
                return self._profile_item(profile, markup)

            rows.append((_profile_key(profile), factory))

        items = view.reconcile(rows)
        # The keys survive a rebuild, but a reused row's label must reflect the
        # profile's current text (rename/port/command edits land in the markup).
        for item, (build, profile) in zip(items, entries, strict=False):
            item.item_key = _profile_key(profile)  # type: ignore[attr-defined]
            label = next(
                (c for c in item.children if c.has_class("profile-row")), None
            )
            markup = _profile_markup(profile, self._build_label(build))
            if label is not None and str(label.render()) != markup:
                label.update(markup)

    def _build_label(self, build: Build) -> str | None:
        """Show which build a profile belongs to in the flat "all" list."""
        return build.name if self._all_selected() else None

    def _profile_item(self, profile: Profile, markup: str | None = None) -> ListItem:
        """Two lines like a build row; start/stop live in the right pane."""
        item = ListItem(
            Label(markup or _profile_markup(profile), classes="profile-row"),
            classes="profile-item",
        )
        item.item_key = _profile_key(profile)  # type: ignore[attr-defined]
        return item

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "add-build":
            event.stop()
            self.action_add_build()
            return
        if button_id == "add-profile":
            event.stop()
            self.action_add_profile()
            return
        if button_id == "clone-profile":
            event.stop()
            self.action_clone_profile()
            return

    def on_click(self, event: events.Click) -> None:
        """Double-clicking a profile row edits it."""
        if event.chain != 2 or self.screen is not self.screen_stack[0]:
            return
        widget = event.widget
        if widget is None:
            return
        if not self._own_profile_list(widget):
            return
        profile = self._clicked_profile(widget)
        if profile is None:
            return
        event.stop()
        self.action_edit_profile(profile)

    def _own_profile_list(self, widget) -> bool:
        with contextlib.suppress(NoMatches):
            view = self.query_one("#profile-list", ListView)
            return widget is view or view in widget.ancestors
        return False

    def _clicked_profile(self, widget) -> Profile | None:
        with contextlib.suppress(NoMatches):
            view = self.query_one("#profile-list", ListView)
            for index, item in enumerate(view.children):
                inside = item is widget or item in widget.ancestors
                if inside and 0 <= index < len(self._profile_rows):
                    return self._profile_rows[index][1]
        return None

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "build-list" and self.is_mounted:
            with contextlib.suppress(NoMatches):
                self._reload_profiles()
        elif event.list_view.id == "profile-list":
            with contextlib.suppress(NoMatches):
                index = event.list_view.index
                if index is not None and 0 <= index < len(self._profile_rows):
                    build, profile = self._profile_rows[index]
                    memory = ALL_SELECTION if self._all_selected() else build.name
                    self._profile_selection[memory] = _profile_key(profile)
            if self._detail_timer is not None:
                self._detail_timer.stop()
            self._schedule_detail()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "build-list":
            self.query_one("#profile-list", ListView).focus()
        # A profile is started with its own button, not by being selected.

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "build-filter":
            self._build_query = event.value
            self._render_build_list()
            return
        if event.input.id != "profile-filter":
            return
        self._profile_query = event.value
        self._reload_profiles()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter in the filter starts the highlighted match, like `-s`."""
        if event.input.id == "build-filter":
            event.stop()
            self.query_one("#build-list", ListView).focus()
            return
        if event.input.id != "profile-filter":
            return
        event.stop()
        self.action_start()

    def on_key(self, event: events.Key) -> None:
        """Keyboard navigation shared by the lists, buttons and dropdowns."""
        focused = self.focused
        if focused is None:
            return
        if event.key == "space":
            if (
                isinstance(focused, Button)
                and focused.can_focus
                and not focused.disabled
            ):
                focused.press()
                event.stop()
                event.prevent_default()
            elif isinstance(focused, OptionList):
                focused.action_select()
                event.stop()
                event.prevent_default()
            return
        if event.key == "up" and isinstance(focused, ListView):
            # Up from the first row enters the filter above the list.
            if focused.id == "build-list" and focused.index in (None, 0):
                self.query_one("#build-filter", Input).focus()
                event.stop()
                event.prevent_default()
                return
            if focused.id == "profile-list" and focused.index in (None, 0):
                self.query_one("#profile-filter", Input).focus()
                event.stop()
                event.prevent_default()
                return
        if event.key in ("left", "right") and isinstance(focused, ListView):
            if focused.id == "build-list" and event.key == "right":
                self.query_one("#profile-list", ListView).focus()
                event.stop()
                event.prevent_default()
            elif focused.id == "profile-list":
                target = "#build-list" if event.key == "left" else "#detail-name"
                self.query_one(target).focus()
                event.stop()
                event.prevent_default()
            return
        # Up/down in a filter walk its list without leaving the filter.
        if focused.id == "build-filter":
            if event.key not in ("up", "down"):
                return
            selectable = [
                index
                for index, build in enumerate(self._build_rows)
                if build is not None or index == 0
            ]
            if not selectable:
                return
            view = self.query_one("#build-list", ListView)
            current = view.index if view.index in selectable else selectable[0]
            step = -1 if event.key == "up" else 1
            position = selectable.index(current)
            view.index = selectable[(position + step) % len(selectable)]
            event.stop()
            event.prevent_default()
            return
        if focused.id != "profile-filter":
            return
        if event.key not in ("up", "down") or not self._profile_rows:
            return
        view = self.query_one("#profile-list", ListView)
        current = view.index if view.index is not None else 0
        step = -1 if event.key == "up" else 1
        view.index = (current + step) % len(self._profile_rows)
        event.stop()
        event.prevent_default()

    def _within_pane(self, pane_id: str, widget) -> bool:
        if widget is None:
            return False
        with contextlib.suppress(NoMatches):
            pane = self.query_one(f"#{pane_id}")
            return widget is pane or pane in widget.ancestors
        return False

    def _main_screen_active(self) -> bool:
        return bool(self.screen_stack) and self.screen is self.screen_stack[0]

    def action_focus_builds(self) -> None:
        """Focus the builds pane; digits stay literal inside text fields."""
        if not self._main_screen_active():
            return
        self.query_one("#build-list", ListView).focus()

    def action_focus_profiles(self) -> None:
        if not self._main_screen_active():
            return
        self.query_one("#profile-list", ListView).focus()

    def action_focus_detail(self) -> None:
        if not self._main_screen_active():
            return
        self.query_one("#detail-name", Input).focus()

    def action_focus_filter(self) -> None:
        """Focus the filter of the pane the keyboard is currently in."""
        focused = self.focused
        if self._within_pane("builds", focused):
            self.query_one("#build-filter", Input).focus()
            return
        if focused is not None:
            detail = self.query_one(ProfileDetail)
            if detail._owns_focus(focused):
                detail.focus_param_filter()
                return
        self.query_one("#profile-filter", Input).focus()

    def action_clear_filter(self) -> None:
        focused = self.focused
        if focused is not None and focused.id == "build-filter":
            field = self.query_one("#build-filter", Input)
            if field.value:
                field.value = ""
            self._build_query = ""
            self._render_build_list()
            self.query_one("#build-list", ListView).focus()
            return
        if focused is not None and focused.id == "detail-param-filter":
            self.query_one(ProfileDetail).clear_param_filter()
            return
        if focused is not None:
            detail = self.query_one(ProfileDetail)
            if detail._owns_focus(focused) and detail.has_param_filter():
                detail.clear_param_filter()
                return
        field = self.query_one("#profile-filter", Input)
        if field.value:
            field.value = ""
        if field.has_focus:
            self.query_one("#profile-list", ListView).focus()

    def _clear_build_filter(self) -> None:
        """Drop the build filter so a newly added/edited build is visible."""
        if not self._build_query:
            return
        self._build_query = ""
        with contextlib.suppress(NoMatches):
            self.query_one("#build-filter", Input).value = ""

    def _clear_profile_filter(self) -> None:
        """Drop the filter so a newly added profile is visible and selectable."""
        if not self._profile_query:
            return
        self._profile_query = ""
        with contextlib.suppress(NoMatches):
            self.query_one("#profile-filter", Input).value = ""

    def on_paste(self, event: events.Paste) -> None:
        if self.screen is not self.screen_stack[0]:
            return
        # A whole command line (`llama-server.exe -m ... -c 8192`) becomes a new
        # profile on the selected build, pre-filled from the pasted arguments.
        if is_command_paste(event.text):
            self._add_profile_from_command(event.text)
            return
        paths = existing_paths(parse_dropped_paths(event.text))
        if not paths:
            return
        directories = [p for p in paths if p.is_dir()]
        models = [p for p in paths if is_model_file(p)]
        if directories and not models:
            self.action_add_build(str(directories[0]))
        elif models and not directories:
            self._add_model_profile(models)
        else:
            self.action_add_build(str(paths[0]))

    def _add_profile_from_command(self, text: str) -> None:
        """Open the profile form filled from a pasted command line."""
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first, then paste the command", severity="warning")
            return
        parsed = parse_command(text)
        if parsed is None:
            return

        # The pasted executable's name is only a hint: warn when it is a
        # different program than the selected build's, but still let the user
        # save (they may have pasted flags for the build they meant to use).
        pasted_exe = parsed.executable_path.name.lower()
        if build.binary and pasted_exe and pasted_exe != Path(build.binary).name.lower():
            self.notify(
                f"Command is for {pasted_exe}, this build runs {Path(build.binary).name}",
                severity="warning",
            )

        args = list(parsed.args)
        port = _port_from_args(args)
        name = _profile_name_from_args(args) or "pasted profile"
        # Port lives in its own field (and the starter appends it); leaving it in
        # the arguments too would emit `--port` twice.
        command = join_command(_without_port(args))

        def handle(profile: Profile | None) -> None:
            if profile is None:
                return
            build.profiles.append(profile)
            self._profile_selection[build.name] = _profile_key(profile)
            save_config(self.config)
            self._reload_profiles()
            self.notify(f"Added profile {profile.name}")

        self.push_screen(
            self._profile_form(
                build,
                initial_command=command,
                initial_name=name,
                initial_port=port,
            ),
            handle,
        )

    def _add_model_profile(self, models: list[Path]) -> None:
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first, then drop the model", severity="warning")
            return
        self._clear_profile_filter()
        # `--model` is the canonical form for every supported engine.
        for model in models:
            name = model.stem
            if any(p.name == name for p in build.profiles):
                name = f"{name}-{len(build.profiles) + 1}"
            build.profiles.append(Profile(name=name, command=f"--model {quote(str(model))}"))
        save_config(self.config)
        self._reload_profiles()
        self.notify(
            f"Added {plural(len(models), 'profile')} from dropped {plural(len(models), 'model')}"
        )

    def action_add_build(self, initial_path: str = "") -> None:
        def handle(build: Build | None) -> None:
            if build is None:
                return
            if any(b.name == build.name for b in self.config.builds):
                self.notify(f"Build '{build.name}' already exists", severity="error")
                return
            self.config.builds.append(build)
            save_config(self.config)
            self._clear_build_filter()
            self._reload_builds()
            self.refresh_tags(build.name)
            self.notify(f"Added build {build.name}")

        self.push_screen(BuildForm(initial_path), handle)

    def action_edit_build(self) -> None:
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return

        def handle(edited: Build | None) -> None:
            if edited is None:
                return
            renamed = build.name != edited.name
            if renamed and any(
                other is not build and other.name == edited.name
                for other in self.config.builds
            ):
                self.notify(f"Build '{edited.name}' already exists", severity="error")
                return
            old_name = build.name
            build.name = edited.name
            build.path = edited.path
            build.binary = edited.binary
            build.engine = edited.engine
            if renamed:
                self._profile_selection.pop(old_name, None)
            save_config(self.config)
            self._clear_build_filter()
            self._reload_builds()
            self.refresh_tags(build.name)
            self.notify(f"Updated build {build.name}")

        self.push_screen(
            BuildForm(initial_path=build.path, engine=build.engine, build=build),
            handle,
        )

    def action_add_profile(self) -> None:
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        self._clear_profile_filter()
        # No dialog: append a draft and drop the caret straight into the name
        # field in the right pane, where the rest is edited inline.
        profile = Profile(name=self._new_profile_name(build))
        build.profiles.append(profile)
        self._profile_selection[build.name] = _profile_key(profile)
        save_config(self.config)
        self._reload_profiles()
        self.notify(f"Added profile {profile.name}")
        self._focus_profile_name()

    @staticmethod
    def _new_profile_name(build: Build) -> str:
        """A non-colliding default name for a freshly added profile."""
        taken = {profile.name for profile in build.profiles}
        candidate = "profile"
        index = 2
        while candidate in taken:
            candidate = f"profile {index}"
            index += 1
        return candidate

    def _focus_profile_name(self) -> None:
        """Load the just-added profile into the pane and focus its name."""
        with contextlib.suppress(NoMatches):
            self._sync_detail()
            name_input = self.query_one("#detail-name", Input)
            name_input.focus()
            name_input.select_all()

    @staticmethod
    def _unique_profile_name(build: Build, base: str) -> str:
        """A name for the clone that does not collide with existing profiles."""
        taken = {profile.name for profile in build.profiles}
        candidate = f"{base} copy"
        index = 2
        while candidate in taken:
            candidate = f"{base} copy {index}"
            index += 1
        return candidate

    def action_clone_profile(self) -> None:
        """Copy the selected profile into a new one; the original stays intact."""
        build, profile = self._selected_entry()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        if profile is None:
            self.notify("Select a profile to clone", severity="warning")
            return

        clone = deepcopy(profile)
        clone.name = self._unique_profile_name(build, profile.name)

        def handle(new: Profile | None) -> None:
            if new is None:
                return
            build.profiles.append(new)
            self._profile_selection[build.name] = _profile_key(new)
            save_config(self.config)
            self._reload_profiles()
            self.notify(f"Cloned profile as {new.name}")

        self.push_screen(self._profile_form(build, clone, clone=True), handle)

    def action_edit_profile(self, profile: Profile | None = None) -> None:
        build, selected = self._selected_entry()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        if profile is None:
            profile = selected
        if profile is None:
            self.notify("Select a profile first", severity="warning")
            return

        def handle(edited: Profile | None) -> None:
            self._apply_profile_edit(build, profile, edited)

        self.push_screen(self._profile_form(build, profile), handle)

    def _apply_profile_edit(
        self, build: Build, original: Profile, edited: Profile | None
    ) -> None:
        """Replace the profile in place: editing must never add a second one."""
        if edited is None:
            return
        with contextlib.suppress(ValueError):
            index = build.profiles.index(original)
            build.profiles[index] = edited
            self._profile_selection[build.name] = _profile_key(edited)
            save_config(self.config)
            self._reload_profiles()
            self.notify(f"Updated profile {edited.name}")

    def _profile_form(
        self,
        build: Build,
        profile: Profile | None = None,
        clone: bool = False,
        *,
        initial_command: str = "",
        initial_name: str = "",
        initial_port: int | None = None,
    ) -> ProfileForm:
        return ProfileForm(
            resolve_engine_spec(build),
            build,
            profile=profile,
            clone=clone,
            initial_command=initial_command,
            initial_name=initial_name,
            initial_port=initial_port,
        )

    def action_start(self, build: Build | None = None, profile: Profile | None = None) -> None:
        if build is None or profile is None:
            entry_build, entry_profile = self._selected_entry()
            build = build or entry_build
            profile = profile or entry_profile
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        if profile is None:
            self.notify("Select a profile first", severity="warning")
            return
        if self.server and self.server.running:
            self.notify("A server is already running", severity="warning")
            return
        if self._servers_for(build):
            self.notify(f"{build.name} is already running — stop it first", severity="warning")
            return
        server = ServerProcess(
            build,
            profile,
            auto_port=self.config.proxy.enabled and self.config.proxy.auto_port,
        )
        self.server = server
        self.current_build = build
        self._stopped_by_user = False
        self._starting = True
        self._health = None
        self._exited = False
        self._log_lines = 0
        self._last_log_tail = []
        console = self._console()
        console.ensure(f"build:{build.name}", build.name)
        console.select(f"build:{build.name}")
        # Give the UI feedback now: building the command probes the engine
        # (`--help`) and spawning a cold binary can take seconds. The tab is not
        # cleared here: a start that fails must keep the previous run's output.
        self._log(f"$ starting {build.name} / {profile.name}")
        self._set_status()
        self._run_start(server)

    @work(exclusive=True, group="start")
    async def _run_start(self, server: ServerProcess) -> None:
        """Build the command and spawn the process off the UI thread."""
        try:
            cmd = await asyncio.to_thread(server.start)
        except ValueError as exc:
            self._fail_start(
                server,
                headline=f"$ cannot start {server.profile.name}",
                problems=str(exc).split("; "),
                message="Command check failed - see log",
            )
            return
        except Exception as exc:
            self._fail_start(
                server,
                headline=f"$ cannot start {server.profile.name}",
                problems=[str(exc)],
                message=str(exc),
            )
            return
        finally:
            if self.server is server:
                self._starting = False
        if self.server is not server or not self.is_mounted:
            return
        # The process is up. Never clear the tab: the next run appends to the
        # previous output, so a crash's log stays readable. The `$ starting`
        # heading was already written before the spawn for immediate feedback.
        self._log(f"$ {describe_command(cmd)}")
        self._log(f"started (pid {server.pid})")
        self.notify(f"Started {server.profile.name}")
        self._set_status()
        self._reload_profiles()
        self.refresh_build_health()

    def _fail_start(
        self,
        server: ServerProcess,
        *,
        headline: str,
        problems: list[str],
        message: str,
    ) -> None:
        """A start that never spawned: keep the build's tab and show the error.

        The tab must survive the next process scan so the failure stays readable
        in the engine's own console, exactly like a crash after the spawn. The
        server object is kept (never running) solely to keep that status.
        """
        self._exited = True
        self._starting = False
        self._stopped_by_user = True
        self._log(headline)
        for problem in problems:
            self._log(f"  ✗ {problem}")
        self.notify(message, severity="error", timeout=8)
        self._set_status()
        self.refresh_build_health()

    def action_apply_flags(self) -> None:
        """Move engine flags a wrapper cannot take into its run config's user_args."""
        build, profile = self._selected_entry()
        if build is None or profile is None:
            self.notify("Select a profile first", severity="warning")
            return
        if not profile.config:
            self.notify("This profile has no run config", severity="warning")
            return
        engine, spec = plan(build, profile)
        if engine is None:
            self.notify("Engine not detected for this build", severity="warning")
            return
        tokens = engine_flags(engine, spec.args)
        if not tokens:
            self.notify("Profile flags are all understood by the wrapper")
            return
        if not set_engine_args(Path(profile.config), tokens):
            self.notify(f"Cannot write {profile.config}", severity="error")
            return
        names = ", ".join("--" + flag for flag, _ in iter_flags(tokens))
        total = merge_user_args([], tokens)
        self._log(f"$ {names} -> user_args in {Path(profile.config).name}")
        self._log(
            f"  profile command now means the {len(tokens)} engine option(s): {total}"
        )
        self.notify(f"Wrote {names} into the run config", timeout=6)

    def _check_for_early_exit(self) -> None:
        server = self.server
        if server is None or self._starting or server.running or self._stopped_by_user:
            return
        self._drain_log()
        last = self._last_log_tail[-1] if self._last_log_tail else "no output"
        self.notify(f"{server.profile.name} exited: {last}", severity="error", timeout=8)
        self._stopped_by_user = True
        self._exited = True
        self._health = None
        self._set_status()
        self._reload_profiles()
        self.refresh_build_health()

    def action_stop(self, build: Build | None = None, profile: Profile | None = None) -> None:
        """Stop a build's server, or just one profile's process when given."""
        if build is None or profile is None:
            entry_build, entry_profile = self._selected_entry()
            build = build or entry_build
            profile = profile or entry_profile
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        server = self.server
        if server is not None and server.running:
            if self.current_build is not None and self.current_build is not build:
                self.notify(self._running_elsewhere(), severity="warning")
                return
            if profile is not None and server.profile is not profile:
                self.notify(f"{server.profile.name} is the running profile", severity="warning")
                return
            self._stop_running(server)
            return
        servers = self._servers_for(build)
        if profile is not None:
            servers = [
                server for server in servers if self._profile_for_server(build, server) is profile
            ]
        if not servers:
            self.notify("Nothing to stop", severity="warning")
            return
        self._stop_external(build, servers)

    def _running_elsewhere(self) -> str:
        """s/r act on the selected build, so say where the live server lives."""
        name = self.current_build.name if self.current_build else "?"
        return f"The running server belongs to {name}; select that build first"

    def _stop_running(self, server: ServerProcess) -> None:
        self._stopped_by_user = True
        self._health = None
        self._log("[stopping]")
        self._set_status()
        self._stop_server(server)

    @work(exclusive=True, group="stop")
    async def _stop_server(self, server: ServerProcess) -> None:
        """Terminate without freezing the UI (terminate + wait can take seconds)."""
        await asyncio.to_thread(server.stop)
        if not self.is_mounted:
            return
        self._log("[stopped]")
        self._set_status()
        self._reload_profiles()
        self.refresh_build_health()

    @work(exclusive=True, group="stop")
    async def _stop_external(self, build: Build, servers: list[RunningServer]) -> None:
        """Stop processes found by the scanner, not just the one this app owns."""
        pids = sorted({server.pid for server in servers})
        results = await asyncio.to_thread(lambda: [stop_process(pid) for pid in pids])
        if not self.is_mounted:
            return
        self._servers = [server for server in self._servers if server.pid not in set(pids)]
        if any(results):
            self.notify(f"Stopped {build.name}")
        else:
            self.notify(f"Could not stop {build.name}", severity="error")
        self._set_status()
        self._reload_profiles()
        self.refresh_build_health()

    def action_restart(self) -> None:
        build, profile = self._selected_entry()
        server = self.server
        if server is not None and server.running:
            if build is not None and self.current_build is not build:
                self.notify(self._running_elsewhere(), severity="warning")
                return
            profile = server.profile
            build = server.build
            self.action_stop()
            server = ServerProcess(
                build,
                profile,
                auto_port=self.config.proxy.enabled and self.config.proxy.auto_port,
            )
            self.server = server
            self.current_build = build
            self._stopped_by_user = False
            self._starting = True
            self._health = None
            self._exited = False
            self._log_lines = 0
            self._log(f"$ restarting {build.name} / {profile.name}")
            self._set_status()
            self._run_start(server)
            return
        if build is None or profile is None:
            self.notify("Nothing to restart", severity="warning")
            return
        if not self._servers_for(build):
            self.notify("Nothing to restart", severity="warning")
            return
        self._restart_external(build, profile)

    @work(exclusive=True, group="restart")
    async def _restart_external(self, build: Build, profile: Profile) -> None:
        servers = self._servers_for(build)
        pids = sorted({server.pid for server in servers})
        await asyncio.to_thread(lambda: [stop_process(pid) for pid in pids])
        if not self.is_mounted:
            return
        self._servers = [server for server in self._servers if server.pid not in set(pids)]
        self.action_start(build, profile)

    # ------------------------------------------------------------ proxy/swap

    def _profile_command_port(self, build: Build, profile: Profile) -> int:
        """The `--port` the profile's own command asks for, else 0."""
        _engine, spec = plan(build, profile)
        return port_of(spec)

    def _live_target(self, build: Build, profile: Profile) -> tuple[int, list[str]] | None:
        """Port and command line of the running server this profile names."""
        server = self.server
        if (
            server is not None
            and server.running
            and self.current_build is build
            and server.profile is profile
            and server.port
        ):
            return server.port, server.command_argv
        live = self._profile_server(build, profile)
        if live is not None and live.port:
            return live.port, live.cmdline
        return None

    def action_toggle_proxy(self) -> None:
        self._apply_settings(replace(self.config.proxy, enabled=not self.config.proxy.enabled))

    def action_settings(self) -> None:
        self.push_screen(SettingsScreen(self.config.proxy), self._apply_settings)

    def _apply_settings(self, edited: ProxySettings | None) -> None:
        if edited is None:
            return
        previous = self.config.proxy
        self.config.proxy = edited
        save_config(self.config)
        listen_changed = (
            edited.listen_host != previous.listen_host
            or edited.listen_port != previous.listen_port
        )
        if edited.enabled and not previous.enabled:
            self._log("[proxy] starting...")
            self._ensure_proxy()
        elif previous.enabled and not edited.enabled:
            self._log("[proxy] disabled")
            self._stop_proxy_daemon()
            self.notify("Proxy disabled")
        elif edited.enabled and listen_changed:
            self._log("[proxy] restarting...")
            self._restart_proxy()
        elif edited.enabled:
            self.notify(f"Settings saved; proxy on {proxy.proxy_url(self.config)}")
        else:
            self.notify("Settings saved")
        self._set_status()

    @work(exclusive=True, group="proxy")
    async def _ensure_proxy(self) -> None:
        await self._start_proxy_daemon()

    async def _start_proxy_daemon(self) -> None:
        try:
            pid, url = await asyncio.to_thread(proxy.spawn_proxy, self.config)
        except Exception as exc:
            self.config.proxy.enabled = False
            await asyncio.to_thread(save_config, self.config)
            if self.is_mounted:
                self._log(f"[proxy] cannot start: {exc}")
                self.notify(f"Proxy failed: {exc}", severity="error", timeout=8)
                self._set_status()
            return
        if not self.is_mounted:
            return
        self._log(f"[proxy] {url} (pid {pid})")
        self.notify(f"Proxy on {url}")
        self._set_status()

    @work(exclusive=True, group="proxy")
    async def _restart_proxy(self) -> None:
        await asyncio.to_thread(proxy.stop_proxy)
        await self._start_proxy_daemon()

    @work(exclusive=True, group="proxy-stop")
    async def _stop_proxy_daemon(self) -> None:
        await asyncio.to_thread(proxy.stop_proxy)
        if self.is_mounted:
            self._set_status()

    def action_activate_proxy(self) -> None:
        build, profile = self._selected_entry()
        if build is None or profile is None:
            self.notify("Select a profile first", severity="warning")
            return
        live = self._live_target(build, profile)
        if live is None:
            self.notify(f"{profile.name} is not running", severity="warning")
            return
        port, cmdline = live
        upstream = proxy.set_active(
            build.name,
            profile.name,
            port,
            models=proxy.models_for(profile, profile.config, cmdline),
        )
        self._log(f"[proxy] active {upstream.label}")
        self.notify(f"Proxy -> {upstream.label}")
        self._set_status()

    def action_hotswap(self) -> None:
        build, profile = self._selected_entry()
        if build is None or profile is None:
            self.notify("Select a profile first", severity="warning")
            return
        if not self.config.proxy.enabled:
            self.notify("Enable the proxy first (x)", severity="warning")
            return
        if self._swap is not None and self._swap.running:
            self.notify("A swap is already in progress", severity="warning")
            return
        if self._live_target(build, profile) is not None:
            self.action_activate_proxy()
            return
        if self._profile_command_port(build, profile):
            self.notify(
                "This profile pins --port; remove it to hot-swap",
                severity="warning",
                timeout=8,
            )
            return
        self._hotswap(build, profile)

    @work(exclusive=True, group="swap")
    async def _hotswap(self, build: Build, profile: Profile) -> None:
        previous = proxy.active_upstream()
        old_owned = self.server if self.server is not None and self.server.running else None
        newcomer = ServerProcess(build, profile, auto_port=True)
        newcomer.detach()
        self._swap = newcomer
        self._log(f"$ hot swap: starting {profile.name}")
        self.notify(f"Hot swap: starting {profile.name}...")
        try:
            await asyncio.to_thread(newcomer.start)
        except Exception as exc:
            self._swap = None
            self._log(f"$ hot swap failed: {exc}")
            self.notify(f"Hot swap failed: {exc}", severity="error", timeout=8)
            return
        deadline = time.monotonic() + self.config.proxy.startup_timeout
        healthy = False
        while time.monotonic() < deadline:
            if not newcomer.running:
                break
            if await newcomer.health_async():
                healthy = True
                break
            await asyncio.sleep(0.75)
        if not healthy:
            reason = "did not become healthy"
            if newcomer.tail_path is not None:
                lines, _ = await asyncio.to_thread(read_tail, str(newcomer.tail_path), 20)
                if lines:
                    reason = lines[-1]
            await asyncio.to_thread(newcomer.stop)
            self._swap = None
            self._log(f"$ hot swap failed: {reason}")
            self.notify(f"Hot swap failed: {reason}", severity="error", timeout=8)
            return
        upstream = proxy.set_active(
            build.name,
            profile.name,
            newcomer.port,
            models=proxy.models_for(profile, profile.config, newcomer.command_argv),
        )
        self._log(f"[proxy] active {upstream.label}")
        self._promote_swap(newcomer, build)
        if self.config.proxy.stop_old_on_swap:
            await self._stop_replaced(newcomer.port, old_owned, previous)
        if not self.is_mounted:
            return
        self.notify(f"Swapped to {profile.name}")
        self._set_status()
        self.refresh_build_health()

    def _promote_swap(self, newcomer: ServerProcess, build: Build) -> None:
        """Make the healthy newcomer the app's server and show its log."""
        self._swap = None
        self.server = newcomer
        self.current_build = build
        self._stopped_by_user = False
        self._starting = False
        self._health = True
        self._exited = False
        self._log_lines = 0
        self._last_log_tail = []
        newcomer.attach()
        console = self._console()
        console.ensure(f"build:{build.name}", build.name)
        console.select(f"build:{build.name}")
        self._log(f"$ {describe_command(newcomer.command_argv)}")

    async def _stop_replaced(
        self,
        new_port: int,
        old_owned: ServerProcess | None,
        previous: proxy.Upstream | None,
    ) -> None:
        ports = {old_owned.port} if old_owned is not None and old_owned.running else set()
        if previous is not None:
            ports.add(previous.port)
        ports.discard(new_port)
        for port in ports:
            if old_owned is not None and old_owned.port == port and old_owned.running:
                await asyncio.to_thread(old_owned.stop)
                continue
            for server in list(self._servers):
                if server.port == port:
                    await asyncio.to_thread(stop_process, server.pid)
                    break

    def action_refresh_tags(self) -> None:
        build = self._selected_build()
        if build is None:
            self.refresh_tags(force=True)
            return
        self.refresh_tags(build.name, force=True)
        self.notify(f"Detecting tags for {build.name}...")

    def action_delete(self) -> None:
        """Delete the selected profile, else the selected build.

        The selection moves to whatever took the removed row's place (the next
        item), or to the previous one when it was last. It must never fall back
        to the first row: pressing delete twice would then delete a different
        item than the one the user was looking at.
        """
        build, profile = self._selected_entry()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        deleted = ""
        if profile is not None and profile in build.profiles:
            deleted = f"profile {profile.name}"
            index = build.profiles.index(profile)
            build.profiles.remove(profile)
            remaining = build.profiles
            if remaining:
                chosen = remaining[index] if index < len(remaining) else remaining[-1]
                self._profile_selection[build.name] = _profile_key(chosen)
            else:
                self._profile_selection.pop(build.name, None)
            if self._all_selected():
                self._profile_selection.pop(ALL_SELECTION, None)
        elif not self._all_selected() and build in self.config.builds:
            deleted = f"build {build.name}"
            index = self.config.builds.index(build)
            self.config.builds.remove(build)
            self._profile_selection.pop(build.name, None)
            remaining = self.config.builds
            self._pending_build_select = (
                (remaining[index] if index < len(remaining) else remaining[-1]).name
                if remaining
                else None
            )
        if not deleted:
            return
        save_config(self.config)
        self._reload_builds()
        self.notify(f"Deleted {deleted}")

    def on_unmount(self) -> None:
        # The server is spawned detached with its output going to a file, so it
        # deliberately outlives the TUI: quitting only closes the switcher, and
        # the running build is reattached (process scan + log file) next launch.
        pass


def run_app() -> None:
    SwitcherApp().run()