from __future__ import annotations

import asyncio
import contextlib
import shlex
import time
from pathlib import Path

from rich.markup import escape
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Select,
    Static,
)

from .config import Build, Config, Profile, config_path, load_config, save_config
from .discovery import discover, discover_with
from .drop import existing_paths, is_model_file, parse_dropped_paths
from .engines import (
    AUTO_ENGINE,
    EngineSpec,
    all_engines,
    config_port,
    describe_config,
    detect_engine,
    engine_choices,
    engine_spec,
    find_binary,
    find_configs,
    find_launcher_for,
)
from .models import ModelFile, scan_all
from .models_screen import ModelsScreen
from .processes_screen import ProcessesScreen
from .runner import ServerProcess, describe_command, resolve_engine_spec
from .tags import detect_info


def _profile_summary(profile: Profile, build: Build) -> str:
    if profile.config:
        label = describe_config(Path(profile.config))
        extra = f"  {' '.join(shlex.quote(a) for a in profile.args)}" if profile.args else ""
        return f"{profile.name}  {label}{extra}"
    text = " ".join(shlex.quote(a) for a in profile.args)
    if len(text) > 60:
        text = text[:57] + "..."
    return f"{profile.name}  :{profile.port}  {text}"


TAG_STYLES = {
    "llama.cpp": "bold cyan",
    "strata": "bold magenta",
    "win": "grey62",
    "linux": "grey62",
    "mac": "grey62",
    "cuda": "bold green",
    "rocm": "bold red",
    "vulkan": "bold yellow",
    "metal": "bold blue",
    "cpu": "grey62",
}


def _tag_markup(tag: str) -> str:
    style = TAG_STYLES.get(tag)
    if style is None:
        style = "green" if tag.startswith("b") and tag[1:].isdigit() else "grey54"
    return f"[{style}]{escape(tag)}[/]"


def _build_markup(build: Build) -> str:
    line = f"{escape(build.name)}"
    if build.tags:
        line += "\n" + " ".join(_tag_markup(tag) for tag in build.tags)
    return line


class BuildForm(ModalScreen[Build | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, initial_path: str = "", engine: str = AUTO_ENGINE) -> None:
        super().__init__()
        self._initial_path = initial_path
        self._initial_engine = engine
        self._result: Build | None = None
        self._done = False
        self._preview_timer = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Add build", classes="dialog-title")
            yield Input(
                value=self._initial_path,
                placeholder=self._path_placeholder(AUTO_ENGINE),
                id="path",
            )
            yield Static("", id="path-preview", classes="dialog-hint")
            yield Label("engine", classes="dialog-label")
            yield Select(list(engine_choices()), prompt="engine", value=AUTO_ENGINE, id="engine")
            yield Input(placeholder="Name (optional)", id="name")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Add", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    @staticmethod
    def _path_placeholder(engine: str) -> str:
        return "Path to checkout or build/bin (drop or paste)"

    @staticmethod
    def _binaries_for(engine: str) -> str:
        spec = engine_spec(engine) if engine != AUTO_ENGINE else None
        if spec is None:
            names: list[str] = []
            for choice in all_engines():
                name = choice.binaries[0] if choice.binaries else choice.family
                names.append(name)
            return " / ".join(names)
        return " / ".join(spec.binaries[:2])

    def on_mount(self) -> None:
        self.call_after_refresh(self._init_form)

    def _init_form(self) -> None:
        if self._initial_engine != AUTO_ENGINE:
            self.query_one("#engine", Select).value = self._initial_engine
        self._update_preview()
        self.query_one("#path", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "path":
            if self._preview_timer is not None:
                self._preview_timer.stop()
            self._preview_timer = self.set_timer(0.25, self._update_preview)

    def _update_preview(self) -> None:
        if self._done:
            return
        if not self.query("#path-preview"):
            return
        preview = self.query_one("#path-preview", Static)
        engine = self._selected_engine()
        raw = self.query_one("#path", Input).value.strip()
        if not raw:
            binaries = self._binaries_for(engine)
            preview.update(f"{binaries} will be located automatically under this path")
            return
        preview.update("searching...")
        self._run_preview(raw)

    def _discover_for(self, raw_path: str, engine: str) -> tuple[str, str] | None:
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if spec is not None and spec.uses_config:
            # Wrapper engines are recognized by their script; the engine binary
            # is optional (a `strata` shell script in bin/ is not one).
            hit = find_launcher_for(raw_path, spec)
            if hit is not None:
                _script, root = hit
                binary = find_binary(spec, str(root), None)
                if binary is not None:
                    return str(root), binary.name
                return str(root), ""
        if spec is None:
            return discover(raw_path)
        return discover_with(raw_path, spec.binaries)

    @work(exclusive=True, group="preview")
    async def _run_preview(self, raw: str) -> None:
        engine = self._selected_engine()
        found = await asyncio.to_thread(self._discover_for, raw, engine)
        if self._done:
            return
        if found is None:
            suggestion = ""
            if engine != AUTO_ENGINE:
                suggestion = f"  ({engine} selected - binary name may differ)"
            text = f"✗ no engine binary found at this path{suggestion}"
        else:
            info = await asyncio.to_thread(detect_info, found[0], found[1], False)
            family = engine if engine != AUTO_ENGINE else (info.engine or "?")
            version = f" b{info.version}" if info.version else ""
            text = f"✓ {found[1]}  →  {found[0]}   [{family}{version}]"
        with contextlib.suppress(NoMatches):
            self.query_one("#path-preview", Static).update(text)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "engine":
            self._update_preview()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self._close(None)
            return
        self._submit()

    def on_input_submitted(self) -> None:
        self._submit()

    def _close(self, result: Build | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        if self._preview_timer is not None:
            self._preview_timer.stop()
            self._preview_timer = None
        self.dismiss(result)

    def _selected_engine(self) -> str:
        value = self.query_one("#engine", Select).value
        return value if isinstance(value, str) and value else AUTO_ENGINE

    def _submit(self) -> None:
        if self._done:
            return
        raw_path = self.query_one("#path", Input).value.strip()
        name = self.query_one("#name", Input).value.strip()
        engine = self._selected_engine()
        if not raw_path:
            self.notify("Path is required", severity="error")
            return
        found = self._discover_for(raw_path, engine)
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if found is None:
            if spec is not None and spec.uses_config:
                # A wrapper engine is identified by its script, not a binary.
                self.notify(
                    f"No {spec.launcher.replace('{root}/', '')} under that path",
                    severity="error",
                )
            else:
                hint = "llama-server" if engine == AUTO_ENGINE else f"{engine} binary"
                self.notify(f"No {hint} found at that path", severity="error")
            return
        directory, binary = found
        self._result = Build(
            name=name or Path(directory).name or directory,
            path=directory,
            binary=binary,
            engine=engine,
        )
        self._close(self._result)

    def action_cancel(self) -> None:
        self._close(None)


class ProfileForm(ModalScreen[Profile | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        models: list[ModelFile] | None = None,
        engine: EngineSpec | str | None = None,
        build: Build | None = None,
    ) -> None:
        super().__init__()
        self._done = False
        self._models = models or []
        self._model_path: str | None = None
        self._build = build
        if isinstance(engine, EngineSpec):
            self._spec: EngineSpec | None = engine
        elif engine and engine != AUTO_ENGINE:
            self._spec = engine_spec(engine)
        else:
            self._spec = None
        self._runs: list = []
        self._run_path: str = ""
        hit = (
            find_launcher_for(build.path, self._spec)
            if build is not None and self._spec is not None
            else None
        )
        self._has_launcher = hit is not None
        if hit is not None and build is not None and self._spec is not None:
            self._runs = find_configs(build.path, self._spec)

    @property
    def _engine_label(self) -> str:
        return self._spec.label if self._spec is not None else "engine"

    @property
    def _uses_config(self) -> bool:
        return self._has_launcher

    def _args_hint(self) -> str:
        if self._spec is not None and self._spec.args_hint:
            return self._spec.args_hint
        hints = [spec.args_hint for spec in all_engines() if spec.args_hint]
        return hints[0] if hints else "extra arguments"

    def _port_default(self) -> str:
        if self._spec is not None:
            return self._spec.port_hint
        for spec in all_engines():
            if spec.port_hint:
                return spec.port_hint
        return ""

    def compose(self) -> ComposeResult:
        options = [("(none — add args manually)", "")]
        for model in self._models:
            options.append((model.label(), model.path))
        with Vertical(classes="dialog"):
            yield Label("Add profile", classes="dialog-title")
            yield Input(placeholder="Name", id="name")
            if self._uses_config:
                # Wrapper-script engines start from a generated run config; the
                # model, context and every tuned argument live in that file.
                run_options = [(describe_config(path), str(path)) for path in self._runs]
                yield Label("run config", classes="dialog-label")
                if run_options:
                    yield Select(run_options, prompt="select a configuration", id="runconfig")
                else:
                    yield Static(
                        f"no {self._spec.config_glob.replace('{root}/', '')} found "
                        f"under {self._build.path if self._build else ''}",
                        classes="dialog-hint",
                    )
                yield Input(
                    placeholder=f"Port ({self._engine_label})",
                    id="port",
                    value=self._port_default(),
                )
                yield Input(placeholder="extra arguments (optional)", id="args")
            else:
                if self._port_default():
                    yield Input(
                        placeholder=f"Port ({self._engine_label})",
                        id="port",
                        value=self._port_default(),
                    )
                yield Label("model", classes="dialog-label")
                yield Select(options, prompt="select a model", id="model", allow_blank=True)
                yield Input(placeholder=self._args_hint(), id="args")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Add", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._init()

    def _init(self) -> None:
        self.query_one("#name", Input).focus()
        if not self._uses_config and len(self._models) == 1:
            self.query_one("#model", Select).value = self._models[0].path
        if self._uses_config and self._runs:
            first = str(self._runs[0])
            self.query_one("#runconfig", Select).value = first
            self._select_run(first)

    def _select_run(self, path: str) -> None:
        self._run_path = path
        name_input = self.query_one("#name", Input)
        if not name_input.value.strip():
            name_input.value = describe_config(Path(path)).split("  :")[0]
        port_field = self.query("#port")
        port = config_port(Path(path))
        if port and port_field:
            port_field.first(Input).value = str(port)

    def on_select_changed(self, event: Select.Changed) -> None:
        value = event.value
        if event.select.id == "runconfig":
            if isinstance(value, str) and value:
                self._select_run(value)
            return
        if event.select.id != "model":
            return
        self._model_path = value if isinstance(value, str) and value else None
        name_input = self.query_one("#name", Input)
        if self._model_path and not name_input.value.strip():
            name_input.value = Path(self._model_path).stem

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self._close(None)
            return
        self._submit()

    def on_input_submitted(self) -> None:
        self._submit()

    def _close(self, result: Profile | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(result)

    def _submit(self) -> None:
        if self._done:
            return
        name = self.query_one("#name", Input).value.strip()
        if not name:
            self.notify("Name is required", severity="error")
            return
        port_fields = self.query("#port")
        port = 0
        if port_fields:
            port_raw = port_fields.first(Input).value.strip() or "8080"
            try:
                port = int(port_raw)
            except ValueError:
                self.notify("Port must be a number", severity="error")
                return
        args_raw = self.query_one("#args", Input).value.strip()
        try:
            args = shlex.split(args_raw) if args_raw else []
        except ValueError as exc:
            self.notify(f"Bad args: {exc}", severity="error")
            return

        if self._uses_config:
            if not self._run_path:
                self.notify("Select a run config", severity="error")
                return
            self._close(
                Profile(
                    name=name,
                    port=port,
                    config=self._run_path,
                    extra_args=args,
                )
            )
            return

        if self._model_path and not any(a.startswith("--model") or a == "-m" for a in args):
            # `--model` is understood by both llama.cpp and strata.
            args = ["--model", self._model_path, *args]
        self._close(Profile(name=name, args=args, port=port))

    def action_cancel(self) -> None:
        self._close(None)


class SwitcherApp(App):
    CSS = """
    Screen { layout: vertical; background: $background; }
    #main { height: 1fr; }
    #builds { width: 40%; }
    #profiles { width: 1fr; }
    #builds > .pane-title, #profiles > .pane-title { color: $text-muted; padding: 0 1; }
    #log { height: 10; }
    .dialog { width: 70; height: auto; padding: 1 2; background: $surface; }
    .dialog-title { text-style: bold; padding-bottom: 1; }
    .dialog-label { color: $text-muted; padding: 1 1 0 1; }
    .dialog-hint { color: $text-muted; padding: 0 1; height: auto; }
    .dialog-buttons { height: auto; align: right middle; padding-top: 1; }
    .dialog-buttons Button { margin-left: 1; }
    ListView { height: 1fr; background: transparent; }
    ListView > ListItem { padding: 0 1; }
    #status { height: 1; color: $text-muted; padding: 0 1; }
    #log { padding: 0 1; background: transparent; }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("a", "add_build", "Add build"),
        Binding("n", "add_profile", "New profile"),
        Binding("enter", "start", "Start"),
        Binding("s", "stop", "Stop"),
        Binding("r", "restart", "Restart"),
        Binding("d", "delete", "Delete"),
        Binding("t", "refresh_tags", "Tags"),
        Binding("m", "models", "Models"),
        Binding("p", "processes", "Processes"),
        Binding("v", "preview", "Dry run"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.config: Config = load_config()
        self.server: ServerProcess | None = None
        self.current_build: Build | None = None
        self.models: list[ModelFile] = []
        self._started_at: float = 0.0
        self._stopped_by_user = True
        self._last_log_tail: list[str] = []
        self._log_lines = 0

    def compose(self) -> ComposeResult:
        with Vertical(id="main"):
            with Horizontal():
                with Vertical(id="builds"):
                    yield Static("builds", classes="pane-title")
                    yield ListView(id="build-list")
                with Vertical(id="profiles"):
                    yield Static("profiles", classes="pane-title")
                    yield ListView(id="profile-list")
            yield Static("", id="status")
            yield RichLog(id="log", wrap=True, markup=False, highlight=False)
        yield Footer()

    def on_mount(self) -> None:
        self._reload_builds()
        self._set_status()
        self.set_interval(1.0, self._refresh_status)
        self.set_interval(0.2, self._drain_log)
        self.refresh_tags()
        self.load_models()
        self.query_one("#build-list", ListView).focus()

    @work(exclusive=True, group="models")
    async def load_models(self) -> None:
        self.models = await asyncio.to_thread(scan_all, list(self.config.model_dirs))

    def action_models(self) -> None:
        def refresh() -> None:
            save_config(self.config)
            self.load_models()

        self.push_screen(ModelsScreen(self.config, refresh), lambda _: self.load_models())

    def action_processes(self) -> None:
        self.push_screen(ProcessesScreen(self.config))

    @work(exclusive=True, group="tags")
    async def refresh_tags(self, only_name: str | None = None) -> None:
        changed = False
        for build in list(self.config.builds):
            if only_name is not None and build.name != only_name:
                continue
            if only_name is None and build.tags:
                continue
            info = await asyncio.to_thread(detect_info, build.path, build.binary)
            tags = info.tags()
            if getattr(build, "engine", AUTO_ENGINE) not in (AUTO_ENGINE, None):
                tags = [build.engine, *[t for t in tags if t not in ("llama.cpp", "strata")]]
            if tags and tags != build.tags:
                build.tags = tags
                changed = True
        if changed:
            await asyncio.to_thread(save_config, self.config)
            self._reload_builds()

    def notify_config(self) -> None:
        self.notify(f"Config: {config_path()}")

    def _set_status(self, health: str | None = None) -> None:
        status = self.query_one("#status", Static)
        if self.server and self.server.running:
            state = health or "checking..."
            uptime = int(time.monotonic() - self._started_at)
            extra = f"  ·  {self._log_lines} log lines" if self._log_lines else ""
            status.update(
                f"● {self.current_build.name} / {self.server.profile.name}  "
                f"pid {self.server.pid}  :{self.server.profile.port}  "
                f"{state}  {uptime}s{extra}"
            )
        else:
            extra = f"  ·  {len(self.models)} models" if self.config.model_dirs else ""
            status.update(f"○ idle{extra}")

    def _refresh_status(self) -> None:
        self._check_for_early_exit()
        self._set_status()
        if self.server and self.server.running:
            self._check_health()

    @work(exclusive=True, group="health")
    async def _check_health(self) -> None:
        assert self.server is not None
        ok = await self.server.health_async()
        if self.server and self.server.running:
            self._set_status("healthy" if ok else "starting...")

    def _drain_log(self) -> None:
        if not self.server:
            return
        log = self.query_one("#log", RichLog)
        for line in self.server.drain():
            log.write(line)
            self._log_lines += 1
            self._last_log_tail.append(line)
            del self._last_log_tail[:-8]

    def _reload_builds(self) -> None:
        view = self.query_one("#build-list", ListView)
        view.clear()
        for build in self.config.builds:
            view.append(ListItem(Label(_build_markup(build))))
        if self.config.builds and view.index is None:
            view.index = 0
        self._reload_profiles()

    def _selected_build(self) -> Build | None:
        view = self.query_one("#build-list", ListView)
        if view.index is None or view.index < 0:
            return None
        return self.config.builds[view.index]

    def _selected_profile(self) -> Profile | None:
        build = self._selected_build()
        if build is None:
            return None
        view = self.query_one("#profile-list", ListView)
        if view.index is None or view.index < 0 or view.index >= len(build.profiles):
            return None
        return build.profiles[view.index]

    def _reload_profiles(self) -> None:
        view = self.query_one("#profile-list", ListView)
        view.clear()
        build = self._selected_build()
        if build is None:
            return
        for profile in build.profiles:
            view.append(ListItem(Label(_profile_summary(profile, build))))
        if build.profiles and view.index is None:
            view.index = 0

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "build-list":
            self._reload_profiles()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "build-list":
            self.query_one("#profile-list", ListView).focus()
            return
        if event.list_view.id == "profile-list":
            self.action_start()

    def on_paste(self, event: events.Paste) -> None:
        paths = existing_paths(parse_dropped_paths(event.text))
        if not paths:
            return
        if self.screen is not self.screen_stack[0]:
            return
        directories = [p for p in paths if p.is_dir()]
        models = [p for p in paths if is_model_file(p)]
        if directories and not models:
            self.action_add_build(str(directories[0]))
        elif models and not directories:
            self._add_model_profile(models)
        else:
            self.action_add_build(str(paths[0]))

    def _add_model_profile(self, models: list[Path]) -> None:
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first, then drop the model", severity="warning")
            return
        # `--model` is the canonical form for every supported engine.
        for model in models:
            name = model.stem
            if any(p.name == name for p in build.profiles):
                name = f"{name}-{len(build.profiles) + 1}"
            build.profiles.append(Profile(name=name, args=["--model", str(model)]))
        save_config(self.config)
        self._reload_profiles()
        self.notify(f"Added {len(models)} profile(s) from dropped model(s)")

    def action_add_build(self, initial_path: str = "") -> None:
        def handle(build: Build | None) -> None:
            if build is None:
                return
            if any(b.name == build.name for b in self.config.builds):
                self.notify(f"Build '{build.name}' already exists", severity="error")
                return
            self.config.builds.append(build)
            save_config(self.config)
            self._reload_builds()
            self.refresh_tags(build.name)
            self.notify(f"Added {build.name}")

        self.push_screen(BuildForm(initial_path), handle)

    def action_add_profile(self) -> None:
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return

        def handle(profile: Profile | None) -> None:
            if profile is None:
                return
            build.profiles.append(profile)
            save_config(self.config)
            self._reload_profiles()
            self.notify(f"Added profile {profile.name}")

        self.push_screen(ProfileForm(self.models, resolve_engine_spec(build), build), handle)

    def action_start(self) -> None:
        build = self._selected_build()
        profile = self._selected_profile()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        if profile is None:
            self.notify("Select a profile (Tab or Enter on the build)", severity="warning")
            return
        if self.server and self.server.running:
            self.notify("A server is already running", severity="warning")
            return
        server = ServerProcess(build, profile)
        self.server = server
        self.current_build = build
        self._started_at = time.monotonic()
        self._stopped_by_user = False
        self._log_lines = 0
        self._last_log_tail = []
        self.query_one("#log", RichLog).clear()
        try:
            cmd = server.start()
        except ValueError as exc:
            self.server = None
            log = self.query_one("#log", RichLog)
            log.write(f"$ cannot start {profile.name}")
            for problem in str(exc).split("; "):
                log.write(f"  ✗ {problem}")
            self.notify("Unsupported flags - see log", severity="error", timeout=8)
            return
        except Exception as exc:
            self.server = None
            self.notify(str(exc), severity="error")
            return
        log = self.query_one("#log", RichLog)
        log.write(f"$ {describe_command(cmd)}")
        log.write(f"starting {build.name} / {profile.name} (pid {server.pid})")
        self.notify(f"Starting {profile.name}")
        self._set_status("starting...")

    def action_preview(self) -> None:
        """Show the exact command for the selection without running it."""
        build = self._selected_build()
        profile = self._selected_profile()
        if build is None or profile is None:
            self.notify("Select a build and a profile", severity="warning")
            return
        cmd, problems = ServerProcess(build, profile).preview()
        log = self.query_one("#log", RichLog)
        log.write(f"$ {describe_command(cmd) if cmd else '(not found)'}")
        for problem in problems:
            log.write(f"  ✗ {problem}")
        if not problems:
            self.notify("Command OK (dry run)")

    def _check_for_early_exit(self) -> None:
        server = self.server
        if server is None or server.running or self._stopped_by_user:
            return
        self._drain_log()
        last = self._last_log_tail[-1] if self._last_log_tail else "no output"
        self.notify(f"{server.profile.name} exited: {last}", severity="error", timeout=8)
        self._stopped_by_user = True

    def action_stop(self) -> None:
        if not self.server:
            return
        self._stopped_by_user = True
        self.server.stop()
        self.query_one("#log", RichLog).write("[stopped]")
        self._set_status()

    def action_restart(self) -> None:
        if not self.server:
            self.notify("Nothing to restart", severity="warning")
            return
        build, profile = self.server.build, self.server.profile
        self.action_stop()
        self.server = ServerProcess(build, profile)
        self.current_build = build
        self._started_at = time.monotonic()
        self._stopped_by_user = False
        self._log_lines = 0
        try:
            cmd = self.server.start()
        except Exception as exc:
            self.server = None
            self.notify(str(exc), severity="error")
            return
        self.query_one("#log", RichLog).write(f"$ {describe_command(cmd)}")
        self._set_status("starting...")

    def action_refresh_tags(self) -> None:
        build = self._selected_build()
        if build is None:
            self.refresh_tags()
            return
        self.refresh_tags(build.name)
        self.notify(f"Detecting tags for {build.name}...")

    def action_delete(self) -> None:
        build = self._selected_build()
        profile = self._selected_profile()
        if profile is not None and build is not None:
            build.profiles.remove(profile)
        elif build is not None:
            self.config.builds.remove(build)
        else:
            return
        save_config(self.config)
        self._reload_builds()
        self.notify("Deleted")

    def on_unmount(self) -> None:
        if self.server:
            self.server.stop()


def run_app() -> None:
    SwitcherApp().run()
