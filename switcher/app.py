from __future__ import annotations

import shlex
from pathlib import Path

from rich.markup import escape
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Static,
)

from .config import Build, Config, Profile, config_path, load_config, save_config
from .discovery import discover
from .drop import existing_paths, is_model_file, parse_dropped_paths
from .runner import ServerProcess, describe_command
from .tags import detect_info


def _profile_summary(profile: Profile, build: Build) -> str:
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

    def __init__(self, initial_path: str = "") -> None:
        super().__init__()
        self._initial_path = initial_path
        self._result: Build | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Add build", classes="dialog-title")
            yield Input(
                value=self._initial_path,
                placeholder="Path to llama.cpp checkout or build/bin (drop or paste)",
                id="path",
            )
            yield Static("", id="path-preview", classes="dialog-hint")
            yield Input(placeholder="Name (optional)", id="name")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Add", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.call_after_refresh(self._init_form)

    def _init_form(self) -> None:
        self._update_preview()
        self.query_one("#path", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "path":
            self._update_preview()

    def _update_preview(self) -> None:
        preview = self.query_one("#path-preview", Static)
        raw = self.query_one("#path", Input).value.strip()
        if not raw:
            preview.update("llama-server / llama-server.exe will be located automatically")
            return
        found = discover(raw)
        if found is None:
            preview.update("✗ llama-server not found at this path")
            return
        directory, binary = found
        preview.update(f"✓ {binary}  →  {directory}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        self._submit()

    def on_input_submitted(self) -> None:
        self._submit()

    def _submit(self) -> None:
        raw_path = self.query_one("#path", Input).value.strip()
        name = self.query_one("#name", Input).value.strip()
        if not raw_path:
            self.notify("Path is required", severity="error")
            return
        found = discover(raw_path)
        if found is None:
            self.notify("No llama-server found at that path", severity="error")
            return
        directory, binary = found
        self._result = Build(
            name=name or Path(directory).name or directory,
            path=directory,
            binary=binary,
        )
        self.dismiss(self._result)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ProfileForm(ModalScreen[Profile | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Add profile", classes="dialog-title")
            yield Input(placeholder="Name", id="name")
            yield Input(placeholder="Port", id="port", value="8080")
            yield Input(placeholder="-m model.gguf -c 8192 -ngl 99", id="args")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Add", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        self._submit()

    def on_input_submitted(self) -> None:
        self._submit()

    def _submit(self) -> None:
        name = self.query_one("#name", Input).value.strip()
        if not name:
            self.notify("Name is required", severity="error")
            return
        port_raw = self.query_one("#port", Input).value.strip() or "8080"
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
        self.dismiss(Profile(name=name, args=args, port=port))

    def action_cancel(self) -> None:
        self.dismiss(None)


class SwitcherApp(App):
    CSS = """
    Screen { layout: vertical; }
    #main { height: 1fr; }
    #builds { width: 38%; border: round $primary; }
    #profiles { width: 1fr; border: round $secondary; }
    #log { height: 12; border: round $accent; }
    .dialog { width: 70; height: auto; padding: 1 2; border: thick $accent; background: $surface; }
    .dialog-title { text-style: bold; padding-bottom: 1; }
    .dialog-hint { color: $text-muted; padding: 0 1; height: auto; }
    .dialog-buttons { height: auto; align: right middle; padding-top: 1; }
    .dialog-buttons Button { margin-left: 1; }
    .pane-title { text-style: bold; padding: 0 1; }
    ListView { height: 1fr; }
    #status { height: 2; padding: 0 1; }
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
    ]

    def __init__(self) -> None:
        super().__init__()
        self.config: Config = load_config()
        self.server: ServerProcess | None = None
        self.current_build: Build | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="main"):
            with Horizontal():
                with Vertical(id="builds"):
                    yield Static("Builds", classes="pane-title")
                    yield ListView(id="build-list")
                with Vertical(id="profiles"):
                    yield Static("Profiles", classes="pane-title")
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

    @work(thread=True, exclusive=True, group="tags")
    def refresh_tags(self, only_name: str | None = None) -> None:
        changed = False
        for build in list(self.config.builds):
            if only_name is not None and build.name != only_name:
                continue
            if only_name is None and build.tags:
                continue
            info = detect_info(build.path, build.binary)
            if info.tags() and info.tags() != build.tags:
                build.tags = info.tags()
                changed = True
        if changed:
            save_config(self.config)
            self.call_from_thread(self._reload_builds)

    def notify_config(self) -> None:
        self.notify(f"Config: {config_path()}")

    def _set_status(self) -> None:
        status = self.query_one("#status", Static)
        if self.server and self.server.running:
            health = "healthy" if self.server.health() else "starting..."
            status.update(
                f"● {self.current_build.name} / {self.server.profile.name}  "
                f"pid {self.server.pid}  :{self.server.profile.port}  {health}"
            )
        else:
            status.update("○ idle")

    def _refresh_status(self) -> None:
        self._set_status()

    def _drain_log(self) -> None:
        if not self.server:
            return
        log = self.query_one("#log", RichLog)
        for line in self.server.drain():
            log.write(line)

    def _reload_builds(self) -> None:
        view = self.query_one("#build-list", ListView)
        view.clear()
        for build in self.config.builds:
            view.append(ListItem(Label(_build_markup(build))))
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

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "build-list":
            self._reload_profiles()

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
        for model in models:
            name = model.stem
            if any(p.name == name for p in build.profiles):
                name = f"{name}-{len(build.profiles) + 1}"
            build.profiles.append(Profile(name=name, args=["-m", str(model)]))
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

        self.push_screen(ProfileForm(), handle)

    def action_start(self) -> None:
        build = self._selected_build()
        profile = self._selected_profile()
        if build is None or profile is None:
            self.notify("Select build and profile", severity="warning")
            return
        if self.server and self.server.running:
            self.notify("A server is already running", severity="warning")
            return
        self.server = ServerProcess(build, profile)
        self.current_build = build
        self.query_one("#log", RichLog).clear()
        try:
            cmd = self.server.start()
        except Exception as exc:
            self.server = None
            self.notify(str(exc), severity="error")
            return
        self.query_one("#log", RichLog).write(f"$ {describe_command(cmd)}")
        self._set_status()

    def action_stop(self) -> None:
        if not self.server:
            return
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
        try:
            cmd = self.server.start()
        except Exception as exc:
            self.server = None
            self.notify(str(exc), severity="error")
            return
        self.query_one("#log", RichLog).write(f"$ {describe_command(cmd)}")
        self._set_status()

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
