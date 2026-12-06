from __future__ import annotations

import asyncio
import contextlib
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from rich.markup import escape
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    OptionList,
    Select,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option

from .config import Build, Config, Profile, load_config, save_config
from .consoles import APP_KEY, ConsolePanel, initial_tail
from .discovery import discover, discover_with, list_binaries, resolve_binary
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
from .flags import FlagSpec
from .models import ModelFile, scan_all
from .models_screen import ModelsScreen
from .processes import RunningServer, check_engine_health, list_servers, stop_process
from .processes_screen import ProcessesScreen
from .runner import ServerProcess, build_argv, describe_command, plan, resolve_engine_spec
from .spec import (
    LaunchSpec,
    iter_flags,
    join_command,
    quote,
    resolve,
    split_command,
    unquote,
)
from .status import BuildStatus, status_dot
from .tags import detect_info
from .wrapper import engine_flags, merge_user_args, set_engine_args

#: Rows mounted per tick when expanding a big engine. A llama build has ~270
#: flags; mounting all of them at once froze the UI for seconds.
FILL_BATCH = 30
#: Below this many rows, mount everything at once (small engines stay instant).
FILL_SYNC_LIMIT = 100

#: Above this many expanded rows, stop mounting a widget per flag and switch to
#: a windowed pool. Mounting one `ParamRow` (Label + star + Input + `…` button)
#: costs ~6 ms, so a real llama.cpp build (274 flags) froze the pane for 1.7 s.
#: Re-binding an already-mounted row is ~0.5 ms, so a fixed window stays smooth.
POOL_MIN_ROWS = 60
#: Widgets the pool keeps mounted (comfortably taller than any viewport).
POOL_ROWS = 48

#: Values that mean a bool flag is switched off.
_OFF_VALUES = ("off", "false", "0", "no")


def _row_tokens(
    flag: str, spec: FlagSpec, value: str | None, setting: bool = False
) -> list[str]:
    """The argv tokens one parameter contributes; shared by rows and the pool.

    A bool flag with an optional value (`--flash-attn [on|off|auto]`) is not a
    plain switch: the value must be emitted explicitly. A bare `--flash-attn`
    makes the engine's parser swallow the *next* token as its value (that is how
    `--flash-attn --n-cpu-moe 32` became `unknown value for --flash-attn:
    '--n-cpu-moe'`), and dropping `off` would silently fall back to the default
    (`auto`). So an optional-value bool always keeps the value the user typed.
    """
    if setting:
        return []
    if spec.kind == "bool":
        if spec.optional_value:
            if not value:
                return []
            return ["--" + flag, value]
        if not value or value.lower() in _OFF_VALUES:
            return []
        return ["--" + flag]
    if not value:
        return []
    return ["--" + flag, value]


def _profile_detail(profile: Profile) -> str:
    """What a profile will actually run, for the second line of its row."""
    parts = [f":{profile.port}"]
    if profile.config:
        parts.append(Path(profile.config).name)
    if profile.command:
        parts.append(profile.command)
    return "  ".join(parts)


def _arg_value(args: list[str], *flags: str) -> str | None:
    """Value of `--flag value` or `--flag=value` in a token list."""
    for index, token in enumerate(args):
        if token in flags and index + 1 < len(args):
            return args[index + 1]
        for flag in flags:
            if token.startswith(flag + "="):
                return token.split("=", 1)[1]
    return None


def _same_path(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    return str(Path(left).expanduser()).lower() == str(Path(right).expanduser()).lower()


def _profile_port(profile: Profile) -> int:
    if profile.port:
        return profile.port
    if profile.config:
        return config_port(Path(profile.config)) or 0
    return 0


class SelectableList(ListView):
    """A list that keeps its visible selection when the rows are rebuilt.

    `ListView` draws the highlight from a watcher on `index`. Rows are mounted
    and removed asynchronously, so after `clear()` + `append()` the watcher
    fires while the list is still empty, or lands on a row that is about to be
    removed: the index is right but nothing looks selected, and clicking that
    same row changes nothing. Selecting by a stable key instead of a position
    survives all of that.
    """

    def __init__(self, *children, **kwargs) -> None:
        super().__init__(*children, **kwargs)
        #: The `item_key` that should look selected; None means "use the index".
        self.selected_key: str | None = None

    def watch_index(self, old_index: int | None, new_index: int | None) -> None:
        super().watch_index(old_index, new_index)
        # Clicking/keying a row changes the index; the key must follow it, or a
        # restore pass would immediately un-highlight what the user just picked.
        if self.selected_key is not None:
            self.selected_key = self._key_at(new_index)
        self.call_after_refresh(self.restore_highlight)

    def _key_at(self, index: int | None) -> str | None:
        if index is None or not (0 <= index < len(self.children)):
            return None
        return getattr(self.children[index], "item_key", None)

    def extend(self, items):
        await_mount = super().extend(items)
        self.call_after_refresh(self.restore_highlight)
        return await_mount

    def clear(self):
        await_remove = super().clear()
        self.call_after_refresh(self.restore_highlight)
        return await_remove

    def select_key(self, key: str | None) -> None:
        self.selected_key = key
        self.restore_highlight()

    def restore_highlight(self) -> None:
        if not self.is_mounted:
            return
        # Only touch items whose highlight state actually changes. Assigning
        # `highlighted` unconditionally re-applies CSS on every row of the list on
        # every index change (32 `Stylesheet.apply` calls per build switch).
        for position, item in enumerate(self.children):
            if self.selected_key is not None:
                wanted = getattr(item, "item_key", None) == self.selected_key
            else:
                wanted = position == self.index
            if item.highlighted != wanted:
                item.highlighted = wanted


def _profile_key(profile: Profile) -> str:
    """Stable identity of a profile row (the object, not its position)."""
    return str(id(profile))


def _profile_markup(profile: Profile) -> str:
    """The profile row, laid out like a build row: name on top, details below."""
    detail = _profile_detail(profile)
    if len(detail) > 80:
        detail = detail[:77] + "..."
    return f"[bold]{escape(profile.name)}[/]\n[#8b949e]{escape(detail)}[/]"


TAG_COLOURS = {
    "llama.cpp": "#4dd0e1",
    "strata": "#e07bd0",
    "win": "#9e9e9e",
    "linux": "#9e9e9e",
    "mac": "#9e9e9e",
    "cuda": "#7ee787",
    "rocm": "#ff7b72",
    "vulkan": "#e3b341",
    "metal": "#79c0ff",
    "cpu": "#8b949e",
}
TAG_FALLBACK = "#8b949e"
TAG_VERSION = "#7ee787"

#: How much darker a tag's background is relative to its text colour.
TAG_BG_FACTOR = 0.22


def _tag_colour(tag: str) -> str:
    colour = TAG_COLOURS.get(tag)
    if colour is not None:
        return colour
    if tag.startswith("b") and tag[1:].isdigit():
        return TAG_VERSION
    return TAG_FALLBACK


def _shade(hex_colour: str, factor: float) -> str:
    """Mix a colour towards black; 0.0 keeps it, 1.0 is black."""
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    scale = 1.0 - factor
    return f"#{int(red * scale):02x}{int(green * scale):02x}{int(blue * scale):02x}"


def _tag_markup(tag: str) -> str:
    colour = _tag_colour(tag)
    background = _shade(colour, TAG_BG_FACTOR)
    return f"[{colour} on {background}] {escape(tag)} [/]"


def _build_markup(build: Build, status: BuildStatus | None = None) -> str:
    status = status or BuildStatus()
    head = f"{status_dot(status)} [bold]{escape(build.name)}[/]"
    if status.running and status.port:
        head += f"  [#8b949e]:{status.port}[/]"
        if status.extra:
            head += f"[#6e7681]+{status.extra}[/]"
    lines = [head]
    if build.tags:
        lines.append(" ".join(_tag_markup(tag) for tag in build.tags))
    return "\n".join(lines)


class BuildForm(ModalScreen[Build | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        initial_path: str = "",
        engine: str = AUTO_ENGINE,
        build: Build | None = None,
    ) -> None:
        super().__init__()
        self._build = build
        self._initial_path = build.path if build is not None else initial_path
        self._initial_engine = (
            (getattr(build, "engine", "") or AUTO_ENGINE)
            if build is not None
            else (engine or AUTO_ENGINE)
        )
        self._initial_binary = build.binary if build is not None else ""
        self._initial_name = build.name if build is not None else ""
        self._result: Build | None = None
        self._done = False
        self._preview_timer = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Edit build" if self._build else "Add build", classes="dialog-title")
            yield Input(
                value=self._initial_path,
                placeholder=self._path_placeholder(AUTO_ENGINE),
                id="path",
            )
            yield Static("", id="path-preview", classes="dialog-hint")
            yield Label("engine", classes="dialog-label")
            yield Select(list(engine_choices()), prompt="engine", value=AUTO_ENGINE, id="engine")
            yield Label("server binary", classes="dialog-label")
            yield Select([], prompt="binary (auto)", id="binary")
            yield Input(value=self._initial_name, placeholder="Name (optional)", id="name")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save" if self._build else "Add", variant="primary", id="ok")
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
        self._refresh_binary_options()
        self._update_preview()
        self.query_one("#path", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "path":
            if self._preview_timer is not None:
                self._preview_timer.stop()
            self._preview_timer = self.set_timer(0.25, self._on_path_changed)

    def _on_path_changed(self) -> None:
        self._refresh_binary_options()
        self._update_preview()

    def _ordered_binaries(self, path: str, engine: str) -> list[str]:
        """Found executables, with the engine's likely servers first."""
        names = list_binaries(path)
        spec = engine_spec(engine) if engine != AUTO_ENGINE else None
        preferred = (
            [name.lower().removesuffix(".exe") for name in spec.binaries]
            if spec is not None
            else []
        )

        def key(name: str) -> tuple[int, int, str]:
            stem = name.lower().removesuffix(".exe")
            if stem in preferred:
                return (0, preferred.index(stem), stem)
            if "server" in stem:
                return (1, 0, stem)
            return (2, 0, stem)

        return sorted(names, key=key)

    def _refresh_binary_options(self) -> None:
        """Offer every executable under the path; keep the user's choice."""
        if not self.query("#binary"):
            return
        select = self.query_one("#binary", Select)
        raw = self.query_one("#path", Input).value.strip()
        engine = self._selected_engine()
        names = self._ordered_binaries(raw, engine) if raw else []
        current = select.value if isinstance(select.value, str) else ""
        select.set_options([(name, name) for name in names])
        if current in names:
            chosen = current
        elif self._initial_binary in names:
            chosen = self._initial_binary
        else:
            chosen = names[0] if names else ""
        if chosen:
            select.value = chosen
        else:
            select.clear()

    def _selected_binary(self) -> str:
        if not self.query("#binary"):
            return ""
        value = self.query_one("#binary", Select).value
        return value if isinstance(value, str) else ""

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
        self._run_preview(raw, engine, self._selected_binary())

    def _discover_for(
        self, raw_path: str, engine: str, binary: str = ""
    ) -> tuple[str, str] | None:
        if binary:
            found = resolve_binary(raw_path, binary)
            if found is None:
                return None
            return str(found.parent), found.name
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if spec is not None and spec.has_wrapper:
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
    async def _run_preview(self, raw: str, engine: str, binary: str) -> None:
        found = await asyncio.to_thread(self._discover_for, raw, engine, binary)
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
            self._refresh_binary_options()
            self._update_preview()
        elif event.select.id == "binary":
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

    @work(exclusive=True, group="build-submit")
    async def _submit(self) -> None:
        if self._done:
            return
        raw_path = self.query_one("#path", Input).value.strip()
        name = self.query_one("#name", Input).value.strip()
        engine = self._selected_engine()
        binary = self._selected_binary()
        if not raw_path:
            self.notify("Path is required", severity="error")
            return
        found = await asyncio.to_thread(self._discover_for, raw_path, engine, binary)
        if self._done or not self.is_attached:
            return
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if found is None:
            if binary:
                self.notify(f"{binary} not found under that path", severity="error")
            elif spec is not None and spec.has_wrapper:
                # A wrapper engine is identified by its script, not a binary.
                self.notify(
                    f"No {spec.launcher.replace('{root}/', '')} under that path",
                    severity="error",
                )
            else:
                hint = "llama-server" if engine == AUTO_ENGINE else f"{engine} binary"
                self.notify(f"No {hint} found at that path", severity="error")
            return
        directory, found_binary = found
        self._result = Build(
            name=name or Path(directory).name or directory,
            path=directory,
            binary=found_binary,
            engine=engine,
        )
        self._close(self._result)

    def action_cancel(self) -> None:
        self._close(None)


class ProfileForm(ModalScreen[Profile | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        engine: EngineSpec | str | None = None,
        build: Build | None = None,
        profile: Profile | None = None,
        clone: bool = False,
    ) -> None:
        super().__init__()
        self._done = False
        #: The profile being edited; None means "add a new one".
        self._editing = profile
        #: True when the form opens pre-filled from a clone: saving appends a
        #: new profile instead of replacing the one it was filled from.
        self._clone = clone
        self._build = build
        if isinstance(engine, EngineSpec):
            self._spec: EngineSpec | None = engine
        elif engine and engine != AUTO_ENGINE:
            self._spec = engine_spec(engine)
        else:
            self._spec = None
        self._runs: list = []
        self._run_path: str = ""
        # The name is auto-filled from the model/run config, but only once the
        # user has actually picked one (not for a preselected default).
        self._name_auto: str | None = None
        #: The (select id, value) set programmatically, whose Changed is not a choice.
        self._pending_preset: tuple[str, str] | None = None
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

    def _command_hint(self) -> str:
        if self._spec is not None and self._spec.command_hint:
            return self._spec.command_hint
        hints = [spec.command_hint for spec in all_engines() if spec.command_hint]
        return hints[0] if hints else "--model {model} ..."

    def _port_default(self) -> str:
        if self._spec is not None:
            return self._spec.port_hint
        for spec in all_engines():
            if spec.port_hint:
                return spec.port_hint
        return ""

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(
                "Clone profile" if self._clone
                else "Edit profile" if self._editing
                else "Add profile",
                classes="dialog-title",
            )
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
            if self._port_default():
                yield Input(
                    placeholder=f"Port ({self._engine_label})",
                    id="port",
                    value=self._port_default(),
                )
            yield Label("arguments", classes="dialog-label")
            yield Input(placeholder=self._command_hint(), id="command")
            yield Static(
                "placeholders: {model} {port} {host} {config}", classes="dialog-hint"
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button(
                    "Clone" if self._clone else "Save" if self._editing else "Add",
                    variant="primary",
                    id="ok",
                )
                yield Button("Cancel", id="cancel")

    def _prefill(self, profile: Profile) -> None:
        """Show an existing profile in the form, without pretending it was typed."""
        self.query_one("#name", Input).value = profile.name
        port_fields = self.query("#port")
        if port_fields and profile.port:
            port_fields.first(Input).value = str(profile.port)
        self.query_one("#command", Input).value = profile.command
        if self._uses_config:
            self._run_path = profile.config
            if profile.config and self.query("#runconfig"):
                select = self.query_one("#runconfig", Select)
                if any(profile.config == value for _, value in select._options):
                    # Setting `.value` posts Changed; mark it as a preset so it is
                    # not mistaken for the user picking a run config.
                    self._pending_preset = ("runconfig", profile.config)
                    select.value = profile.config

    def on_mount(self) -> None:
        self._init()

    def _init(self) -> None:
        self.query_one("#name", Input).focus()
        if self._editing is not None:
            self._prefill(self._editing)
            return
        if self._uses_config and self._runs:
            first = str(self._runs[0])
            self._pending_preset = ("runconfig", first)
            self.query_one("#runconfig", Select).value = first
            self._select_run(first)

    def _consume_preset(self, select_id: str, value: object) -> bool:
        """True for the one Changed event caused by setting the default value."""
        if self._pending_preset is None:
            return False
        pending_id, pending_value = self._pending_preset
        if pending_id == select_id and pending_value == value:
            self._pending_preset = None
            return True
        return False

    def _select_run(self, path: str, *, chosen: bool = False) -> None:
        self._run_path = path
        if not chosen:
            return
        name_input = self.query_one("#name", Input)
        current = name_input.value.strip()
        if not current or current == self._name_auto:
            self._name_auto = describe_config(Path(path)).split("  :")[0]
            name_input.value = self._name_auto

    def on_select_changed(self, event: Select.Changed) -> None:
        value = event.value
        if event.select.id != "runconfig":
            return
        if isinstance(value, str) and value:
            self._select_run(value, chosen=not self._consume_preset("runconfig", value))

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
        command = self.query_one("#command", Input).value.strip()

        if self._uses_config:
            if not self._run_path:
                self.notify("Select a run config", severity="error")
                return
            self._close(
                Profile(
                    name=name,
                    port=port,
                    env=dict(self._editing.env) if self._editing else {},
                    config=self._run_path,
                    command=command,
                )
            )
            return

        self._close(
            Profile(
                name=name,
                command=command,
                port=port,
                env=dict(self._editing.env) if self._editing else {},
            )
        )

    def action_cancel(self) -> None:
        self._close(None)


class PathPicker(ModalScreen[str | None]):
    """Pick one of the known models, or paste any path by hand."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    CSS = """
    #picker-dialog { width: 84; height: 70%; padding: 1 2; background: $surface; }
    #picker-options { height: 1fr; border: none; background: transparent; }
    #picker-options > .option-list--option-highlighted {
        background: $primary; color: $text;
    }
    """

    def __init__(self, current: str = "", models: list[ModelFile] | None = None) -> None:
        super().__init__()
        self._current = current
        self._models = models or []
        self._done = False

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-dialog"):
            yield Label("path", classes="dialog-label")
            yield Input(
                value=self._current,
                placeholder="paste any path or pick a model below",
                id="picker-input",
            )
            yield OptionList(id="picker-options")
            yield Static(
                "known models are listed above; the field accepts any path",
                classes="dialog-hint",
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Use", variant="primary", id="picker-use")
                yield Button("Cancel", id="picker-cancel")

    def on_mount(self) -> None:
        options = self.query_one("#picker-options", OptionList)
        options.add_options(
            [Option(model.label(), id=model.path) for model in self._models]
        )
        self.query_one("#picker-input", Input).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._close(event.option.id)

    def on_input_submitted(self) -> None:
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "picker-cancel":
            self._close(None)
            return
        self._submit()

    def _submit(self) -> None:
        path = unquote(self.query_one("#picker-input", Input).value.strip())
        if not path:
            self.notify("Path is required", severity="error")
            return
        self._close(path)

    def _close(self, result: str | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(result)

    def action_cancel(self) -> None:
        self._close(None)


class ParamRow(Horizontal):
    """One engine argument: a flag plus a type-aware editor."""

    def __init__(
        self,
        flag: str,
        spec: FlagSpec,
        value: str | None,
        present: bool = True,
        setting: bool = False,
        favorite: bool = False,
    ) -> None:
        super().__init__(classes="param-row")
        self.flag = flag
        self.spec = spec
        self._value = value
        self._present = present
        self._setting = setting
        self._favorite = favorite
        self.help_text = spec.help.strip()
        self._input: Input | None = None
        self._pick_button: Button | None = None
        self._fav_button: Button | None = None
        self._name_label: Label | None = None
        self._tools_visible = False

    def _title(self) -> str:
        """The label text: the flag, plus its short help when it fits."""
        title = self.flag if self._setting else f"--{self.flag}"
        short_help = self.help_text
        if not short_help or len(title) + 2 + len(short_help) > 21:
            return title
        return f"{title}  [#6e7681]{escape(short_help)}[/]"

    def compose(self) -> ComposeResult:
        self._name_label = Label(self._title(), classes="param-name")
        yield self._name_label
        if not self._setting:
            # The star lives in a fixed-width column of its own, so hovering a
            # row never shifts the input next to it.
            self._fav_button = Button("★" if self._favorite else "☆", classes="param-fav")
            # Button ignores a click while its press animation runs (0.2 s),
            # so a quick second click on the star silently did nothing.
            self._fav_button.active_effect_duration = 0
            yield self._fav_button
        else:
            yield Static(" ", classes="param-fav-slot")
        # Every argument is one plain string field. Bool flags use "on"/"off"
        # (empty is off) instead of a separate checkbox widget.
        self._input = Input(
            value=self._display_value(),
            placeholder="on / off" if self.spec.kind == "bool" else self.spec.value_type,
            classes="param-input",
            compact=True,
        )
        yield self._input
        self._pick_button = Button("…", classes="param-pick", tooltip="Pick a path")
        self._pick_button.active_effect_duration = 0
        yield self._pick_button
        self._refresh_tools()

    @staticmethod
    def _is_off(value: str | None) -> bool:
        return bool(value) and value.lower() in ("off", "false", "0", "no")

    def _display_value(self) -> str:
        if self.spec.kind == "bool":
            if not self._present or self._is_off(self._value):
                return ""
            return self._value or "on"
        return self._value or ""

    def _typed_value(self) -> str:
        return unquote(self._input.value.strip()) if self._input is not None else ""


    def render_help(self) -> Text:
        """The flag's help: the raw `--help` line dim, the description normal.

        A wrapped description (`raw_help` spanning several lines) cannot be
        located inside the joined text, so only the joined description is shown.
        """
        text = Text()
        raw = self.spec.raw_help.strip()
        if not raw or "\n" in raw:
            # Multi-line help: limit to 3-4 lines of description
            desc = self.help_text or raw
            # Limit to 3-4 lines
            lines = desc.split("\n")[:4]
            if len(lines) < 4:
                text.append(desc, style="dim")
            else:
                text.append("\n".join(lines[:3]), style="dim")
                text.append("\n  [bold]…[/]")
            return text
        # Single-line help: show raw help dimmed, description normal
        text.append(raw, style="dim")
        if self.help_text:
            text.append("\n")
            text.append(self.help_text)
        return text

    def _refresh_tools(self) -> None:
        # `opacity`, never `disabled` or `visibility`. A disabled button swallows
        # clicks, and a hidden one has a zero-size region, so aiming at the star
        # column right after the rows move would hit nothing. A transparent
        # button keeps its region and stays clickable; the row's hover turns it
        # visible, so the click always lands.
        if self._fav_button is not None:
            show = self._tools_visible or self._favorite
            self._fav_button.styles.opacity = 1 if show else 0

    def set_tools_visible(self, visible: bool) -> None:
        if visible == self._tools_visible:
            return
        self._tools_visible = visible
        self._refresh_tools()

    def set_favorite(self, favorite: bool) -> None:
        self._favorite = favorite
        if self._fav_button is not None:
            self._fav_button.label = "★" if favorite else "☆"
        self._refresh_tools()

    def set_value(self, value: str | None, present: bool = True) -> None:
        """Update an already-mounted row without rebuilding the widget."""
        self._value = value
        self._present = present
        if self._input is not None:
            self._input.value = self._display_value()

    def rebind(
        self,
        flag: str,
        spec: FlagSpec,
        value: str | None,
        present: bool,
        favorite: bool,
        setting: bool = False,
    ) -> None:
        """Point an already-mounted row at a different parameter.

        Used by the windowed pool: instead of mounting a widget per flag, the
        same rows are re-used while scrolling. `Input.value` is only written when
        it actually differs, so re-binding an unchanged row costs no events.
        """
        self.flag = flag
        self.spec = spec
        self._value = value
        self._present = present
        self._setting = setting
        self.help_text = spec.help.strip()
        if self._name_label is not None:
            self._name_label.update(self._title())
        if self._input is not None:
            self._input.placeholder = (
                "on / off" if spec.kind == "bool" else spec.value_type
            )
            display = self._display_value()
            if self._input.value != display:
                self._input.value = display
        if self._fav_button is not None:
            self._fav_button.display = not setting
        self.set_favorite(favorite)

    def is_changed(self) -> bool:
        """True when this row carries a value, for the collapsed view."""
        value = self._typed_value()
        if self.spec.kind == "bool":
            # An optional-value bool is "set" whenever it has any text, even
            # `off`/`auto`; only a plain switch treats `off` as unset.
            if self.spec.optional_value:
                return bool(value)
            return bool(value) and not self._is_off(value)
        return bool(value)

    def tokens(self) -> list[str]:
        """The argv tokens for this row; raises ValueError on a bad value."""
        if self._setting:
            return []
        value = self._typed_value()
        if self.spec.kind == "bool":
            if self.spec.optional_value:
                return ["--" + self.flag, value] if value else []
            return [] if not value or self._is_off(value) else ["--" + self.flag]
        if not value:
            return []
        # Raw, unquoted: `join_command` adds quotes only when the token is
        # turned back into display text. Quoting here too would re-quote an
        # already quoted value (and every save would add another layer).
        return ["--" + self.flag, value]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._pick_button is None or event.button is not self._pick_button:
            return
        event.stop()
        current = self._typed_value()
        models = getattr(self.app, "models", [])
        self.app.push_screen(PathPicker(current, models), self._use_path)

    def _use_path(self, path: str | None) -> None:
        if not path or self._input is None:
            return
        self._input.value = path
        self._input.focus()


class ParamPool(VerticalScroll):
    """A windowed list: fixed widgets, a taller virtual height.

    A big engine has ~270 flags. Mounting a widget per flag cost ~1.7 s because
    each `ParamRow` carries an `Input`. This container keeps only `window_size`
    rows mounted, pads the list with two spacers to keep the scrollbar honest,
    and asks its owner to re-bind the rows when the scroll position moves far
    enough to need a different slice.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.total = 0
        self.window_size = POOL_ROWS
        self.rows: list[ParamRow] = []
        self.top: Static | None = None
        self.bottom: Static | None = None
        self.window_offset = 0
        self._binding = False
        self._built = False
        self.on_bind = None  # callable(offset: int) -> None

    def compose(self) -> ComposeResult:
        # Rows are created lazily in `ensure_rows`: a small engine never pays
        # for the pool's widget window at startup.
        self.top = Static("", id="pool-top")
        yield self.top
        self.bottom = Static("", id="pool-bottom")
        yield self.bottom

    def ensure_rows(self) -> None:
        """Create the fixed row window once, mounted in a single batch."""
        if self._built or self.bottom is None:
            return
        self._built = True
        self.rows = [ParamRow("", FlagSpec(name=""), None) for _ in range(self.window_size)]
        for row in self.rows:
            row.display = False
        with self.app.batch_update():
            self.mount_all(self.rows, before=self.bottom)

    def set_total(self, total: int) -> None:
        self.total = total
        self._place_spacers(self.window_offset)

    def _place_spacers(self, offset: int) -> None:
        window = min(self.window_size, self.total)
        if self.top is not None:
            self.top.styles.height = offset
        if self.bottom is not None:
            self.bottom.styles.height = max(0, self.total - window - offset)

    def bind(self, offset: int, *, force: bool = False) -> None:
        window = min(self.window_size, self.total)
        offset = max(0, min(offset, max(0, self.total - window)))
        if offset == self.window_offset and not force:
            return
        self.window_offset = offset
        self._binding = True
        try:
            self._place_spacers(offset)
            if self.on_bind is not None:
                self.on_bind(offset)
        finally:
            self._binding = False

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        if self._binding or not self.rows or not self.total:
            return
        window = min(self.window_size, self.total)
        offset = max(0, min(int(new_value), max(0, self.total - window)))
        # Re-bind only when the window would actually show different rows; a
        # one-line scroll inside the window is free.
        if abs(offset - self.window_offset) >= max(1, window // 2):
            with self.app.batch_update():
                self.bind(offset)

    def scroll_to_index(self, index: int) -> None:
        """Bring a given row into the window (used when a row is revealed)."""
        window = min(self.window_size, self.total)
        if index < self.window_offset or index >= self.window_offset + window:
            self.scroll_to(y=max(0, index - window // 2), animate=False, immediate=True)


class ProfileDetail(Vertical):
    """Right pane: actions, live state, and typed profile arguments."""

    def __init__(self, **kwargs) -> None:
        super().__init__(id="detail", **kwargs)
        self._build: Build | None = None
        self._profile: Profile | None = None
        self._engine = None
        self._engine_key: str | None = None
        self._rows: list[ParamRow] = []
        #: Hidden, mounted rows kept for re-use so a switch never re-mounts.
        self._spares: list[ParamRow] = []
        #: Every argument the profile can show, including rows not mounted yet.
        self._desired: list[tuple[str, FlagSpec, str | None, bool, bool]] = []
        #: The subset of `_desired` that has widgets right now (see `_materialize`).
        self._row_map: dict[str, ParamRow] = {}
        #: Rows revealed by "add parameter" while the pane is collapsed.
        self._revealed: set[str] = set()
        #: Per-build engine/spec/config lookups; these touch disk, not per click.
        self._engine_cache: dict[str, object] = {}
        self._spec_cache: dict[str, object] = {}
        self._config_options: dict[str, list[tuple[str, str]]] = {}
        self._uses_wrapper: dict[str, bool] = {}
        self._all_params: list[tuple[str, FlagSpec]] = []
        self._collapsed = True
        #: Live value of every desired flag, keyed by name. Rows are editors; this
        #: is the model, so flags outside the visible window (the pool) still
        #: serialize into the command.
        self._current: dict[str, str] = {}
        #: True when the expanded pane is big enough to use the windowed pool.
        self._pool_active = False
        #: First flag index shown by the pool (its scroll offset).
        self._pool_offset = 0
        self._gap: Static | None = None
        self._help_shown: str | None = None
        #: Identity of the previous row set, to skip rebuilding unchanged rows.
        self._rows_signature: tuple[str, tuple[str, ...]] | None = None
        #: The last option list in `#detail-add`, so an unchanged set is not rebuilt.
        self._add_options_sig: tuple[tuple[str, str], ...] | None = None
        #: "parsed" (engine `--help` order) or "alpha"; see `_sort_flags`.
        self._sort_alpha = False
        #: Extra flags typed by hand into the command field. Kept per profile, so
        #: switching the sort or the pane does not throw them away.
        self._extra: list[str] = []
        self._extra_owner: str | None = None
        #: The command text and its generated prefix as last written into the
        #: command field. Typing is diffed against this snapshot, not against a
        #: freshly rebuilt prefix: a queued Input.Changed from an earlier repaint
        #: would otherwise look like a hand-written tail (`--port`, `--log-file`
        #: ended up saved into profiles that way).
        self._field_prefix: list[str] = []
        self._field_text: str = ""
        #: The row under the mouse, so its tools can be hidden again.
        self._hovered: ParamRow | None = None
        #: Last status text/disabled state, so the 1 s tick stays quiet.
        self._state_text: str | None = None
        #: Timer that mounts the remaining rows while expanding a large engine.
        self._fill_timer = None
        #: Coalesces row edits into one command-preview repaint.
        self._preview_timer = None

    def _sort_flags(self, names: list[str]) -> list[str]:
        """Order flags for display.

        Favorites always come first and keep their stored order; in "alpha"
        mode each group (favorites, then the rest) is additionally sorted by
        name, while "parsed" keeps the order the engine's `--help` reported.
        """
        stored = list(
            self.app.config.favorites.get(self._engine.family, []) if self._engine else []
        )
        rank = {flag: index for index, flag in enumerate(stored)}
        tail = len(stored)
        ordered = sorted(names, key=lambda name: rank.get(name, tail))
        if not self._sort_alpha:
            return ordered
        return sorted(ordered, key=lambda name: (name not in rank, name))

    def compose(self) -> ComposeResult:
        yield Label("profile", id="detail-title", classes="pane-title")
        yield Static("select a profile", id="detail-status")
        with Horizontal(id="detail-actions"):
            yield Button("▶ start", id="detail-start", variant="success")
            yield Button("■ stop", id="detail-stop", variant="error")
        yield Label("name", classes="detail-label")
        yield Input(id="detail-name", compact=True)
        with Vertical(id="detail-config-box"):
            yield Label("run config", classes="detail-label")
            yield Select([], prompt="select run config", id="detail-config", allow_blank=True)
        with Horizontal(id="detail-param-header"):
            yield Label("parameters", classes="detail-label")
            yield Button("sort: parsed", id="detail-sort")
            yield Button("collapse", id="detail-toggle")
        # Two ways to show the same flags: a plain scroll mounts every row (small
        # engines, exact scrolling), the pool mounts a fixed window and re-binds
        # it (big engines, no mount storm). Exactly one is shown at a time.
        yield VerticalScroll(id="detail-params")
        yield ParamPool(id="detail-pool")
        yield Static("", id="detail-help")
        with Horizontal(id="detail-add-row"):
            yield Select(
                [], prompt="add parameter", id="detail-add", allow_blank=True, compact=True
            )
            yield Button("add", id="detail-add-btn")
        # The final command: a wrapped, multiline preview that also accepts
        # extra flags typed by hand, with copy right above it.
        with Horizontal(id="detail-command-header"):
            yield Label("command", classes="detail-label")
            yield Button("copy", id="detail-copy")
        yield TextArea(
            id="detail-command",
            placeholder="extra flags",
            soft_wrap=True,
            show_line_numbers=False,
        )
        with Horizontal(id="detail-buttons"):
            yield Button("Apply", id="detail-apply", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#detail-config-box").display = False
        self.query_one(ParamPool).display = False

    def clear_caches(self) -> None:
        """Drop per-build lookups after the config/build list changes."""
        self._engine_cache.clear()
        self._spec_cache.clear()
        self._config_options.clear()
        self._uses_wrapper.clear()
        self._all_params = []

    def load(self, build: Build | None, profile: Profile | None) -> None:
        self._cancel_fill()
        # A rebuild starts from the plain path; `_apply_collapse` re-activates the
        # pool afterwards if the expanded set is still large.
        self._deactivate_pool()
        if self._preview_timer is not None:
            self._preview_timer.stop()
            self._preview_timer = None
        previous_engine = self._engine_key
        box = self.query_one("#detail-config-box")
        box.display = False
        params = self.query_one("#detail-params", VerticalScroll)
        self.query_one("#detail-name", Input).value = profile.name if profile else ""
        add_select = self.query_one("#detail-add", Select)
        add_select.set_options([])
        add_select.clear()
        # Hand-written flags belong to one profile; another profile starts clean.
        owner = _profile_key(profile) if profile is not None else None
        if owner != self._extra_owner:
            self._extra = []
            self._extra_owner = owner
        self.query_one("#detail-command", TextArea).text = ""
        self._show_help(None)
        self._hovered = None
        for old_row in self._rows:
            old_row.set_tools_visible(False)
        self._build = build
        self._profile = profile
        if build is None or profile is None:
            params.remove_children()
            self._rows = []
            self._row_map = {}
            self._desired = []
            self._revealed.clear()
            self._rows_signature = None
            self._engine = None
            self._engine_key = None
            self.query_one("#detail-title", Label).update("profile")
            self.query_one("#detail-status", Static).update("select a profile")
            self._refresh_command_field()
            return

        if build.name in self._engine_cache:
            engine = self._engine_cache[build.name]
            args = resolve(split_command(profile.command), engine=engine).args
        else:
            engine, launch = plan(build, profile)
            self._engine_cache[build.name] = engine
            args = launch.args if launch is not None else split_command(profile.command)
        engine_key = engine.family if engine is not None else None
        self._engine = engine
        if build.name in self._spec_cache:
            spec = self._spec_cache[build.name]
        else:
            spec = resolve_engine_spec(build)
            self._spec_cache[build.name] = spec
        if build.name not in self._uses_wrapper:
            self._uses_wrapper[build.name] = bool(
                spec is not None and find_launcher_for(build.path, spec) is not None
            )
        use_wrapper = self._uses_wrapper[build.name]
        flags = list(iter_flags(args))
        values = dict(flags)
        order = [name for name, _ in flags]
        if engine_key != previous_engine:
            self._collapsed = True
        # Model is a normal row now: no separate picker, no hardcoded flag.
        # A wrapper engine keeps the model in its run config, so it has no row.
        hidden = {"port"} | ({"model", "m"} if use_wrapper else set())
        self._all_params = (
            [
                (name, fspec)
                for name, fspec in engine.specs.items()
                if name not in hidden
            ]
            if engine is not None
            else []
        )
        by_name = dict(self._all_params)
        self._all_params = [(name, by_name[name]) for name in self._sort_flags(list(by_name))]
        desired: list[tuple[str, FlagSpec, str | None, bool, bool]] = []
        port_spec = engine.spec("port") if engine is not None else None
        if port_spec is None:
            port_spec = FlagSpec(name="port", value_type="int")
        port_value = values.get("port") or str(profile.port or _profile_port(profile) or "")
        desired.append(("port", port_spec, port_value, bool(port_value), True))
        present = [name for name in order if name not in hidden]
        present = self._sort_flags(present)
        # One row set for both modes; collapsing only hides rows (see
        # `_apply_collapse`). Collapsed shows the flags already in the command
        # plus every favorite, so pinning a flag keeps it reachable.
        seen = {"port", *(name for name, _ in self._all_params)}
        for name, fspec in self._all_params:
            desired.append((name, fspec, values.get(name), name in values, False))
        for name in present:
            if name in seen:
                continue
            value = values.get(name)
            fspec = engine.spec(name) if engine is not None else None
            if fspec is None:
                kind = "bool" if value is None else "value"
                fspec = FlagSpec(name=name, kind=kind, value_type="str")
            desired.append((name, fspec, value, True, False))
            seen.add(name)

        # Reuse the mounted rows when the *set* of flags is unchanged and only
        # the order differs. Rows are mounted lazily: with the pane collapsed a
        # build switch only builds the handful of rows you can see, instead of
        # hundreds of hidden widgets (which made switching take seconds).
        signature = (engine_key or "", tuple(sorted(item[0] for item in desired)))
        if signature != self._rows_signature:
            # Re-bind the mounted rows to the new flag set instead of destroying
            # and re-creating them. Every fresh ParamRow runs the whole Textual
            # CSS matcher (Label + Button + Input + Button), and a build switch
            # used to do that ~140 times (~80 ms of frozen UI). Re-binding keeps
            # the same widgets and only rewrites their text/value.
            self._row_map = {}
            self._revealed.clear()
            self._add_options_sig = None
            self._rebind_all(desired)
        else:
            wanted = {item[0]: item for item in desired}
            for row in self._rows:
                _name, _fspec, value, present, _setting = wanted[row.flag]
                row.set_value(value, present)
        self._desired = desired
        self._rows_signature = signature
        self._pool_active = False
        self._pool_offset = 0
        self._current = self._values_from(desired)
        # Only the collapsed-visible rows are mounted here. If the pane is
        # expanded, `_apply_collapse` fills the rest in batches after the first
        # paint, so a build switch never blocks for seconds.
        self._materialize(expanded=False)
        self._reorder_rows()
        self._engine_key = engine_key

        label = engine.family if engine is not None else "engine"
        self.query_one("#detail-title", Label).update(
            f"[bold]{escape(profile.name)}[/]  [#8b949e]{escape(label)}[/]"
        )

        if build.name not in self._config_options:
            if use_wrapper and spec is not None:
                configs = find_configs(build.path, spec)
                self._config_options[build.name] = [
                    (describe_config(path), str(path)) for path in configs
                ]
            else:
                self._config_options[build.name] = []
        options = self._config_options[build.name]
        if use_wrapper and spec is not None:
            select = self.query_one("#detail-config", Select)
            select.set_options(options)
            known = [value for _, value in options]
            if profile.config in known:
                select.value = profile.config
            else:
                select.clear()
            box.display = bool(options)
        # Collapse first: the add-select offers whatever the collapse left
        # hidden, so it must run after visibility is settled.
        self.call_after_refresh(self._apply_collapse)
        self.call_after_refresh(self._refresh_add_options)
        self.call_after_refresh(self._refresh_command_field)

    @property
    def visible_flags(self) -> list[str]:
        """Flags the pane is showing right now (collapsed hides empty rows)."""
        if self._pool_active:
            pool = self._pool()
            return [row.flag for row in pool.rows if row.display]
        return [row.flag for row in self._rows if row.display]

    @staticmethod
    def _values_from(desired: list[tuple[str, FlagSpec, str | None, bool, bool]]) -> dict[str, str]:
        """The value every desired flag starts with, in editor-display form.

        A bare bool flag arrives as `None`; the model stores "on" for it so the
        very same value serializes back to `--flag` (empty means off).
        """
        values: dict[str, str] = {}
        for name, spec, value, present, _setting in desired:
            if spec.kind == "bool":
                if spec.optional_value:
                    # `--flash-attn [on|off|auto]`: the value is meaningful text
                    # (`off` is not "absent"). A bare `--flag` (present, no value)
                    # means the switch is on, so seed it as `on`.
                    if value:
                        values[name] = value
                    else:
                        values[name] = "on" if present else ""
                elif not present or (value and value.lower() in _OFF_VALUES):
                    values[name] = ""
                else:
                    values[name] = value or "on"
            else:
                values[name] = value or ""
        return values

    def _rebind_all(self, desired: list[tuple[str, FlagSpec, str | None, bool, bool]]) -> None:
        """Point the existing collapsed rows at a new flag set, in place.

        The collapsed pane shows a handful of rows (port + the flags in the
        command + favorites). A build switch used to throw them all away and
        mount fresh ones, paying Textual's CSS matcher for every new widget.
        Here the widgets are kept and only their data changes; rows are added or
        removed only for the difference in count.
        """
        wanted = [item for item in desired if self._is_visible_collapsed(item)]
        favorites = self._favorite_names()
        params = self.query_one("#detail-params", VerticalScroll)
        for index, item in enumerate(wanted):
            name, fspec, value, present, setting = item
            if index < len(self._rows):
                row = self._rows[index]
                row.rebind(
                    name,
                    fspec,
                    value,
                    present=present,
                    favorite=name in favorites,
                    setting=setting,
                )
                row.display = True
            else:
                row = self._spares.pop() if self._spares else None
                if row is None:
                    row = ParamRow(
                        name,
                        fspec,
                        value,
                        present=present,
                        setting=setting,
                        favorite=name in favorites,
                    )
                    params.mount(row)
                else:
                    row.rebind(
                        name,
                        fspec,
                        value,
                        present=present,
                        favorite=name in favorites,
                        setting=setting,
                    )
                row.display = True
                self._rows.append(row)
            self._row_map[name] = row
        # Move surplus rows into the spare pool (kept mounted, hidden) instead of
        # destroying them, so a later build with more visible flags re-uses them
        # and never pays the CSS matcher again.
        extra = self._rows[len(wanted):]
        for row in extra:
            self._row_map.pop(row.flag, None)
            row.display = False
            self._spares.append(row)
        if extra:
            self._rows = self._rows[: len(wanted)]

    def _is_visible_collapsed(
        self, item: tuple[str, FlagSpec, str | None, bool, bool]
    ) -> bool:
        name, spec, value, present, setting = item
        if setting or name == "port":
            return True
        if name in self._revealed or name in self._favorite_names():
            return True
        return self._row_would_show(spec, value, present)

    def _sync_current(self) -> None:
        """Copy the visible editors' text into the value model.

        Values live in the model, not only in widgets: with the pool, most flags
        have no widget at all, and the profile is serialized from `_current`.
        Only the active editor set is read, otherwise the hidden plain rows would
        overwrite the edits the pool's rows just made.
        """
        editors = self._pool().rows if self._pool_active else self._rows
        for row in editors:
            if row.display:
                self._current[row.flag] = row._typed_value()

    def _current_value(self, name: str) -> str:
        return self._current.get(name, "")

    def _param_tokens(self) -> list[str]:
        """Every flag's argv, read from the value model (visible rows or not)."""
        tokens: list[str] = []
        for name, fspec, _value, _present, setting in self._desired:
            tokens.extend(_row_tokens(name, fspec, self._current.get(name), setting))
        return tokens

    def _favorite_names(self) -> set[str]:
        if self._engine is None:
            return set()
        return set(self.app.config.favorites.get(self._engine.family, []))

    @staticmethod
    def _row_would_show(spec: FlagSpec, value: str | None, present: bool) -> bool:
        """Would a row have something in it while the pane is collapsed?"""
        if not present:
            return False
        if spec.kind == "bool":
            if spec.optional_value:
                # Present with no explicit value means "on" (see `_values_from`),
                # so a bare `--flash-attn` in the command is still shown.
                return present
            return not (value and value.lower() in ("off", "false", "0", "no"))
        return bool(value)

    def _needed_items(
        self, expanded: bool
    ) -> list[tuple[str, FlagSpec, str | None, bool, bool]]:
        if expanded:
            return [item for item in self._desired if item[0] not in self._row_map]
        favorites = self._favorite_names()
        return [
            item
            for item in self._desired
            if item[0] not in self._row_map
            and (
                item[4]
                or item[0] == "port"
                or item[0] in favorites
                or item[0] in self._revealed
                or self._row_would_show(item[1], item[2], item[3])
            )
        ]

    def _materialize(
        self, *, expanded: bool | None = None, limit: int | None = None
    ) -> bool:
        """Mount only the rows that are actually needed right now.

        Textual builds every widget eagerly, and an engine like llama.cpp has
        ~270 flags. Mounting a row for each one took seconds on every build
        switch even though the collapsed pane shows a dozen. Expanded mode fills
        big engines in small batches so the UI keeps responding.

        Returns True when more rows are still waiting to be mounted.
        """
        if expanded is None:
            expanded = not self._collapsed
        needed = self._needed_items(expanded)
        more = limit is not None and len(needed) > limit
        chosen = needed[:limit] if more else needed
        favorites = self._favorite_names()
        rows: list[ParamRow] = []
        for name, fspec, value, present, setting in chosen:
            row = ParamRow(
                name,
                fspec,
                value,
                present=present,
                setting=setting,
                favorite=name in favorites,
            )
            self._row_map[name] = row
            rows.append(row)
        if rows:
            self._rows.extend(rows)
            self.query_one("#detail-params", VerticalScroll).mount_all(rows)
        return more

    def _cancel_fill(self) -> None:
        if self._fill_timer is not None:
            self._fill_timer.stop()
            self._fill_timer = None

    def _fill_more(self) -> None:
        """Mount the next batch of flags after the expanded pane paints."""
        self._fill_timer = None
        if self._pool_active or self._collapsed or not self.is_attached:
            return
        with self.app.batch_update():
            more = self._materialize(expanded=True, limit=FILL_BATCH)
            self._reorder_rows()
            for row in self._rows:
                row.display = True
            self._update_gap()
        if more:
            self._fill_timer = self.set_timer(0.01, self._fill_more)
        else:
            self.call_after_refresh(self._refresh_add_options)

    def _apply_collapse(self) -> None:
        self._cancel_fill()
        favorites = self._favorite_names()
        expanded = not self._collapsed
        button = self.query_one("#detail-toggle", Button)
        button.label = "expand" if self._collapsed else "collapse"
        # Expanding a real engine (llama.cpp ~270 flags) is where mounting a row
        # per flag cost ~1.7 s. Above the threshold, show a fixed window of rows
        # and re-bind it on scroll instead of mounting hundreds of widgets.
        if expanded and len(self._desired) >= POOL_MIN_ROWS and self._engine is not None:
            self._activate_pool()
            return
        self._deactivate_pool()
        needed = self._needed_items(expanded)
        limit = FILL_BATCH if expanded and len(needed) > FILL_SYNC_LIMIT else None
        # One refresh for the whole batch: mounting a row per flag re-layouts
        # the scroll container each time otherwise.
        with self.app.batch_update():
            more = self._materialize(expanded=expanded, limit=limit)
            # Rows mounted on demand are appended at the end; put them in their
            # sorted/favorite position before they become visible.
            self._reorder_rows()
            for row in self._rows:
                row.display = (
                    expanded
                    or row.flag == "port"
                    or row.is_changed()
                    or row.flag in favorites
                    or row.flag in self._revealed
                )
            self._update_gap()
        if more:
            self._fill_timer = self.set_timer(0.01, self._fill_more)
        else:
            self.call_after_refresh(self._refresh_add_options)

    # ------------------------------------------------------------- pool path

    def _pool(self) -> ParamPool:
        return self.query_one(ParamPool)

    def _mount_target(self) -> ParamPool | VerticalScroll:
        """Where new rows go: the pool when active, else the plain scroll."""
        return self._pool() if self._pool_active else self.query_one(
            "#detail-params", VerticalScroll
        )

    def _activate_pool(self) -> None:
        """Show the expanded flags through a re-used window of rows.

        `_rows`/`_row_map` keep tracking the *plain* container, which stays
        mounted (just hidden). Clearing them here made the next collapsed
        `_materialize` believe nothing was built and mount a second copy on top
        of the first, so every expand/collapse round left duplicate rows.
        """
        plain = self.query_one("#detail-params", VerticalScroll)
        pool = self._pool()
        plain.display = False
        pool.display = True
        self._pool_active = True
        pool.ensure_rows()
        pool.on_bind = self._bind_pool
        pool.set_total(len(self._desired))
        pool.bind(self._pool_offset, force=True)
        self.call_after_refresh(self._refresh_add_options)

    def _deactivate_pool(self) -> None:
        if not self._pool_active:
            return
        self._pool_active = False
        plain = self.query_one("#detail-params", VerticalScroll)
        pool = self._pool()
        pool.display = False
        plain.display = True

    def _bind_pool(self, offset: int) -> None:
        """Point the window's rows at the flags starting at `offset`."""
        pool = self._pool()
        favorites = self._favorite_names()
        items = self._desired
        for index, row in enumerate(pool.rows):
            position = offset + index
            if position >= len(items):
                row.display = False
                continue
            name, fspec, _value, _present, setting = items[position]
            row.display = True
            row.rebind(
                name,
                fspec,
                self._current.get(name, ""),
                present=_present,
                favorite=name in favorites,
                setting=setting,
            )
        self._pool_offset = offset

    def _update_gap(self) -> None:
        """One blank line between the favorite group and the rest.

        The margin is set on the whole `margin` tuple: assigning `margin_top`
        alone does not trigger the relayout the scroll container needs, so the
        blank line would only appear on some updates. Only the rows whose margin
        actually changes are touched, so a hover or a value edit does not
        re-style every row in the pane.
        """
        if self._pool_active:
            return
        if self._engine is None:
            return
        favorites = set(self.app.config.favorites.get(self._engine.family, []))
        boundary = next(
            (
                row
                for row in self._rows
                if row.display and row.flag != "port" and row.flag not in favorites
            ),
            None,
        )
        for row in self._rows:
            wanted = (1, 0, 0, 0) if row is boundary else (0, 0, 0, 0)
            if row.styles.margin != wanted:
                row.styles.margin = wanted

    def _toggle_sort(self) -> None:
        """Switch between the engine's `--help` order and alphabetical."""
        self._sort_alpha = not self._sort_alpha
        self.query_one("#detail-sort", Button).label = (
            "sort: a-z" if self._sort_alpha else "sort: parsed"
        )
        # The same key drives the rows, the add-select and the expanded set, so
        # one rebuild after this reorders everything at once.
        self.load(self._build, self._profile)

    def _toggle_favorite(self, row: ParamRow) -> None:
        engine = self._engine
        if engine is None or row.flag == "port":
            return
        family = engine.family
        favorites = self.app.config.favorites.setdefault(family, [])
        if row.flag in favorites:
            favorites.remove(row.flag)
            row.set_favorite(False)
        else:
            favorites.append(row.flag)
            row.set_favorite(True)
        save_config(self.app.config)
        self._reorder_rows()
        self._apply_collapse()
        self._refresh_add_options()

    def _reorder_rows(self) -> None:
        if self._pool_active:
            # The pool's order is `_desired`; `_bind_pool` already reflects it.
            return
        if self._engine is None:
            return
        order = self._sort_flags([row.flag for row in self._rows if row.flag != "port"])
        position = {flag: index for index, flag in enumerate(order)}
        ordered = sorted(
            self._rows,
            key=lambda row: 0 if row.flag == "port" else 1 + position[row.flag],
        )
        # Every `move_child` triggers a relayout (~55 ms for a full flag set), and
        # the common case (a value edit, a hover, the same build re-selected)
        # leaves the order untouched. Skip the work when it would change nothing.
        if ordered == self._rows:
            self._update_gap()
            return
        container = self.query_one("#detail-params", VerticalScroll)
        for index, row in enumerate(ordered):
            container.move_child(row, before=index)
        self._rows = ordered
        self._update_gap()
        # Reordering moves a different row under the pointer. Rows only get their
        # new regions on the next layout pass, so refresh the hover after it,
        # otherwise the tools stay on the old row until the mouse moves again.
        self.call_after_refresh(self._sync_hover)

    def _toggle_collapse(self) -> None:
        """Show/hide empty flags.

        Both modes share one row set, so this only flips visibility: no rows are
        built or destroyed, which is what made "expand" freeze for ~200 ms.
        """
        self._collapsed = not self._collapsed
        self._apply_collapse()

    def _current_tokens(self) -> list[str]:
        """Flags from the value model, plus whatever was added in the command field."""
        self._sync_current()
        tokens = self._param_tokens()
        tokens.extend(self._extra_tokens())
        return tokens

    def _extra_tokens(self) -> list[str]:
        """The hand-written tail of the command field (never the preview part)."""
        return list(self._extra)

    def _port_value(self) -> int:
        row = next((row for row in self._rows if row.flag == "port"), None)
        if row is not None and row._input is not None:
            value = row._input.value.strip()
        else:
            value = self._current.get("port", "").strip()
        if not value:
            return 0
        return int(value)

    def _profile_tokens(self) -> list[str]:
        """The flags that belong *in* the profile, as opposed to the run argv.

        `_current_tokens()` is the rendered command: it carries what the starter
        adds itself (`--port`, `--log-file`) and the hand-written tail. Saving
        that back would store runtime details in the profile, so the flags are
        read from the value model here -- the same way the command was written.
        """
        self._sync_current()
        return self._param_tokens()

    def _command_prefix(self) -> str:
        """The command generated from the rows, before any hand-written flags."""
        try:
            tokens = self._profile_tokens()
        except ValueError:
            tokens = []
        if self._build is None or self._profile is None or self._engine is None:
            return join_command(tokens)
        try:
            port = self._port_value()
        except ValueError:
            port = self._profile.port
        profile = replace(self._profile, port=port, command=join_command(tokens))
        return join_command(build_argv(self._engine, LaunchSpec(args=tokens), profile))

    def _command_text(self) -> str:
        """What will actually run: the generated command plus the typed tail."""
        try:
            tokens = self._current_tokens()
        except ValueError as exc:
            return f"invalid: {exc}"
        if self._build is None or self._profile is None or self._engine is None:
            return join_command(tokens)
        try:
            port = self._port_value()
        except ValueError:
            port = self._profile.port
        profile = replace(
            self._profile,
            port=port,
            command=join_command(tokens),
        )
        return join_command(build_argv(self._engine, LaunchSpec(args=tokens), profile))

    def _refresh_command_field(self) -> None:
        """Repaint the command preview: generated part + the hand-written tail."""
        field = self.query_one("#detail-command", TextArea)
        if not field.is_mounted:
            return
        # A debounced repaint can land before the field's own TextArea.Changed is
        # delivered. If the field holds text we did not write (the user typed
        # into it since the last repaint), adopt that tail first, or the repaint
        # would silently discard it.
        if field.text != self._field_text:
            self._adopt_tail(field.text)
        prefix = split_command(self._command_prefix())
        self._field_prefix = prefix
        self._field_text = join_command([*prefix, *self._extra])
        field.text = self._field_text

    def _adopt_tail(self, text: str) -> None:
        """Keep whatever follows the generated prefix as the hand-written tail."""
        prefix = list(self._field_prefix)
        tokens = split_command(text)
        while prefix and tokens and tokens[0] == prefix[0]:
            tokens.pop(0)
            prefix.pop(0)
        self._extra = tokens

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "detail-command":
            return
        # Our own repaint, not typing: the tail is already correct.
        if event.text_area.text == self._field_text:
            return
        # The field holds preview + tail; keep the tail, drop the stale preview.
        self._adopt_tail(event.text_area.text)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Keep the command preview in step with a typed parameter value.

        Without this, editing `--ctx-size` left the preview showing the old
        value; the next keystroke in the field diffed against that stale prefix
        and adopted the whole generated command as a hand-written tail, so the
        profile was saved with duplicated flags. The repaint is debounced: it
        rebuilds the whole command string, which is not worth doing per key.
        """
        if event.input.id == "detail-name" or event.input.id == "detail-command":
            return
        editors = self._pool().rows if self._pool_active else self._rows
        edited = None
        for row in editors:
            if row._input is event.input:
                edited = row
                break
        if edited is None:
            return
        # Mirror the edit into the value model, so it survives scrolling the row
        # out of the pool window before Apply is pressed.
        self._current[edited.flag] = edited._typed_value()
        if self._preview_timer is not None:
            self._preview_timer.stop()
        self._preview_timer = self.set_timer(0.15, self._refresh_command_field)

    def _copy_command(self) -> None:
        self.app.copy_to_clipboard(self._command_text())
        self.notify("Command copied")

    def _refresh_add_options(self) -> None:
        """Offer the flags that are currently *hidden*.

        Every flag of the engine already has a row; collapsing only hides the
        empty ones. So "add parameter" reveals an existing row instead of
        creating a second one, which is why the options are the hidden flags.
        """
        select = self.query_one("#detail-add", Select)
        engine = self._engine
        if engine is None:
            select.set_options([])
            select.clear()
            return
        # In the expanded pool every flag is on screen (only the widget window
        # moves), so nothing is "hidden" and the add list is empty.
        if self._pool_active:
            visible = {name for name, *_ in self._desired}
        else:
            visible = set(self.visible_flags)
        names = self._sort_flags(
            [
                name
                for name, _fspec, _value, _present, _setting in self._desired
                if name not in visible and name in engine.specs
            ]
        )
        options = [(f"--{name}", name) for name in names]
        # `set_options` rebuilds the whole OptionList widget; with ~260 engine
        # flags that is ~140 ms, paid on every build switch even when the hidden
        # set did not change. Only touch it when the options actually differ.
        if tuple(options) == self._add_options_sig:
            return
        self._add_options_sig = tuple(options)
        select.set_options(options)
        select.clear()

    def set_state(self, running: bool, text: str, can_start: bool = True) -> None:
        if text != self._state_text:
            self._state_text = text
            self.query_one("#detail-status", Static).update(text)
        start = self.query_one("#detail-start", Button)
        stop = self.query_one("#detail-stop", Button)
        has_profile = self._profile is not None
        start_disabled = not has_profile or running or not can_start
        stop_disabled = not has_profile or not running
        if start.disabled != start_disabled:
            start.disabled = start_disabled
        if stop.disabled != stop_disabled:
            stop.disabled = stop_disabled

    def _add_param(self) -> None:
        """Reveal the row for the chosen flag.

        Every engine flag already has data; only the widget may be missing. This
        materializes just that one row instead of expanding the whole pane.
        """
        select = self.query_one("#detail-add", Select)
        name = select.value
        if not isinstance(name, str) or not name:
            return
        if self._pool_active:
            # Everything is already shown; scroll the window to the chosen flag.
            for index, item in enumerate(self._desired):
                if item[0] == name:
                    self._pool().scroll_to_index(index)
                    break
            return
        self._revealed.add(name)
        self._materialize(expanded=False)
        row = self._row_map.get(name)
        if row is None:
            return
        row.display = True
        self.call_after_refresh(self._apply_collapse)
        self.call_after_refresh(self._refresh_add_options)

    def _apply(self) -> None:
        profile = self._profile
        if profile is None:
            return
        name = self.query_one("#detail-name", Input).value.strip()
        if not name:
            self.notify("Name is required", severity="error")
            return
        try:
            port = self._port_value()
        except ValueError:
            self.notify("Port must be a number", severity="error")
            return
        tokens: list[str] = []
        try:
            tokens = [*self._profile_tokens(), *self._extra_tokens()]
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        config_box = self.query_one("#detail-config-box")
        config = profile.config
        if config_box.display:
            value = self.query_one("#detail-config", Select).value
            if not isinstance(value, str) or not value:
                self.notify("Select a run config", severity="error")
                return
            config = value
        app = self.app
        running = app._profile_running(self._build, profile) if self._build else False
        command = join_command(tokens)
        # The stored string is what the next load parses back into rows. If it
        # does not split into the same tokens (a value held a stray quote, a path
        # with spaces slipped through), the profile would quietly lose or merge
        # an argument. Refuse to save that and say which token is at fault.
        if split_command(command) != tokens:
            self.notify("A value cannot be stored unambiguously (check quotes)", severity="error")
            return
        profile.name = name
        profile.port = port
        profile.command = command
        profile.config = config
        save_config(app.config)
        family = self._engine.family if self._engine else "engine"
        self.query_one("#detail-title", Label).update(
            f"[bold]{escape(profile.name)}[/]  [#8b949e]{escape(family)}[/]"
        )
        self._refresh_command_field()
        self._apply_collapse()
        app._reload_profiles()
        app.notify("Saved; restart to apply" if running else "Saved", timeout=3)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        widget = event.widget
        row: ParamRow | None = None
        while widget is not None:
            if isinstance(widget, ParamRow):
                row = widget
                break
            widget = widget.parent
        self._apply_hover(row)

    def _sync_hover(self) -> None:
        """Recompute the hovered row from the pointer's current position."""
        try:
            widget, _ = self.app.screen.get_widget_at(*self.app.mouse_position)
        except Exception:
            return
        row: ParamRow | None = None
        while widget is not None:
            if isinstance(widget, ParamRow):
                row = widget
                break
            widget = widget.parent
        self._apply_hover(row)

    def _apply_hover(self, row: ParamRow | None) -> None:
        if row is self._hovered:
            return
        previous = self._hovered
        self._hovered = row
        if previous is not None:
            previous.set_tools_visible(False)
        if row is not None:
            row.set_tools_visible(True)
        self._show_help(row)

    def _show_help(self, row: ParamRow | None) -> None:
        flag = row.flag if row is not None and (row.help_text or row.spec.raw_help) else None
        if flag == self._help_shown:
            return
        self._help_shown = flag
        static = self.query_one("#detail-help", Static)
        static.update(row.render_help() if row is not None and flag else "")

    def on_mouse_leave(self) -> None:
        if self._hovered is not None:
            self._hovered.set_tools_visible(False)
            self._hovered = None
        self._show_help(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "detail-start" and self._build is not None and self._profile is not None:
            self.app.action_start(self._build, self._profile)
        elif button_id == "detail-stop":
            self.app.action_stop(self._build, self._profile)
        elif button_id == "detail-apply":
            self._apply()
        elif button_id == "detail-add-btn":
            self._add_param()
        elif button_id == "detail-toggle":
            self._toggle_collapse()
        elif button_id == "detail-sort":
            self._toggle_sort()
        elif button_id == "detail-copy":
            self._copy_command()
        elif event.button.has_class("param-fav"):
            row = event.button.parent
            if row is not None and not isinstance(row, ParamRow):
                row = row.parent
            if isinstance(row, ParamRow):
                self._toggle_favorite(row)


class SwitcherApp(App):
    CSS = """
    Screen { layout: vertical; background: $background; }
    #main { height: 1fr; }
    #main > Horizontal { height: 1fr; }
    #builds { width: 30%; margin-right: 1; }
    #profiles { width: 20%; margin-right: 1; }
    #detail { width: 1fr; padding: 0 1; }
    #detail-status { color: $text-muted; padding: 0 1; height: 1; }
    #detail-help {
        height: 4; padding: 0 1; color: $text-muted;
        text-wrap: wrap; text-overflow: ellipsis;
    }
    #detail-actions { height: 1; padding: 0 1; }
    #detail-actions Button {
        height: 1; min-height: 1; min-width: 9; border: none; padding: 0 1;
        margin-right: 1;
    }
    .detail-label { color: $text-muted; padding: 1 1 0 1; height: 1; }
    .detail-hint { color: $text-muted; padding: 0 1; height: auto; }
    #detail-config-box { height: auto; }
    #detail-config { width: 1fr; }
    #detail-params { height: 1fr; }
    #detail-pool { height: 1fr; }
    #pool-top, #pool-bottom { height: 0; }
    .param-row { height: 1; }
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
    #detail-param-header { height: 1; padding: 0 1; }
    #detail-param-header .detail-label { width: 1fr; padding: 0; height: 1; }
    #detail-toggle, #detail-sort, #detail-copy {
        height: 1; min-height: 1; border: none; padding: 0 1;
        background: $surface; color: $text-muted;
    }
    #detail-toggle:hover, #detail-sort:hover, #detail-copy:hover {
        background: $primary; color: $text;
    }
    #detail-command-header { height: 1; padding: 1 1 0 1; }
    #detail-command-header .detail-label { width: 1fr; padding: 1 0 0 0; height: 1; }
    #detail-command {
        height: 6; margin: 0 1; border: none; background: $surface;
    }
    #detail-command:focus { border: none; }
    #detail-add-row { height: 1; padding-top: 1; }
    #detail-add { width: 1fr; }
    #detail-add-btn { width: 5; min-width: 5; height: 1; min-height: 1; }
    #detail-buttons { height: auto; padding-top: 1; align: right middle; }
    #detail-buttons Button { margin-left: 1; }
    .pane-header { height: 1; }
    .pane-title { width: 1fr; color: $text-muted; padding: 0 1; }
    .pane-add {
        width: auto; min-width: 7; height: 1; border: none;
        padding: 0 1; background: $surface; color: $text-muted;
    }
    .pane-add:hover { background: $primary; color: $text; }
    .dialog { width: 70; height: auto; padding: 1 2; background: $surface; }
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
    .console-tab.-active { background: $accent 30%; color: $text; text-style: bold; }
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
    ]

    def __init__(self) -> None:
        super().__init__()
        self.config: Config = load_config()
        self.server: ServerProcess | None = None
        self.current_build: Build | None = None
        self.models: list[ModelFile] = []
        self._started_at: float = 0.0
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

    def compose(self) -> ComposeResult:
        with Vertical(id="main"):
            with Horizontal():
                with Vertical(id="builds"):
                    with Horizontal(classes="pane-header"):
                        yield Static("builds", classes="pane-title")
                        yield Button("+ add", id="add-build", classes="pane-add")
                    yield SelectableList(id="build-list")
                with Vertical(id="profiles"):
                    with Horizontal(classes="pane-header"):
                        yield Static("profiles", classes="pane-title")
                        yield Button("+ add", id="add-profile", classes="pane-add")
                        yield Button("clone", id="clone-profile", classes="pane-add")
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
            # Only the build labels changed; re-rendering them in place keeps
            # the profile rows (and the button under the mouse) alive.
            self._render_build_rows()

    def _set_status(self) -> None:
        """Re-render every place a state dot appears, from one computation."""
        with contextlib.suppress(NoMatches):
            self._maybe_regroup_builds()
            self._render_build_rows()
            console = self._console()
            for build in self.config.builds:
                console.set_status(f"build:{build.name}", self._status_for(build))
            self._refresh_detail_state()

    def _status_for(self, build: Build) -> BuildStatus | None:
        """The honest state of one build, shared by the pane and the tabs.

        The process scan is the normal source. While this app owns a server it
        knows better: it can be spawning (no API yet) or have just crashed.
        """
        if self.server is not None and self.current_build is build:
            if self._exited:
                return BuildStatus(running=False, exited=True)
            if self.server.running:
                return BuildStatus(
                    running=True,
                    port=self.server.port,
                    healthy=bool(self._health),
                )
            if self._starting:
                return BuildStatus(running=True, port=self.server.port, healthy=False)
        return self._build_status.get(build.name)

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
        ok = await server.health_async()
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
        self._render_build_list()

    def _render_build_list(self) -> None:
        """Running builds first, then the rest in their stable config order."""
        selected = self._selected_build()
        selected_name = selected.name if selected is not None else None
        view = self.query_one("#build-list", SelectableList)
        view.clear()
        self._build_labels = {}
        self._build_markup_text = {}
        self._build_rows = []
        running = [
            build
            for build in self.config.builds
            if (status := self._status_for(build)) is not None and status.running
        ]
        rest = [build for build in self.config.builds if build not in running]

        def header(title: str) -> None:
            view.append(
                ListItem(
                    Label(title, classes="build-group"),
                    classes="build-group-item",
                    disabled=True,
                )
            )
            self._build_rows.append(None)

        def build_row(build: Build) -> None:
            markup = _build_markup(build, self._status_for(build))
            label = Label(markup)
            self._build_labels[build.name] = label
            self._build_markup_text[build.name] = markup
            item = ListItem(label)
            item.item_key = build.name  # type: ignore[attr-defined]
            view.append(item)
            self._build_rows.append(build)

        if running:
            header("running")
            for build in running:
                build_row(build)
            if rest:
                header("all")
        for build in rest:
            build_row(build)

        if not self._build_rows:
            view.index = None
            self._reload_profiles()
            return
        target = selected_name or (self.config.builds[0].name if self.config.builds else None)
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
                position for position, build in enumerate(self._build_rows) if build is not None
            )
        view.index = index
        selected_build = self._build_rows[index]
        if selected_build is not None:
            view.select_key(selected_build.name)
        self._reload_profiles()

    def _maybe_regroup_builds(self) -> None:
        running = {
            build.name
            for build in self.config.builds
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
        servers = await asyncio.to_thread(list_servers, self.config)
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

        statuses: dict[str, BuildStatus] = {}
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
            healthy = await asyncio.to_thread(check_engine_health, spec, port)
            statuses[build.name] = BuildStatus(
                running=True,
                port=port,
                healthy=healthy,
                extra=len(ports) - 1,
            )
        self._build_status = statuses
        self._maybe_regroup_builds()
        self._render_build_rows()
        self._sync_consoles(servers)
        self._refresh_detail_state()

    def _sync_consoles(self, servers) -> None:
        """One console tab per running build, discovered from live processes."""
        with contextlib.suppress(NoMatches):
            console = self._console()
            # The build this app spawned streams its own stdout into the tab.
            owned = self.server is not None and self.server.running
            entries: list[tuple[str, str, str | None, list[str], BuildStatus | None]] = []
            for build in self.config.builds:
                status = self._status_for(build)
                if status is None:
                    continue
                owned_build = owned and self.current_build is build
                log_path = None
                if not owned_build:
                    for server in servers:
                        if server.build_name == build.name and server.log_path:
                            log_path = server.log_path
                            break
                if owned_build:
                    entries.append((f"build:{build.name}", build.name, None, [], status))
                    continue
                label = build.name
                if status.extra:
                    label = f"{build.name} +{status.extra}"
                # Re-reading 64 KB of log every 2 s for an unchanged tab was
                # pure disk work on the UI thread. Only a new or truncated file
                # needs its tail loaded; the rest is caught up by the console.
                key = f"build:{build.name}"
                tab = console.tabs.get(key)
                rotated = False
                if tab is not None and log_path:
                    try:
                        rotated = Path(log_path).stat().st_size < tab.offset
                    except OSError:
                        rotated = False
                initial = (
                    initial_tail(log_path)
                    if tab is None or tab.path != log_path or rotated
                    else []
                )
                entries.append((key, label, log_path, initial, status))
            console.sync(entries)
            if (
                self.server is not None
                and self.current_build is not None
                and console.active == APP_KEY
            ):
                console.select(f"build:{self.current_build.name}")

    def _selected_build(self) -> Build | None:
        view = self.query_one("#build-list", ListView)
        if view.index is None or view.index < 0 or view.index >= len(self._build_rows):
            return None
        return self._build_rows[view.index]

    def _selected_profile(self) -> Profile | None:
        build = self._selected_build()
        if build is None:
            return None
        view = self.query_one("#profile-list", ListView)
        if view.index is None or view.index < 0 or view.index >= len(build.profiles):
            return None
        return build.profiles[view.index]

    # --------------------------------------------------------- live processes

    def _servers_for(self, build: Build) -> list[RunningServer]:
        return [server for server in self._servers if server.build_name == build.name]

    def _profile_for_server(self, build: Build, server: RunningServer) -> Profile | None:
        """Which profile of `build` this process is running, if it can be told."""
        server_model = _arg_value(server.cmdline, "--model", "-m")
        server_config = _arg_value(server.cmdline, "--config", "-config")
        port_matches: list[Profile] = []
        for profile in build.profiles:
            args = split_command(profile.command)
            model = _arg_value(args, "--model", "-m")
            if profile.config and server_config and _same_path(profile.config, server_config):
                return profile
            if model and server_model and _same_path(model, server_model):
                return profile
            if server.port and _profile_port(profile) == server.port:
                port_matches.append(profile)
        # A port alone is only enough when it identifies one profile.
        return port_matches[0] if len(port_matches) == 1 else None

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
            build = self._selected_build()
            profile = self._selected_profile()
            key = (
                build.name if build is not None else None,
                _profile_key(profile) if profile is not None else None,
            )
            if key != self._detail_key:
                self._detail_key = key
                detail.load(build, profile)
            self._refresh_detail_state()

    def _refresh_detail_state(self) -> None:
        with contextlib.suppress(NoMatches):
            detail = self.query_one(ProfileDetail)
            build = self._selected_build()
            profile = self._selected_profile()
            if build is None or profile is None:
                detail.set_state(False, "select a profile", can_start=False)
                return
            if (
                self.server is not None
                and self.current_build is build
                and self.server.running
                and self.server.profile is profile
            ):
                health = "healthy" if self._health else "starting"
                detail.set_state(
                    True,
                    f"running · pid {self.server.pid} · :{self.server.port} · {health}",
                )
                return
            server = self._profile_server(build, profile)
            if server is not None:
                status = self._status_for(build)
                health = "healthy" if status is not None and status.healthy else "starting"
                port = server.port or _profile_port(profile)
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
        signature = None
        if build is not None:
            signature = (
                build.name,
                tuple((id(p), p.name, p.port, p.command, p.config) for p in build.profiles),
            )
        if signature is not None and signature == self._profiles_shown and view.children:
            self._schedule_detail()
            return
        self._profiles_shown = signature
        if build is None:
            self._reconcile_profiles(view, [])
            view.select_key(None)
            self._schedule_detail()
            return
        self._reconcile_profiles(view, build.profiles)
        profiles = build.profiles
        if not profiles:
            view.index = None
            view.select_key(None)
            self._schedule_detail()
            return
        remembered = self._profile_selection.get(build.name)
        selected = next(
            (profile for profile in profiles if _profile_key(profile) == remembered),
            profiles[0],
        )
        view.index = profiles.index(selected)
        key = _profile_key(selected)
        view.select_key(key)
        self._profile_selection[build.name] = key
        self._schedule_detail()

    def _reconcile_profiles(self, view: SelectableList, profiles: list[Profile]) -> None:
        """Update the profile rows in place instead of tearing them down.

        `clear()` + `append()` per profile made Textual mount brand-new widgets
        on every build switch, and each fresh widget re-runs the whole CSS
        matcher: the profile showed 166 `Stylesheet.apply` calls and ~80 ms on a
        single switch. Reusing the mounted `ListItem`s (only their label text and
        key change) drops that to the handful that are genuinely new.
        """
        children = list(view.children)
        # Remove surplus rows from the end.
        for extra in children[len(profiles):]:
            extra.remove()
        keep = children[: len(profiles)]
        for index, profile in enumerate(profiles):
            markup = _profile_markup(profile)
            key = _profile_key(profile)
            if index < len(keep):
                item = keep[index]
                item.item_key = key  # type: ignore[attr-defined]
                label = next(
                    (c for c in item.children if c.has_class("profile-row")), None
                )
                if label is not None and str(label.render()) != markup:
                    label.update(markup)
            else:
                view.append(self._profile_item(profile))

    def _profile_item(self, profile: Profile) -> ListItem:
        """Two lines like a build row; start/stop live in the right pane."""
        item = ListItem(
            Label(_profile_markup(profile), classes="profile-row"),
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
        build = self._selected_build()
        if build is None:
            return None
        with contextlib.suppress(NoMatches):
            view = self.query_one("#profile-list", ListView)
            for index, item in enumerate(view.children):
                inside = item is widget or item in widget.ancestors
                if inside and 0 <= index < len(build.profiles):
                    return build.profiles[index]
        return None

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "build-list" and self.is_mounted:
            with contextlib.suppress(NoMatches):
                self._reload_profiles()
        elif event.list_view.id == "profile-list":
            with contextlib.suppress(NoMatches):
                build = self._selected_build()
                index = event.list_view.index
                if build is not None and index is not None and 0 <= index < len(build.profiles):
                    self._profile_selection[build.name] = _profile_key(build.profiles[index])
            if self._detail_timer is not None:
                self._detail_timer.stop()
            self._schedule_detail()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id == "build-list":
            self.query_one("#profile-list", ListView).focus()
        # A profile is started with its own button, not by being selected.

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
            build.profiles.append(Profile(name=name, command=f"--model {quote(str(model))}"))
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
            self._reload_builds()
            self.refresh_tags(build.name)
            self.notify(f"Updated {build.name}")

        self.push_screen(
            BuildForm(initial_path=build.path, engine=build.engine, build=build),
            handle,
        )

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

        self.push_screen(self._profile_form(build), handle)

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
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        profile = self._selected_profile()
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
        build = self._selected_build()
        if build is None:
            self.notify("Select a build first", severity="warning")
            return
        if profile is None:
            profile = self._selected_profile()
        if profile is None:
            self.notify("Select a profile to edit", severity="warning")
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
        self, build: Build, profile: Profile | None = None, clone: bool = False
    ) -> ProfileForm:
        return ProfileForm(
            resolve_engine_spec(build),
            build,
            profile=profile,
            clone=clone,
        )

    def action_start(self, build: Build | None = None, profile: Profile | None = None) -> None:
        if build is None:
            build = self._selected_build()
        if profile is None:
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
        if self._servers_for(build):
            self.notify(f"{build.name} is already running; stop it first", severity="warning")
            return
        server = ServerProcess(build, profile)
        self.server = server
        self.current_build = build
        self._started_at = time.monotonic()
        self._stopped_by_user = False
        self._starting = True
        self._health = None
        self._exited = False
        self._log_lines = 0
        self._last_log_tail = []
        console = self._console()
        console.ensure(f"build:{build.name}", build.name)
        console.clear_tab(f"build:{build.name}")
        console.select(f"build:{build.name}")
        # Give the UI feedback now: building the command probes the engine
        # (`--help`) and spawning a cold binary can take seconds.
        self._log(f"$ starting {build.name} / {profile.name}")
        self._set_status()
        self._run_start(server)

    @work(exclusive=True, group="start")
    async def _run_start(self, server: ServerProcess) -> None:
        """Build the command and spawn the process off the UI thread."""
        try:
            cmd = await asyncio.to_thread(server.start)
        except ValueError as exc:
            self.server = None
            self._log(f"$ cannot start {server.profile.name}")
            for problem in str(exc).split("; "):
                self._log(f"  ✗ {problem}")
            self.notify("Command check failed - see log", severity="error", timeout=8)
            self._set_status()
            return
        except Exception as exc:
            self.server = None
            self.notify(str(exc), severity="error")
            self._set_status()
            return
        finally:
            if self.server is server:
                self._starting = False
        if self.server is not server or not self.is_mounted:
            return
        self._log(f"$ {describe_command(cmd)}")
        self._log(f"started (pid {server.pid})")
        self.notify(f"Started {server.profile.name}")
        self._set_status()
        self._reload_profiles()
        self.refresh_build_health()

    def action_apply_flags(self) -> None:
        """Move engine flags a wrapper cannot take into its run config's user_args."""
        build = self._selected_build()
        profile = self._selected_profile()
        if build is None or profile is None:
            self.notify("Select a build and a profile", severity="warning")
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
        build = build or self._selected_build()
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
        build = self._selected_build()
        profile = self._selected_profile()
        server = self.server
        if server is not None and server.running:
            if build is not None and self.current_build is not build:
                self.notify(self._running_elsewhere(), severity="warning")
                return
            profile = server.profile
            build = server.build
            self.action_stop()
            server = ServerProcess(build, profile)
            self.server = server
            self.current_build = build
            self._started_at = time.monotonic()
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

    def action_refresh_tags(self) -> None:
        build = self._selected_build()
        if build is None:
            self.refresh_tags()
            return
        self.refresh_tags(build.name)
        self.notify(f"Detecting tags for {build.name}...")

    def action_delete(self) -> None:
        """Delete the selected profile, else the selected build."""
        build = self._selected_build()
        if build is None:
            return
        profile = self._selected_profile()
        if profile is not None:
            build.profiles.remove(profile)
            if self._profile_selection.get(build.name) == _profile_key(profile):
                del self._profile_selection[build.name]
        else:
            self.config.builds.remove(build)
            self._profile_selection.pop(build.name, None)
        save_config(self.config)
        self._reload_builds()
        self.notify("Deleted")

    def on_unmount(self) -> None:
        if self.server:
            self.server.stop()


def run_app() -> None:
    SwitcherApp().run()
