from __future__ import annotations

import asyncio
import contextlib
import time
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
    Checkbox,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    Static,
)

from .config import Build, Config, Profile, load_config, save_config
from .consoles import APP_KEY, ConsolePanel, initial_tail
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
from .flags import FlagSpec
from .models import ModelFile, scan_all
from .models_screen import ModelsScreen
from .processes import RunningServer, check_engine_health, list_servers, stop_process
from .processes_screen import ProcessesScreen
from .runner import ServerProcess, build_argv, describe_command, plan, resolve_engine_spec
from .spec import LaunchSpec, iter_flags, join_command, quote, resolve, split_command
from .status import BuildStatus, status_dot
from .tags import detect_info
from .wrapper import engine_flags, merge_user_args, set_engine_args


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
        for position, item in enumerate(self.children):
            if self.selected_key is not None:
                item.highlighted = getattr(item, "item_key", None) == self.selected_key
            else:
                item.highlighted = position == self.index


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

    @work(exclusive=True, group="build-submit")
    async def _submit(self) -> None:
        if self._done:
            return
        raw_path = self.query_one("#path", Input).value.strip()
        name = self.query_one("#name", Input).value.strip()
        engine = self._selected_engine()
        if not raw_path:
            self.notify("Path is required", severity="error")
            return
        found = await asyncio.to_thread(self._discover_for, raw_path, engine)
        if self._done or not self.is_attached:
            return
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if found is None:
            if spec is not None and spec.has_wrapper:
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
        profile: Profile | None = None,
    ) -> None:
        super().__init__()
        self._done = False
        self._models = models or []
        #: The profile being edited; None means "add a new one".
        self._editing = profile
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
        options = [("(none — add args manually)", "")]
        for model in self._models:
            options.append((model.label(), model.path))
        with Vertical(classes="dialog"):
            yield Label(
                "Edit profile" if self._editing else "Add profile",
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
            if not self._uses_config:
                yield Label("model", classes="dialog-label")
                yield Select(options, prompt="select a model", id="model", allow_blank=True)
            yield Input(placeholder=self._command_hint(), id="command")
            yield Static(
                "placeholders: {model} {port} {host} {config}", classes="dialog-hint"
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button(
                    "Save" if self._editing else "Add",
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
        self._model_path = next(
            (model.path for model in self._models if model.path in profile.command),
            None,
        )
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
        if not self._uses_config and len(self._models) == 1:
            first_model = self._models[0].path
            # `Select.value =` posts a Changed event too; mark it as a preset so
            # it does not count as the user picking a model.
            self._pending_preset = ("model", first_model)
            self.query_one("#model", Select).value = first_model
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
        if event.select.id == "runconfig":
            if isinstance(value, str) and value:
                self._select_run(value, chosen=not self._consume_preset("runconfig", value))
            return
        if event.select.id != "model":
            return
        chosen = not self._consume_preset("model", value)
        self._model_path = value if isinstance(value, str) and value else None
        if self._model_path:
            if chosen:
                name_input = self.query_one("#name", Input)
                current = name_input.value.strip()
                if not current or current == self._name_auto:
                    self._name_auto = Path(self._model_path).stem
                    name_input.value = self._name_auto
            command = self.query_one("#command", Input)
            if "{model}" not in command.value:
                command.value = self._with_model_arg(command.value, self._model_path)

    def _with_model_arg(self, command: str, path: str) -> str:
        """Replace any `--model` already in the command with the new one."""
        tokens: list[str] = []
        args = split_command(command)
        index = 0
        while index < len(args):
            token = args[index]
            if token in ("--model", "-m"):
                index += 2
                continue
            if token.startswith("--model="):
                index += 1
                continue
            tokens.append(token)
            index += 1
        return " ".join([f"--model {quote(path)}", *tokens]).strip()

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
        self._check: Checkbox | None = None
        self._fav_button: Button | None = None
        self._info_button: Button | None = None
        self._tools_visible = False

    def compose(self) -> ComposeResult:
        title = self.flag if self._setting else f"--{self.flag}"
        short_help = self.help_text
        if not short_help or len(title) + 2 + len(short_help) > 21:
            short_help = ""
        else:
            title += f"  [#6e7681]{escape(short_help)}[/]"
        yield Label(title, classes="param-name")
        with Horizontal(classes="param-tools"):
            if self.help_text or self.spec.raw_help:
                self._info_button = Button(
                    "i",
                    classes="param-info",
                )
                self._info_button.active_effect_duration = 0
                yield self._info_button
            else:
                yield Static("   ", classes="param-slot")
            if self._setting:
                yield Static("   ", classes="param-slot")
            else:
                self._fav_button = Button(
                    "★" if self._favorite else "☆",
                    classes="param-fav",
                )
                # Button ignores a click while its press animation runs (0.2 s),
                # so a quick second click on the star silently did nothing.
                self._fav_button.active_effect_duration = 0
                yield self._fav_button
        if self.spec.kind == "bool":
            off = self._value is not None and self._value.lower() in ("off", "false", "0", "no")
            self._check = Checkbox(
                value=self._present and not off,
                classes="param-input",
                compact=True,
            )
            yield self._check
        else:
            self._input = Input(
                value=self._value or "",
                placeholder=self.spec.value_type,
                classes="param-input",
                compact=True,
            )
            yield self._input
        self._refresh_tools()

    def render_help(self) -> Text:
        """The flag's help: the raw `--help` line dim, the description normal.

        A wrapped description (`raw_help` spanning several lines) cannot be
        located inside the joined text, so only the joined description is shown.
        """
        text = Text()
        raw = self.spec.raw_help.strip()
        if not raw or "\n" in raw:
            text.append(self.help_text or raw)
            return text
        start = raw.rfind(self.help_text) if self.help_text else -1
        if start < 0:
            text.append(raw, style="dim")
            if self.help_text:
                text.append("\n")
                text.append(self.help_text)
            return text
        end = start + len(self.help_text)
        text.append(raw[:start], style="dim")
        text.append(raw[start:end])
        text.append(raw[end:], style="dim")
        return text

    def _refresh_tools(self) -> None:
        # `opacity`, never `disabled` or `visibility`. A disabled button swallows
        # clicks, and a hidden one has a zero-size region, so aiming at the star
        # column right after the rows move would hit nothing. A transparent
        # button keeps its region and stays clickable; the row's hover turns it
        # visible, so the click always lands.
        if self._info_button is not None:
            self._info_button.styles.opacity = 1 if self._tools_visible else 0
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
        if self._check is not None:
            off = value is not None and value.lower() in ("off", "false", "0", "no")
            self._check.value = present and not off
        elif self._input is not None:
            self._input.value = value or ""

    def is_changed(self) -> bool:
        """True when this row carries a value, for the collapsed view."""
        if self._check is not None:
            return self._check.value
        if self._input is not None:
            return bool(self._input.value.strip())
        return False

    def tokens(self) -> list[str]:
        """The argv tokens for this row; raises ValueError on a bad value."""
        if self._setting:
            return []
        if self.spec.kind == "bool":
            return ["--" + self.flag] if self._check is not None and self._check.value else []
        if self._input is None:
            return []
        value = self._input.value.strip()
        if not value:
            return []
        return ["--" + self.flag, quote(value)]


class ProfileDetail(Vertical):
    """Right pane: actions, live state, and typed profile arguments."""

    def __init__(self, **kwargs) -> None:
        super().__init__(id="detail", **kwargs)
        self._build: Build | None = None
        self._profile: Profile | None = None
        self._engine = None
        self._engine_key: str | None = None
        self._rows: list[ParamRow] = []
        #: Per-build engine/spec/config lookups; these touch disk, not per click.
        self._engine_cache: dict[str, object] = {}
        self._spec_cache: dict[str, object] = {}
        self._config_options: dict[str, list[tuple[str, str]]] = {}
        self._uses_wrapper: dict[str, bool] = {}
        self._all_params: list[tuple[str, FlagSpec]] = []
        self._expanded_once = False
        self._collapsed = True
        self._command_shown = False
        self._help_shown: str | None = None
        self._hovered: ParamRow | None = None

    def compose(self) -> ComposeResult:
        yield Label("profile", id="detail-title", classes="pane-title")
        yield Static("select a profile", id="detail-status")
        with Horizontal(id="detail-actions"):
            yield Button("▶ start", id="detail-start", variant="success")
            yield Button("■ stop", id="detail-stop", variant="error")
        yield Label("name", classes="detail-label")
        yield Input(id="detail-name", compact=True)
        with Vertical(id="detail-model-box"):
            yield Label("model", classes="detail-label")
            yield Select([], prompt="select model", id="detail-model", allow_blank=True)
        with Vertical(id="detail-config-box"):
            yield Label("run config", classes="detail-label")
            yield Select([], prompt="select run config", id="detail-config", allow_blank=True)
        with Horizontal(id="detail-param-header"):
            yield Label("parameters", classes="detail-label")
            yield Button("collapse", id="detail-toggle")
        yield VerticalScroll(id="detail-params")
        yield Static("", id="detail-help")
        with Horizontal(id="detail-add-row"):
            yield Select(
                [], prompt="add parameter", id="detail-add", allow_blank=True, compact=True
            )
            yield Button("add", id="detail-add-btn")
        yield Label("extra args", classes="detail-label")
        yield Input(id="detail-extra", placeholder="custom flags", compact=True)
        with Horizontal(id="detail-command-header"):
            yield Button("command", id="detail-command-toggle")
            yield Button("copy", id="detail-copy")
        yield Static("", id="detail-command")
        with Horizontal(id="detail-buttons"):
            yield Button("Apply", id="detail-apply", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#detail-config-box").display = False
        self.query_one("#detail-model-box").display = False
        self.query_one("#detail-command").display = False

    def invalidate(self) -> None:
        """Force the next load to rebuild rows (e.g. after models arrived)."""
        self._rows = []

    def clear_caches(self) -> None:
        """Drop per-build lookups after the config/build list changes."""
        self._engine_cache.clear()
        self._spec_cache.clear()
        self._config_options.clear()
        self._uses_wrapper.clear()
        self._all_params = []
        self._expanded_once = False

    def load(self, build: Build | None, profile: Profile | None) -> None:
        previous_engine = self._engine_key
        box = self.query_one("#detail-config-box")
        box.display = False
        params = self.query_one("#detail-params", VerticalScroll)
        self.query_one("#detail-name", Input).value = profile.name if profile else ""
        add_select = self.query_one("#detail-add", Select)
        add_select.set_options([])
        add_select.clear()
        self.query_one("#detail-command", Static).update("")
        self.query_one("#detail-command").display = False
        self.query_one("#detail-command-toggle", Button).label = "command"
        self.query_one("#detail-extra", Input).value = ""
        self._command_shown = False
        self._show_help(None)
        self._hovered = None
        for old_row in self._rows:
            old_row.set_tools_visible(False)
        self._build = build
        self._profile = profile
        if build is None or profile is None:
            params.remove_children()
            self._rows = []
            self._engine = None
            self._engine_key = None
            self.query_one("#detail-title", Label).update("profile")
            self.query_one("#detail-status", Static).update("select a profile")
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
        favorites_list = (
            list(self.app.config.favorites.get(engine.family, [])) if engine else []
        )
        favorites = set(favorites_list)
        favorite_rank = {flag: index for index, flag in enumerate(favorites_list)}
        flags = list(iter_flags(args))
        values = dict(flags)
        order = [name for name, _ in flags]
        choices = [(model.label(), model.path) for model in self.app.models]
        model_box = self.query_one("#detail-model-box")
        model_box.display = not use_wrapper
        if not use_wrapper:
            model_value = values.get("model") or values.get("m")
            options = list(choices)
            known_models = [value for _, value in options]
            if model_value and model_value not in known_models:
                options.append((Path(model_value).name or model_value, model_value))
            select = self.query_one("#detail-model", Select)
            select.set_options(options)
            if model_value:
                select.value = model_value
            else:
                select.clear()
        if engine_key != previous_engine:
            self._expanded_once = False
            self._collapsed = True
        self._all_params = (
            [
                (name, fspec)
                for name, fspec in engine.specs.items()
                if name not in ("model", "m", "port")
            ]
            if engine is not None
            else []
        )
        self._all_params.sort(key=lambda item: favorite_rank.get(item[0], len(favorites_list)))
        desired: list[tuple[str, FlagSpec, str | None, bool, bool]] = []
        port_spec = engine.spec("port") if engine is not None else None
        if port_spec is None:
            port_spec = FlagSpec(name="port", value_type="int")
        port_value = values.get("port") or str(profile.port or _profile_port(profile) or "")
        desired.append(("port", port_spec, port_value, bool(port_value), True))
        present = [name for name in order if name not in ("model", "m", "port")]
        present.sort(key=lambda name: favorite_rank.get(name, len(favorites_list)))
        if self._expanded_once:
            seen = {"port", "model", "m", *(name for name, _ in self._all_params)}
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
        else:
            # Collapsed: the flags already in the command plus every favorite,
            # so pinning a flag keeps it reachable without expanding the list.
            seen = {"port", "model", "m"}
            for name, fspec in self._all_params:
                if name in favorites:
                    desired.append((name, fspec, values.get(name), name in values, False))
                    seen.add(name)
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

        # Same engine and the same row set: only values change, nothing is
        # remounted. This also covers switching between two builds of a family.
        same_rows = (
            previous_engine == engine_key
            and bool(self._rows)
            and [row.flag for row in self._rows] == [item[0] for item in desired]
        )
        if same_rows:
            for row, (_, _, value, present, _) in zip(self._rows, desired, strict=True):
                row.set_value(value, present)
        else:
            params.remove_children()
            rows = [
                ParamRow(
                    name,
                    fspec,
                    value,
                    present=present,
                    setting=setting,
                    favorite=name in favorites,
                )
                for name, fspec, value, present, setting in desired
            ]
            params.mount_all(rows)
            self._rows = rows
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
        self._refresh_add_options()
        self.call_after_refresh(self._apply_collapse)

    def _apply_collapse(self) -> None:
        favorites: set[str] = set()
        if self._engine is not None:
            favorites = set(self.app.config.favorites.get(self._engine.family, []))
        for row in self._rows:
            row.display = (
                not self._collapsed or row.is_changed() or row.flag in favorites
            )
        button = self.query_one("#detail-toggle", Button)
        button.label = "expand" if self._collapsed else "collapse"
        self._update_gap()

    def _update_gap(self) -> None:
        """One blank line between the favorite group and the rest.

        The margin is set on the whole `margin` tuple: assigning `margin_top`
        alone does not trigger the relayout the scroll container needs, so the
        blank line would only appear on some updates.
        """
        for row in self._rows:
            row.styles.margin = (0, 0, 0, 0)
        if self._engine is None:
            return
        favorites = set(self.app.config.favorites.get(self._engine.family, []))
        visible = [row for row in self._rows if row.display]
        if not any(row.flag != "port" and row.flag in favorites for row in visible):
            return
        for row in visible:
            if row.flag != "port" and row.flag not in favorites:
                row.styles.margin = (1, 0, 0, 0)
                return

    def _favorite_rank(self) -> dict[str, int]:
        """Position of each favorite flag, so the stored order wins over engine order."""
        if self._engine is None:
            return {}
        flags = self.app.config.favorites.get(self._engine.family, [])
        return {flag: index for index, flag in enumerate(flags)}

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
        if self._engine is None:
            return
        rank = self._favorite_rank()
        ordered = sorted(
            self._rows,
            key=lambda row: 0 if row.flag == "port" else 1 + rank.get(row.flag, len(rank)),
        )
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
        self._collapsed = not self._collapsed
        if not self._collapsed and not self._expanded_once:
            self._expanded_once = True
            self.load(self._build, self._profile)
            return
        self._apply_collapse()

    def _model_tokens(self) -> list[str]:
        box = self.query_one("#detail-model-box")
        if not box.display:
            return []
        value = self.query_one("#detail-model", Select).value
        if isinstance(value, str) and value:
            return ["--model", quote(value)]
        return []

    def _current_tokens(self) -> list[str]:
        tokens = list(self._model_tokens())
        for row in self._rows:
            tokens.extend(row.tokens())
        tokens.extend(split_command(self.query_one("#detail-extra", Input).value))
        return tokens

    def _port_value(self) -> int:
        row = next((row for row in self._rows if row.flag == "port"), None)
        if row is None or row._input is None:
            return self._profile.port if self._profile is not None else 0
        value = row._input.value.strip()
        if not value:
            return 0
        return int(value)

    def _command_text(self) -> str:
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

    def _toggle_command(self) -> None:
        static = self.query_one("#detail-command", Static)
        button = self.query_one("#detail-command-toggle", Button)
        self._command_shown = not self._command_shown
        if self._command_shown:
            static.update(self._command_text())
            static.display = True
            button.label = "hide"
        else:
            static.display = False
            button.label = "command"

    def _copy_command(self) -> None:
        self.app.copy_to_clipboard(self._command_text())
        self.notify("Command copied")

    def _refresh_add_options(self) -> None:
        select = self.query_one("#detail-add", Select)
        engine = self._engine
        if engine is None:
            select.set_options([])
            select.clear()
            return
        seen = {row.flag for row in self._rows}
        rank = self._favorite_rank()
        names = list(engine.specs)
        names.sort(key=lambda name: rank.get(name, len(rank)))
        options = []
        for name in names:
            spec = engine.specs.get(name)
            if spec is None or name in seen or name in ("model", "m"):
                continue
            options.append((f"--{name}", name))
        select.set_options(options)
        select.clear()

    def set_state(self, running: bool, text: str, can_start: bool = True) -> None:
        self.query_one("#detail-status", Static).update(text)
        start = self.query_one("#detail-start", Button)
        stop = self.query_one("#detail-stop", Button)
        has_profile = self._profile is not None
        start.disabled = not has_profile or running or not can_start
        stop.disabled = not has_profile or not running

    def _add_param(self) -> None:
        select = self.query_one("#detail-add", Select)
        name = select.value
        if not isinstance(name, str) or not name or self._engine is None:
            return
        spec = self._engine.spec(name)
        if spec is None:
            return
        row = ParamRow(name, spec, None, present=False)
        self.query_one("#detail-params", VerticalScroll).mount(row)
        self._rows.append(row)
        self._collapsed = False
        self.call_after_refresh(self._refresh_add_options)
        self.call_after_refresh(self._apply_collapse)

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
            tokens = self._current_tokens()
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
        profile.name = name
        profile.port = port
        profile.command = join_command(tokens)
        profile.config = config
        save_config(app.config)
        family = self._engine.family if self._engine else "engine"
        self.query_one("#detail-title", Label).update(
            f"[bold]{escape(profile.name)}[/]  [#8b949e]{escape(family)}[/]"
        )
        if self._command_shown:
            self.query_one("#detail-command", Static).update(self._command_text())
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
        elif button_id == "detail-command-toggle":
            self._toggle_command()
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
        height: auto; max-height: 10; padding: 0 1; color: $text-muted;
        text-wrap: wrap;
    }
    #detail-actions { height: 1; padding: 0 1; }
    #detail-actions Button {
        height: 1; min-height: 1; min-width: 9; border: none; padding: 0 1;
        margin-right: 1;
    }
    .detail-label { color: $text-muted; padding: 1 1 0 1; height: 1; }
    .detail-hint { color: $text-muted; padding: 0 1; height: auto; }
    #detail-config-box { height: auto; }
    #detail-model-box { height: auto; }
    #detail-model, #detail-config { width: 1fr; }
    #detail-params { height: 1fr; }
    .param-row { height: 1; }
    .param-name {
        width: 30; padding: 0 1; content-align: left middle;
        text-wrap: nowrap; text-overflow: ellipsis; overflow: hidden;
    }
    .param-input { width: 1fr; min-width: 0; height: 1; }
    .param-tools { width: 6; height: 1; }
    .param-slot { width: 3; min-width: 3; height: 1; }
    .param-info, .param-fav {
        width: 3; min-width: 3; height: 1; min-height: 1; border: none;
        padding: 0; background: transparent; color: $text-muted;
    }
    .param-info:hover, .param-fav:hover { background: $primary; color: $text; }
    .param-row Checkbox:focus {
        border: none;
        background: transparent;
        background-tint: transparent;
    }
    .param-row Checkbox:focus > .toggle--label {
        background: transparent;
        color: $text;
        text-style: none;
    }
    .param-row Checkbox:hover {
        background: transparent;
        background-tint: transparent;
    }
    .param-row Checkbox:hover > .toggle--label {
        background: transparent;
    }
    #detail-param-header { height: 1; padding: 0 1; }
    #detail-param-header .detail-label { width: 1fr; padding: 0; height: 1; }
    #detail-toggle, #detail-command-toggle, #detail-copy {
        height: 1; min-height: 1; border: none; padding: 0 1;
        background: $surface; color: $text-muted;
    }
    #detail-toggle:hover, #detail-command-toggle:hover, #detail-copy:hover {
        background: $primary; color: $text;
    }
    #detail-command-header { height: 1; padding: 1 1 0 1; }
    #detail-command {
        height: auto; max-height: 8; padding: 0 1; background: $surface;
        color: $text-muted;
    }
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
        #: Coalesces profile-highlight events while the user is navigating.
        self._detail_timer = None
        #: Health of the currently selected server: None = not known yet.
        self._health: bool | None = None
        #: The server exited on its own (as opposed to being stopped by us).
        self._exited = False
        #: Per-build live status, keyed by build name.
        self._build_status: dict[str, BuildStatus] = {}
        self._build_labels: dict[str, Label] = {}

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
                    yield SelectableList(id="profile-list")
                yield ProfileDetail()
            yield ConsolePanel()
        yield Footer()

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
        # The model parameter becomes a picker once the list is available.
        self.call_after_refresh(self._reload_detail)

    def _reload_detail(self) -> None:
        self._detail_key = None
        with contextlib.suppress(NoMatches):
            self.query_one(ProfileDetail).invalidate()
        self._sync_detail()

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
            for line in self.server.drain():
                self._log(line)
                self._log_lines += 1
                self._last_log_tail.append(line)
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
            label = Label(_build_markup(build, self._status_for(build)))
            self._build_labels[build.name] = label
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
            if label is not None:
                label.update(_build_markup(build, self._status_for(build)))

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
                entries.append(
                    (
                        f"build:{build.name}",
                        label,
                        log_path,
                        initial_tail(log_path),
                        status,
                    )
                )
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
        self._detail_timer = self.set_timer(0.08, self._sync_detail)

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
        view.clear()
        build = self._selected_build()
        if build is None:
            view.select_key(None)
            self._schedule_detail()
            return
        for profile in build.profiles:
            view.append(self._profile_item(build, profile))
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
        # Highlight by identity: the rebuild cannot leave the selection on a
        # stale position, and another build starts on its own remembered row.
        key = _profile_key(selected)
        view.select_key(key)
        self._profile_selection[build.name] = key
        self._schedule_detail()

    def _profile_item(self, build: Build, profile: Profile) -> ListItem:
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

    def _profile_form(self, build: Build, profile: Profile | None = None) -> ProfileForm:
        return ProfileForm(
            self.models,
            resolve_engine_spec(build),
            build,
            profile=profile,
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
