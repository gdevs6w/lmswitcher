"""Modal dialogs: build/profile forms, path picker and proxy settings."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

from rich.markup import escape
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    OptionList,
    Select,
    Static,
    Tab,
    Tabs,
)
from textual.widgets.option_list import Option

from ..config import Build, Profile, ProxySettings
from ..discovery import (
    discover,
    discover_with,
    engine_and_relative,
    list_binaries,
    resolve_binary,
)
from ..engines import (
    AUTO_ENGINE,
    EngineSpec,
    all_engines,
    describe_config,
    detect_engine,
    engine_choices,
    engine_spec,
    find_binary,
    find_configs,
    find_launcher_for,
)
from ..keynav import ArrowFormMixin, FormSelect
from ..models import ModelFile, human_size
from ..spec import unquote
from ..tags import detect_info

_engine_and_relative = engine_and_relative

class BuildForm(ArrowFormMixin, ModalScreen[Build | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "submit", "Save"),
    ]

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
            yield Label(
                "edit build" if self._build else "add build", classes="dialog-title"
            )
            yield Input(
                value=self._initial_path,
                placeholder=self._path_placeholder(AUTO_ENGINE),
                id="path",
                compact=True,
            )
            yield Static("", id="path-preview", classes="dialog-hint")
            yield Label("engine", classes="dialog-label")
            yield FormSelect(
                list(engine_choices()), prompt="engine", value=AUTO_ENGINE, id="engine"
            )
            yield Label("server binary", classes="dialog-label")
            yield FormSelect([], prompt="binary (auto)", id="binary")
            yield Input(
                value=self._initial_name,
                placeholder="name (optional)",
                id="name",
                compact=True,
            )
            yield Static(
                "↑↓/Tab — move · Enter/Space — change · Ctrl+S — save · Esc — cancel",
                classes="dialog-hint",
            )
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
        """Found executables (relative to the folder), engine servers first."""
        names = list_binaries(path)
        spec = engine_spec(engine) if engine != AUTO_ENGINE else None
        preferred = (
            [name.lower().removesuffix(".exe") for name in spec.binaries]
            if spec is not None
            else []
        )

        def key(name: str) -> tuple[int, int, int, str]:
            rel = Path(name)
            stem = rel.name.lower().removesuffix(".exe")
            # A flat folder (no subdirectory) sorts before nested candidates.
            depth = len(rel.parts) - 1
            if stem in preferred:
                return (0, preferred.index(stem), depth, stem)
            if "server" in stem:
                return (1, 0, depth, stem)
            return (2, 0, depth, stem)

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
        self._run_preview(raw, engine, self._selected_binary())

    def _discover_for(
        self, raw_path: str, engine: str, binary: str = ""
    ) -> tuple[str, str] | None:
        root = Path(raw_path).expanduser()
        if binary:
            found = resolve_binary(raw_path, binary)
            if found is None:
                return None
            return _engine_and_relative(root, found)
        spec = engine_spec(engine) if engine != AUTO_ENGINE else detect_engine(raw_path)
        if spec is not None and spec.has_wrapper:
            # Wrapper engines are recognized by their script; the engine binary
            # is optional (a `strata` shell script in bin/ is not one).
            hit = find_launcher_for(raw_path, spec)
            if hit is not None:
                _script, wrapper_root = hit
                binary_path = find_binary(spec, str(wrapper_root), None)
                if binary_path is not None:
                    return _engine_and_relative(root, binary_path)
                return str(wrapper_root), ""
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

    def action_submit(self) -> None:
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

class ProfileForm(ArrowFormMixin, ModalScreen[Profile | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "submit", "Save"),
    ]

    def __init__(
        self,
        engine: EngineSpec | str | None = None,
        build: Build | None = None,
        profile: Profile | None = None,
        clone: bool = False,
        *,
        initial_command: str = "",
        initial_name: str = "",
        initial_port: int | None = None,
    ) -> None:
        super().__init__()
        self._done = False
        #: A command pasted from outside: pre-fill the fields instead of asking
        #: the user to retype every flag. Only used when adding a new profile.
        self._initial_command = initial_command
        self._initial_name = initial_name
        self._initial_port = initial_port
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
                "clone profile" if self._clone
                else "edit profile" if self._editing
                else "add profile",
                classes="dialog-title",
            )
            yield Input(placeholder="name", id="name", compact=True)
            if self._uses_config:
                # Wrapper-script engines start from a generated run config; the
                # model, context and every tuned argument live in that file.
                run_options = [(describe_config(path), str(path)) for path in self._runs]
                yield Label("run config", classes="dialog-label")
                if run_options:
                    yield FormSelect(
                        run_options, prompt="select a configuration", id="runconfig"
                    )
                else:
                    yield Static(
                        f"no {self._spec.config_glob.replace('{root}/', '')} found "
                        f"under {self._build.path if self._build else ''}",
                        classes="dialog-hint",
                    )
            if self._port_default():
                yield Input(
                    placeholder=f"port ({self._engine_label})",
                    id="port",
                    value=self._port_default(),
                    compact=True,
                )
            yield Label("arguments", classes="dialog-label")
            yield Input(placeholder=self._command_hint(), id="command", compact=True)
            yield Static(
                "placeholders: {model} {port} {host} {config}", classes="dialog-hint"
            )
            yield Static(
                "↑↓/Tab — move · Enter/Space — change · Ctrl+S — save · Esc — cancel",
                classes="dialog-hint",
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
        # On a slow mount the child widgets may not exist yet; retry next refresh
        # instead of raising NoMatches (this fired intermittently under load).
        if not self.query("#name"):
            self.call_after_refresh(self._init)
            return
        name_input = self.query_one("#name", Input)
        name_input.focus()
        if self._editing is not None:
            self._prefill(self._editing)
            return
        if self._initial_command or self._initial_name or self._initial_port is not None:
            self._prefill_command()
            return
        if self._uses_config and self._runs:
            first = str(self._runs[0])
            self._pending_preset = ("runconfig", first)
            self.query_one("#runconfig", Select).value = first
            self._select_run(first)

    def _prefill_command(self) -> None:
        """Fill the form from a pasted command (name / arguments / port)."""
        if self._initial_name:
            self.query_one("#name", Input).value = self._initial_name
        if self._initial_port is not None and self.query("#port"):
            self.query("#port").first(Input).value = str(self._initial_port)
        if self._initial_command:
            self.query_one("#command", Input).value = self._initial_command
            # Land the caret at the end so the user can keep typing.
            field = self.query_one("#command", Input)
            field.cursor_position = len(field.value)
        # A wrapper engine still needs a run config; default to the first one so
        # a pasted command can be saved without an extra pick.
        if self._uses_config and self._runs:
            first = str(self._runs[0])
            self._pending_preset = ("runconfig", first)
            self.query_one("#runconfig", Select).value = first
            self._run_path = first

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

    def action_submit(self) -> None:
        self._submit()

    def _close(self, result: Profile | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(result)

    def _submit(self) -> None:
        if self._done:
            return
        name = self.query_one("#name", Input).value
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
                self.notify("Select a run config first", severity="error")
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

class PathPicker(ArrowFormMixin, ModalScreen[str | None]):
    """Pick a path by browsing folders or from the tracked model folders.

    Opens in the folder of the current value. Two tabs: `browse` is the folder
    browser (Enter opens the folder under the cursor), `models` lists the
    tracked model folders and their models; ``Use`` accepts whatever path is in
    the field (a folder, a file, or a path yet to exist).
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "accept", "Use"),
    ]

    CSS = """
    #picker-tabs { height: 2; }
    #picker-cwd { height: 1; padding: 0 1; }
    #picker-options { height: 1fr; border: none; background: transparent; }
    #picker-options > .option-list--option-highlighted {
        background: $primary; color: $text; text-style: bold;
    }
    """

    #: Cap on entries listed for one folder, so a huge model dir stays snappy.
    MAX_ENTRIES = 500

    def __init__(
        self,
        current: str = "",
        models: list[ModelFile] | None = None,
        folders: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._current = current
        self._models = models or []
        self._folders = list(folders or [])
        self._done = False
        self._cwd = self._start_dir(current)
        #: Current tab: "browse" or "models".
        self._mode = "browse"
        #: (kind, path, label); option ids are indices into this list.
        self._entries: list[tuple[str, str, str]] = []

    @staticmethod
    def _clean(raw: str) -> str:
        return unquote(raw.strip())

    @classmethod
    def _start_dir(cls, current: str) -> Path:
        """Open the folder of the current value, not an unrelated one."""
        raw = cls._clean(current)
        if raw:
            try:
                path = Path(raw).expanduser()
                if path.is_dir():
                    return path
                if path.parent.is_dir():
                    return path.parent
            except (OSError, ValueError):
                pass
        return Path.home()

    @staticmethod
    def _parent_dir(path: Path) -> Path | None:
        parent = path.parent
        return None if parent == path else parent

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-dialog", classes="dialog dialog-wide"):
            yield Label("pick a path", classes="dialog-title")
            yield Input(
                value=self._current,
                placeholder="type a path, or browse below",
                id="picker-input",
                compact=True,
            )
            yield Tabs(
                Tab("browse", id="tab-browse"),
                Tab("models", id="tab-models"),
                active="tab-browse",
                id="picker-tabs",
            )
            yield Static("", id="picker-cwd", classes="dialog-hint")
            yield OptionList(id="picker-options")
            yield Static(
                "↑↓/Tab — move · ←→ — tabs · Enter — open · Ctrl+S — use · Esc — cancel",
                classes="dialog-hint",
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Use", variant="primary", id="picker-use")
                yield Button("Cancel", id="picker-cancel")

    def on_mount(self) -> None:
        self._render_for_input()
        field = self.query_one("#picker-input", Input)
        field.focus()
        field.cursor_position = len(field.value)

    def _render_for_input(self) -> None:
        raw = self.query_one("#picker-input", Input).value.strip()
        # A full path is navigation intent, not a filter: the browse tab shows
        # the folder's contents and the models tab all tracked folders instead
        # of filtering everything out by the path already in the field.
        looks_like_path = "/" in raw or "\\" in raw or (len(raw) > 1 and raw[1] == ":")
        self._render_entries("" if looks_like_path else raw)

    def _render_entries(self, query: str = "") -> None:
        if self._mode == "models":
            self._render_models(query)
        else:
            self._render_browse(query)

    def _render_browse(self, query: str = "") -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#picker-cwd", Static).update(
                f"browsing: {escape(str(self._cwd))}"
            )

        entries: list[tuple[str, str, str]] = []
        parent = self._parent_dir(self._cwd)
        if parent is not None:
            entries.append(("parent", str(parent), ".."))

        dirs: list[Path] = []
        files: list[Path] = []
        try:
            children = sorted(self._cwd.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            children = []
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                if child.is_dir():
                    dirs.append(child)
                elif child.is_file():
                    files.append(child)
            except OSError:
                continue
        for folder in dirs[: self.MAX_ENTRIES]:
            entries.append(("dir", str(folder), f"{folder.name}/"))
        room = max(0, self.MAX_ENTRIES - len(entries))
        for file in files[:room]:
            entries.append(("file", str(file), file.name))

        seen = {path for _kind, path, _label in entries}
        for model in self._models:
            if len(entries) >= self.MAX_ENTRIES:
                break
            if model.path in seen:
                continue
            seen.add(model.path)
            entries.append(("model", model.path, model.label()))

        needle = query.strip().lower()
        if needle:
            entries = [
                entry
                for entry in entries
                if needle in entry[1].lower() or needle in entry[2].lower()
            ]

        self._set_options(entries)

    def _set_options(self, entries: list[tuple[str, str, str]]) -> None:
        self._entries = entries
        with contextlib.suppress(NoMatches):
            options = self.query_one("#picker-options", OptionList)
            options.clear_options()
            options.add_options(
                [
                    Option(label, id=str(index))
                    for index, (_kind, _path, label) in enumerate(entries)
                ]
            )

    def _tracked_groups(self) -> list[tuple[str, list[ModelFile]]]:
        roots: list[str] = []
        seen: set[str] = set()
        for root in [*self._folders, *(model.root for model in self._models)]:
            key = str(Path(root).expanduser()).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            roots.append(root)
        groups: list[tuple[str, list[ModelFile]]] = []
        for root in roots:
            key = str(Path(root).expanduser()).lower()
            models = [
                model
                for model in self._models
                if str(Path(model.root).expanduser()).lower() == key
            ]
            groups.append((root, models))
        return groups

    def _render_models(self, query: str = "") -> None:
        groups = self._tracked_groups()
        needle = query.strip().lower()
        entries: list[tuple[str, str, str]] = []
        total = sum(len(models) for _root, models in groups)
        for root, models in groups:
            if len(entries) >= self.MAX_ENTRIES:
                break
            root_matches = not needle or needle in root.lower()
            matching = (
                models
                if root_matches
                else [
                    model
                    for model in models
                    if needle in model.path.lower()
                    or needle in model.rel.lower()
                    or needle in model.name.lower()
                ]
            )
            if needle and not root_matches and not matching:
                continue
            entries.append(("model_root", root, f"{root}  ({len(models)})"))
            room = self.MAX_ENTRIES - len(entries)
            for model in matching[:room]:
                rel = model.rel or model.name
                entries.append(
                    ("model", model.path, f"    {rel}  ({human_size(model.size)})")
                )
        if not groups:
            text = "no tracked model folders (add them on the Models screen: m)"
        elif needle and not entries:
            text = f"no models match {query.strip()!r} in tracked folders"
        else:
            text = f"tracked model folders: {len(groups)}  ({total} models)"
        with contextlib.suppress(NoMatches):
            self.query_one("#picker-cwd", Static).update(escape(text))
        self._set_options(entries)

    def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        with contextlib.suppress(NoMatches):
            if event.tabs is not self.query_one("#picker-tabs", Tabs):
                return
        mode = "models" if event.tab.id == "tab-models" else "browse"
        if mode == self._mode:
            return
        self._mode = mode
        self._render_for_input()

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        with contextlib.suppress(NoMatches):
            tabs = self.query_one("#picker-tabs", Tabs)
            tab_id = "tab-models" if mode == "models" else "tab-browse"
            if tabs.active != tab_id:
                tabs.active = tab_id

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "picker-input":
            return
        self._render_for_input()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        try:
            index = int(event.option.id or "")
        except ValueError:
            return
        if not 0 <= index < len(self._entries):
            return
        kind, path, _label = self._entries[index]
        if kind in ("dir", "parent", "model_root"):
            self._navigate(Path(path))
            return
        # A file or model only fills the field. `Use` confirms it, so a stray
        # click never closes the picker with the wrong path.
        field = self.query_one("#picker-input", Input)
        field.value = path
        field.cursor_position = len(path)
        field.focus()

    def _navigate(self, folder: Path) -> None:
        self._set_mode("browse")
        self._cwd = folder
        field = self.query_one("#picker-input", Input)
        field.value = str(folder)
        self._render_entries()
        field.focus()

    def _typed(self) -> str:
        return self._clean(self.query_one("#picker-input", Input).value)

    def on_input_submitted(self) -> None:
        raw = self._typed()
        if not raw:
            self.notify("Path is required", severity="error")
            return
        try:
            target = Path(raw).expanduser()
        except (OSError, ValueError):
            self._close(raw)
            return
        if target.is_dir():
            self._navigate(target)
            return
        self._close(str(target))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "picker-cancel":
            self._close(None)
            return
        self.action_accept()

    def action_accept(self) -> None:
        raw = self._typed()
        if not raw:
            self.notify("Path is required", severity="error")
            return
        try:
            self._close(str(Path(raw).expanduser()))
        except (OSError, ValueError):
            self._close(raw)

    def _close(self, result: str | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(result)

    def action_cancel(self) -> None:
        self._close(None)

class SettingsScreen(ArrowFormMixin, ModalScreen[ProxySettings | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "save", "Save"),
    ]
    CSS = """
    #proxy-host-port { height: 1; }
    #proxy-host { width: 1fr; }
    #proxy-port { width: 10; margin-left: 1; }
    """

    def __init__(self, settings: ProxySettings) -> None:
        super().__init__()
        self._settings = settings
        self._done = False

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("settings", classes="dialog-title")
            yield Label("proxy", classes="dialog-label")
            yield Checkbox(
                "enabled  (one stable port in front of the servers)",
                value=self._settings.enabled,
                id="proxy-enabled",
                compact=True,
            )
            yield Checkbox(
                "auto port  (each launch picks a free port)",
                value=self._settings.auto_port,
                id="proxy-auto-port",
                compact=True,
            )
            yield Checkbox(
                "stop the old server after a hot swap",
                value=self._settings.stop_old_on_swap,
                id="proxy-stop-old",
                compact=True,
            )
            yield Label("routing", classes="dialog-label")
            yield FormSelect(
                [
                    ("by model, fallback to active", "model"),
                    ("active server only", "active"),
                ],
                value=self._settings.route,
                allow_blank=False,
                id="proxy-route",
            )
            yield Label("listen address and port", classes="dialog-label")
            with Horizontal(id="proxy-host-port"):
                yield Input(
                    value=self._settings.listen_host,
                    placeholder="127.0.0.1",
                    id="proxy-host",
                    compact=True,
                )
                yield Input(
                    value=str(self._settings.listen_port),
                    placeholder="8080",
                    id="proxy-port",
                    compact=True,
                )
            yield Static("", id="settings-error", classes="dialog-hint")
            yield Static(
                "↑↓/Tab — move · Enter/Space — change · Ctrl+S — save · Esc — cancel",
                classes="dialog-hint",
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.call_after_refresh(self._init)

    def _init(self) -> None:
        if not self.query("#proxy-enabled"):
            self.call_after_refresh(self._init)
            return
        self.query_one("#proxy-enabled", Checkbox).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "ok":
            self._save()
        elif event.button.id == "cancel":
            self.action_cancel()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id in ("proxy-host", "proxy-port"):
            self._save()

    def action_save(self) -> None:
        self._save()

    def _error(self, message: str) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#settings-error", Static).update(message)
        self.notify(message, severity="error")

    def _save(self) -> None:
        host = self.query_one("#proxy-host", Input).value.strip() or "127.0.0.1"
        raw_port = self.query_one("#proxy-port", Input).value.strip() or "8080"
        try:
            port = int(raw_port)
        except ValueError:
            self._error("Port must be a number")
            return
        if not 0 < port < 65536:
            self._error("Port must be between 1 and 65535")
            return
        route = self.query_one("#proxy-route", Select).value
        if route not in ("model", "active"):
            route = self._settings.route
        result = ProxySettings(
            enabled=self.query_one("#proxy-enabled", Checkbox).value,
            listen_host=host,
            listen_port=port,
            auto_port=self.query_one("#proxy-auto-port", Checkbox).value,
            route=str(route),
            stop_old_on_swap=self.query_one("#proxy-stop-old", Checkbox).value,
            startup_timeout=self._settings.startup_timeout,
        )
        self._close(result)

    def _close(self, result: ProxySettings | None) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(result)

    def action_cancel(self) -> None:
        self._close(None)
