"""The right-hand profile editor and parameter command preview."""

from __future__ import annotations

import contextlib
from dataclasses import replace

from rich.markup import escape
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Input, Label, OptionList, Select, Static, TextArea

from ..config import Build, Profile, save_config
from ..engines import describe_config, find_configs, find_launcher_for
from ..flags import FlagSpec
from ..keynav import FormSelect, NavScroll
from ..param_model import (
    profile_identity as _profile_key,
)
from ..param_model import (
    row_tokens as _row_tokens,
)
from ..param_model import (
    values_from as _values_from,
)
from ..processes import profile_port
from ..runner import build_argv, plan, preview_engine_for, resolve_engine_spec
from ..spec import LaunchSpec, iter_flags, join_command, resolve, split_command
from .constants import FILL_BATCH, FILL_SYNC_LIMIT, POOL_MIN_ROWS
from .widgets import ParamPool, ParamRow


class ProfileDetail(Vertical):
    """Right pane: actions, live state, and typed profile arguments."""

    def __init__(self, **kwargs) -> None:
        super().__init__(id="detail", **kwargs)
        self._build: Build | None = None
        self._profile: Profile | None = None
        #: Build names last placed into the `detail-build` picker.
        self._build_options: tuple[str, ...] = ()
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
        #: Current parameter filter text (matches flag, aliases and help).
        self._param_query = ""
        self._filter_timer = None

    def _filter_active(self) -> bool:
        return bool(self._param_query.strip())

    def _matches_param(self, name: str, spec: FlagSpec, help_text: str = "") -> bool:
        needle = self._param_query.strip().lower()
        if not needle:
            return True
        parts = [
            name,
            f"--{name}",
            *spec.aliases,
            spec.help or "",
            spec.raw_help or "",
            help_text or "",
        ]
        return any(needle in str(part).lower() for part in parts if part)

    def focus_param_filter(self) -> None:
        self.query_one("#detail-param-filter", Input).focus()

    def has_param_filter(self) -> bool:
        return self._filter_active()

    def clear_param_filter(self) -> None:
        """Clear the parameter query and return focus to the first match."""
        if self._filter_timer is not None:
            self._filter_timer.stop()
            self._filter_timer = None
        self._param_query = ""
        with contextlib.suppress(NoMatches):
            self.query_one("#detail-param-filter", Input).value = ""
        self._apply_collapse()
        if self._param_count():
            self._focus_param(0)
        else:
            self.query_one("#detail-param-filter", Input).focus()

    def _apply_param_filter(self) -> None:
        self._filter_timer = None
        self._cancel_fill()
        self._apply_collapse()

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
        with Horizontal(id="detail-build-row"):
            yield Label("build", classes="detail-label", id="detail-build-label")
            yield FormSelect([], id="detail-build", allow_blank=True, compact=True)
        with Vertical(id="detail-config-box"):
            yield Label("run config", classes="detail-label")
            yield FormSelect(
                [], prompt="select run config", id="detail-config", allow_blank=True
            )
        with Horizontal(id="detail-param-header"):
            yield Label("parameters", classes="detail-label")
            yield Button("sort: parsed", id="detail-sort")
            yield Button("collapse", id="detail-toggle")
        yield Input(
            placeholder="filter parameters",
            id="detail-param-filter",
            compact=True,
        )
        # Two ways to show the same flags: a plain scroll mounts every row (small
        # engines, exact scrolling), the pool mounts a fixed window and re-binds
        # it (big engines, no mount storm). Exactly one is shown at a time.
        yield NavScroll(id="detail-params")
        yield ParamPool(id="detail-pool")
        yield Static("", id="detail-help")
        with Horizontal(id="detail-add-row"):
            yield FormSelect(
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
        # Arrows belong to the fields, not to scrolling these containers.
        self.query_one("#detail-params", VerticalScroll).can_focus = False
        self.query_one(ParamPool).can_focus = False

    def _owns_focus(self, widget) -> bool:
        return widget is self or self in widget.ancestors

    @staticmethod
    def _row_of(widget) -> ParamRow | None:
        node = widget
        while node is not None:
            if isinstance(node, ParamRow):
                return node
            node = node.parent
        return None

    @staticmethod
    def _shown(widget) -> bool:
        node = widget
        while node is not None:
            if not node.display:
                return False
            node = node.parent
        return True

    def _controls(self, ids: tuple[str, ...]) -> list:
        controls = []
        for widget_id in ids:
            with contextlib.suppress(NoMatches):
                widget = self.query_one(f"#{widget_id}")
                if widget.can_focus and not widget.disabled and self._shown(widget):
                    controls.append(widget)
        return controls

    def _controls_before_params(self) -> list:
        return self._controls(
            (
                "detail-start",
                "detail-stop",
                "detail-name",
                "detail-build",
                "detail-config",
                "detail-sort",
                "detail-toggle",
                "detail-param-filter",
            )
        )

    def _controls_after_params(self) -> list:
        return self._controls(
            ("detail-add", "detail-add-btn", "detail-copy", "detail-command", "detail-apply")
        )

    def _param_count(self) -> int:
        if self._pool_active:
            return len(self._desired)
        return sum(1 for row in self._rows if row.display)

    def _param_position(self, row: ParamRow) -> int | None:
        if self._pool_active:
            pool = self._pool()
            if row in pool.rows:
                return pool.window_offset + pool.rows.index(row)
            return None
        visible = [candidate for candidate in self._rows if candidate.display]
        return visible.index(row) if row in visible else None

    def _focus_param(self, index: int) -> None:
        if self._pool_active:
            pool = self._pool()
            if not self._desired:
                return
            index = max(0, min(index, len(self._desired) - 1))
            viewport = max(1, pool.size.height)
            if viewport > pool.window_size:
                pool.ensure_rows(viewport)
            window = min(pool.window_size, pool.total)
            offset = pool.window_offset
            if not (offset <= index < offset + window):
                offset = max(0, min(index - window // 2, max(0, pool.total - window)))
                pool.bind(offset)
            # Keep the viewport inside the bound window, with the target row in
            # it. Focusing with scroll_visible=False matters: the default scroll
            # would move the window and re-bind a different flag under the focus.
            y = max(offset, min(index - viewport // 2, offset + max(0, window - viewport)))
            pool.scroll_to(y=y, animate=False, immediate=True)
            row = pool.rows[index - pool.window_offset]
            if row._input is not None:
                row._input.focus(scroll_visible=False)
            return
        rows = [candidate for candidate in self._rows if candidate.display]
        if not rows:
            return
        index = max(0, min(index, len(rows) - 1))
        row = rows[index]
        if row._input is not None:
            row._input.focus()

    def on_key(self, event: events.Key) -> None:
        if event.key not in ("up", "down"):
            return
        focused = self.app.focused
        if focused is None or not self._owns_focus(focused):
            return
        if isinstance(focused, (TextArea, OptionList)):
            return
        self.move_focus_by(-1 if event.key == "up" else 1)
        event.stop()
        event.prevent_default()

    def move_focus_by(self, step: int) -> None:
        focused = self.app.focused
        if focused is None:
            return
        row = self._row_of(focused)
        if row is not None:
            position = self._param_position(row)
            if position is None:
                return
            target = position + step
            if 0 <= target < self._param_count():
                self._focus_param(target)
                return
            controls = (
                self._controls_before_params()
                if step < 0
                else self._controls_after_params()
            )
            if controls:
                (controls[-1] if step < 0 else controls[0]).focus()
                return
            if self._param_count():
                self._focus_param(target % self._param_count())
            return
        before = self._controls_before_params()
        after = self._controls_after_params()
        if focused in before:
            index = before.index(focused) + step
            if 0 <= index < len(before):
                before[index].focus()
                return
            if index < 0:
                if after:
                    after[-1].focus()
                elif self._param_count():
                    self._focus_param(self._param_count() - 1)
                return
            if self._param_count():
                self._focus_param(0)
            elif after:
                after[0].focus()
            elif before:
                before[0].focus()
            return
        if focused in after:
            index = after.index(focused) + step
            if 0 <= index < len(after):
                after[index].focus()
                return
            if index < 0:
                if self._param_count():
                    self._focus_param(self._param_count() - 1)
                elif before:
                    before[-1].focus()
                return
            if before:
                before[0].focus()
            elif self._param_count():
                self._focus_param(0)
            return
        if before:
            before[0].focus()
        elif self._param_count():
            self._focus_param(0 if step > 0 else self._param_count() - 1)

    def clear_caches(self) -> None:
        """Drop per-build lookups after the config/build list changes."""
        self._engine_cache.clear()
        self._spec_cache.clear()
        self._config_options.clear()
        self._uses_wrapper.clear()
        self._all_params = []

    def load(
        self,
        build: Build | None,
        profile: Profile | None,
        *,
        preview: bool = False,
    ) -> None:
        self._cancel_fill()
        if self._filter_timer is not None:
            self._filter_timer.stop()
            self._filter_timer = None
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
        build_select = self.query_one("#detail-build", Select)
        names = tuple(build.name for build in self.app.config.builds)
        if names != self._build_options:
            self._build_options = names
            build_select.set_options([(name, name) for name in names])
        build_select.value = build.name if build is not None else Select.NULL
        add_select = self.query_one("#detail-add", Select)
        add_select.set_options([])
        add_select.clear()
        self._add_options_sig = None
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

        if build.name in self._spec_cache:
            spec = self._spec_cache[build.name]
        else:
            spec = resolve_engine_spec(build)
            self._spec_cache[build.name] = spec
        if build.name in self._engine_cache:
            engine = self._engine_cache[build.name]
            args = resolve(split_command(profile.command), engine=engine).args
        elif preview:
            # First paint must not wait for a fresh `--help`/`--version` probe:
            # show the engine's seed flags immediately, the app fills the full
            # parsed set from a worker via `_prepare_detail`.
            engine = preview_engine_for(build)
            self._engine_cache[build.name] = engine
            args = resolve(split_command(profile.command), engine=engine).args
        else:
            engine, launch = plan(build, profile)
            self._engine_cache[build.name] = engine
            args = launch.args if launch is not None else split_command(profile.command)
        engine_key = engine.family if engine is not None else None
        self._engine = engine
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
        port_value = values.get("port") or str(profile.port or profile_port(profile) or "")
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

    def has_unsaved_edits(self) -> bool:
        """True when the user has touched a field since it was loaded."""
        if self._profile is None:
            return False
        try:
            name = self.query_one("#detail-name", Input).value
        except NoMatches:
            return False
        if name != self._profile.name:
            return True
        if self._extra:
            return True
        for row in self._rows:
            if not row.display or row._input is None:
                continue
            if row._input.value.strip() != self._current.get(row.flag, ""):
                return True
        return False

    @property
    def visible_flags(self) -> list[str]:
        """Flags the pane is showing right now (collapsed hides empty rows)."""
        if self._pool_active:
            pool = self._pool()
            return [row.flag for row in pool.rows if row.display]
        return [row.flag for row in self._rows if row.display]

    @staticmethod
    def _values_from(desired: list[tuple[str, FlagSpec, str | None, bool, bool]]) -> dict[str, str]:
        """The value every desired flag starts with, in editor-display form."""
        return _values_from(desired)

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
        if self._filter_active():
            return [
                item
                for item in self._desired
                if item[0] not in self._row_map
                and self._matches_param(item[0], item[1])
            ]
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
        filter_active = self._filter_active()
        if self._pool_active or (self._collapsed and not filter_active) or not self.is_attached:
            return
        with self.app.batch_update():
            more = self._materialize(expanded=True, limit=FILL_BATCH)
            self._reorder_rows()
            for row in self._rows:
                if filter_active:
                    row.display = self._matches_param(row.flag, row.spec, row.help_text)
                else:
                    row.display = True
            self._update_gap()
        if more:
            self._fill_timer = self.set_timer(0.01, self._fill_more)
        else:
            self.call_after_refresh(self._refresh_add_options)

    def _apply_collapse(self) -> None:
        self._cancel_fill()
        favorites = self._favorite_names()
        filter_active = self._filter_active()
        expanded = not self._collapsed or filter_active
        button = self.query_one("#detail-toggle", Button)
        button.label = "expand" if self._collapsed else "collapse"
        # Expanding a real engine (llama.cpp ~270 flags) is where mounting a row
        # per flag cost ~1.7 s. Above the threshold, show a fixed window of rows
        # and re-bind it on scroll instead of mounting hundreds of widgets.
        if (
            expanded
            and not filter_active
            and len(self._desired) >= POOL_MIN_ROWS
            and self._engine is not None
        ):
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
                if filter_active:
                    row.display = self._matches_param(row.flag, row.spec, row.help_text)
                else:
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
        pool.ensure_rows(pool.size.height)
        pool.on_bind = self._bind_pool
        pool.set_total(len(self._desired))
        # A reused pool keeps its old scroll offset; a switch starts at the top,
        # and leaving the scroll where it was would put the viewport over a spacer.
        if self._pool_offset == 0:
            pool.scroll_to(y=0, animate=False, immediate=True)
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
        if event.input.id == "detail-param-filter":
            self._param_query = event.value
            if self._filter_timer is not None:
                self._filter_timer.stop()
            self._filter_timer = self.set_timer(0.08, self._apply_param_filter)
            return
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

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "detail-param-filter":
            return
        event.stop()
        if self._param_count():
            self._focus_param(0)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "detail-build":
            return
        self._move_profile(event.value)

    def _move_profile(self, target_name: object) -> None:
        """Move the edited profile to another build, refusing unsafe moves."""
        build = self._build
        profile = self._profile
        if build is None or profile is None or not isinstance(target_name, str):
            return
        if target_name == build.name:
            return
        app = self.app
        target = next(
            (other for other in app.config.builds if other.name == target_name), None
        )
        select = self.query_one("#detail-build", Select)
        if target is None:
            select.value = build.name
            return
        if app._profile_running(build, profile):
            self.notify(f"Stop {profile.name} before moving it", severity="error")
            select.value = build.name
            return
        if any(other.name == profile.name for other in target.profiles):
            self.notify(
                f"{target.name} already has a profile named {profile.name}",
                severity="error",
            )
            select.value = build.name
            return
        build.profiles.remove(profile)
        target.profiles.append(profile)
        app._profile_selection[target.name] = _profile_key(profile)
        app._profile_selection.pop(build.name, None)
        self._build = target
        save_config(app.config)
        app._pending_build_select = target.name
        app._reload_builds()
        self.notify(f"Moved {profile.name} to {target.name}")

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
        name = self.query_one("#detail-name", Input).value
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
                self.notify("Select a run config first", severity="error")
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
