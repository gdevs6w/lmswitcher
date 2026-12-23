"""Reusable widgets: keyed list rows, parameter rows and the windowed pool."""

from __future__ import annotations

from dataclasses import replace

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Button, Input, Label, ListItem, ListView, Static

from ..flags import FlagSpec
from ..keynav import NavScroll
from ..spec import unquote
from .constants import POOL_ROWS
from .dialogs import PathPicker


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
        #: The rows this list intends to show, in order. Reconciling against this
        #: instead of `self.children` is what makes rebuilds race-free: `clear()`
        #: and `append()` only touch the DOM on the next tick, so two rebuilds in
        #: one tick used to leave a duplicate set of rows. Here the intent is
        #: tracked synchronously, so a second rebuild reuses what the first added.
        self._sync_items: list[ListItem] = []

    def reconcile(self, entries) -> list[ListItem]:
        """Make the rows match `entries` = [(key, factory)] without a teardown.

        Reuses an item when a row with the same key already exists, drops items
        whose key is gone, and mounts only genuinely new ones. Deciding by the
        remembered intent (`_sync_items`) rather than by `self.children` keeps a
        rebuild idempotent even when a previous `clear()` has not been pruned yet.
        """
        pools: dict[object, list[ListItem]] = {}
        for item in self._sync_items:
            pools.setdefault(getattr(item, "_sync_key", None), []).append(item)

        items: list[ListItem] = []
        for key, factory in entries:
            pool = pools.get(key) or []
            if pool:
                items.append(pool.pop(0))
            else:
                made = factory()
                made._sync_key = key  # type: ignore[attr-defined]
                items.append(made)

        # Every item we did not carry over is dropped exactly once.
        keep = {id(item) for item in items}
        for item in self._sync_items:
            if id(item) not in keep:
                item.remove()

        mounted = {id(item) for item in self._sync_items}
        for index in range(len(items) - 1, -1, -1):
            item = items[index]
            if id(item) in mounted:
                continue
            if index == len(items) - 1:
                self.mount(item)  # append at the end
            else:
                # Insert before the next row, which is already mounted (we walk
                # backwards), so ordering never depends on stale child counts.
                self.mount(item, before=items[index + 1])
            mounted.add(id(item))

        # Reused rows can keep their key but change position (a build that moved
        # into the running group, or the rows around a removed header). Enforce
        # relative order of every consecutive pair in `items`; removed rows are
        # still in `children` until their prune runs, so positions must be
        # compared per pair rather than against the raw child index.
        nodes = self._nodes
        for index in range(len(items) - 1, 0, -1):
            previous, following = items[index - 1], items[index]
            if previous not in nodes or following not in nodes:
                continue
            if nodes.index(previous) > nodes.index(following):
                self.move_child(previous, before=following)

        self._sync_items = items
        return items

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

class ParamRow(Horizontal):
    """One engine argument: a flag plus a type-aware editor."""

    BINDINGS = [
        # The per-row tools are not in the Tab chain (they are skipped in
        # `compose`); these keys keep them reachable while an input is focused.
        # Which of them the footer shows depends on the row; see
        # `_sync_tool_bindings`.
        Binding("ctrl+f", "toggle_favorite", "Favorite"),
        Binding("ctrl+p", "pick_path", "Pick path"),
    ]

    def _sync_tool_bindings(self) -> None:
        """Show only the shortcuts this row's editor actually has."""
        visible = {
            "toggle_favorite": not self._setting,
            "pick_path": self._takes_path(),
        }
        changed = False
        for key, bindings in self._bindings.key_to_bindings.items():
            updated = [
                replace(binding, show=visible[binding.action]) for binding in bindings
            ]
            if updated != list(bindings):
                self._bindings.key_to_bindings[key] = updated
                changed = True
        if changed:
            self.refresh_bindings()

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
        self._sync_tool_bindings()

    def _title(self) -> str:
        """The label text: just the flag; help lives on hover in the help row."""
        return self.flag if self._setting else f"--{self.flag}"

    def compose(self) -> ComposeResult:
        self._name_label = Label(self._title(), classes="param-name")
        yield self._name_label
        if not self._setting:
            # The star lives in a fixed-width column of its own, so hovering a
            # row never shifts the input next to it.
            self._fav_button = Button(
                "★" if self._favorite else "☆",
                classes="param-fav",
            )
            # Button ignores a click while its press animation runs (0.2 s),
            # so a quick second click on the star silently did nothing.
            self._fav_button.active_effect_duration = 0
            # Keyboard navigation must not stop on per-row tools: Tab goes from
            # one parameter's input straight to the next. The mouse still clicks
            # the star and the picker.
            self._fav_button.can_focus = False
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
        # Mounted for every row (the pool re-binds rows), shown only when the
        # flag's declared type is a path: int/float/bool have nothing to browse.
        self._pick_button = Button("…", classes="param-pick")
        self._pick_button.active_effect_duration = 0
        self._pick_button.can_focus = False
        self._pick_button.display = self._takes_path()
        yield self._pick_button
        self._refresh_tools()

    def _takes_path(self) -> bool:
        return self.spec.kind == "value" and self.spec.value_type == "path"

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
            desc = self.help_text or raw
            text.append(desc, style="dim")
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
        if self._pick_button is not None:
            self._pick_button.display = self._takes_path()
        self._sync_tool_bindings()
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

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._pick_button is None or event.button is not self._pick_button:
            return
        event.stop()
        current = self._typed_value()
        models = getattr(self.app, "models", [])
        config = getattr(self.app, "config", None)
        folders = list(getattr(config, "model_dirs", []))
        self.app.push_screen(PathPicker(current, models, folders), self._use_path)

    def action_toggle_favorite(self) -> None:
        if self._fav_button is not None:
            self._fav_button.press()

    def action_pick_path(self) -> None:
        if self._pick_button is not None and self._pick_button.display:
            self._pick_button.press()

    def _use_path(self, path: str | None) -> None:
        if not path or self._input is None:
            return
        self._input.value = path
        self._input.focus()

class ParamPool(NavScroll):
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

    def ensure_rows(self, minimum: int = 0) -> None:
        """Create the row window (growable) and mount the missing rows.

        Grows when the visible pane is taller than the default window, so a tall
        terminal can still cover its viewport with mounted rows.
        """
        target = max(POOL_ROWS, minimum)
        if target > self.window_size:
            self.window_size = target
        if self.bottom is None:
            return
        self._built = True
        missing = self.window_size - len(self.rows)
        if missing <= 0:
            return
        new = [ParamRow("", FlagSpec(name=""), None) for _ in range(missing)]
        for row in new:
            row.display = False
        with self.app.batch_update():
            self.mount_all(new, before=self.bottom)
        self.rows.extend(new)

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
        # Keep the scrollbar thumb in step with the offset. This override hides
        # the base one, and without the super call the thumb was stuck at 0 even
        # though the window re-bound correctly -- "the scrollbar doesn't show
        # where we are".
        super().watch_scroll_y(old_value, new_value)
        if self._binding or not self.total:
            return
        viewport = max(1, self.size.height)
        if viewport > self.window_size:
            self.ensure_rows(viewport)
        if not self.rows:
            return
        window = min(self.window_size, self.total)
        if window >= self.total:
            return  # the whole list is mounted; offsets do not matter
        y = int(new_value)
        top = self.window_offset
        # Keep the viewport inside the mounted rows [top, top + window). The old
        # rule only re-bound after half a window, so scrolling back up past the
        # offset left the top of the viewport over the spacer: blank lines and
        # missing flags. Re-bind whenever the viewport would leave the window.
        if top <= y and y + viewport <= top + window:
            return
        # Re-center with headroom on both sides, so the next scroll direction
        # does not immediately need another re-bind.
        span = max(1, window - viewport)
        offset = y - span // 2
        offset = max(0, min(offset, max(0, self.total - window)))
        # Guarantee coverage even when rounding put the window in the wrong spot.
        offset = min(offset, y)
        if y + viewport > offset + window:
            offset = max(0, y + viewport - window)
        with self.app.batch_update():
            self.bind(offset)

    def scroll_to_index(self, index: int) -> None:
        """Bring a given row into the window (used when a row is revealed)."""
        window = min(self.window_size, self.total)
        if index < self.window_offset or index >= self.window_offset + window:
            self.scroll_to(y=max(0, index - window // 2), animate=False, immediate=True)
