"""Keyboard navigation shared by modal forms and the profile editor.

One rule everywhere: Up/Down move to the previous/next field exactly like Tab,
and Enter/Space activate the focused control. `FormSelect` keeps a dropdown in
that scheme: closed, arrows move between fields; opened with Enter/Space, the
overlay takes the arrows for its options. `NavScroll` stops a scroll container
from swallowing Up/Down before its owner can move focus.
"""

from __future__ import annotations

from textual import events
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Button, OptionList, Select


class ArrowFormMixin:
    """Up/Down move focus through the screen's focus chain, wrapping around."""

    def on_key(self, event: events.Key) -> None:
        focused = self.app.focused
        if event.key == "space":
            if isinstance(focused, Button) and not focused.disabled:
                focused.press()
                event.stop()
                event.prevent_default()
            elif isinstance(focused, OptionList):
                focused.action_select()
                event.stop()
                event.prevent_default()
            return
        if event.key not in ("up", "down"):
            return
        if isinstance(focused, OptionList):
            return
        self.move_focus_by(-1 if event.key == "up" else 1)
        event.stop()
        event.prevent_default()

    def move_focus_by(self, step: int) -> None:
        chain = self.focus_chain
        if not chain:
            return
        current = self.app.focused
        if current in chain:
            target = chain[(chain.index(current) + step) % len(chain)]
        else:
            target = chain[0] if step > 0 else chain[-1]
        target.focus()


class FormSelect(Select):
    """A Select whose closed arrows move between fields instead of opening.

    Type-to-search is off by default: it consumes Space as text and leaves the
    dropdown without a consistent activation key. Arrows + Enter/Space cover it.
    """

    BINDINGS = [
        Binding("enter,space", "show_overlay", "Show menu", show=False),
        Binding("up", "move_up", show=False),
        Binding("down", "move_down", show=False),
    ]

    def __init__(self, options, *, type_to_search: bool = False, **kwargs) -> None:
        super().__init__(options, type_to_search=type_to_search, **kwargs)

    def action_move_up(self) -> None:
        self._move_focus(-1)

    def action_move_down(self) -> None:
        self._move_focus(1)

    def _move_focus(self, step: int) -> None:
        node = self.parent
        while node is not None:
            move = getattr(node, "move_focus_by", None)
            if callable(move):
                move(step)
                return
            node = node.parent
        move = getattr(self.screen, "move_focus_by", None)
        if callable(move):
            move(step)


class NavScroll(VerticalScroll):
    """A scroll container that leaves Up/Down to its owner for field focus."""

    BINDINGS = [
        binding for binding in VerticalScroll.BINDINGS if binding.key not in ("up", "down")
    ]
