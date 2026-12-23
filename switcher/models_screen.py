from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, RichLog, Static, Tree

from .drop import parse_dropped_paths
from .formatting import plural
from .keynav import ArrowFormMixin
from .models import ModelFile, human_size, scan_all


class ModelsScreen(ArrowFormMixin, ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("a", "add_dir", "Add folder"),
        Binding("r", "rescan", "Rescan"),
        Binding("d", "remove_dir", "Remove folder"),
    ]

    CSS = """
    #drop-zone {
        height: 3; content-align: center middle; color: $text-muted;
        border: dashed #5a5a5a;
    }
    #drop-zone.-active { border: solid $accent; color: $text; }
    #dir-input { margin-top: 1; }
    #models-log { height: 4; color: $text-muted; }
    """

    def __init__(self, config, on_change) -> None:
        super().__init__()
        self.config = config
        self.on_change = on_change
        self.models: list[ModelFile] = []
        self._dirs: list[str] = list(config.model_dirs)
        self._done = False

    def compose(self) -> ComposeResult:
        with Vertical(id="models-box", classes="dialog dialog-wide"):
            yield Label("model folders", id="models-title", classes="dialog-title")
            yield Tree("models", id="model-tree")
            yield Static(
                "drop folders or .gguf files here, or type a path below",
                id="drop-zone",
            )
            yield Input(
                placeholder="path to a folder (Enter to add)",
                id="dir-input",
                compact=True,
            )
            yield RichLog(id="models-log", wrap=True, markup=False)
            yield Static(
                "↑↓/Tab — move · Enter — open · a — add folder · r — rescan · "
                "d — remove folder · Esc — close",
                classes="dialog-hint",
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Close", id="close")

    def on_mount(self) -> None:
        self.call_after_refresh(self._init)

    def _init(self) -> None:
        tree = self.query_one("#model-tree", Tree)
        tree.root.expand()
        self._log(f"{plural(len(self._dirs), 'folder')} tracked")
        self.rescan()
        self.query_one("#dir-input", Input).focus()

    def _log(self, text: str) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#models-log", RichLog).write(text)

    def _set_dirs(self, dirs: list[str]) -> None:
        self._dirs = dirs
        self.config.model_dirs = dirs
        self.on_change()

    def action_add_dir(self) -> None:
        self.query_one("#dir-input", Input).focus()

    def action_rescan(self) -> None:
        self.rescan(force=True)

    def action_remove_dir(self) -> None:
        tree = self.query_one("#model-tree", Tree)
        node = tree.cursor_node
        while node is not None and getattr(node.data, "kind", None) != "root":
            node = node.parent
        if node is None or node.data is None:
            self.notify("Select a folder in the tree first", severity="warning")
            return
        root = node.data.path
        if root not in self._dirs:
            return
        self._set_dirs([d for d in self._dirs if d != root])
        self.notify(f"Removed {root}")
        self.rescan(force=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "dir-input":
            return
        raw = event.value.strip()
        if not raw:
            return
        self._add_paths(parse_dropped_paths(raw))
        event.input.value = ""

    def on_paste(self, event) -> None:
        paths = parse_dropped_paths(event.text)
        if not paths:
            return
        event.stop()
        zone = self.query_one("#drop-zone", Static)
        zone.add_class("-active")
        self.set_timer(0.6, lambda: zone.remove_class("-active"))
        self._add_paths(paths)

    def _add_paths(self, paths: list[Path]) -> None:
        added = 0
        tracked = {
            os.path.normcase(str(Path(d).resolve()))
            for d in self._dirs
            if Path(d).exists()
        }
        for path in paths:
            target = path if path.is_dir() else path.parent
            if not target.is_dir():
                self._log(f"✗ not a folder: {path}")
                continue
            resolved = os.path.normcase(str(target.resolve()))
            text = str(target)
            if resolved in tracked:
                self._log(f"· already tracked: {text}")
                continue
            tracked.add(resolved)
            self._dirs.append(text)
            added += 1
            self._log(f"✓ added: {text}")
        if added:
            self._set_dirs(self._dirs)
            self.rescan(force=True)

    @work(exclusive=True, group="scan")
    async def rescan(self, force: bool = False) -> None:
        models = await asyncio.to_thread(scan_all, list(self._dirs), force=force)
        self.models = models
        self._render_tree(models)
        self._log(f"{plural(len(models), 'model')} found")

    def _render_tree(self, models: list[ModelFile]) -> None:
        tree = self.query_one("#model-tree", Tree)
        tree.clear()
        tree.root.label = f"models  ({len(models)})"
        tree.root.data = _NodeData("root", None)
        tree.root.expand()

        by_root: dict[str, list[ModelFile]] = {}
        for model in models:
            by_root.setdefault(model.root, []).append(model)

        for root in self._dirs:
            files = by_root.get(root, [])
            label = f"{Path(root).name or root}  ({len(files)})"
            root_node = tree.root.add(label, data=_NodeData("root_dir", root), expand=bool(files))
            folders: dict[str, object] = {}
            for model in files:
                parts = Path(model.rel).parts
                parent = root_node
                for depth in range(len(parts) - 1):
                    key = str(Path(*parts[: depth + 1]))
                    if key not in folders:
                        folders[key] = parent.add(parts[depth], data=_NodeData("dir", None))
                    parent = folders[key]
                parent.add_leaf(
                    f"{model.name}  ({human_size(model.size)})",
                    data=_NodeData("model", model.path),
                )

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        data = event.node.data
        if data is None:
            return
        if data.kind == "model":
            self.app.copy_to_clipboard(data.path)
            self.notify(f"Copied path: {data.path}")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close":
            self.action_close()

    def action_close(self) -> None:
        if self._done or not self.is_attached:
            return
        self._done = True
        self.dismiss(None)


class _NodeData:
    __slots__ = ("kind", "path")

    def __init__(self, kind: str, path: str | None) -> None:
        self.kind = kind
        self.path = path
