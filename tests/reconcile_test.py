"""SelectableList.reconcile: idempotent rebuilds, no duplicate rows.

Regression for the double-row bug: `ListView.clear()` is asynchronous, so
`clear()` + `append()` in one tick left an old and a new set of rows on screen.
`reconcile` keeps its intent in `_sync_items`, so a rebuild reuses what is
already mounted and a second rebuild in the same tick adds nothing.
"""

import asyncio
import tempfile
from collections import Counter

import _isolate

_isolate.self_check()

from textual.widgets import Label, ListItem, ListView  # noqa: E402

from switcher.app import ALL_ROW_KEY, SelectableList, SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402


async def test_double_render_has_no_duplicates() -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[
            Build(name="strata-poly", path=r"C:\a", binary="strata-poly.exe"),
            Build(name="llama-b12977", path=r"C:\b", binary="llama-server.exe"),
        ]
    )
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        view = app.query_one("#build-list", ListView)
        app._render_build_list()
        app._render_build_list()  # same tick, no await: the original race
        await pilot.pause()
        keys = [getattr(c, "item_key", None) for c in view.children]
        dups = {k: n for k, n in Counter(k for k in keys if k).items() if n > 1}
        print("keys:", keys)
        assert not dups, dups
        assert keys == [ALL_ROW_KEY, "strata-poly", "llama-b12977"], keys
    print("double render ok")


async def test_reconcile_keeps_order_and_reuses() -> None:
    app = SwitcherApp()
    app.config = Config(builds=[Build(name="x", path=r"C:\x")])
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        view = app.query_one("#build-list", SelectableList)

        def factory(tag: str):
            def make() -> ListItem:
                it = ListItem(Label(tag))
                it.item_key = tag
                return it

            return make

        first = view.reconcile([("a", factory("A")), ("b", factory("B")), ("c", factory("C"))])
        await pilot.pause()
        ids_before = [id(i) for i in first]

        # Reorder and drop "c": "b" moves first, "a" stays, "c" removed.
        second = view.reconcile([("b", factory("B")), ("a", factory("A"))])
        await pilot.pause()
        keys = [getattr(c, "item_key", None) for c in view.children]
        print("keys after reorder:", keys, "ids-before:", ids_before)
        assert keys == ["B", "A"], keys
        # The reused rows are the same widgets (no remount).
        assert {id(i) for i in second} <= set(ids_before), "rows were remounted"
    print("reconcile order/reuse ok")


async def main() -> None:
    await test_double_render_has_no_duplicates()
    await test_reconcile_keeps_order_and_reuses()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory():
        asyncio.run(asyncio.wait_for(main(), timeout=120))
    print("all ok")
