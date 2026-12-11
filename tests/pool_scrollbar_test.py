"""ParamPool's scrollbar must track the real scroll offset.

The pool overrides `watch_scroll_y` to re-bind its window; without delegating to
the base watch the scrollbar thumb stayed at 0 ("the scrollbar doesn't show
where we are").
"""

import asyncio

import _isolate

_isolate.self_check()

from textual.app import App  # noqa: E402

from switcher.app import ParamPool  # noqa: E402


class PoolApp(App):
    CSS = """
    #detail-pool { height: 1fr; }
    #pool-top, #pool-bottom { height: 0; }
    .param-row { height: 1; }
    """

    def compose(self):
        yield ParamPool(id="detail-pool")


async def main() -> None:
    app = PoolApp()
    async with app.run_test(size=(80, 24)) as pilot:
        pool = app.query_one(ParamPool)
        await pilot.pause()
        pool.ensure_rows(pool.size.height)
        pool.set_total(274)
        pool.on_bind = lambda _offset: [setattr(r, "display", True) for r in pool.rows]
        pool.bind(0, force=True)
        await pilot.pause()

        bar = pool.vertical_scrollbar
        assert bar.window_virtual_size == 274, bar.window_virtual_size
        max_y = int(pool.max_scroll_y)
        for target in (0, 50, 120, max_y):
            pool.scroll_to(y=min(target, max_y), animate=False, immediate=True)
            await pilot.pause()
            await pilot.pause()
            print("y", pool.scroll_y, "thumb", bar.position)
            assert bar.position == pool.scroll_y, (bar.position, pool.scroll_y)
    print("param pool scrollbar tracks offset ok")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
