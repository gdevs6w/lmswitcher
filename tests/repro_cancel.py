import asyncio
import tempfile
from pathlib import Path

from textual.widgets import Input

from switcher.app import BuildForm, SwitcherApp


async def repro_click_cancel(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        print("screen:", app.screen, "stack:", len(app.screen_stack))
        assert isinstance(app.screen, BuildForm)
        await pilot.click("#cancel")
        await pilot.pause()
        print("after cancel screen:", app.screen, "stack:", len(app.screen_stack))


async def repro_escape(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        print("after escape screen:", app.screen, "stack:", len(app.screen_stack))


async def repro_double_enter(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        app.screen.query_one("#path", Input).value = str(tmp / "missing")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.click("#cancel")
        await pilot.pause()
        print("after enter+cancel screen:", app.screen)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        for fn in (repro_click_cancel, repro_escape, repro_double_enter):
            try:
                asyncio.run(fn(Path(d)))
                print(fn.__name__, "OK")
            except Exception as exc:
                print(fn.__name__, "FAILED:", type(exc).__name__, exc)
