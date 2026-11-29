import asyncio
import tempfile
from pathlib import Path

from textual.widgets import Input

from switcher.app import BuildForm, SwitcherApp


async def test_repeat_close(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm)
        form.query_one("#path", Input).value = str(tmp / "nope")
        await pilot.pause()
        form._close(None)
        form._close(None)
        form.action_cancel()
        form._submit()
        await pilot.press("enter")
        await pilot.pause()
        assert len(app.screen_stack) == 1, app.screen_stack
    print("repeat close ok")


async def test_cancel_button_twice(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        await pilot.click("#cancel")
        await pilot.click("#cancel")
        await pilot.pause()
        assert len(app.screen_stack) == 1
    print("double click cancel ok")


async def test_escape_after_enter(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1
    print("enter then escape ok")


async def test_profile_form_close(tmp: Path) -> None:
    from switcher.config import Build, Config

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="b", path=str(tmp))])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list").index = 0
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        form = app.screen
        form._close(None)
        form._close(None)
        await pilot.pause()
        assert len(app.screen_stack) == 1
    print("profile form close ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        asyncio.run(test_repeat_close(tmp))
        asyncio.run(test_cancel_button_twice(tmp))
        asyncio.run(test_escape_after_enter(tmp))
        asyncio.run(test_profile_form_close(tmp))
    print("all ok")
