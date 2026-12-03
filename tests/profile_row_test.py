"""Profile rows: same height as builds, started from the right-hand pane."""

import asyncio
import sys
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, ListView  # noqa: E402

from switcher.app import ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


def fake_build(tmp: Path) -> Build:
    script = "import time; print('up', flush=True); time.sleep(30)"
    return Build(
        name="fake",
        path=sys.executable,
        binary="python",
        tags=["llama.cpp", "win"],
        profiles=[
            Profile(name="p1", command=f'-c "{script}"', port=18080),
            Profile(name="p2", command=f'-c "{script}"', port=18081),
        ],
    )


async def wait_running(app: SwitcherApp, pilot) -> None:
    for _ in range(200):
        if app.server is not None and app.server.running:
            return
        await pilot.pause()
        await asyncio.sleep(0.02)
    raise AssertionError("server did not start")


async def wait_stopped(app: SwitcherApp, pilot) -> None:
    for _ in range(200):
        if app.server is None or not app.server.running:
            return
        await pilot.pause()
        await asyncio.sleep(0.02)


async def test_same_height_as_builds(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build_item = app.query_one("#build-list", ListView).children[0]
        profile_item = app.query_one("#profile-list", ListView).children[0]
        print("build:", build_item.size, "profile:", profile_item.size)
        assert profile_item.size.height == build_item.size.height == 2
        text = str(app.query_one(".profile-row").render())
        assert "\n" in text, text
        assert text.splitlines()[0].strip() == "p1", text
        assert ":18080" in text, text
    print("same height ok")


async def test_profile_rows_have_no_buttons(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        assert not app.query("#profile-list .profile-run")
        assert not app.query("#profile-list Button")
    print("profile rows without buttons ok")


async def test_detail_start_button_starts(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#profile-list", ListView).index = 1
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        assert app._selected_profile().name == "p2"
        detail.query_one("#detail-start", Button).press()
        await wait_running(app, pilot)
        assert app.server is not None and app.server.running
        assert app.server.profile.name == "p2", app.server.profile.name
        for _ in range(100):
            if detail.query_one("#detail-start", Button).disabled:
                break
            await pilot.pause()
            await asyncio.sleep(0.02)
        assert detail.query_one("#detail-start", Button).disabled
        assert not detail.query_one("#detail-stop", Button).disabled
        app.action_stop()
        await wait_stopped(app, pilot)
    print("detail start button ok")


async def test_enter_does_not_start(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list", ListView).focus()
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one("#profile-list", ListView).has_focus
        await pilot.press("enter")
        await pilot.pause()
        assert app.server is None, "Enter on a profile must not start it"
    print("enter only focuses ok")


async def main(tmp: Path) -> None:
    await test_same_height_as_builds(tmp / "a")
    await test_profile_rows_have_no_buttons(tmp / "b")
    await test_detail_start_button_starts(tmp / "c")
    await test_enter_does_not_start(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
