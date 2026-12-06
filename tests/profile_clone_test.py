"""Cloning a profile: a copy is added, the original stays untouched."""

import asyncio
import sys
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, ListView  # noqa: E402

from switcher.app import ProfileForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402

SCRIPT = "import time; print('up', flush=True); time.sleep(30)"


def fake_build(name: str = "fake") -> Build:
    return Build(
        name=name,
        path=sys.executable,
        binary="python",
        profiles=[
            Profile(name="p1", command=f'-c "{SCRIPT}"', port=18080),
            Profile(name="p2", command=f'-c "{SCRIPT}"', port=18081),
        ],
    )


async def make_app(pilot) -> SwitcherApp:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    await pilot.pause()
    app._reload_builds()
    await pilot.pause()
    return app


async def wait_screen(pilot, app: SwitcherApp) -> ProfileForm:
    """Wait until the clone form is mounted and prefilled."""
    for _ in range(200):
        await pilot.pause()
        await asyncio.sleep(0.02)
        screen = app.screen
        if (
            isinstance(screen, ProfileForm)
            and screen.is_mounted
            and screen.query_one("#name", Input).value
        ):
            return screen
    raise AssertionError("clone form never appeared prefilled")


def select_profile(app: SwitcherApp, index: int) -> None:
    view = app.query_one("#profile-list", ListView)
    view.focus()
    view.index = index


async def test_clone_appends_copy_and_keeps_original(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]
        original = build.profiles[0]

        select_profile(app, 0)
        await pilot.pause()

        app.action_clone_profile()
        form = await wait_screen(pilot, app)
        assert form._clone is True, "form must be in clone mode"
        # Prefilled with the clone's own values, not the original's name.
        assert form.query_one("#name", Input).value == "p1 copy"
        assert "time.sleep(30)" in form.query_one("#command", Input).value
        assert form.query_one("#port", Input).value == "18080"

        form._submit()
        for _ in range(200):
            if len(build.profiles) == 3:
                break
            await pilot.pause()
            await asyncio.sleep(0.02)

        names = [p.name for p in build.profiles]
        print("profiles after clone:", names)
        assert names == ["p1", "p2", "p1 copy"], names
        # The original is byte-for-byte the same profile object content.
        assert build.profiles[0] is original
        assert original.name == "p1"
        assert original.port == 18080
        clone = build.profiles[2]
        assert clone is not original
        assert clone.command == original.command
        assert clone.port == original.port
    print("clone appends copy ok")


async def test_clone_name_is_unique(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]

        # First clone of p1 -> "p1 copy".
        select_profile(app, 0)
        await pilot.pause()
        app.action_clone_profile()
        form = await wait_screen(pilot, app)
        form._submit()
        for _ in range(200):
            if len(build.profiles) == 3:
                break
            await pilot.pause()
            await asyncio.sleep(0.02)

        # Second clone of p1 -> "p1 copy 2", no collision.
        select_profile(app, 0)
        await pilot.pause()
        app.action_clone_profile()
        form = await wait_screen(pilot, app)
        assert form.query_one("#name", Input).value == "p1 copy 2"
        form._submit()
        for _ in range(200):
            if len(build.profiles) == 4:
                break
            await pilot.pause()
            await asyncio.sleep(0.02)
        names = [p.name for p in build.profiles]
        print("profiles after two clones:", names)
        assert names == ["p1", "p2", "p1 copy", "p1 copy 2"], names
    print("clone name uniqueness ok")


async def test_clone_cancel_changes_nothing(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]

        select_profile(app, 0)
        await pilot.pause()
        app.action_clone_profile()
        form = await wait_screen(pilot, app)
        form._close(None)
        for _ in range(50):
            await pilot.pause()
            await asyncio.sleep(0.02)
        names = [p.name for p in build.profiles]
        assert names == ["p1", "p2"], names
    print("clone cancel ok")


async def test_clone_button_opens_clone_form(tmp: Path) -> None:
    from textual.widgets import Button  # noqa: E402

    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#clone-profile", Button).press()
        form = await wait_screen(pilot, app)
        assert form._clone is True
        form._close(None)
        await pilot.pause()
    print("clone button ok")


async def main(tmp: Path) -> None:
    await test_clone_appends_copy_and_keeps_original(tmp / "a")
    await test_clone_name_is_unique(tmp / "b")
    await test_clone_cancel_changes_nothing(tmp / "c")
    await test_clone_button_opens_clone_form(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=240))
    print("all ok")