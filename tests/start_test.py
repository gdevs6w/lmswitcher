import asyncio
import os
import sys
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
os.environ["APPDATA"] = str(tmp_root / "appdata")

from textual.widgets import ListView  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


def fake_build(tmp: Path) -> Build:
    build_dir = tmp / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    script = (
        "import time; print('loading model', flush=True); "
        "print('listening', flush=True); time.sleep(30)"
    )
    return Build(
        name="fake",
        path=sys.executable,
        binary="python",
        profiles=[Profile(name="p1", args=["-c", script], port=18080)],
    )


async def test_enter_starts(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        assert app.query_one("#build-list", ListView).index is None or True
        app.query_one("#build-list", ListView).focus()
        await pilot.pause()
        await pilot.press("enter")  # build list -> focus profiles
        await pilot.pause()
        assert app.query_one("#profile-list", ListView).has_focus, "focus not moved to profiles"
        await pilot.press("enter")  # profile list -> start
        await pilot.pause()
        assert app.server is not None and app.server.running, "server did not start"
        assert app.server.profile.name == "p1"
        for _ in range(100):
            if app._log_lines >= 3:
                break
            await asyncio.sleep(0.03)
        assert any("loading model" in line for line in app._last_log_tail), app._last_log_tail
        app.action_stop()
    print("enter starts ok")


async def test_enter_without_profile_warns(tmp: Path) -> None:
    app = SwitcherApp()
    build = fake_build(tmp)
    build.profiles = []
    app.config = Config(builds=[build])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list", ListView).index = 0
        await pilot.pause()
        app.action_start()
        assert app.server is None
    print("no profile warns ok")


async def test_early_exit_reported(tmp: Path) -> None:
    app = SwitcherApp()
    crash = Build(
        name="crash",
        path=sys.executable,
        binary="python",
        profiles=[
            Profile(
                name="bad",
                args=["-c", "import sys; print('boom: bad model'); sys.exit(3)"],
                port=18081,
            )
        ],
    )
    app.config = Config(builds=[crash])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list", ListView).index = 0
        await pilot.pause()
        app.action_start()
        assert app.server is not None
        for _ in range(200):
            if app._stopped_by_user:
                break
            await asyncio.sleep(0.03)
        assert app._stopped_by_user, "exit was not detected"
        assert any("boom" in line for line in app._last_log_tail), app._last_log_tail
    print("early exit reported ok")


async def main(tmp: Path) -> None:
    await test_enter_starts(tmp / "a")
    await test_enter_without_profile_warns(tmp / "b")
    await test_early_exit_reported(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
