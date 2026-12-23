"""A crash must not wipe the console tab, and scrolling up must stick.

The bug: an owned server that has just exited, but whose `_exited` flag has
not been set yet (the 1 s `_check_for_early_exit` tick), fell through to the
process scan, which found nothing. `_plan_consoles` skipped the build, so
`sync` deleted the tab and only whatever was drained afterwards survived --
typically just `[process exited with code -1073741819]`. The lines before it
were lost.
"""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.consoles import ConsolePanel  # noqa: E402
from switcher.runner import ServerProcess  # noqa: E402


async def test_crash_race_keeps_tab(tmp: Path) -> None:
    build = Build(
        name="crash",
        path=sys.executable,
        binary="python",
        profiles=[Profile(name="bad", port=18081)],
    )
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        key = "build:crash"
        panel.ensure(key, "crash")
        panel.append(key, ["$ starting crash / bad"])
        panel.append(key, ["boom: bad model", "[process exited with code 3]"])
        panel.select(key)
        await pilot.pause()

        # A server that has already exited, before `_exited` is noticed.
        server = ServerProcess(build, build.profiles[0])
        proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
        proc.wait(timeout=10)
        server.proc = proc
        app.server = server
        app.current_build = build
        app._starting = False
        app._exited = False
        app._build_status = {}

        # The process scan now finds nothing for this build.
        app._sync_consoles([], {})
        await pilot.pause()
        assert key in panel.tabs, f"tab wiped on crash: {list(panel.tabs)}"
        assert panel.tabs[key].lines == [
            "$ starting crash / bad",
            "boom: bad model",
            "[process exited with code 3]",
        ], panel.tabs[key].lines
        status = app._status_for(build)
        assert status is not None and status.exited, status
    print("crash race keeps tab ok")


async def test_append_does_not_yank_scrolled_view(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        key = "build:x"
        panel.ensure(key, "x")
        panel.append(key, [f"line {i}" for i in range(30)])
        panel.select(key)
        for _ in range(10):
            await pilot.pause()
            if panel._body().scroll_offset.y == panel._body().max_scroll_y:
                break
            await asyncio.sleep(0.05)
        body = panel._body()
        assert body.scroll_offset.y == body.max_scroll_y, (
            f"tab switch did not show the last line: {body.scroll_offset} "
            f"vs max {body.max_scroll_y}"
        )
        # Scroll up to read the older output.
        body.scroll_to(y=0, animate=False, immediate=True)
        await pilot.pause()
        assert body.scroll_offset.y == 0, body.scroll_offset
        panel.append(key, ["new line"])
        await pilot.pause()
        assert body.scroll_offset.y == 0, (
            f"new line yanked the view back to the end: {body.scroll_offset}"
        )
        assert panel.tabs[key].lines[-1] == "new line", panel.tabs[key].lines
    print("scroll up stays put ok")


async def main(tmp: Path) -> None:
    await test_crash_race_keeps_tab(tmp / "a")
    await test_append_does_not_yank_scrolled_view(tmp / "b")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
