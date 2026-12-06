"""Launching must not freeze the UI: feedback appears before the spawn finishes."""

import asyncio
import sys
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()


from switcher import runner  # noqa: E402
from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.consoles import ConsolePanel  # noqa: E402


def slow_build(tmp: Path) -> Build:
    script = "import time; print('up', flush=True); time.sleep(30)"
    return Build(
        name="slow",
        path=sys.executable,
        binary="python",
        profiles=[Profile(name="p1", command=f'-c "{script}"', port=18090)],
    )


async def test_ui_alive_while_spawning(tmp: Path) -> None:
    original = runner.ServerProcess.start
    delay = 1.5

    def slow_start(self):
        time.sleep(delay)
        return original(self)

    runner.ServerProcess.start = slow_start
    try:
        app = SwitcherApp()
        app.config = Config(builds=[slow_build(tmp)])
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app._reload_builds()
            await pilot.pause()

            t0 = time.perf_counter()
            app.action_start()
            # Control returns to the event loop immediately.
            assert time.perf_counter() - t0 < 0.5, "action_start blocked the UI"

            await pilot.pause()
            panel = app.query_one(ConsolePanel)
            tab = panel.tabs[f"build:{app.current_build.name}"]
            print("tab caption during spawn:", tab.tab_text())
            # The tab's dot is the build pane's dot: alive, not healthy yet.
            assert "●" in tab.tab_text(), tab.tab_text()
            assert "○" not in tab.tab_text(), tab.tab_text()
            # The UI still processes input while the spawn thread works.
            t0 = time.perf_counter()
            await pilot.press("tab")
            assert time.perf_counter() - t0 < 0.5, "UI frozen during spawn"
            assert time.perf_counter() - t0 < delay
            assert app.server is not None, "server object should exist right away"

            for _ in range(200):
                if app.server is not None and app.server.running:
                    break
                await asyncio.sleep(0.02)
            assert app.server is not None and app.server.running, "never started"
            app.action_stop()
            for _ in range(200):
                if app.server is None or not app.server.running:
                    break
                await asyncio.sleep(0.02)
    finally:
        runner.ServerProcess.start = original
    print("ui alive while spawning ok")


async def test_no_false_exit_while_spawning(tmp: Path) -> None:
    """The 1s early-exit check must not fire before the process exists."""
    original = runner.ServerProcess.start
    delay = 2.5

    def slow_start(self):
        time.sleep(delay)
        return original(self)

    runner.ServerProcess.start = slow_start
    try:
        app = SwitcherApp()
        app.config = Config(builds=[slow_build(tmp)])
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app._reload_builds()
            await pilot.pause()
            app.action_start()
            # Force the periodic checks while the spawn is still in flight.
            for _ in range(int(delay / 0.1)):
                app._refresh_status()
                await asyncio.sleep(0.1)
            assert not app._exited, "reported a false exit during spawn"
            # The spawn runs in a worker thread and may finish a moment after
            # the loop above; wait for it instead of racing the clock.
            for _ in range(100):
                if app.server is not None and app.server.running:
                    break
                await asyncio.sleep(0.05)
            assert app.server is not None and app.server.running, "did not start"
            app.action_stop()
            for _ in range(200):
                if app.server is None or not app.server.running:
                    break
                await asyncio.sleep(0.02)
    finally:
        runner.ServerProcess.start = original
    print("no false exit while spawning ok")


async def main(tmp: Path) -> None:
    await test_ui_alive_while_spawning(tmp / "a")
    await test_no_false_exit_while_spawning(tmp / "b")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
