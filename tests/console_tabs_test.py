"""Bottom console: one clickable tab per running build, detected asynchronously."""

import asyncio
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher import app as app_module  # noqa: E402
from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.consoles import APP_KEY, ConsolePanel  # noqa: E402
from switcher.processes import RunningServer  # noqa: E402


def fake_build(name: str, tmp: Path, port: int) -> Build:
    (tmp / name).mkdir(parents=True, exist_ok=True)
    return Build(
        name=name,
        path=str(tmp / name),
        binary="python",
        profiles=[Profile(name=f"{name}-p", port=port)],
    )


def tab_labels(panel: ConsolePanel) -> list[str]:
    """Tab captions without the leading state dot (rendered text)."""
    out = []
    for button in panel.query(".console-tab"):
        lines = button.label.plain.splitlines() if hasattr(button.label, "plain") else []
        text = lines[0] if lines else ""
        out.append(text.split(" ", 1)[1] if " " in text else text)
    return out


def press(panel: ConsolePanel, label: str) -> None:
    labels = tab_labels(panel)
    for button, text in zip(panel.query(".console-tab"), labels, strict=True):
        if text == label:
            button.press()
            return
    raise AssertionError(f"no tab {label!r} in {labels}")


async def scan(app: SwitcherApp, pilot, servers: list[RunningServer]) -> None:
    """Run the real detection path with a fixed process list, then wait for it."""
    original = app_module.list_servers
    app_module.list_servers = lambda config: servers
    expected = {s.build_name for s in servers if s.build_name}
    try:
        app.refresh_build_health()
        for _ in range(100):
            await pilot.pause()
            if set(app._build_status) == expected:
                break
            await asyncio.sleep(0.05)
    finally:
        app_module.list_servers = original
    await pilot.pause()


def server(build: str, port: int, log_path: str | None = None) -> RunningServer:
    return RunningServer(
        pid=port,
        exe="x",
        name="x",
        build_name=build,
        port=port,
        log_path=log_path,
    )


async def test_tabs_are_one_line(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        tabs = list(panel.query(".console-tab"))
        print("initial tabs:", tab_labels(panel))
        assert tab_labels(panel) == ["switcher"], tabs
        for tab in tabs:
            assert tab.size.height == 1, f"tab is {tab.size.height} lines tall: {tab.label}"
    print("one-line tabs ok")


async def test_detects_running_builds_async(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[fake_build("alpha", tmp, 18100), fake_build("beta", tmp, 18101)]
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        log = tmp / "beta.log"
        log.write_text("hello from beta\n", encoding="utf-8")
        await scan(app, pilot, [server("alpha", 18100), server("beta", 18101, str(log))])
        labels = tab_labels(panel)
        print("tabs after sync:", labels)
        assert labels == ["switcher", "alpha", "beta"], labels
        tab = panel.tabs["build:beta"]
        assert tab.lines == ["hello from beta"], tab.lines
        assert tab.path == str(log)
    print("async detection ok")


async def test_click_switches_tab(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        await scan(app, pilot, [server("alpha", 18100)])
        panel.append("build:alpha", ["alpha line 1", "alpha line 2"])
        panel.append(APP_KEY, ["switcher line"])
        await pilot.pause()
        assert panel.active == APP_KEY, panel.active

        press(panel, "alpha")
        await pilot.pause()
        assert panel.active == "build:alpha", panel.active
        body = panel.query_one("#console-log")
        assert len(body.lines) == 2, len(body.lines)
        active = [b for b in panel.query(".console-tab") if b.has_class("-active")]
        assert len(active) == 1, active
        assert active[0].label.plain.endswith("alpha"), active[0].label.plain

        press(panel, "switcher")
        await pilot.pause()
        assert panel.active == APP_KEY
        assert len(body.lines) == 1, len(body.lines)
    print("click switches ok")


async def test_tab_attaches_log_when_it_appears(tmp: Path) -> None:
    """A log file created after the process is noticed must start following."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18102)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        await scan(app, pilot, [server("alpha", 18102)])
        tab = panel.tabs["build:alpha"]
        assert tab.path is None and tab.lines == [], (tab.path, tab.lines)
        log = tmp / "late.log"
        log.write_text("first line\n", encoding="utf-8")
        await scan(app, pilot, [server("alpha", 18102, str(log))])
        for _ in range(100):
            await pilot.pause()
            if tab.path == str(log):
                break
            await asyncio.sleep(0.05)
        assert tab.path == str(log), tab.path
        assert tab.lines == ["first line"], tab.lines
    print("late log attach ok")


async def test_tab_disappears_when_build_stops(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        await scan(app, pilot, [server("alpha", 18100)])
        assert "alpha" in tab_labels(panel)
        panel.select("build:alpha")
        assert panel.active == "build:alpha"

        await scan(app, pilot, [])
        print("tabs after stop:", tab_labels(panel))
        assert tab_labels(panel) == ["switcher"], tab_labels(panel)
        assert panel.active == APP_KEY, "fell back to the switcher tab"
    print("tab removed ok")


async def test_truncated_log_appends_instead_of_clearing(tmp: Path) -> None:
    """A restarted engine truncates its log; the tab keeps what it showed."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        log = tmp / "alpha.log"
        log.write_text("old run output\n", encoding="utf-8")
        await scan(app, pilot, [server("alpha", 18100, str(log))])
        tab = panel.tabs["build:alpha"]
        assert tab.lines == ["old run output"], tab.lines

        # Restart: the engine truncates the log and writes a shorter file.
        log.write_text("new\n", encoding="utf-8")
        await scan(app, pilot, [server("alpha", 18100, str(log))])
        for _ in range(100):
            if len(tab.lines) > 1:
                break
            await asyncio.sleep(0.05)
            await pilot.pause()
        print("after truncation:", tab.lines)
        assert tab.lines == ["old run output", "new"], tab.lines
    print("truncated log keeps history ok")


async def test_attaching_a_log_keeps_prior_lines(tmp: Path) -> None:
    """A process scan attaching a log must append, not replace, the tab."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        # Let the mount-time scan settle first, so the tab exists and the
        # background refresh cannot remove it while the log is being attached.
        await scan(app, pilot, [server("alpha", 18100)])
        panel.append("build:alpha", ["$ starting alpha", "started (pid 1)"])
        log = tmp / "alpha.log"
        log.write_text("engine error\n", encoding="utf-8")
        await scan(app, pilot, [server("alpha", 18100, str(log))])
        for _ in range(100):
            if "engine error" in panel.tabs["build:alpha"].lines:
                break
            await asyncio.sleep(0.05)
            await pilot.pause()
        lines = panel.tabs["build:alpha"].lines
        print("after attach:", lines)
        assert lines == [
            "$ starting alpha",
            "started (pid 1)",
            "engine error",
        ], lines
    print("attach keeps prior lines ok")


async def test_switcher_tab_gets_app_output(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        app._log("dry run output")
        await pilot.pause()
        assert panel.tabs[APP_KEY].lines[-1] == "dry run output"
    print("app output ok")


async def test_switching_keeps_scrollback(tmp: Path) -> None:
    """Switching away and back must not lose what the tab already showed."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha", tmp, 18100)])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        await scan(app, pilot, [server("alpha", 18100)])
        panel.append("build:alpha", [f"line {index}" for index in range(5)])
        press(panel, "alpha")
        await pilot.pause()
        press(panel, "switcher")
        await pilot.pause()
        press(panel, "alpha")
        await pilot.pause()
        body = panel.query_one("#console-log")
        assert len(body.lines) == 5, len(body.lines)
        assert panel.tabs["build:alpha"].lines[-1] == "line 4"
    print("scrollback kept ok")


async def test_long_lines_are_capped_for_the_pane(tmp: Path) -> None:
    """A chatty engine must not wedge the UI through the console.

    `RichLog.write` wraps every line, and the cost grows faster than the text:
    a 400-line repaint of strata's ~4000-char lines took ~900 ms on the UI
    thread (a visible freeze), 500-char lines take ~90 ms. The pane therefore
    caps line length and writes a batch with one `write`.
    """
    from switcher.consoles import LINE_CAP, shorten

    long_line = "x" * (LINE_CAP * 4)
    assert len(shorten(long_line)) == LINE_CAP + 1, len(shorten(long_line))
    assert shorten("short") == "short"

    app = SwitcherApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        tab = "build:alpha"
        panel.ensure(tab, "alpha")
        panel.select(tab)
        await pilot.pause()

        body = panel.query_one("#console-log")
        started = time.perf_counter()
        panel.append(tab, [long_line] * 400)
        elapsed = (time.perf_counter() - started) * 1000
        print(f"400 capped long lines: {elapsed:.0f} ms, {len(body.lines)} strips")
        # Uncapped this is ~900 ms. Capped it is far less, but the exact figure
        # depends on the machine (a busy CI box measured ~560 ms), so the bound
        # stays below the uncapped cost rather than at a tight absolute number.
        assert elapsed < 800, elapsed
        assert all(len(line) <= LINE_CAP + 1 for line in panel.tabs[tab].lines[:5])
        # The buffer keeps the capped form, so re-showing the tab is cheap too.
        started = time.perf_counter()
        panel.select("app")
        await pilot.pause()
        panel.select(tab)
        await pilot.pause()
        # Re-showing a capped tab is cheap in practice, but the bound is loose on
        # purpose: this guards against re-wrapping the full uncapped text, not a
        # precise figure that varies with the machine.
        assert (time.perf_counter() - started) * 1000 < 800
    print("long lines capped ok")


async def main(tmp: Path) -> None:
    await test_tabs_are_one_line(tmp / "a")
    await test_detects_running_builds_async(tmp / "b")
    await test_click_switches_tab(tmp / "c")
    await test_tab_attaches_log_when_it_appears(tmp / "c2")
    await test_tab_disappears_when_build_stops(tmp / "d")
    await test_truncated_log_appends_instead_of_clearing(tmp / "d2")
    await test_attaching_a_log_keeps_prior_lines(tmp / "d3")
    await test_switcher_tab_gets_app_output(tmp / "e")
    await test_switching_keeps_scrollback(tmp / "f")
    await test_long_lines_are_capped_for_the_pane(tmp / "g")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
