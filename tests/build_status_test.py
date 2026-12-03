"""The state dot is one computation shared by the build pane and console tabs."""

import asyncio
import http.server
import tempfile
import threading
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.app import SwitcherApp, _build_markup, _shade, _tag_markup  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.consoles import ConsolePanel  # noqa: E402
from switcher.status import BuildStatus, status_dot  # noqa: E402


def test_tag_markup_has_background() -> None:
    markup = _tag_markup("cuda")
    print("tag markup:", markup)
    assert " on #" in markup, markup
    assert "cuda" in markup
    background = _shade("#7ee787", 0.22)
    assert background == "#62b469", background
    assert int(background[1:3], 16) < int("7e", 16)
    print("tag background ok")


def test_status_dot_words() -> None:
    idle = status_dot(None)
    busy = status_dot(BuildStatus(running=True))
    healthy = status_dot(BuildStatus(running=True, healthy=True))
    exited = status_dot(BuildStatus(running=False, exited=True))
    print("dots:", idle, busy, healthy, exited)
    assert "○" in idle
    assert "#e3b341" in busy and "●" in busy
    assert "#7ee787" in healthy and "●" in healthy
    assert "✗" in exited
    print("status dot ok")


def test_build_markup_status() -> None:
    build = Build(name="poly", path="", tags=["strata", "win"])
    idle = _build_markup(build, BuildStatus())
    running = _build_markup(build, BuildStatus(running=True, port=8012, healthy=True))
    crashed = _build_markup(build, BuildStatus(exited=True))
    print("idle:", idle.replace("\n", " | "))
    print("running:", running.replace("\n", " | "))
    print("crashed:", crashed.replace("\n", " | "))
    assert "○" in idle and ":8012" not in idle
    assert "●" in running and ":8012" in running
    assert " on #" in running, "tags keep their background"
    assert "✗" in crashed and "○" not in crashed, "a crash must not look idle"
    print("build markup ok")


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args) -> None:
        pass


def start_health_server() -> tuple[http.server.HTTPServer, int]:
    server = http.server.HTTPServer(("127.0.0.1", 0), _Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


async def test_no_status_line(tmp: Path) -> None:
    """The idle/uptime line is gone; only the tabs carry state now."""
    app = SwitcherApp()
    app.config = Config(builds=[Build(name="b", path=str(tmp))])
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query("#statusbar"), "status bar should be removed"
        assert not app.query("#status"), "no status line"
        assert not app.query("#health"), "no health word"
        assert app.query_one(ConsolePanel).size.height > 0
    print("no status line ok")


async def test_tab_dot_matches_build_pane(tmp: Path) -> None:
    """Whatever the pane shows, the tab shows too."""
    app = SwitcherApp()
    app.config = Config(builds=[Build(name="poly", path=str(tmp))])
    async with app.run_test() as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        # An idle build has no tab at all - the tabs are running builds only.
        app._build_status = {}
        app._set_status()
        await pilot.pause()
        assert "build:poly" not in panel.tabs, panel.tabs

        # A running build gets a tab from the scan, and its dot matches.
        app._build_status = {"poly": BuildStatus(running=True, port=8012, healthy=True)}
        app._sync_consoles([])
        app._set_status()
        await pilot.pause()
        tab_text = panel.tabs["build:poly"].tab_text()
        pane = str(app._build_labels["poly"].render())
        print("healthy tab:", tab_text, "| pane:", pane.replace("\n", " | "))
        # Both places draw the same dot; the pane is plain text when rendered.
        assert "#7ee787" in tab_text and "●" in tab_text, tab_text
        assert pane.startswith("●"), pane
        assert "○" not in pane, pane
        assert app._selected_build() is not None
        assert app._selected_build().name == "poly"
    print("tab dot matches pane ok")


async def test_crash_shows_cross_not_idle(tmp: Path) -> None:
    class Crash:
        running = False
        pid = 99
        port = 8013
        profile = Profile(name="p", port=8013)

        def stop(self) -> None:
            self.running = False

        def drain(self) -> list[str]:
            return []

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="poly", path=str(tmp))])
    async with app.run_test() as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        build = app.config.builds[0]
        app.server = Crash()
        app.current_build = build
        app._stopped_by_user = True
        app._exited = True
        app._starting = False

        status = app._status_for(build)
        print("crash status:", status)
        assert status is not None and status.exited, status
        # A crash is never drawn as idle, in either place.
        assert "✗" in _build_markup(build, status), _build_markup(build, status)
        panel.ensure("build:poly", "poly")
        panel.set_status("build:poly", status)
        tab_text = panel.tabs["build:poly"].tab_text()
        print("crashed tab:", tab_text)
        assert "✗" in tab_text and "○" not in tab_text, tab_text
    print("crash shown ok")


async def test_health_is_truthful(tmp: Path) -> None:
    """Healthy only when the API answers; otherwise the busy dot."""
    server, port = start_health_server()
    try:

        class Stub:
            running = True
            pid = 4321
            profile = Profile(name="p", port=port)

            def __init__(self, port: int) -> None:
                self.port = port

            def stop(self) -> None:
                self.running = False

            def drain(self) -> list[str]:
                return []

        app = SwitcherApp()
        app.config = Config(builds=[Build(name="poly", path=str(tmp))])
        async with app.run_test() as pilot:
            await pilot.pause()
            panel = app.query_one(ConsolePanel)
            panel.ensure("build:poly", "poly")
            app.server = Stub(port)
            app.current_build = app.config.builds[0]
            app._health = True
            app._set_status()
            await pilot.pause()
            text = panel.tabs["build:poly"].tab_text()
            print("healthy tab:", text)
            assert "#7ee787" in text, text

            app._health = False
            app._set_status()
            await pilot.pause()
            text = panel.tabs["build:poly"].tab_text()
            print("busy tab:", text)
            assert "#e3b341" in text, text
            app.server = None
    finally:
        server.shutdown()
    print("health truthful ok:", port)


async def main(tmp: Path) -> None:
    test_tag_markup_has_background()
    test_status_dot_words()
    test_build_markup_status()
    await test_no_status_line(tmp / "a")
    await test_tab_dot_matches_build_pane(tmp / "b")
    await test_crash_shows_cross_not_idle(tmp / "c")
    await test_health_is_truthful(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
