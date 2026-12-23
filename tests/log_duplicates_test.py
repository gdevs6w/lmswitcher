"""No duplicate lines in the TUI logs (app headings, mirrored engine logs, polls)."""

import asyncio
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher import consoles as consoles_module  # noqa: E402
from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.consoles import ConsolePanel  # noqa: E402
from switcher.runner import ServerProcess  # noqa: E402


async def test_start_heading_is_logged_once() -> None:
    script = (
        "import time; print('loading model', flush=True); "
        "print('listening', flush=True); time.sleep(2)"
    )
    build = Build(
        name="fake",
        path=sys.executable,
        binary="python",
        profiles=[Profile(name="p1", command=f'-c "{script}"', port=18080)],
    )
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.action_start()
        for _ in range(150):
            await asyncio.sleep(0.03)
            await pilot.pause()
            tab = app.query_one(ConsolePanel).tabs.get("build:fake")
            if tab and "listening" in tab.lines:
                break
        tab = app.query_one(ConsolePanel).tabs["build:fake"]
        print("lines:", tab.lines)
        assert tab.lines.count("$ starting fake / p1") == 1, tab.lines
        assert tab.lines.count("loading model") == 1, tab.lines
        assert tab.lines.count("listening") == 1, tab.lines
        app.action_stop()
        await asyncio.sleep(0.2)
        await pilot.pause()
    print("start heading once ok")


def test_pump_does_not_duplicate_mirrored_logs(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    capture = tmp / "capture.log"
    engine_log = tmp / "engine.log"
    capture.write_text("", encoding="utf-8")
    server = ServerProcess(Build(name="b", path=str(tmp), binary="x"), Profile(name="p"))
    server.tail_path = engine_log
    server.capture_path = capture
    server._tail_start = 0
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.2)"])
    server.proc = proc
    thread = threading.Thread(target=server._pump, daemon=True)
    thread.start()
    try:
        # Before the engine log exists, capture output (a startup error) shows.
        with open(capture, "a", encoding="utf-8") as handle:
            handle.write("startup error\n")
            handle.flush()
        time.sleep(0.25)
        # From here the engine mirrors every line to stderr and --log-file.
        for text in ("same line\n", "later duplicate\n"):
            with open(capture, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
            with open(engine_log, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
            time.sleep(0.25)
        thread.join(timeout=6)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
    lines = server.drain()
    print("pumped:", lines)
    assert lines.count("startup error") == 1, lines
    assert lines.count("same line") == 1, lines
    assert lines.count("later duplicate") == 1, lines
    assert lines[-1] == "[process exited with code 0]", lines
    print("pump mirrored logs ok")


def test_pump_keeps_capture_when_engine_log_never_starts(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    capture = tmp / "capture.log"
    engine_log = tmp / "never-engine.log"
    capture.write_text("", encoding="utf-8")
    server = ServerProcess(Build(name="b", path=str(tmp), binary="x"), Profile(name="p"))
    server.tail_path = engine_log
    server.capture_path = capture
    server._tail_start = 0
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.7)"])
    server.proc = proc
    thread = threading.Thread(target=server._pump, daemon=True)
    thread.start()
    try:
        with open(capture, "a", encoding="utf-8") as handle:
            handle.write("fatal: bad model\n")
            handle.flush()
        thread.join(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
    lines = server.drain()
    print("capture fallback:", lines)
    assert lines.count("fatal: bad model") == 1, lines
    print("pump capture fallback ok")


async def test_console_concurrent_reads_do_not_duplicate(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    log = tmp / "external.log"
    log.write_text("one\ntwo\nthree\n", encoding="utf-8")
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        panel = app.query_one(ConsolePanel)
        panel.ensure("build:x", "x")
        tab = panel.tabs["build:x"]
        tab.path = str(log)
        tab.offset = 0
        panel.active = "build:x"

        original = consoles_module.read_since

        def slow(path: str, offset: int):
            time.sleep(0.1)
            return original(path, offset)

        consoles_module.read_since = slow
        try:
            await asyncio.gather(
                panel._read_tab("build:x"),
                panel._read_tab("build:x"),
            )
        finally:
            consoles_module.read_since = original
        print("concurrent lines:", tab.lines)
        assert tab.lines == ["one", "two", "three"], tab.lines
        assert tab.offset == log.stat().st_size

        # A read that started before a sync/rotation must not replay its lines.
        log2 = tmp / "rotated.log"
        log2.write_text("alpha\nbeta\n", encoding="utf-8")
        panel.ensure("build:y", "y")
        tab2 = panel.tabs["build:y"]
        tab2.path = str(log2)
        tab2.offset = 0
        consoles_module.read_since = slow
        try:
            task = asyncio.create_task(panel._read_tab("build:y"))
            await asyncio.sleep(0.02)
            tab2.offset = log2.stat().st_size
            await task
        finally:
            consoles_module.read_since = original
        assert tab2.lines == [], "stale read replayed lines after sync moved the offset"
        assert tab2.offset == log2.stat().st_size
    print("console concurrent reads ok")


async def main(tmp: Path) -> None:
    await test_start_heading_is_logged_once()
    test_pump_does_not_duplicate_mirrored_logs(tmp / "a")
    test_pump_keeps_capture_when_engine_log_never_starts(tmp / "b")
    await test_console_concurrent_reads_do_not_duplicate(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
