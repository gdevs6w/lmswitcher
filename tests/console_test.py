"""The processes screen can follow a running server's log."""

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import RichLog  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402
from switcher.engines import engine_spec  # noqa: E402
from switcher.processes import log_path_for, read_since, read_tail  # noqa: E402
from switcher.processes_screen import ProcessesScreen  # noqa: E402


def test_log_path_from_flags(tmp: Path) -> None:
    log = tmp / "a.log"
    log.write_text("x\n", encoding="utf-8")
    assert log_path_for(["llama-server", "--log", str(log)]) == str(log)
    assert log_path_for(["llama-server", f"--log-file={log}"]) == str(log)
    assert log_path_for(["llama-server"]) is None
    print("log path from flags ok")


def test_log_path_from_config(tmp: Path) -> None:
    log = tmp / "b.log"
    log.write_text("x\n", encoding="utf-8")
    config = tmp / "strata-x.json"
    config.write_text(json.dumps({"log": str(log)}), encoding="utf-8")
    assert log_path_for(["python", "server.py", "--config", str(config)]) == str(log)
    assert (
        log_path_for(
            ["python", "server.py", "--config", str(config)], engine_spec("strata")
        )
        == str(log)
    )
    print("log path from config ok")


def test_log_flag_comes_from_engine(tmp: Path) -> None:
    """A custom log flag works only when the engine says so."""
    from dataclasses import replace

    log = tmp / "custom.log"
    log.write_text("x\n", encoding="utf-8")
    custom = replace(engine_spec("llama.cpp"), log_flag="log-path")
    assert log_path_for(["llama-server", "--log-path", str(log)], custom) == str(log)
    assert log_path_for(["llama-server", "--log-file", str(log)], custom) is None
    print("engine log flag ok")


def test_tail_and_since(tmp: Path) -> None:
    log = tmp / "c.log"
    log.write_text("one\ntwo\nthree\n", encoding="utf-8")
    lines, offset = read_tail(str(log), lines=2)
    assert lines == ["two", "three"], lines
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("four\npart")
    new, offset2 = read_since(str(log), offset)
    print("since:", new)
    assert new == ["four"], new  # the unfinished "part" stays buffered
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("ial\n")
    new, _ = read_since(str(log), offset2)
    assert new == ["partial"], new
    print("tail/since ok")


async def test_console_follows_process(tmp: Path) -> None:
    """A live process writing a log; the console shows it and new lines arrive."""
    build_dir = tmp / "eng"
    build_dir.mkdir()
    log = tmp / "server.log"
    log.write_text("starting up\n", encoding="utf-8")

    launcher = Path(sys.executable).with_name("llama-server.exe")
    shutil.copy2(sys.executable, launcher)
    code = (
        "import time, pathlib\n"
        f"p = pathlib.Path(r'{log}')\n"
        "for i in range(30):\n"
        "    with p.open('a', encoding='utf-8') as f:\n"
        "        f.write(f'line {i}\\n')\n"
        "    time.sleep(0.1)\n"
    )
    proc = subprocess.Popen(
        [str(launcher), "-c", code, "--log", str(log), "--port", "18799"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 5
        while time.time() < deadline and "line 2" not in log.read_text(encoding="utf-8"):
            time.sleep(0.05)

        app = SwitcherApp()
        app.config = Config(
            builds=[Build(name="eng", path=str(build_dir), binary="llama-server.exe")]
        )
        async with app.run_test() as pilot:
            await pilot.pause()
            app.action_processes()
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, ProcessesScreen), screen
            for _ in range(60):
                if screen.servers:
                    break
                await asyncio.sleep(0.05)
            print("servers:", [(s.pid, s.log_path) for s in screen.servers])
            assert any(s.log_path == str(log) for s in screen.servers), screen.servers

            # select OUR server row (the machine may run other engines too)
            table = screen.query_one("#proc-table")
            for index in range(table.row_count):
                row = table.get_row_at(index)
                if row[0] == "server" and f"pid {proc.pid}" in str(row[1]):
                    table.move_cursor(row=index)
                    break
            else:
                raise AssertionError(f"our pid {proc.pid} is not in the table")
            await pilot.pause()
            screen.action_toggle_console()
            await pilot.pause()
            console = screen.query_one("#console", RichLog)
            assert console.display
            assert screen._console_path == str(log), screen._console_path

            before = len(console.lines)
            print("console lines:", before)
            assert before >= 2, before
            # new output must appear on its own
            for _ in range(60):
                if len(console.lines) > before:
                    break
                await asyncio.sleep(0.05)
            print("console grew to:", len(console.lines))
            assert len(console.lines) > before, "console did not follow the log"
    finally:
        if proc.poll() is None:
            proc.kill()
        time.sleep(0.2)
        launcher.unlink(missing_ok=True)
    print("console follows process ok")


async def main(tmp: Path) -> None:
    for name in ("a", "b", "c", "d"):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    test_log_path_from_flags(tmp / "a")
    test_log_path_from_config(tmp / "b")
    test_log_flag_comes_from_engine(tmp / "b")
    test_tail_and_since(tmp / "c")
    await test_console_follows_process(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
