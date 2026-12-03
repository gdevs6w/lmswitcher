"""Persistence + process-scanning tests."""

import asyncio
import http.server
import json
import os
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Config, Profile, load_config, save_config  # noqa: E402
from switcher.engines import engine_spec  # noqa: E402
from switcher.processes import (  # noqa: E402
    _port_from_cmdline,
    check_engine_health,
    list_servers,
    ready_file_path,
    scan_builds,
    stop_process,
)


def test_everything_persists(tmp: Path) -> None:
    path = tmp / "config.toml"
    build_dir = tmp / "llama"
    model_dir = tmp / "models"
    cfg = Config(
        builds=[
            Build(
                name="b1",
                path=str(build_dir),
                binary="llama-server",
                engine="strata",
                tags=["strata", "win", "cuda"],
                profiles=[
                    Profile(
                        name="p1",
                        port=9091,
                        command="--model m.gguf --ctx-size 8192 --flash-attn",
                    )
                ],
            )
        ],
        model_dirs=[str(model_dir)],
        favorites={"llama.cpp": ["ctx-size", "gpu-layers"]},
    )
    save_config(cfg, path)
    back = load_config(path)
    build = back.builds[0]
    assert build.engine == "strata", build.engine
    assert build.tags == ["strata", "win", "cuda"]
    assert back.favorites == {"llama.cpp": ["ctx-size", "gpu-layers"]}, back.favorites
    profile = build.profiles[0]
    assert profile.command == "--model m.gguf --ctx-size 8192 --flash-attn", profile.command
    assert back.model_dirs == [str(model_dir)]
    # and the file is human-readable TOML with those keys
    text = path.read_text(encoding="utf-8")
    for key in ("engine", "command", "model_dirs", "tags"):
        assert key in text, key
    print("persistence ok")


def test_legacy_profile_migrated(tmp: Path) -> None:
    """Profiles written before the template refactor still load."""
    path = tmp / "legacy.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""
[[build]]
name = "old"
path = '{tmp / "llama"}'

[[build.profile]]
name = "p"
args = ["-m", "a.gguf", "-c", "4096"]
port = 8080
""",
        encoding="utf-8",
    )
    profile = load_config(path).builds[0].profiles[0]
    print("migrated:", profile.command)
    assert profile.command == "-m a.gguf -c 4096", profile.command
    print("legacy migration ok")


def test_port_parsing() -> None:
    assert _port_from_cmdline(["llama-server", "--port", "8123"]) == 8123
    assert _port_from_cmdline(["llama-server", "--port=8124"]) == 8124
    assert _port_from_cmdline(["llama-server", "-p", "8125"]) == 8125
    assert _port_from_cmdline(["llama-server", "-m", "x.gguf"]) is None
    print("port parsing ok")


def test_scan_builds_reports_missing(tmp: Path) -> None:
    real = tmp / "real" / "build" / "bin"
    real.mkdir(parents=True)
    (real / "llama-server.exe").write_text("", encoding="utf-8")
    cfg = Config(
        builds=[
            Build(name="ok", path=str(tmp / "real")),
            Build(name="gone", path=str(tmp / "missing")),
        ]
    )
    scanned = scan_builds(cfg)
    by_name = {b.name: b for b in scanned}
    assert by_name["ok"].found is True
    assert by_name["gone"].found is False
    print("scan builds ok")


def test_health_modes(tmp: Path) -> None:
    """Ready-file, HTTP and none are declared by the engine, not guessed."""
    strata = engine_spec("strata")
    port = 18888
    path = ready_file_path(strata.family, port)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"api_state": "ready", "pid": os.getpid()}), encoding="utf-8"
    )
    try:
        assert check_engine_health(strata, port, os.getpid()) is True
        assert check_engine_health(strata, port, os.getpid() + 1) is False
        path.write_text(
            json.dumps({"api_state": "loading", "pid": os.getpid()}), encoding="utf-8"
        )
        assert check_engine_health(strata, port) is False
    finally:
        path.unlink(missing_ok=True)
    # An engine with no health endpoint is "healthy" whenever the process lives.
    none = replace(engine_spec("llama.cpp"), health="none")
    assert check_engine_health(none, 1) is True
    # No ready file (their own run-*.bat) falls back to the HTTP endpoint.
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert check_engine_health(strata, server.server_address[1]) is True
    finally:
        server.shutdown()
    print("health modes ok")


def test_list_servers_maps_build(tmp: Path) -> None:
    """Run a real process named llama-server with --port and see it detected."""
    import shutil
    import subprocess
    import time

    build_dir = tmp / "eng" / "build" / "bin"
    build_dir.mkdir(parents=True)
    # psutil matches on the process *name*, so copy a real executable under the
    # engine's name. It must stay next to the interpreter it was copied from,
    # otherwise Python cannot find its stdlib and exits immediately.
    launcher = Path(sys.executable).with_name("llama-server.exe")
    shutil.copy2(sys.executable, launcher)
    code = "import time; time.sleep(30)"
    proc = subprocess.Popen(
        [str(launcher), "-c", code, "--port", "18765"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        cfg = Config(builds=[Build(name="engine", path=str(build_dir), binary="llama-server.exe")])
        mine = None
        for _ in range(60):
            # Other engine processes may already be running on this machine
            # (a real strata server, for example) -- match our own pid only.
            for server in list_servers(cfg):
                if server.pid == proc.pid:
                    mine = server
                    break
            if mine is not None:
                break
            time.sleep(0.05)
        assert mine is not None, "our server process was not detected"
        print("detected:", mine.pid, mine.exe, mine.port)
        assert mine.port == 18765
        # stop via the same helper the UI uses
        assert stop_process(mine.pid)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        time.sleep(0.2)
        launcher.unlink(missing_ok=True)
    print("list servers ok")


def test_server_maps_to_build(tmp: Path) -> None:
    """A process living inside a tracked build dir is attributed to it."""
    from switcher.processes import _matches_build

    build = tmp / "llama"
    exe = build / "build" / "bin" / "llama-server.exe"
    assert _matches_build(str(exe), str(build / "build" / "bin"))
    assert _matches_build(str(exe), str(build))
    assert not _matches_build(str(tmp / "other" / "llama-server.exe"), str(build))
    print("build attribution ok")


def test_wrapper_process_detected(tmp: Path) -> None:
    """strata runs as `python .../server.py`, so process_names() never matches it."""
    import shutil
    import subprocess
    import time

    repo = tmp / "poly"
    (repo / "terminal" / "serve").mkdir(parents=True)
    script = repo / "terminal" / "serve" / "server.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    (repo / "terminal" / "strata-a.json").write_text("{}", encoding="utf-8")

    launcher = Path(sys.executable).with_name("python.exe")
    if not launcher.is_file():
        shutil.copy2(sys.executable, launcher)
    proc = subprocess.Popen(
        [str(launcher), str(script), "--engine", "strata", "--port", "18777"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        cfg = Config(builds=[Build(name="poly", path=str(repo), binary="strata-poly.exe")])
        found = None
        for _ in range(60):
            for server in list_servers(cfg):
                if server.pid == proc.pid:
                    found = server
                    break
            if found:
                break
            time.sleep(0.05)
        print("wrapper:", found)
        assert found is not None, "the wrapper process was not detected"
        assert found.port == 18777, found.port
        assert found.build_name == "poly", found.build_name
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


async def main(tmp: Path) -> None:
    test_everything_persists(tmp / "a")
    test_legacy_profile_migrated(tmp / "a2")
    test_port_parsing()
    test_scan_builds_reports_missing(tmp / "b")
    test_server_maps_to_build(tmp / "c")
    test_wrapper_process_detected(tmp / "e")
    test_health_modes(tmp / "f")
    test_list_servers_maps_build(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
