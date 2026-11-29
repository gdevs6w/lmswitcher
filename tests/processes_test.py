"""Persistence + process-scanning tests."""

import asyncio
import sys
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Config, Profile, load_config, save_config  # noqa: E402
from switcher.processes import (  # noqa: E402
    _port_from_cmdline,
    list_servers,
    scan_builds,
    stop_process,
)


def test_everything_persists(tmp: Path) -> None:
    path = tmp / "config.toml"
    cfg = Config(
        builds=[
            Build(
                name="b1",
                path="C:/llama",
                binary="llama-server",
                engine="strata",
                tags=["strata", "win", "cuda"],
                profiles=[
                    Profile(
                        name="p1",
                        port=9091,
                        flags={"model": "m.gguf", "ctx-size": 8192, "flash-attn": True},
                        extra_args=["--custom"],
                    )
                ],
            )
        ],
        model_dirs=["C:/models"],
    )
    save_config(cfg, path)
    back = load_config(path)
    build = back.builds[0]
    assert build.engine == "strata", build.engine
    assert build.tags == ["strata", "win", "cuda"]
    profile = build.profiles[0]
    assert profile.flags == {"model": "m.gguf", "ctx-size": 8192, "flash-attn": True}
    assert profile.extra_args == ["--custom"]
    assert back.model_dirs == ["C:/models"]
    # and the file is human-readable TOML with those keys
    text = path.read_text(encoding="utf-8")
    for key in ("engine", "flags", "extra_args", "model_dirs", "tags"):
        assert key in text, key
    print("persistence ok")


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

    assert _matches_build(r"C:\llama\build\bin\llama-server.exe", r"C:\llama\build\bin")
    assert _matches_build(r"C:\llama\build\bin\llama-server.exe", r"C:\llama")
    assert not _matches_build(r"C:\other\llama-server.exe", r"C:\llama")
    print("build attribution ok")


async def main(tmp: Path) -> None:
    test_everything_persists(tmp / "a")
    test_port_parsing()
    test_scan_builds_reports_missing(tmp / "b")
    test_server_maps_to_build(tmp / "c")
    test_list_servers_maps_build(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
