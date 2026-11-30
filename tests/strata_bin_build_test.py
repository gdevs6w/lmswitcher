"""The real PolyStrata checkout: terminal/bin must resolve to the wrapper."""

import asyncio
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Select  # noqa: E402

from switcher.app import ProfileForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.engines import (  # noqa: E402
    engine_spec,
    find_binary,
    find_configs,
    find_launcher_for,
    find_project_root,
)
from switcher.runner import ServerProcess  # noqa: E402

REPO = Path(r"C:\Users\kostya\Downloads\PolyStrata-main")
BIN = REPO / "terminal" / "bin"


def test_root_from_bin_dir() -> None:
    if not BIN.is_dir():
        print("skip: no terminal/bin")
        return
    assert find_project_root(BIN) == REPO, find_project_root(BIN)
    hit = find_launcher_for(BIN, engine_spec("strata"))
    assert hit is not None, "launcher not found from terminal/bin"
    script, root = hit
    print("launcher:", script)
    print("root:", root)
    assert script.name == "server.py"
    assert root == REPO
    configs = find_configs(BIN, engine_spec("strata"))
    print("configs:", [c.name for c in configs])
    assert configs, "no run configs found from terminal/bin"
    # `strata` in bin/ is a shell script, never a Windows process image
    binary = find_binary(engine_spec("strata"), str(BIN), None)
    print("engine binary:", binary)
    if binary is not None:
        assert binary.suffix.lower() == ".exe", binary
    print("root from bin ok")


def test_command_from_bin_build() -> None:
    if not BIN.is_dir():
        return
    build = Build(name="bin", path=str(BIN), binary="strata", engine="strata")
    configs = find_configs(BIN, engine_spec("strata"))
    profile = Profile(name="p", config=str(configs[0]), port=8080)
    server = ServerProcess(build, profile)
    argv = server.command()
    print("argv:", argv)
    assert argv[0].endswith("python.exe"), argv[0]
    assert argv[1].endswith("server.py"), argv[1]
    assert "--ready-file" in argv
    # must run from the repository root, not from terminal/bin
    assert Path(server.workdir()) == REPO, server.workdir()
    print("command from bin ok")


async def test_form_from_bin_build() -> None:
    if not BIN.is_dir():
        return
    build = Build(name="bin", path=str(BIN), binary="strata", engine="strata")
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ProfileForm([], engine_spec("strata"), build))
        await pilot.pause()
        form = app.screen
        assert form._uses_config, "wrapper not detected for terminal/bin build"
        options = [str(v) for _, v in form.query_one("#runconfig", Select)._options]
        print("form options:", len(options))
        assert any("strata-qwen36" in o for o in options), options
        form._close(None)
    print("form from bin ok")


async def main() -> None:
    test_root_from_bin_dir()
    test_command_from_bin_build()
    await test_form_from_bin_build()


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
