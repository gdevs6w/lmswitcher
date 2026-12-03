"""A build pointed at terminal/bin must resolve to the wrapper above it."""

import asyncio
import tempfile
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


def make_checkout(root: Path) -> Path:
    """A repository whose wrapper lives at the root, with terminal/bin below it."""
    terminal = root / "terminal"
    (terminal / "serve").mkdir(parents=True)
    (terminal / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    scripts = terminal / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "python.exe").write_text("", encoding="utf-8")
    bin_dir = terminal / "bin"
    bin_dir.mkdir()
    # `strata` in bin/ is a shell script, never a Windows process image.
    (bin_dir / "strata").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bin_dir / "strata-poly.exe").write_text("", encoding="utf-8")
    (terminal / "strata-qwen36.json").write_text('{"port": 8080}', encoding="utf-8")
    return root


def test_root_from_bin_dir(tmp: Path) -> None:
    repo = make_checkout(tmp / "poly")
    bin_dir = repo / "terminal" / "bin"
    spec = engine_spec("strata")
    assert find_project_root(bin_dir, spec.launcher) == repo, find_project_root(
        bin_dir, spec.launcher
    )
    hit = find_launcher_for(bin_dir, spec)
    assert hit is not None, "launcher not found from terminal/bin"
    script, root = hit
    print("launcher:", script)
    print("root:", root)
    assert script.name == "server.py"
    assert root == repo
    configs = find_configs(bin_dir, spec)
    print("configs:", [c.name for c in configs])
    assert configs, "no run configs found from terminal/bin"
    # `strata` in bin/ is a shell script, never a Windows process image
    binary = find_binary(spec, str(bin_dir), None)
    print("engine binary:", binary)
    if binary is not None:
        assert binary.suffix.lower() == ".exe", binary
    print("root from bin ok")


def test_command_from_bin_build(tmp: Path) -> None:
    repo = make_checkout(tmp / "poly")
    bin_dir = repo / "terminal" / "bin"
    build = Build(name="bin", path=str(bin_dir), binary="strata", engine="strata")
    configs = find_configs(bin_dir, engine_spec("strata"))
    profile = Profile(name="p", config=str(configs[0]), port=8080)
    server = ServerProcess(build, profile)
    argv = server.command()
    print("argv:", argv)
    assert argv[0].endswith("python.exe"), argv[0]
    assert argv[1].endswith("server.py"), argv[1]
    assert "--ready-file" in argv
    # must run from the repository root, not from terminal/bin
    assert Path(server.workdir()) == repo, server.workdir()
    print("command from bin ok")


async def test_form_from_bin_build(tmp: Path) -> None:
    repo = make_checkout(tmp / "poly")
    bin_dir = repo / "terminal" / "bin"
    build = Build(name="bin", path=str(bin_dir), binary="strata", engine="strata")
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


async def main(tmp: Path) -> None:
    test_root_from_bin_dir(tmp / "a")
    test_command_from_bin_build(tmp / "b")
    await test_form_from_bin_build(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=60))
    print("all ok")
