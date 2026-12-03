"""strata is started through its Python wrapper with a generated run config."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, Select  # noqa: E402

from switcher.app import ProfileForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.engines import (  # noqa: E402
    describe_config,
    engine_spec,
    find_configs,
    find_python,
)
from switcher.runner import ServerProcess  # noqa: E402


def make_tree(root: Path) -> Path:
    """A miniature PolyStrata layout: wrapper, venv, two run configs."""
    terminal = root / "terminal"
    (terminal / "serve").mkdir(parents=True)
    (terminal / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    scripts = terminal / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "python.exe").write_text("", encoding="utf-8")
    engine_dir = terminal / "engine-poly"
    engine_dir.mkdir()
    (engine_dir / "strata-poly.exe").write_text("", encoding="utf-8")
    (terminal / "strata-a.json").write_text(
        '{"display_name": "Model A", "model_name": "model-a", '
        '"port": 8080, "args": ["--model", "a.gguf"]}',
        encoding="utf-8",
    )
    (terminal / "strata-b.json").write_text(
        '{"display_name": "Model B", "model_name": "model-b", "port": 8090, "args": []}',
        encoding="utf-8",
    )
    return root


def test_launcher_and_configs(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    spec = engine_spec("strata")
    configs = find_configs(root, spec)
    names = [describe_config(c) for c in configs]
    print("configs:", names)
    assert len(configs) == 2, names
    assert any("Model A" in n and ":8080" in n for n in names), names
    assert any("Model B" in n and ":8090" in n for n in names), names
    assert find_python(root) is not None
    print("launcher/config discovery ok")


def test_command_uses_wrapper(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    cfg = root / "terminal" / "strata-a.json"
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="p", config=str(cfg), port=8080)
    server = ServerProcess(build, profile)
    argv = server.command()
    print("argv:", [Path(a).name for a in argv[:3]], argv[3:])
    assert argv[0].endswith("python.exe"), argv[0]
    assert argv[1].endswith("server.py"), argv[1]
    assert argv[argv.index("--engine") + 1] == "strata"
    assert argv[argv.index("--config") + 1] == str(cfg)
    assert argv[argv.index("--port") + 1] == "8080"
    assert "--ready-file" in argv
    assert "--log-file" not in argv, "the wrapper owns its log (run config)"
    # the wrapper imports its own packages, so it must start at the root
    assert Path(server.workdir()) == root, server.workdir()
    print("wrapper command ok")


def test_port_from_config(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    cfg = root / "terminal" / "strata-b.json"
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    # The profile's own port wins; the run config's 8090 is only a fallback.
    profile = Profile(name="p", config=str(cfg), port=1234)
    argv = ServerProcess(build, profile).command()
    print("port:", argv[argv.index("--port") + 1])
    assert argv[argv.index("--port") + 1] == "1234", "the profile port must win"
    # With no port set on the profile, the run config's port applies.
    fallback = Profile(name="q", config=str(cfg), port=0)
    argv = ServerProcess(build, fallback).command()
    print("fallback port:", argv[argv.index("--port") + 1])
    assert argv[argv.index("--port") + 1] == "8090"
    print("config port ok")


def test_missing_config_is_reported(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="p", config="")
    cmd, problems = ServerProcess(build, profile).preview()
    print("problems:", problems)
    assert cmd, "without a config the wrapper still has a command line"
    assert any("run config" in p for p in problems), problems
    print("missing config reported ok")


async def test_profile_form_lists_configs(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")

    app = SwitcherApp()
    app.config = Config(builds=[build])
    captured: list[object] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ProfileForm([], engine_spec("strata"), build), captured.append)
        await pilot.pause()
        form = app.screen
        assert isinstance(form, ProfileForm), form
        assert form.query("#runconfig"), "strata must offer a run config picker"
        assert not form.query("#model"), "strata must not ask for a gguf here"
        name = str(form.query_one("#name", Input).value)
        port = str(form.query_one("#port", Input).value)
        print("on open:", repr(name), port)
        assert name == "", "a preselected config must not name the profile"
        assert port == "8080", port

        form.query_one("#runconfig", Select).value = str(root / "terminal" / "strata-b.json")
        await pilot.pause()
        name = str(form.query_one("#name", Input).value)
        port = str(form.query_one("#port", Input).value)
        print("after switch:", name, port)
        assert name == "Model B", "the name comes from the config the user picked"
        # the port field keeps the user's value; the run config's port is only a fallback
        assert port == "8080", port
        form._submit()
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.02)
    profile = captured[0]
    print("profile:", profile.name, profile.config, profile.port, repr(profile.command))
    assert profile.config.endswith("strata-b.json")
    assert profile.port == 8080
    assert profile.command == ""
    print("profile form ok")


async def main(tmp: Path) -> None:
    test_launcher_and_configs(tmp / "a")
    test_command_uses_wrapper(tmp / "b")
    test_port_from_config(tmp / "c")
    test_missing_config_is_reported(tmp / "d")
    await test_profile_form_lists_configs(tmp / "e")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
