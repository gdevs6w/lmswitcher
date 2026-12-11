"""ProfileForm must resolve the build's real engine, not just build.engine."""

import asyncio
import json
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, Select  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402


def make_repo(root: Path) -> Path:
    """A PolyStrata-shaped checkout: wrapper, venv, engine binary, run configs."""
    terminal = root / "terminal"
    (terminal / "serve").mkdir(parents=True)
    (terminal / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    scripts = terminal / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "python.exe").write_text("", encoding="utf-8")
    engine_dir = terminal / "engine-poly"
    engine_dir.mkdir()
    (engine_dir / "strata-poly.exe").write_text("", encoding="utf-8")
    (terminal / "strata-llama.json").write_text(
        json.dumps({"display_name": "Llama 3", "port": 8081}), encoding="utf-8"
    )
    (terminal / "strata-qwen36.json").write_text(
        json.dumps({"display_name": "Qwen 3.6", "port": 8080}), encoding="utf-8"
    )
    return root


async def main(tmp: Path) -> None:
    repo = make_repo(tmp / "poly")

    # An auto-detected build: the engine must be resolved from the path, and the
    # repository layout has the wrapper + run configs the form should offer.
    build = Build(
        name="polystrata",
        path=str(repo),
        binary="strata-poly.exe",
        tags=["strata", "win"],
        engine="auto",  # exactly what the user has
    )
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list").index = 0
        await pilot.pause()

        # The add action is inline now; open the form directly to check that an
        # auto-detected build resolves to the wrapper engine.
        app.push_screen(app._profile_form(build))
        await pilot.pause()
        form = app.screen
        # An auto-detected PolyStrata build must be recognized as the wrapper
        # engine, so the form offers run configs instead of raw engine args.
        assert form._uses_config, "wrapper engine not detected"
        picker = form.query("#runconfig")
        assert picker, "no run config picker for a strata build with a wrapper"
        options = [str(v) for _, v in picker.first(Select)._options]
        print("configs:", options)
        assert any("strata-qwen36" in o for o in options), options
        assert form.query("#port"), "the wrapper takes a port"
        name = str(form.query_one("#name", Input).value)
        print("name on open:", repr(name))
        assert name == "", "a preselected config must not name the profile"
        options_list = [value for _, value in picker.first(Select)._options]
        target = next(
            (v for v in options_list if isinstance(v, str) and "strata-qwen36" in v), None
        )
        assert target is not None, options_list
        form.query_one("#runconfig", Select).value = target
        await pilot.pause()
        name = str(form.query_one("#name", Input).value)
        print("name after pick:", name)
        assert name, "the picked config names the profile"
        form._close(None)
    print("resolved engine form ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=60))
    print("all ok")
