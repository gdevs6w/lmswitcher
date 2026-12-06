"""Input placeholders must follow the selected engine, not llama.cpp's flags."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input  # noqa: E402

from switcher.app import ProfileForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402
from switcher.models import ModelFile  # noqa: E402


async def open_profile_form(app, pilot, engine: str) -> ProfileForm:
    app.push_screen(ProfileForm(engine))
    await pilot.pause()
    form = app.screen
    assert isinstance(form, ProfileForm), form
    return form


async def test_args_hint_matches_engine(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()

        llama = await open_profile_form(app, pilot, "llama.cpp")
        hint = str(llama.query_one("#command", Input).placeholder)
        print("llama command hint:", hint)
        assert "-ngl" in hint, hint
        assert llama.query("#port"), "llama.cpp should show a port field"
        llama._close(None)
        await pilot.pause()

        strata = await open_profile_form(app, pilot, "strata")
        hint = str(strata.query_one("#command", Input).placeholder)
        print("strata command hint:", hint)
        # strata starts through its wrapper with a run config, so the field is
        # for extra wrapper arguments, not llama.cpp flags.
        assert "-ngl" not in hint, hint
        assert "--max-context" in hint or "--model" in hint, hint
        assert strata.query("#port"), "the wrapper takes --port"
        strata._close(None)
    print("command hint per engine ok")


async def test_auto_engine_hint(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()
        form = await open_profile_form(app, pilot, "auto")
        hint = str(form.query_one("#command", Input).placeholder)
        print("auto hint:", hint)
        assert hint, "auto must still show some hint"
        form._close(None)
    print("auto hint ok")


async def test_strata_profile_without_wrapper(tmp: Path) -> None:
    """A strata build without its wrapper falls back to plain engine args."""
    build_dir = tmp / "strata"
    build_dir.mkdir(parents=True)
    (build_dir / "strata-poly.exe").write_text("", encoding="utf-8")

    model = ModelFile(path=str(tmp / "m.gguf"), root=str(tmp), rel="m.gguf", size=1)

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="s", path=str(build_dir), engine="strata")])
    captured: list[object] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ProfileForm("strata"), captured.append)
        await pilot.pause()
        form = app.screen
        form.query_one("#name", Input).value = "p"
        form.query_one("#command", Input).value = f"--model {model.path}"
        await pilot.pause()
        form._submit()
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.02)
    assert captured and captured[0] is not None, "profile not created"
    profile = captured[0]
    print("strata profile:", profile.command, "port:", profile.port)
    assert "--model" in profile.command, profile.command
    print("strata profile ok")


async def main(tmp: Path) -> None:
    await test_args_hint_matches_engine(tmp / "a")
    await test_auto_engine_hint(tmp / "b")
    await test_strata_profile_without_wrapper(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
