"""Number keys switch between the three main panes."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input  # noqa: E402

from switcher.app import BuildForm, ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


def fake_build(tmp: Path) -> Build:
    engine_dir = tmp / "llama"
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / "llama-server.exe").write_text("", encoding="utf-8")
    return Build(
        name="fake",
        path=str(engine_dir),
        binary="llama-server.exe",
        engine="llama.cpp",
        profiles=[Profile(name="p1", command="--ctx-size 8192", port=18080)],
    )


async def main(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        assert app.focused.id == "build-list", app.focused

        await pilot.press("2")
        await pilot.pause()
        assert app.focused.id == "profile-list", app.focused

        await pilot.press("3")
        await pilot.pause()
        assert app.focused.id == "detail-name", app.focused

        # detail-name is a text field, so the Alt variant switches from there.
        await pilot.press("alt+1")
        await pilot.pause()
        assert app.focused.id == "build-list", app.focused

        # Digits stay literal in text inputs, while Alt digit switches.
        detail = app.query_one(ProfileDetail)
        row = next(r for r in detail._rows if r.flag == "ctx-size")
        row._input.focus()
        await pilot.pause()
        await pilot.press("1")
        await pilot.pause()
        assert app.focused is row._input, app.focused

        await pilot.press("alt+2")
        await pilot.pause()
        assert app.focused.id == "profile-list", app.focused

        # From a non-input detail control, plain digits switch panes too.
        detail.query_one("#detail-copy").focus()
        await pilot.pause()
        await pilot.press("1")
        await pilot.pause()
        assert app.focused.id == "build-list", app.focused
        await pilot.press("2")
        await pilot.pause()
        assert app.focused.id == "profile-list", app.focused

        # Shortcuts do not reach the main screen through a modal dialog.
        form = BuildForm()
        app.push_screen(form)
        await pilot.pause()
        form.query_one("#path", Input).focus()
        await pilot.pause()
        await pilot.press("alt+1")
        await pilot.pause()
        assert app.screen is form
        assert app.focused is not app.query_one("#build-list"), app.focused
        form._close(None)
        await pilot.pause()
    print("pane shortcuts ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
