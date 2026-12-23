"""Build form: pick which executable in the folder is the server."""

import asyncio
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Select, Static  # noqa: E402

from switcher.app import BuildForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402


def fake_build_dir(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    for name in ("llama-server.exe", "strata.exe", "strata-q4-lite.exe", "notes.txt"):
        (tmp / name).write_text("", encoding="utf-8")
    return tmp


def option_values(select: Select) -> list[str]:
    return [
        value
        for _, value in select._options
        if isinstance(value, str) and value
    ]


async def test_form_lists_every_executable(tmp: Path) -> None:
    root = fake_build_dir(tmp)
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(BuildForm(initial_path=str(root)))
        await pilot.pause()
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm), form
        select = form.query_one("#binary", Select)
        offered = option_values(select)
        print("offered:", offered)
        assert offered == ["llama-server.exe", "strata.exe", "strata-q4-lite.exe"], offered
        assert select.value == "llama-server.exe", select.value

        # Choosing another exe updates the preview and is what gets saved.
        select.value = "strata-q4-lite.exe"
        await pilot.pause()
        deadline = time.perf_counter() + 10
        preview = ""
        while time.perf_counter() < deadline:
            preview = str(form.query_one("#path-preview", Static).content)
            if "strata-q4-lite.exe" in preview:
                break
            await asyncio.sleep(0.02)
            await pilot.pause()
        print("preview:", preview)
        assert "strata-q4-lite.exe" in preview, preview
        found = form._discover_for(str(root), form._selected_engine(), "strata-q4-lite.exe")
        assert found == (str(root), "strata-q4-lite.exe"), found
        form._close(None)
    print("binary list ok")


async def test_edit_build_keeps_the_chosen_binary(tmp: Path) -> None:
    root = fake_build_dir(tmp)
    build = Build(name="st", path=str(root), binary="strata.exe", engine="strata")
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.action_edit_build()
        await pilot.pause()
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm), form
        assert form.query_one("#binary", Select).value == "strata.exe"
        form.query_one("#binary", Select).value = "llama-server.exe"
        await pilot.pause()
        form._submit()
        for _ in range(100):
            if build.binary == "llama-server.exe":
                break
            await pilot.pause()
            await asyncio.sleep(0.02)
        print("binary after edit:", build.binary)
        assert build.binary == "llama-server.exe", build.binary
        assert build.path == str(root), build.path
    print("binary edit ok")


async def main(tmp: Path) -> None:
    await test_form_lists_every_executable(tmp / "add")
    await test_edit_build_keeps_the_chosen_binary(tmp / "edit")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
