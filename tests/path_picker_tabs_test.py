"""Path picker: folder browser tab + tracked model folders tab."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, OptionList, Tabs  # noqa: E402

from switcher.app import PathPicker, ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.models import human_size, scan_all  # noqa: E402


def make_app(tmp: Path) -> tuple[SwitcherApp, Build, Path, Path, Path, Path]:
    browse = tmp / "browse"
    browse.mkdir(parents=True)
    (browse / "notes.txt").write_text("x", encoding="utf-8")
    model1 = browse / "x.gguf"

    folder = tmp / "models"
    nested = folder / "sub"
    nested.mkdir(parents=True)
    a = folder / "a.gguf"
    a.write_bytes(b"0" * 100)
    b = nested / "b.gguf"
    b.write_bytes(b"0" * 2000)
    empty = tmp / "empty_models"
    empty.mkdir()

    engine_dir = tmp / "llama"
    engine_dir.mkdir()
    (engine_dir / "llama-server.exe").write_text("", encoding="utf-8")
    build = Build(
        name="fake",
        path=str(engine_dir),
        binary="llama-server.exe",
        engine="llama.cpp",
        profiles=[Profile(name="p1", command=f"--model {model1}", port=18080)],
    )
    app = SwitcherApp()
    app.config = Config(builds=[build], model_dirs=[str(folder), str(empty)])
    app.models = scan_all([str(folder), str(empty)])
    return app, build, browse, folder, a, b


async def open_picker(app: SwitcherApp, pilot) -> PathPicker:
    await pilot.pause()
    app._reload_builds()
    await asyncio.sleep(0.15)
    await pilot.pause()
    detail = app.query_one(ProfileDetail)
    row = next(row for row in detail._rows if row.flag == "model")
    row._pick_button.press()
    await pilot.pause()
    picker = app.screen
    assert isinstance(picker, PathPicker), picker
    tabs = picker.query_one("#picker-tabs", Tabs)
    for _ in range(50):
        if tabs.active == "tab-browse" and picker._entries:
            break
        await pilot.pause()
    return picker


async def switch_to_models(picker: PathPicker, pilot) -> None:
    tabs = picker.query_one("#picker-tabs", Tabs)
    picker.query_one("#picker-input", Input).focus()
    await pilot.pause()
    await pilot.press("down")
    await pilot.pause()
    assert picker.app.focused is tabs, picker.app.focused
    await pilot.press("right")
    await pilot.pause()
    assert tabs.active == "tab-models", tabs.active
    assert picker._mode == "models", picker._mode


async def test_browse_and_models_tabs(tmp: Path) -> None:
    app, _build, browse, folder, a, b = make_app(tmp)
    async with app.run_test(size=(140, 45)) as pilot:
        picker = await open_picker(app, pilot)
        assert picker._mode == "browse"
        tabs = picker.query_one("#picker-tabs", Tabs)
        assert tabs.active == "tab-browse", tabs.active
        # Browse tab is the folder browser as before; the current file's folder
        # is the starting cwd.
        kinds = [kind for kind, _path, _label in picker._entries]
        assert kinds and kinds[0] == "parent", picker._entries[:2]
        assert any(path == str(browse / "notes.txt") for _k, path, _l in picker._entries)

        await switch_to_models(picker, pilot)
        entries = picker._entries
        print("models entries:", [(kind, label) for kind, _p, label in entries])
        assert entries[0][0] == "model_root" and entries[0][1] == str(folder), entries[0]
        assert ("model", str(a)) in [(kind, path) for kind, path, _l in entries]
        assert ("model", str(b)) in [(kind, path) for kind, path, _l in entries]
        assert any(
            kind == "model_root" and path == str(tmp / "empty_models")
            for kind, path, _l in entries
        ), "tracked folder with no models must still be listed"
        labels = [label for _k, _p, label in entries]
        assert any("a.gguf" in label and human_size(100) in label for label in labels), labels
        assert any("b.gguf" in label and human_size(2000) in label for label in labels), labels

        # Left/Right on the tabs switch both ways and re-render the entries.
        await pilot.press("left")
        await pilot.pause()
        assert tabs.active == "tab-browse" and picker._mode == "browse"
        kinds = [kind for kind, _path, _label in picker._entries]
        assert "model_root" not in kinds, kinds
        assert any(path == str(browse / "notes.txt") for _k, path, _l in picker._entries)

        await pilot.press("right")
        await pilot.pause()
        assert tabs.active == "tab-models" and picker._mode == "models"
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is not picker
    print("browse/models tabs ok")


async def test_selecting_model_and_folder_from_models_tab(tmp: Path) -> None:
    app, _build, _browse, folder, _a, b = make_app(tmp)
    async with app.run_test(size=(140, 45)) as pilot:
        picker = await open_picker(app, pilot)
        await switch_to_models(picker, pilot)

        # Move focus from Tabs to the list and pick a model.
        await pilot.press("down")
        await pilot.pause()
        options = picker.query_one("#picker-options", OptionList)
        assert app.focused is options, app.focused
        index = next(
            i
            for i, (kind, path, _l) in enumerate(picker._entries)
            if kind == "model" and path == str(b)
        )
        options.highlighted = index
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert picker.query_one("#picker-input", Input).value == str(b)
        assert app.screen is picker
        picker.query_one("#picker-use").press()
        await pilot.pause()
        assert app.screen is not picker
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "model")
        assert row._input.value == str(b), row._input.value

        # Picking a tracked folder opens the browse tab at that folder.
        picker = await open_picker(app, pilot)
        await switch_to_models(picker, pilot)
        await pilot.press("down")
        await pilot.pause()
        options = picker.query_one("#picker-options", OptionList)
        assert app.focused is options
        options.highlighted = 0  # first tracked folder root
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        tabs = picker.query_one("#picker-tabs", Tabs)
        assert tabs.active == "tab-browse", tabs.active
        assert picker._mode == "browse"
        assert picker._cwd == folder, picker._cwd
        assert picker.query_one("#picker-input", Input).value == str(folder)
        assert any(
            kind == "file" and path == str(folder / "a.gguf")
            for kind, path, _l in picker._entries
        ), picker._entries
        assert any(
            kind == "dir" and path == str(folder / "sub")
            for kind, path, _l in picker._entries
        ), picker._entries
        await pilot.press("escape")
        await pilot.pause()
    print("model/folder selection ok")


async def test_models_tab_filter(tmp: Path) -> None:
    app, _build, _browse, folder, _a, b = make_app(tmp)
    async with app.run_test(size=(140, 45)) as pilot:
        picker = await open_picker(app, pilot)
        await switch_to_models(picker, pilot)
        field = picker.query_one("#picker-input", Input)
        field.value = "b.gguf"
        await pilot.pause()
        entries = picker._entries
        print("filtered:", entries)
        assert entries and entries[0][0] == "model_root" and entries[0][1] == str(folder)
        assert [path for kind, path, _l in entries if kind == "model"] == [str(b)]
        assert not any(path == str(tmp / "empty_models") for _k, path, _l in entries)

        field.value = ""
        await pilot.pause()
        assert any(
            kind == "model_root" and path == str(tmp / "empty_models")
            for kind, path, _l in picker._entries
        )
        # A path-looking value is not treated as a filter in the models tab
        # after returning to browse: browse still shows the folder contents.
        assert picker._mode == "models"
        await pilot.press("escape")
        await pilot.pause()
    print("models tab filter ok")


async def main(tmp: Path) -> None:
    await test_browse_and_models_tabs(tmp / "a")
    await test_selecting_model_and_folder_from_models_tab(tmp / "b")
    await test_models_tab_filter(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
