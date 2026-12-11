"""Profile rows: visible selection, inline add buttons, double-click to edit."""

import asyncio
import sys
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, Input, ListView  # noqa: E402

from switcher.app import ProfileForm, SelectableList, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402

SCRIPT = "import time; print('up', flush=True); time.sleep(30)"


def fake_build(name: str = "fake") -> Build:
    return Build(
        name=name,
        path=sys.executable,
        binary="python",
        profiles=[
            Profile(name="p1", command=f'-c "{SCRIPT}"', port=18080),
            Profile(name="p2", command=f'-c "{SCRIPT}"', port=18081),
        ],
    )


async def make_app(pilot, build: Build | None = None) -> SwitcherApp:
    app = SwitcherApp()
    app.config = Config(builds=[build or fake_build()])
    await pilot.pause()
    app._reload_builds()
    await pilot.pause()
    return app


async def test_selection_is_visible(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        view = app.query_one("#profile-list", ListView)
        row = view.children[1].query_one(".profile-row")
        await pilot.click(row, offset=(2, 0))
        await pilot.pause()

        item = view.children[1]
        print("index:", view.index, "classes:", sorted(item.classes))
        assert view.index == 1, view.index
        assert item.has_class("-highlight"), "clicked row must be highlighted"
        assert view.has_focus, "clicking a profile must focus its list"

        # The highlight is actually painted, not just a class.
        svg = app.export_screenshot()
        painted = "#0178d4" in svg.lower() or "#0c3555" in svg.lower()
        assert painted, "the selected row is not painted"

        # It stays visible through background refreshes.
        for _ in range(4):
            app._set_status()
            await asyncio.sleep(0.15)
            await pilot.pause()
            assert item.has_class("-highlight"), "selection disappeared"

        # Rebuilding the rows keeps the highlight on the same index instead of
        # leaving an index with no visibly selected row.
        app._reload_profiles()
        await pilot.pause()
        rebuilt = view.children[1]
        print("after rebuild:", sorted(rebuilt.classes))
        assert rebuilt.has_class("-highlight"), "highlight lost on rebuild"
    print("selection visible ok")


async def test_unfocused_list_is_not_darkened(tmp: Path) -> None:
    """The selected row keeps its colour when the other pane has focus."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build_item = app.query_one("#build-list", ListView).children[0]
        profile_view = app.query_one("#profile-list", SelectableList)
        profile_item = profile_view.children[0]
        profile_view.focus()
        await pilot.pause()
        print(
            "build bg:",
            build_item.styles.background,
            "profile bg:",
            profile_item.styles.background,
        )
        assert build_item.styles.background == profile_item.styles.background
    print("no blur dimming ok")


async def test_build_switch_keeps_each_builds_profile(tmp: Path) -> None:
    """Switching builds remembers the profile chosen in each one."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build("alpha"), fake_build("beta")])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build_view = app.query_one("#build-list", ListView)
        profile_view = app.query_one("#profile-list", SelectableList)

        profile_view.focus()
        profile_view.index = 1
        await pilot.pause()
        # Switch to beta: it starts on its own first profile, not row 1.
        build_view.focus()
        build_view.index = 1
        await pilot.pause()
        await asyncio.sleep(0.05)
        await pilot.pause()
        assert profile_view.index == 0, profile_view.index

        # Pick beta's second profile, then go back to alpha.
        profile_view.focus()
        profile_view.index = 1
        await pilot.pause()
        build_view.focus()
        build_view.index = 0
        await pilot.pause()
        await asyncio.sleep(0.05)
        await pilot.pause()
        assert profile_view.index == 1, profile_view.index
        assert app._selected_build().name == "alpha"
        assert app._selected_profile().name == "p2"
    print("per-build profile selection ok")


async def test_add_buttons_reuse_actions(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    opened: list[str] = []

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()

        app.action_add_build = lambda initial_path="": opened.append(
            f"build:{initial_path}"
        )
        app.action_add_profile = lambda: opened.append("profile")

        app.query_one("#add-build", Button).press()
        await pilot.pause()
        app.query_one("#add-profile", Button).press()
        await pilot.pause()

        print("opened:", opened)
        assert opened == ["build:", "profile"], opened
    print("add buttons reuse actions ok")


async def test_add_profile_button_is_inline(tmp: Path) -> None:
    """The button adds a profile in the pane (no dialog) and focuses its name."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]
        app.query_one("#add-profile", Button).press()
        await pilot.pause()
        # No modal dialog: the draft is appended straight away.
        assert app.screen is app.screen_stack[0], "a dialog opened"
        assert len(build.profiles) == 3, [p.name for p in build.profiles]
        new = build.profiles[-1]
        assert new.name == "profile", new.name
        # The new draft is selected and its name field is focused for typing.
        name_input = app.query_one("#detail-name", Input)
        assert name_input.has_focus, "name field not focused"
        assert name_input.value == "profile", name_input.value
    print("add profile inline ok")


async def test_double_click_opens_editor(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        view = app.query_one("#profile-list", ListView)
        row = view.children[1].query_one(".profile-row")

        await pilot.click(row, offset=(2, 0), times=2)
        await pilot.pause()
        form = app.screen
        print("screen after double click:", type(form).__name__)
        assert isinstance(form, ProfileForm), form
        assert form._editing is not None, "editing the wrong thing"
        assert form._editing.name == "p2", form._editing
        # The form is prefilled with the profile's own values.
        assert form.query_one("#name", Input).value == "p2"
        assert "time.sleep(30)" in form.query_one("#command", Input).value
        assert form.query_one("#port", Input).value == "18081"
        form._close(None)
        await pilot.pause()
    print("double click edits ok")


async def test_editing_a_profile_saves_in_place(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build()])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]
        original = build.profiles[1]

        app.push_screen(
            ProfileForm("llama.cpp", build, profile=original),
            lambda edited: app._apply_profile_edit(build, original, edited),
        )
        await pilot.pause()
        form = app.screen
        form.query_one("#name", Input).value = "renamed"
        form._submit()
        # The dismiss callback runs after the screen closes, so wait for the
        # effect, not for the screen.
        for _ in range(200):
            if [p.name for p in build.profiles] == ["p1", "renamed"]:
                break
            await pilot.pause()
            await asyncio.sleep(0.02)
        names = [p.name for p in build.profiles]
        print("profiles after edit:", names)
        assert names == ["p1", "renamed"], names
        assert len(build.profiles) == 2, "edit must not append a third profile"
    print("edit in place ok")


async def test_double_click_on_button_does_not_edit(tmp: Path) -> None:
    """Left as a placeholder: profile rows no longer contain buttons."""
    print("button double click skipped")


async def main(tmp: Path) -> None:
    await test_selection_is_visible(tmp / "a")
    await test_unfocused_list_is_not_darkened(tmp / "a2")
    await test_build_switch_keeps_each_builds_profile(tmp / "a3")
    await test_add_buttons_reuse_actions(tmp / "b")
    await test_add_profile_button_is_inline(tmp / "c")
    await test_double_click_opens_editor(tmp / "d")
    await test_editing_a_profile_saves_in_place(tmp / "e")
    await test_double_click_on_button_does_not_edit(tmp / "f")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=240))
    print("all ok")
