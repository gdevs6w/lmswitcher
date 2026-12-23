"""Keyboard-first navigation: arrows and Tab everywhere, Space/Enter activate."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, Checkbox, ListView, Select  # noqa: E402

import switcher.runner as runner  # noqa: E402
from switcher.app import (  # noqa: E402
    BuildForm,
    ParamPool,
    ParamRow,
    ProfileDetail,
    SettingsScreen,
    SwitcherApp,
)
from switcher.config import Build, Config, Profile, load_config, save_config  # noqa: E402
from switcher.engines import Engine  # noqa: E402
from switcher.flags import FlagSpec  # noqa: E402


def focused_id(app) -> str:
    widget = app.focused
    return getattr(widget, "id", None) or type(widget).__name__


def focused_flag(app) -> str | None:
    node = app.focused
    while node is not None:
        if isinstance(node, ParamRow):
            return node.flag
        node = node.parent
    return None


def fake_build(
    tmp: Path,
    name: str = "b1",
    command: str = "",
    profiles: list[str] | None = None,
) -> Build:
    root = tmp / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "llama-server.exe").write_text("", encoding="utf-8")
    names = profiles or ["p1"]
    return Build(
        name=name,
        path=str(root),
        binary="llama-server.exe",
        engine="llama.cpp",
        profiles=[
            Profile(name=profile_name, command=command, port=18080 + index)
            for index, profile_name in enumerate(names)
        ],
    )


def big_engine() -> Engine:
    specs: dict[str, FlagSpec] = {"port": FlagSpec(name="port", value_type="int")}
    for i in range(100):
        specs[f"f{i:03d}"] = FlagSpec(name=f"f{i:03d}", kind="bool")
    return Engine(family="llama.cpp", specs=specs)


async def test_settings_arrows_and_tab() -> None:
    save_config(Config())
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, SettingsScreen), screen
        assert focused_id(app) == "proxy-enabled"

        # Down walks every field and wraps around back to the first one.
        order = [
            "proxy-auto-port",
            "proxy-stop-old",
            "proxy-route",
            "proxy-host",
            "proxy-port",
            "ok",
            "cancel",
            "proxy-enabled",
        ]
        for expected in order:
            await pilot.press("down")
            await pilot.pause()
            assert focused_id(app) == expected, (expected, focused_id(app))

        await pilot.press("up")
        await pilot.pause()
        assert focused_id(app) == "cancel", focused_id(app)

        # Tab walks the same fields (and Shift+Tab goes back).
        screen.query_one("#proxy-enabled", Checkbox).focus()
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert focused_id(app) == "proxy-auto-port", focused_id(app)
        await pilot.press("shift+tab")
        await pilot.pause()
        assert focused_id(app) == "proxy-enabled", focused_id(app)

        # Space/Enter toggle a checkbox.
        enabled = screen.query_one("#proxy-enabled", Checkbox)
        assert enabled.value is False
        await pilot.press("space")
        await pilot.pause()
        assert enabled.value is True
        await pilot.press("enter")
        await pilot.pause()
        assert enabled.value is False
        await pilot.press("space")
        await pilot.pause()
        assert enabled.value is True

        # Arrows on a closed select move focus; Space/Enter opens its menu.
        route = screen.query_one("#proxy-route", Select)
        route.focus()
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        assert focused_id(app) == "proxy-host", focused_id(app)
        assert route.expanded is False
        route.focus()
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert route.expanded is True, "space should open the select menu"
        await pilot.press("down")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert route.expanded is False
        assert route.value == "active", route.value
        assert isinstance(app.focused, Select), app.focused

        # Esc closes the menu first, not the dialog.
        await pilot.press("enter")
        await pilot.pause()
        assert route.expanded is True
        await pilot.press("escape")
        await pilot.pause()
        assert route.expanded is False
        assert app.screen is screen, "Esc on an open menu closed the dialog"

        # Space also activates the highlighted option in the open menu.
        await pilot.press("enter")
        await pilot.pause()
        assert route.expanded is True
        await pilot.press("up")
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert route.expanded is False
        assert route.value == "model", route.value

        # Space presses a focused button (Cancel closes without saving).
        screen.query_one("#cancel", Button).focus()
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert app.screen is not screen, "space did not press Cancel"
    print("settings arrows/tab ok")


async def test_ctrl_s_saves_from_anywhere() -> None:
    save_config(Config())
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, SettingsScreen)
        screen.query_one("#proxy-auto-port", Checkbox).value = False
        screen.query_one("#proxy-enabled", Checkbox).focus()
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.screen is not screen, "Ctrl+S did not save/close"
        assert load_config().proxy.auto_port is False
    print("ctrl+s ok")


async def test_build_form_arrows_and_space() -> None:
    save_config(Config())
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm), form
        assert focused_id(app) == "path"

        for expected in ("engine", "binary", "name", "ok", "cancel", "path"):
            await pilot.press("down")
            await pilot.pause()
            assert focused_id(app) == expected, (expected, focused_id(app))

        await pilot.press("up")
        await pilot.pause()
        assert focused_id(app) == "cancel", focused_id(app)
        await pilot.press("space")
        await pilot.pause()
        assert app.screen is not form, "space did not press Cancel"
    print("build form arrows/space ok")


async def test_profile_form_arrows(tmp: Path) -> None:
    save_config(Config())
    build = fake_build(tmp, command="--ctx-size 4096")
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.action_clone_profile()
        await pilot.pause()
        form = app.screen
        assert type(form).__name__ == "ProfileForm", form
        assert focused_id(app) == "name", focused_id(app)
        for expected in ("port", "command", "ok", "cancel", "name"):
            await pilot.press("down")
            await pilot.pause()
            assert focused_id(app) == expected, (expected, focused_id(app))
        form.query_one("#cancel", Button).focus()
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        assert app.screen is not form, "space did not press Cancel"
    print("profile form arrows ok")


async def test_detail_params_arrows_and_tab(tmp: Path) -> None:
    build = fake_build(tmp, command="--ctx-size 8192 --jinja")
    app = SwitcherApp()
    app.config = Config(builds=[build], favorites={"llama.cpp": ["threads"]})
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await asyncio.sleep(0.15)
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        flags = detail.visible_flags
        assert len(flags) >= 3, flags
        rows = {
            row.flag: row for row in detail._rows if row.display and row._input is not None
        }
        first = rows[flags[0]]
        first._input.focus()
        await pilot.pause()
        assert focused_flag(app) == flags[0]

        # Down walks the parameter rows in order.
        for flag in flags[1:]:
            await pilot.press("down")
            await pilot.pause()
            assert focused_flag(app) == flag, (flag, focused_flag(app))
        # Past the last row: the next control below the list.
        await pilot.press("down")
        await pilot.pause()
        assert focused_id(app) == "detail-add", focused_id(app)
        await pilot.press("up")
        await pilot.pause()
        assert focused_flag(app) == flags[-1], focused_flag(app)
        # Up from the first row: the filter, then the last control above it.
        for _ in range(len(flags) - 1):
            await pilot.press("up")
            await pilot.pause()
        assert focused_flag(app) == flags[0], focused_flag(app)
        await pilot.press("up")
        await pilot.pause()
        assert focused_id(app) == "detail-param-filter", focused_id(app)
        await pilot.press("up")
        await pilot.pause()
        assert focused_id(app) == "detail-toggle", focused_id(app)

        # Tab from a parameter input goes to the next parameter input.
        first._input.focus()
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert focused_flag(app) == flags[1], focused_flag(app)

        # The build select moves focus with arrows instead of opening.
        build_select = detail.query_one("#detail-build", Select)
        build_select.focus()
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        assert build_select.expanded is False
        assert focused_id(app) == "detail-sort", focused_id(app)

        # Space presses detail buttons too.
        toggle = detail.query_one("#detail-toggle", Button)
        toggle.focus()
        await pilot.pause()
        before = detail._collapsed
        await pilot.press("space")
        await pilot.pause()
        assert detail._collapsed is not before, "space did not press the button"
    print("detail params arrows/tab ok")


async def test_pool_params_arrows_cross_window(tmp: Path) -> None:
    original = runner.engine_for
    runner.engine_for = lambda build: big_engine()  # type: ignore[assignment]
    try:
        build = Build(
            name="eng",
            path=str(tmp),
            binary="llama-server.exe",
            engine="llama.cpp",
            profiles=[Profile(name="p", command="", port=8080)],
        )
        app = SwitcherApp()
        app.config = Config(builds=[build])
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.pause()
            detail = app.query_one(ProfileDetail)
            detail.load(build, build.profiles[0])
            await pilot.pause(0.2)
            detail.query_one("#detail-toggle").press()
            for _ in range(60):
                await pilot.pause(0.02)
                if detail._pool_active:
                    break
            assert detail._pool_active, "pool should be active"
            pool = detail.query_one(ParamPool)
            rows = [row for row in pool.rows if row.display]
            assert rows, "no pool rows"
            rows[0]._input.focus()
            await pilot.pause()
            start_flag = focused_flag(app)
            assert start_flag == detail._desired[0][0], start_flag

            # Walk past the mounted window; the pool must re-bind under focus.
            for _ in range(62):
                await pilot.press("down")
                await pilot.pause()
                await asyncio.sleep(0.002)
                await pilot.pause()
            row = next(
                (row for row in pool.rows if row._input is not None and row._input.has_focus),
                None,
            )
            assert row is not None, "focus left the pool rows"
            position = detail._param_position(row)
            assert position == 62, position
            assert row.flag == detail._desired[62][0], (row.flag, detail._desired[62][0])
            window = min(pool.window_size, pool.total)
            assert pool.window_offset <= position < pool.window_offset + window, (
                pool.window_offset,
                position,
                window,
            )

            for _ in range(5):
                await pilot.press("up")
                await pilot.pause()
                await asyncio.sleep(0.002)
                await pilot.pause()
            row = next(
                (row for row in pool.rows if row._input is not None and row._input.has_focus),
                None,
            )
            assert row is not None
            assert detail._param_position(row) == 57
    finally:
        runner.engine_for = original  # type: ignore[assignment]
    print("pool params arrows ok")


async def test_lists_and_panes_keyboard(tmp: Path) -> None:
    build_a = fake_build(tmp, "a", profiles=["p1"])
    build_b = fake_build(tmp, "b", profiles=["p2"])
    app = SwitcherApp()
    app.config = Config(builds=[build_a, build_b])
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build_list = app.query_one("#build-list", ListView)
        profile_list = app.query_one("#profile-list", ListView)
        assert app.focused is build_list

        # Header add buttons are mouse shortcuts, not Tab stops (a/n/c exist).
        for button_id in ("add-build", "add-profile", "clone-profile"):
            assert app.query_one(f"#{button_id}", Button).can_focus is False, button_id

        # Right/Left switch between the builds and profiles lists.
        await pilot.press("right")
        await pilot.pause()
        assert app.focused is profile_list, app.focused
        await pilot.press("left")
        await pilot.pause()
        assert app.focused is build_list, app.focused

        # Builds are selected with arrows exactly like profiles.
        assert app._selected_build().name == "a"
        await pilot.press("down")
        await pilot.pause()
        assert app._selected_build().name == "b", app._selected_build()
        assert build_list.index == 2, build_list.index
        await pilot.press("up")
        await pilot.pause()
        assert app._selected_build().name == "a", app._selected_build()

        # Right from the profile list enters the editor.
        profile_list.focus()
        await pilot.pause()
        await pilot.press("right")
        await pilot.pause()
        assert focused_id(app) == "detail-name", focused_id(app)

        # Tab order goes list -> filter -> profile list -> editor.
        build_list.focus()
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert focused_id(app) == "profile-filter", focused_id(app)
        await pilot.press("tab")
        await pilot.pause()
        assert focused_id(app) == "profile-list", focused_id(app)
        await pilot.press("tab")
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        assert detail._owns_focus(app.focused), app.focused
    print("lists/pane navigation ok")


async def main(tmp: Path) -> None:
    await test_settings_arrows_and_tab()
    await test_ctrl_s_saves_from_anywhere()
    await test_build_form_arrows_and_space()
    await test_profile_form_arrows(tmp / "f")
    await test_detail_params_arrows_and_tab(tmp / "d")
    await test_pool_params_arrows_cross_window(tmp / "p")
    await test_lists_and_panes_keyboard(tmp / "l")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
