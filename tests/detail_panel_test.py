"""Right-hand profile editor: typed arguments, live buttons, external stops."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, Input, ListView, Select, TextArea  # noqa: E402

import switcher.app as app_module  # noqa: E402
from switcher.app import PathPicker, ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402
from switcher.processes import RunningServer  # noqa: E402


def model_path(tmp: Path, stem: str = "a") -> str:
    return str(tmp / f"{stem}.gguf")


def fake_build(tmp: Path, extra: str = "--ctx-size 8192") -> Build:
    engine_dir = tmp / "llama"
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / "llama-server.exe").write_text("", encoding="utf-8")
    command = f"--model {model_path(tmp)} {extra}".strip()
    return Build(
        name="fake",
        path=str(engine_dir),
        binary="llama-server.exe",
        engine="llama.cpp",
        profiles=[Profile(name="p1", command=command, port=18080)],
    )


async def test_fields_follow_the_command(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        flags = detail.visible_flags
        print("rows:", flags[:5], "...", len(flags))
        assert flags == ["port", "model", "ctx-size"], flags
        model = next(row for row in detail._rows if row.flag == "model")
        assert model._input.value == model_path(tmp), model._input.value
        assert detail.query_one("#detail-name", Input).value == "p1"
        port = next(row for row in detail._rows if row.flag == "port")
        assert port._input.value == "18080", port._input.value
    print("detail fields ok")


async def test_apply_keeps_typed_arguments(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "--ctx-size 8192 --flash-attn")])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "ctx-size")
        row._input.value = "16384"
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("command:", command)
        assert "--ctx-size 16384" in command
        assert "--flash-attn" in command
    print("detail apply ok")


async def test_inputs_accept_typing(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "ctx-size")
        row._input.focus()
        await pilot.pause()
        await pilot.press("1", "6", "3", "8", "4")
        await pilot.pause()
        print("typed:", row._input.value)
        assert row._input.value == "16384", row._input.value
        name = detail.query_one("#detail-name", Input)
        name.focus()
        await pilot.pause()
        await pilot.press("x")
        await pilot.pause()
        assert name.value.endswith("x") or name.value == "x", name.value
    print("detail typing ok")


async def test_bool_input_toggles(tmp: Path) -> None:
    """An optional-value bool keeps the value it is given (`on`/`off`/`auto`).

    `--flash-attn [on|off|auto]` is not a plain switch: a bare `--flash-attn`
    makes llama.cpp eat the next token as its value (`--flash-attn --n-cpu-moe`
    → "unknown value for --flash-attn: '--n-cpu-moe'"), and dropping `off` would
    silently fall back to the default `auto`. So the value must round-trip.
    """
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "--flash-attn")])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "flash-attn")
        assert row._input is not None and row._input.value == "on"
        row._input.value = "off"
        await pilot.pause()
        print("bool input after toggle:", row._input.value)
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("with bool off:", command)
        # `off` is a real value for this flag, not "absent".
        assert "--flash-attn off" in command, command

        # Clearing the field is what removes the flag entirely.
        row = next(row for row in detail._rows if row.flag == "flash-attn")
        row._input.value = ""
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("without bool:", command)
        assert "--flash-attn" not in command, command
    print("detail bool ok")


async def test_optional_value_flag_keeps_its_value(tmp: Path) -> None:
    """`--flash-attn on` must stay `--flash-attn on`, never a bare flag.

    A bare `--flash-attn` makes llama.cpp consume the next token as its value,
    which crashed with: unknown value for --flash-attn: '--n-cpu-moe'.
    """
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "--flash-attn on --n-cpu-moe 32")])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "flash-attn")
        assert row._input.value == "on", row._input.value
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("saved:", command)
        assert "--flash-attn on" in command, command
        assert "--n-cpu-moe 32" in command, command
        # Re-applying with no edits must not drift to the bare form.
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        assert app.config.builds[0].profiles[0].command == command
    print("optional value kept ok")


async def test_add_parameter_from_the_engine_list(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        select = detail.query_one("#detail-add", Select)
        # Every engine flag already has a row; collapsed hides the empty ones,
        # so "add parameter" offers exactly those hidden rows. The list is
        # filled once the pane finishes its debounced load.
        offered: list[str] = []
        for _ in range(100):
            offered = [
                value
                for _, value in select._options
                if isinstance(value, str) and value
            ]
            if offered:
                break
            await asyncio.sleep(0.02)
            await pilot.pause()
        print("add offers:", offered[:6], "...", len(offered))
        assert "alias" in offered, offered
        assert all(flag not in detail.visible_flags for flag in offered)
        select.value = "alias"
        detail.query_one("#detail-add-btn").press()
        await pilot.pause()
        assert "alias" in detail.visible_flags, detail.visible_flags
        row = next(row for row in detail._rows if row.flag == "alias")
        row._input.value = "test-alias"
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("with added param:", command)
        assert "--alias test-alias" in command
    print("detail add ok")


async def test_external_server_shows_stop_and_can_be_stopped(tmp: Path) -> None:
    app = SwitcherApp()
    build = fake_build(tmp)
    app.config = Config(builds=[build])
    server = RunningServer(
        pid=99999,
        exe="llama-server",
        name="llama-server",
        build_name=build.name,
        port=18080,
        cmdline=["llama-server", "--model", model_path(tmp), "--port", "18080"],
    )
    calls: list[int] = []
    original = app_module.stop_process
    original_list = app_module.list_servers
    app_module.stop_process = lambda pid: calls.append(pid) or True
    app_module.list_servers = lambda config: [server]
    try:
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            app._servers = [server]
            app._reload_builds()
            app._refresh_detail_state()
            await pilot.pause()
            detail = app.query_one(ProfileDetail)
            assert detail.query_one("#detail-start", Button).disabled
            assert not detail.query_one("#detail-stop", Button).disabled
            assert "running" in str(detail.query_one("#detail-status").render())

            app.action_stop()
            for _ in range(100):
                if calls:
                    break
                await asyncio.sleep(0.02)
            print("stop calls:", calls)
            assert calls == [server.pid], calls
    finally:
        app_module.stop_process = original
        app_module.list_servers = original_list
    print("external stop ok")


async def test_collapse_shows_only_changed_arguments(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        # Collapsed by default: only the arguments already in the profile.
        assert detail.visible_flags == ["port", "model", "ctx-size"]
        # ... and only those rows are mounted. Building a widget for every one
        # of the engine's ~270 flags is what made switching builds crawl.
        assert len(detail._rows) == 3, [row.flag for row in detail._rows]
        detail.query_one("#detail-toggle", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        gpu = next(row for row in detail._rows if row.flag == "gpu-layers")
        ctx = next(row for row in detail._rows if row.flag == "ctx-size")
        port = next(row for row in detail._rows if row.flag == "port")
        rows_before = list(detail._rows)
        print("expanded rows:", len(detail._rows))
        assert gpu.display and ctx.display and port.display
        print("expanded visible:", detail.visible_flags)
        assert detail.visible_flags[0] == "port"
        assert {"ctx-size", "gpu-layers"} <= set(detail.visible_flags)
        detail.query_one("#detail-toggle", Button).press()
        await pilot.pause()
        print("collapsed:", gpu.display, ctx.display, port.display)
        assert not gpu.display, "empty parameter must be hidden"
        assert ctx.display and port.display
        # Collapsing must only hide rows, not rebuild them: rebuilding was what
        # froze the pane for ~200 ms in both directions.
        assert detail._rows == rows_before, "expand/collapse must reuse the rows"
        assert detail.visible_flags == ["port", "model", "ctx-size"]
    print("collapse ok")


async def test_command_section_and_copy(tmp: Path) -> None:
    """The command pane is a live, editable preview under all the parameters."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        command = detail.query_one("#detail-command", TextArea)
        # Always visible: it is the preview, not something behind a toggle.
        assert command.display
        text = command.text
        print("command:", text)
        assert "--ctx-size" in text, text
        # The copy button must actually be on screen: a header row whose whole
        # height went into padding rendered both the label and the button with
        # zero content height, so the button was unclickable but still pressable
        # in a test. Its region has to sit inside the screen.
        copy = detail.query_one("#detail-copy", Button)
        assert copy.display and copy.region.height == 1, copy.region
        assert app.screen.region.contains_region(copy.region), copy.region
        assert copy.region.y < command.region.y, (copy.region, command.region)
        copied: list[str] = []
        app.copy_to_clipboard = lambda text: copied.append(text)  # type: ignore[method-assign]
        copy.press()
        await pilot.pause()
        assert copied and "--ctx-size" in copied[0], copied
    print("command section ok")


async def test_extra_flags_are_typed_into_the_command(tmp: Path) -> None:
    """The preview is also the free-text field: typing appends flags to the run."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        command = detail.query_one("#detail-command", TextArea)
        assert "--ctx-size" in command.text
        assert "--host 0.0.0.0" not in command.text

        # Append by hand, as a user would.
        command.text = command.text + " --host 0.0.0.0"
        await pilot.pause()
        assert "--host" in detail._command_text(), detail._command_text()
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        saved = app.config.builds[0].profiles[0].command
        print("saved command:", saved)
        assert "--host 0.0.0.0" in saved and "--ctx-size" in saved

        # Editing a row keeps the hand-written tail and refreshes the preview.
        row = next(row for row in detail._rows if row.flag == "ctx-size")
        row._input.value = "4096"
        detail._refresh_command_field()
        await pilot.pause()
        assert "--ctx-size 4096" in command.text, command.text
        assert "--host 0.0.0.0" in command.text, command.text

        # The tail belongs to the profile, not the pane: reloading starts clean.
        assert detail._extra == ["--host", "0.0.0.0"], detail._extra
        detail._extra_owner = None
        detail.load(detail._build, detail._build.profiles[0])
        await pilot.pause()
        assert detail._extra == [], detail._extra
    print("extra flags in the command ok")


async def test_pasted_quoted_value_is_clean_and_stable(tmp: Path) -> None:
    """Explorer's "Copy as path" is quoted; the app must not store the quotes.

    A quoted value used to be quoted again on every save (`\\"` -> `\\\\\\"`),
    and the mismatched preview leaked `--port`/`--log-file` into the profile.
    """
    app = SwitcherApp()
    build = fake_build(tmp, f"--mmproj {tmp / 'old.gguf'}")
    app.config = Config(builds=[build])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        spaced = tmp / "my model.gguf"
        row = next(row for row in detail._rows if row.flag == "mmproj")
        row._input.value = f'"{spaced}"'
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        profile = app.config.builds[0].profiles[0]
        first = profile.command
        print("saved after paste:", first)
        assert f'--mmproj "{spaced}"' in first, first
        assert '\\"' not in first, first
        assert "--port" not in first and "--log-file" not in first, first

        # Saving again (no edits) must be a no-op, not another escape layer.
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        assert profile.command == first, (first, profile.command)
    print("quoted value stable ok")


async def test_port_is_a_parameter(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        port = next(row for row in detail._rows if row.flag == "port")
        assert port._input.value == "18080"
        port._input.value = "19090"
        detail.query_one("#detail-apply", Button).press()
        await pilot.pause()
        profile = app.config.builds[0].profiles[0]
        print("profile port:", profile.port, profile.command)
        assert profile.port == 19090
        assert "--port" not in profile.command
        assert "--port 19090" in detail._command_text()
    print("port parameter ok")


async def test_strata_has_one_model_choice(tmp: Path) -> None:
    root = tmp / "poly"
    terminal = root / "terminal"
    (terminal / "serve").mkdir(parents=True)
    (terminal / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    (terminal / ".venv" / "Scripts").mkdir(parents=True)
    (terminal / ".venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    (terminal / "engine-poly").mkdir()
    (terminal / "engine-poly" / "strata-poly.exe").write_text("", encoding="utf-8")
    cfg = terminal / "strata-a.json"
    cfg.write_text('{"display_name": "Model A", "port": 8080}', encoding="utf-8")
    build = Build(
        name="poly",
        path=str(root),
        binary="strata-poly.exe",
        engine="strata",
        profiles=[Profile(name="p", config=str(cfg), port=8080)],
    )
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        assert not detail.query("#detail-model")
        assert detail.query_one("#detail-config-box").display
        assert not any(row.flag == "model" for row in detail._rows)
    print("strata single model choice ok")


async def test_sort_toggle_orders_flags_and_favorites(tmp: Path) -> None:
    """The sort button next to `collapse` switches parsed order <-> alphabetical.

    Favorites stay in their own group at the top; in alphabetical mode each
    group is sorted by name, in parsed mode the engine's `--help` order wins.
    """
    app = SwitcherApp()
    app.config = Config(
        builds=[fake_build(tmp, "--ctx-size 8192 --jinja")],
        favorites={"llama.cpp": ["jinja", "ctx-size"]},
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        sort_button = detail.query_one("#detail-sort", Button)

        def flags() -> list[str]:
            return detail.visible_flags

        assert str(sort_button.label) == "sort: parsed", sort_button.label
        assert flags() == ["port", "jinja", "ctx-size", "model"], flags()

        sort_button.press()
        await pilot.pause()
        assert str(sort_button.label) == "sort: a-z", sort_button.label
        # Favorites first, alphabetical inside each group.
        assert flags() == ["port", "ctx-size", "jinja", "model"], flags()

        detail.query_one("#detail-toggle", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        expanded = flags()
        favorites = ["ctx-size", "jinja"]
        assert expanded[:2] == ["port", "ctx-size"], expanded[:3]
        assert "jinja" in expanded[:3], expanded[:4]
        assert expanded[3:] == sorted(expanded[3:]), "plain flags sorted A-Z"
        assert set(favorites).issubset(set(expanded))

        sort_button.press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        assert str(sort_button.label) == "sort: parsed", sort_button.label
        # Parsed order groups favorites first, then follows the engine's order.
        parsed = flags()
        assert parsed[:3] == ["port", "jinja", "ctx-size"], parsed[:4]
        assert sorted(parsed) == sorted(expanded), "toggling must not lose flags"
        print("sort toggle ok:", parsed[:4], "->", len(parsed), "flags")


async def test_favorite_flags_move_to_the_top(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "--ctx-size 8192 --jinja")])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "jinja")
        assert row._fav_button is not None
        row.set_tools_visible(True)
        row._fav_button.press()
        await pilot.pause()
        print("favorites:", app.config.favorites)
        assert app.config.favorites.get("llama.cpp") == ["jinja"]
        assert detail.visible_flags == ["port", "jinja", "model", "ctx-size"]
        first_plain = next(row for row in detail._rows if row.flag == "model")
        assert first_plain.styles.margin.top == 1, "blank line before the plain group"
    print("favorite flags ok")


async def test_favorites_keep_order_and_stay_visible(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[fake_build(tmp)],
        favorites={"llama.cpp": ["gpu-layers", "flash-attn"]},
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        collapsed = detail.visible_flags
        print("collapsed favorite rows:", collapsed)
        assert collapsed[:3] == ["port", "gpu-layers", "flash-attn"], collapsed
        fav_row = next(row for row in detail._rows if row.flag == "gpu-layers")
        plain_row = next(row for row in detail._rows if row.flag == "model")
        assert float(fav_row._fav_button.styles.opacity) == 1, "favorite star is always shown"
        assert float(plain_row._fav_button.styles.opacity) == 0, "non-favorite star waits for hover"
        assert plain_row.styles.margin.top == 1, "blank line before the plain group"
        assert fav_row.styles.margin.top == 0, "no blank line inside the favorite group"
        detail.query_one("#detail-toggle").press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        expanded = detail.visible_flags
        print("expanded favorite rows:", expanded[:3])
        assert expanded[:3] == ["port", "gpu-layers", "flash-attn"], expanded
        # The stored order wins over the engine's spec order after a rebuild.
        app.config.favorites["llama.cpp"] = ["flash-attn", "gpu-layers"]
        detail._collapsed = True
        detail.load(detail._build, detail._profile)
        await pilot.pause()
        reordered = detail.visible_flags
        print("reordered favorite rows:", reordered[:3])
        assert reordered[:3] == ["port", "flash-attn", "gpu-layers"], reordered
    print("favorite order and visibility ok")


async def test_star_is_clickable_without_hover(tmp: Path) -> None:
    """A click straight onto the star column must toggle, even before hover.

    Three separate defects made the star feel unresponsive:
    * `disabled` while not hovered -- a disabled button eats the click;
    * `visibility: hidden` -- a hidden widget has a zero-size region, so the
      click aimed at the star column hit nothing;
    * the 0.2 s press animation (`-active`) -- `Button._on_click` ignores clicks
      while it runs, so a quick second click did nothing.
    """
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)], favorites={"llama.cpp": ["ctx-size"]})
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        # The star has a region only after the pane's first layout pass.
        for _ in range(100):
            row = next(row for row in detail._rows if row.flag == "ctx-size")
            if row._fav_button.region.width > 0:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        states: list[bool] = []
        # Straight clicks with no hover and no pause: every one must toggle.
        for _ in range(4):
            row = next(row for row in detail._rows if row.flag == "ctx-size")
            button = row._fav_button
            assert not button.disabled, "the star must never be disabled"
            assert button.region.width > 0, "an un-hovered star keeps its region"
            await pilot.click(None, offset=(button.region.x + 1, button.region.y))
            row = next(row for row in detail._rows if row.flag == "ctx-size")
            states.append(row._favorite)
        print("favorite toggles:", states)
        assert states == [False, True, False, True], states
    print("star clickable without hover ok")


async def test_argument_path_button_opens_a_picker(tmp: Path) -> None:
    """Only path arguments get the `…` browser; numbers/bools do not."""
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        rows = {row.flag: row for row in detail._rows}
        assert rows["model"]._pick_button is not None
        assert rows["model"]._pick_button.display
        assert not rows["ctx-size"]._pick_button.display, "int flag must not browse"
        row = rows["model"]
        row._pick_button.press()
        await pilot.pause()
        picker = app.screen
        assert isinstance(picker, PathPicker), picker
        picked = str(tmp / "picked model.gguf")
        picker.query_one("#picker-input", Input).value = picked
        picker.query_one("#picker-use", Button).press()
        await pilot.pause()
        assert row._input.value == picked, row._input.value
    print("argument path picker ok")


async def test_selection_switches_the_detail(tmp: Path) -> None:
    app = SwitcherApp()
    build = fake_build(tmp)
    build.profiles.append(Profile(name="p2", command=f"--model {model_path(tmp, 'b')} -c 4096"))
    app.config = Config(builds=[build])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#profile-list", ListView).index = 1
        await pilot.pause()
        await asyncio.sleep(0.12)
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        assert detail.query_one("#detail-name", Input).value == "p2"
        assert detail.visible_flags[:3] == ["port", "model", "ctx-size"]
        model = next(row for row in detail._rows if row.flag == "model")
        assert model._input.value == model_path(tmp, "b")
    print("detail selection ok")


async def test_row_edit_refreshes_preview_before_next_field_keystroke(tmp: Path) -> None:
    """Editing a row must repaint the preview, or the next field edit corrupts it.

    With a stale preview, typing into the command field diffed against the old
    prefix and adopted the whole generated command as a hand-written tail, so the
    profile was saved with the flag twice.
    """
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        command = detail.query_one("#detail-command", TextArea)

        row = next(row for row in detail._rows if row.flag == "ctx-size")
        row._input.value = "16384"
        # The debounced repaint needs a real tick.
        await asyncio.sleep(0.2)
        await pilot.pause()
        assert "--ctx-size 16384" in command.text, command.text

        # A keystroke in the field now only adds the tail; no duplicated flags.
        command.text = command.text + " --jinja"
        await pilot.pause()
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        saved = app.config.builds[0].profiles[0].command
        print("saved:", saved)
        assert saved.count("--ctx-size") == 1, saved
        assert "--ctx-size 16384" in saved, saved
        assert "--jinja" in saved, saved
    print("row edit refreshes preview ok")


async def main(tmp: Path) -> None:
    await test_fields_follow_the_command(tmp / "a")
    await test_inputs_accept_typing(tmp / "a2")
    await test_bool_input_toggles(tmp / "a3")
    await test_optional_value_flag_keeps_its_value(tmp / "a3b")
    await test_apply_keeps_typed_arguments(tmp / "b")
    await test_add_parameter_from_the_engine_list(tmp / "c")
    await test_collapse_shows_only_changed_arguments(tmp / "c2")
    await test_command_section_and_copy(tmp / "c3")
    await test_extra_flags_are_typed_into_the_command(tmp / "c3b")
    await test_pasted_quoted_value_is_clean_and_stable(tmp / "c3c")
    await test_port_is_a_parameter(tmp / "c4")
    await test_external_server_shows_stop_and_can_be_stopped(tmp / "d")
    await test_strata_has_one_model_choice(tmp / "d2")
    await test_sort_toggle_orders_flags_and_favorites(tmp / "d2b")
    await test_favorite_flags_move_to_the_top(tmp / "d3")
    await test_favorites_keep_order_and_stay_visible(tmp / "d4")
    await test_star_is_clickable_without_hover(tmp / "d5")
    await test_argument_path_button_opens_a_picker(tmp / "d6")
    await test_selection_switches_the_detail(tmp / "e")
    await test_row_edit_refreshes_preview_before_next_field_keystroke(tmp / "e2")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
