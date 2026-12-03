"""Right-hand profile editor: typed arguments, live buttons, external stops."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, Input, ListView, Select, Static  # noqa: E402

import switcher.app as app_module  # noqa: E402
from switcher.app import ProfileDetail, SwitcherApp  # noqa: E402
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
        flags = [row.flag for row in detail._rows]
        print("rows:", flags[:5], "...", len(flags))
        assert flags == ["port", "ctx-size"], flags
        model = detail.query_one("#detail-model", Select)
        assert model.value == model_path(tmp), model.value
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


async def test_bool_checkbox_toggles(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "--flash-attn")])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        row = next(row for row in detail._rows if row.flag == "flash-attn")
        assert row._check is not None and row._check.value is True
        row._check.value = False
        await pilot.pause()
        print("checkbox after toggle:", row._check.value)
        assert row._check.value is False
        detail.query_one("#detail-apply").press()
        await pilot.pause()
        command = app.config.builds[0].profiles[0].command
        print("without bool:", command)
        assert "--flash-attn" not in command
    print("detail bool ok")


async def test_add_parameter_from_the_engine_list(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        select = detail.query_one("#detail-add", Select)
        assert any(value == "alias" for _, value in select._options)
        select.value = "alias"
        detail.query_one("#detail-add-btn").press()
        await pilot.pause()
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
        assert [row.flag for row in detail._rows] == ["port", "ctx-size"]
        detail.query_one("#detail-toggle", Button).press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        gpu = next(row for row in detail._rows if row.flag == "gpu-layers")
        ctx = next(row for row in detail._rows if row.flag == "ctx-size")
        port = next(row for row in detail._rows if row.flag == "port")
        print("expanded rows:", len(detail._rows))
        assert gpu.display and ctx.display and port.display
        detail.query_one("#detail-toggle", Button).press()
        await pilot.pause()
        print("collapsed:", gpu.display, ctx.display, port.display)
        assert not gpu.display, "empty parameter must be hidden"
        assert ctx.display and port.display
    print("collapse ok")


async def test_command_section_and_copy(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp)])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        command = detail.query_one("#detail-command", Static)
        assert not command.display
        detail.query_one("#detail-command-toggle", Button).press()
        await pilot.pause()
        text = str(command.render())
        print("command:", text)
        assert command.display and "--ctx-size" in text
        copied: list[str] = []
        app.copy_to_clipboard = lambda text: copied.append(text)  # type: ignore[method-assign]
        detail.query_one("#detail-copy", Button).press()
        await pilot.pause()
        assert copied and "--ctx-size" in copied[0], copied
    print("command section ok")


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
        assert not detail.query_one("#detail-model-box").display
        assert detail.query_one("#detail-config-box").display
        assert not any(row.flag == "model" for row in detail._rows)
    print("strata single model choice ok")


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
        assert [row.flag for row in detail._rows] == ["port", "jinja", "ctx-size"]
        first_plain = next(row for row in detail._rows if row.flag == "ctx-size")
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
        collapsed = [row.flag for row in detail._rows]
        print("collapsed favorite rows:", collapsed)
        assert collapsed[:3] == ["port", "gpu-layers", "flash-attn"], collapsed
        fav_row = next(row for row in detail._rows if row.flag == "gpu-layers")
        plain_row = next(row for row in detail._rows if row.flag == "ctx-size")
        assert float(fav_row._fav_button.styles.opacity) == 1, "favorite star is always shown"
        assert float(plain_row._fav_button.styles.opacity) == 0, "non-favorite star waits for hover"
        assert plain_row.styles.margin.top == 1, "blank line before the plain group"
        assert fav_row.styles.margin.top == 0, "no blank line inside the favorite group"
        detail.query_one("#detail-toggle").press()
        await pilot.pause()
        await asyncio.sleep(0.1)
        await pilot.pause()
        expanded = [row.flag for row in detail._rows]
        print("expanded favorite rows:", expanded[:3])
        assert expanded[:3] == ["port", "gpu-layers", "flash-attn"], expanded
        # The stored order wins over the engine's spec order after a rebuild.
        app.config.favorites["llama.cpp"] = ["flash-attn", "gpu-layers"]
        detail._expanded_once = False
        detail._collapsed = True
        detail.load(detail._build, detail._profile)
        await pilot.pause()
        reordered = [row.flag for row in detail._rows]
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
        assert [row.flag for row in detail._rows][:2] == ["port", "ctx-size"]
        assert detail.query_one("#detail-model", Select).value == model_path(tmp, "b")
    print("detail selection ok")


async def main(tmp: Path) -> None:
    await test_fields_follow_the_command(tmp / "a")
    await test_inputs_accept_typing(tmp / "a2")
    await test_bool_checkbox_toggles(tmp / "a3")
    await test_apply_keeps_typed_arguments(tmp / "b")
    await test_add_parameter_from_the_engine_list(tmp / "c")
    await test_collapse_shows_only_changed_arguments(tmp / "c2")
    await test_command_section_and_copy(tmp / "c3")
    await test_port_is_a_parameter(tmp / "c4")
    await test_external_server_shows_stop_and_can_be_stopped(tmp / "d")
    await test_strata_has_one_model_choice(tmp / "d2")
    await test_favorite_flags_move_to_the_top(tmp / "d3")
    await test_favorites_keep_order_and_stay_visible(tmp / "d4")
    await test_star_is_clickable_without_hover(tmp / "d5")
    await test_selection_switches_the_detail(tmp / "e")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
