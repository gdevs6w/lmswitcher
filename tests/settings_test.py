"""Settings menu (F2) toggles and saves the proxy options."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Button, Checkbox, Input, Select, Static  # noqa: E402

from switcher import app as app_module  # noqa: E402
from switcher.app import SettingsScreen, SwitcherApp  # noqa: E402
from switcher.config import Config, ProxySettings, load_config, save_config  # noqa: E402


def patch_proxy(spawned: list, stopped: list):
    original_spawn = app_module.proxy.spawn_proxy
    original_stop = app_module.proxy.stop_proxy

    def fake_spawn(config):
        spawned.append(config.proxy.listen_port)
        return 4242, f"http://127.0.0.1:{config.proxy.listen_port}"

    def fake_stop(*args, **kwargs):
        stopped.append(True)
        return True

    app_module.proxy.spawn_proxy = fake_spawn
    app_module.proxy.stop_proxy = fake_stop
    return original_spawn, original_stop


def restore_proxy(original_spawn, original_stop) -> None:
    app_module.proxy.spawn_proxy = original_spawn
    app_module.proxy.stop_proxy = original_stop


async def wait_until(condition, pilot) -> bool:
    for _ in range(100):
        if condition():
            return True
        await asyncio.sleep(0.02)
        await pilot.pause()
    return condition()


async def test_settings_enables_proxy(tmp: Path) -> None:
    spawned: list = []
    stopped: list = []
    original = patch_proxy(spawned, stopped)
    try:
        save_config(Config())
        app = SwitcherApp()
        app.config = Config()
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, SettingsScreen), screen
            assert screen.query_one("#proxy-enabled", Checkbox).value is False

            screen.query_one("#proxy-enabled", Checkbox).value = True
            screen.query_one("#proxy-auto-port", Checkbox).value = False
            screen.query_one("#proxy-port", Input).value = "18091"
            screen.query_one("#proxy-route", Select).value = "active"
            await pilot.pause()
            screen.query_one("#ok", Button).press()
            assert await wait_until(lambda: bool(spawned), pilot), "spawn was not called"
            assert spawned == [18091], spawned
            assert app.screen is not screen, "dialog did not close"
            saved = load_config().proxy
            assert saved.enabled is True, saved
            assert saved.listen_port == 18091, saved
            assert saved.auto_port is False, saved
            assert saved.route == "active", saved
    finally:
        restore_proxy(*original)
    print("settings enable ok")


async def test_settings_disables_proxy(tmp: Path) -> None:
    spawned: list = []
    stopped: list = []
    original = patch_proxy(spawned, stopped)
    try:
        settings = ProxySettings(enabled=True, listen_port=18092)
        save_config(Config(proxy=settings))
        app = SwitcherApp()
        app.config = Config(proxy=settings)
        async with app.run_test(size=(120, 45)) as pilot:
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, SettingsScreen), screen
            assert screen.query_one("#proxy-enabled", Checkbox).value is True

            screen.query_one("#proxy-enabled", Checkbox).value = False
            await pilot.pause()
            screen.query_one("#ok", Button).press()
            assert await wait_until(lambda: bool(stopped), pilot), "stop was not called"
            assert app.screen is not screen, "dialog did not close"
            assert load_config().proxy.enabled is False
    finally:
        restore_proxy(*original)
    print("settings disable ok")


async def test_settings_rejects_bad_port(tmp: Path) -> None:
    save_config(Config())
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, SettingsScreen), screen
        screen.query_one("#proxy-enabled", Checkbox).value = True
        screen.query_one("#proxy-port", Input).value = "nope"
        await pilot.pause()
        screen.query_one("#ok", Button).press()
        await pilot.pause()
        await pilot.pause()
        assert app.screen is screen, "dialog must stay open on a bad port"
        error = str(screen.query_one("#settings-error", Static).content)
        assert "Port" in error, error
        screen.query_one("#cancel", Button).press()
        await pilot.pause()
        assert app.screen is not screen, "cancel did not close the dialog"
        assert load_config().proxy.enabled is False
    print("settings validation ok")


def assert_centered(app, dialog) -> None:
    region = dialog.region
    width, height = app.size.width, app.size.height
    assert abs(region.x - (width - region.width) / 2) <= 1, (region, width)
    assert abs(region.y - (height - region.height) / 2) <= 1, (region, height)


async def test_modals_are_centered(tmp: Path) -> None:
    save_config(Config())
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test(size=(120, 45)) as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        build_form = app.screen
        assert type(build_form).__name__ == "BuildForm", build_form
        assert_centered(app, build_form.query_one(".dialog"))
        await pilot.press("escape")
        await pilot.pause()

        await pilot.press("f2")
        await pilot.pause()
        settings = app.screen
        assert isinstance(settings, SettingsScreen), settings
        assert_centered(app, settings.query_one(".dialog"))
        await pilot.press("escape")
        await pilot.pause()
    print("modals centered ok")


async def main(tmp: Path) -> None:
    await test_settings_enables_proxy(tmp / "a")
    await test_settings_disables_proxy(tmp / "b")
    await test_settings_rejects_bad_port(tmp / "c")
    await test_modals_are_centered(tmp / "d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
