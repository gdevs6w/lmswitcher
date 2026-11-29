"""ProfileForm must resolve the build's real engine, not just build.engine."""

import asyncio
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402

REAL = Path(r"C:\Users\kostya\Downloads\PolyStrata-data\strata-poly-windows-x64-be429311cde9fc84")


async def main() -> None:
    if not REAL.is_dir():
        print("skip: no real strata build")
        return

    build = Build(
        name="strata-poly",
        path=str(REAL),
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

        app.action_add_profile()
        await pilot.pause()
        form = app.screen
        hint = str(form.query_one("#args", Input).placeholder)
        print("args hint:", hint)
        ports = form.query("#port")
        print("port fields:", len(ports))
        assert "--max-context" in hint, hint
        assert "-ngl" not in hint, hint
        assert not ports, "strata must not show a port field"
        form._close(None)
    print("resolved engine hints ok")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
