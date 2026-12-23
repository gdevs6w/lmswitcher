"""Profiles pane quick filter: same matching as `switcher -s`, Enter runs."""

import asyncio
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, ListView  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


async def wait_for(pilot, check, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        await pilot.pause()
        await asyncio.sleep(0.01)
    assert check()


def fake_build(tmp: Path, name: str, profiles: list[str]) -> Build:
    engine_dir = tmp / name
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / "llama-server.exe").write_text("", encoding="utf-8")
    return Build(
        name=name,
        path=str(engine_dir),
        binary="llama-server.exe",
        engine="llama.cpp",
        profiles=[
            Profile(name=p, command="--ctx-size 4096", port=18080) for p in profiles
        ],
    )


async def main(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[
            fake_build(tmp, "alpha", ["a1", "a2"]),
            fake_build(tmp, "beta", ["b1"]),
        ]
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()

        # "/" focuses the filter of the focused pane: enter the profiles pane
        # first, then type to narrow the selected build's list.
        await pilot.press("right")
        await pilot.pause()
        assert app.focused.id == "profile-list", app.focused
        await pilot.press("slash")
        await pilot.pause()
        assert app.focused.id == "profile-filter", app.focused
        app.focused.value = "a"
        await wait_for(
            pilot,
            lambda: [(b.name, p.name) for b, p in app._profile_rows]
            == [("alpha", "a1"), ("alpha", "a2")],
        )
        list_view = app.query_one("#profile-list", ListView)
        assert list_view.index == 0

        # Arrows move the list selection while the filter keeps focus.
        await pilot.press("down")
        await wait_for(pilot, lambda: list_view.index == 1)
        assert app.focused.id == "profile-filter"
        await pilot.press("up")
        await wait_for(pilot, lambda: list_view.index == 0)
        assert app.focused.id == "profile-filter"

        # Narrow down again for the Enter check.
        app.focused.value = "a2"
        await wait_for(
            pilot,
            lambda: [(b.name, p.name) for b, p in app._profile_rows]
            == [("alpha", "a2")],
        )
        assert app.query_one("#profile-list", ListView).index == 0

        # Enter starts the highlighted match instead of just selecting it.
        started: list[tuple[str, str]] = []
        app.action_start = lambda *a, **k: started.append(
            (app._selected_entry()[0].name, app._selected_entry()[1].name)
        )
        await pilot.press("enter")
        await wait_for(pilot, lambda: bool(started))
        assert started == [("alpha", "a2")], started

        # Esc clears the query and hands focus back to the list.
        await pilot.press("escape")
        await wait_for(pilot, lambda: app.focused.id == "profile-list")
        assert app._profile_query == ""

        # In "all" mode the same filter searches every build.
        app.query_one("#build-list", ListView).index = 0
        await pilot.pause()
        await pilot.pause()
        field = app.query_one("#profile-filter", Input)
        field.focus()
        field.value = "b1"
        await wait_for(
            pilot,
            lambda: [(b.name, p.name) for b, p in app._profile_rows]
            == [("beta", "b1")],
        )
        assert app._selected_entry()[0].name == "beta"
    print("profile filter ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
