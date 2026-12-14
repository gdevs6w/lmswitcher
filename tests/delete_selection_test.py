"""Deleting keeps the selection on the neighbouring row, not the first one.

After a delete the removed row's slot is taken by the next item; focus must land
there (or on the previous item when the last one was removed). Falling back to
index 0 made a second `d` delete a different item than the highlighted one.
"""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import ListView  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


def make_build(name: str, profiles: list[str]) -> Build:
    build = Build(name=name, path=r"C:\missing", binary="llama-server.exe", engine="llama.cpp")
    for p in profiles:
        build.profiles.append(Profile(name=p, command="", port=8080))
    return build


async def select(app, pilot, list_id: str, index: int) -> None:
    view = app.query_one(f"#{list_id}", ListView)
    view.index = index
    await pilot.pause(0.1)


async def test_profile_delete_moves_to_next(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[make_build("b", ["p0", "p1", "p2"])])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build = app.config.builds[0]

        await select(app, pilot, "profile-list", 1)  # p1
        assert app._selected_profile().name == "p1"
        app.action_delete()
        await pilot.pause(0.1)
        # p2 took p1's slot; it must be selected, not p0.
        assert [p.name for p in build.profiles] == ["p0", "p2"], build.profiles
        assert app._selected_profile() is not None, "selection lost after delete"
        assert app._selected_profile().name == "p2", app._selected_profile().name
        assert app.query_one("#profile-list", ListView).index == 1

        # Deleting the last (now index 1 of 2) falls back to the previous (p0).
        app.action_delete()
        await pilot.pause(0.1)
        assert [p.name for p in build.profiles] == ["p0"], build.profiles
        assert app._selected_profile() is not None
        assert app._selected_profile().name == "p0", app._selected_profile().name
        assert app.query_one("#profile-list", ListView).index == 0

        # Deleting the only profile clears the selection (no crash).
        app.action_delete()
        await pilot.pause(0.1)
        assert build.profiles == []
        assert app._selected_profile() is None
        assert app.query_one("#profile-list", ListView).index is None
    print("profile delete selection ok")


async def test_build_delete_moves_to_next(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[make_build("b0", []), make_build("b1", []), make_build("b2", [])])
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()

        await select(app, pilot, "build-list", 2)  # b1 (row 0 is "all")
        assert app._selected_build().name == "b1"
        app.action_delete()
        await pilot.pause(0.1)
        # b2 took b1's slot; it must be selected, not b0.
        assert [b.name for b in app.config.builds] == ["b0", "b2"], app.config.builds
        assert app._selected_build() is not None, "no build selected after delete"
        assert app._selected_build().name == "b2", app._selected_build().name
        assert app.query_one("#build-list", ListView).index == 2

        # Deleting the last build falls back to the previous (b0).
        app.action_delete()
        await pilot.pause(0.1)
        assert [b.name for b in app.config.builds] == ["b0"], app.config.builds
        assert app._selected_build() is not None
        assert app._selected_build().name == "b0", app._selected_build().name
        assert app.query_one("#build-list", ListView).index == 1
    print("build delete selection ok")


async def main(tmp: Path) -> None:
    await test_profile_delete_moves_to_next(tmp / "p")
    await test_build_delete_moves_to_next(tmp / "b")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
