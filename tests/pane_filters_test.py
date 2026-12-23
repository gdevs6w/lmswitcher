"""Builds and parameters panes both have a live filter."""

import asyncio
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, ListView  # noqa: E402

from switcher.app import ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


async def wait_for(pilot, check, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        await pilot.pause()
        await asyncio.sleep(0.01)
    assert check()


def fake_build(tmp: Path, name: str, profiles: list[str], tags: list[str] | None = None) -> Build:
    engine_dir = tmp / name
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / "llama-server.exe").write_text("", encoding="utf-8")
    return Build(
        name=name,
        path=str(engine_dir),
        binary="llama-server.exe",
        engine="llama.cpp",
        tags=tags or [],
        profiles=[
            Profile(name=p, command="--ctx-size 8192 --jinja", port=18080) for p in profiles
        ],
    )


async def test_build_filter(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[
            fake_build(tmp, "llama-main", ["main-p"], ["cuda"]),
            fake_build(tmp, "llama-cuda", ["cuda-p"], ["cuda"]),
            fake_build(tmp, "strata-poly", ["strata-p"], ["vulkan"]),
        ]
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        view = app.query_one("#build-list", ListView)

        # Up from the first row enters the builds filter; "/" also focuses it.
        view.focus()
        view.index = 0
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert app.focused.id == "build-filter", app.focused
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused.id == "build-list", app.focused
        await pilot.press("slash")
        await pilot.pause()
        assert app.focused.id == "build-filter", app.focused

        field = app.query_one("#build-filter", Input)
        field.value = "llama-"
        await wait_for(pilot, lambda: [
            b for b in app._build_rows if b is not None
        ] == [b for b in app.config.builds if b.name.startswith("llama-")])
        names = [b.name if b else None for b in app._build_rows]
        assert names == [None, "llama-main", "llama-cuda"], names
        assert app._selected_build().name == "llama-main"

        # Arrows move list selection without leaving the filter.
        await pilot.press("down")
        await wait_for(pilot, lambda: app._selected_build().name == "llama-cuda")
        assert app.focused.id == "build-filter", app.focused
        assert view.index == 2

        # Tags/engine/path are searchable too.
        field.value = "vulkan"
        await wait_for(pilot, lambda: [
            b.name for b in app._build_rows if b is not None
        ] == ["strata-poly"])
        assert app._selected_build().name == "strata-poly"

        # No match -> only the "all" row is left; Esc clears the filter.
        field.value = "nothing-matches"
        await wait_for(pilot, lambda: app._build_rows == [None])
        assert app._selected_build() is None
        await pilot.press("escape")
        await wait_for(pilot, lambda: app._build_query == "")
        assert app.focused.id == "build-list", app.focused
        assert [b.name if b else None for b in app._build_rows] == [
            None,
            "llama-main",
            "llama-cuda",
            "strata-poly",
        ]

        # Enter in the filter hands focus to the filtered list.
        field.focus()
        field.value = "strata"
        await wait_for(pilot, lambda: [
            b.name for b in app._build_rows if b is not None
        ] == ["strata-poly"])
        await pilot.press("enter")
        await pilot.pause()
        assert app.focused.id == "build-list", app.focused

        # Up from the first profile row enters the profiles filter.
        await pilot.press("2")
        await pilot.pause()
        profile_view = app.query_one("#profile-list", ListView)
        profile_view.index = 0
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert app.focused.id == "profile-filter", app.focused
    print("build filter ok")


async def test_param_filter(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(builds=[fake_build(tmp, "llama-main", ["main-p"])])
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await asyncio.sleep(0.12)
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        field = detail.query_one("#detail-param-filter", Input)

        # The filter is in the arrow chain: Up from the first row reaches it.
        row = next(r for r in detail._rows if r.display and r._input is not None)
        row._input.focus()
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert app.focused is field, app.focused
        await pilot.press("down")
        await pilot.pause()
        assert detail._row_of(app.focused) is row, app.focused

        # "/" from a non-input detail control also focuses the filter.
        detail.query_one("#detail-copy").focus()
        await pilot.pause()
        await pilot.press("slash")
        await pilot.pause()
        assert app.focused is field, app.focused

        # Collapsed mode still lets the filter reach hidden flags.
        field.value = "threads"
        await wait_for(pilot, lambda: set(detail.visible_flags) == {"threads", "threads-batch"})
        assert "ctx-size" not in detail.visible_flags

        # Match by help text / description, not just the flag name.
        field.value = "flash"
        await wait_for(pilot, lambda: detail.visible_flags == ["flash-attn"])

        # No match -> nothing visible.
        field.value = "no-such-flag"
        await wait_for(pilot, lambda: detail.visible_flags == [])
        await pilot.press("escape")
        await wait_for(pilot, lambda: not detail.has_param_filter())
        assert field.value == ""
        assert "ctx-size" in detail.visible_flags

        # Enter / Down from the filter lands in the visible parameter rows.
        field.focus()
        await pilot.pause()
        field.value = "ctx"
        await wait_for(pilot, lambda: detail.visible_flags == ["ctx-size"])
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        focused = app.focused
        assert focused is not field and focused is not None, focused
        assert detail._row_of(focused) is not None, focused
        detail.focus_param_filter()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert detail._row_of(app.focused) is not None, app.focused

        # Clearing restores the normal collapsed view.
        detail.clear_param_filter()
        await wait_for(pilot, lambda: "port" in detail.visible_flags)
        assert "threads" not in detail.visible_flags
    print("param filter ok")


async def main(tmp: Path) -> None:
    await test_build_filter(tmp / "b")
    await test_param_filter(tmp / "p")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
