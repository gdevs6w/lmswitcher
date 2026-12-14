"""Build list grouping: running first, then the stable all order."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402
from switcher.status import BuildStatus  # noqa: E402


def names(app: SwitcherApp) -> list[str | None]:
    return [build.name if build is not None else None for build in app._build_rows]


async def main(tmp: Path) -> None:
    app = SwitcherApp()
    app.config = Config(
        builds=[
            Build(name="a", path=str(tmp / "a")),
            Build(name="b", path=str(tmp / "b")),
            Build(name="c", path=str(tmp / "c")),
        ]
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        assert names(app) == [None, "a", "b", "c"], names(app)
        assert app._selected_build().name == "a"

        app._build_status = {"b": BuildStatus(running=True, port=8080)}
        app._running_names = set()
        app._render_build_list()
        await pilot.pause()
        print("grouped:", names(app))
        assert names(app) == [None, None, "b", None, "a", "c"]
        assert app._selected_build().name == "a", "selection follows the build, not the row"

        app._build_status = {}
        app._running_names = {"b"}
        app._render_build_list()
        await pilot.pause()
        print("after stop:", names(app))
        assert names(app) == [None, "a", "b", "c"], "b returns to its stable all position"
    print("build grouping ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
