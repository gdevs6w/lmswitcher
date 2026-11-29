"""ProfileForm must resolve the build's real engine, not just build.engine."""

import asyncio
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, Select  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402

REPO = Path(r"C:\Users\kostya\Downloads\PolyStrata-main")


async def main() -> None:
    if not (REPO / "terminal" / "serve" / "server.py").is_file():
        print("skip: PolyStrata repository not installed")
        return

    # An auto-detected build: the engine must be resolved from the path, and the
    # repository layout has the wrapper + run configs the form should offer.
    build = Build(
        name="polystrata",
        path=str(REPO),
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
        # An auto-detected PolyStrata build must be recognized as the wrapper
        # engine, so the form offers run configs instead of raw engine args.
        assert form._uses_config, "wrapper engine not detected"
        picker = form.query("#runconfig")
        assert picker, "no run config picker for a strata build with a wrapper"
        options = [str(v) for _, v in picker.first(Select)._options]
        print("configs:", options)
        assert any("strata-qwen36" in o for o in options), options
        assert form.query("#port"), "the wrapper takes a port"
        name = str(form.query_one("#name", Input).value)
        print("prefilled name:", name)
        assert name, "profile name should come from the config"
        form._close(None)
    print("resolved engine form ok")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
