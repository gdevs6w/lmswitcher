import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input, Select  # noqa: E402

from switcher.app import BuildForm, SwitcherApp  # noqa: E402


def make_release(root: Path) -> Path:
    """A prebuilt strata release folder: engine binaries, no wrapper script."""
    root.mkdir(parents=True)
    (root / "strata-poly.exe").write_text("", encoding="utf-8")
    (root / "strata-vision.exe").write_text("", encoding="utf-8")
    (root / "BUILD.json").write_text('{"version": "0.1.66"}', encoding="utf-8")
    return root


async def main(tmp: Path) -> None:
    real = make_release(tmp / "strata-poly-windows-x64")
    app = SwitcherApp()
    captured: list[object] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(BuildForm(str(real)), captured.append)
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm)
        form.query_one("#engine", Select).value = "strata"
        await pilot.pause(0.5)
        preview = str(form.query_one("#path-preview").content)
        print("preview:", preview)
        assert "strata-poly.exe" in preview, preview
        form.query_one("#name", Input).value = "poly"
        form._submit()
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.03)
    build = captured[0]
    print("build:", build.name, build.path, build.binary, build.engine)
    assert build.binary == "strata-poly.exe"
    assert build.engine == "strata"
    print("build form strata ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=60))
    print("all ok")
