import asyncio
import os
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
os.environ["APPDATA"] = str(tmp_root / "appdata")
os.environ["SWITCHER_CACHE_DIR"] = str(tmp_root / "cache")

from textual.widgets import Input, Select  # noqa: E402

from switcher.app import BuildForm, SwitcherApp  # noqa: E402

REAL = r"C:\Users\kostya\Downloads\PolyStrata-data\strata-poly-windows-x64-be429311cde9fc84"


async def main() -> None:
    if not Path(REAL).is_dir():
        print("skip: no real build")
        return
    app = SwitcherApp()
    captured: list[object] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(BuildForm(REAL), captured.append)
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
    asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
