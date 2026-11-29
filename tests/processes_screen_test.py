import asyncio
import os
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
os.environ["APPDATA"] = str(tmp_root / "appdata")
os.environ["SWITCHER_CACHE_DIR"] = str(tmp_root / "cache")

from textual.widgets import DataTable  # noqa: E402

from switcher.app import SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402
from switcher.processes_screen import ProcessesScreen  # noqa: E402


async def main(tmp: Path) -> None:
    build_dir = tmp / "b" / "build"
    build_dir.mkdir(parents=True)
    (build_dir / "llama-server.exe").write_text("", encoding="utf-8")

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="b", path=str(build_dir), tags=["llama.cpp"])])
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_processes()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, ProcessesScreen), screen
        table = screen.query_one("#proc-table", DataTable)
        for _ in range(60):
            if table.row_count:
                break
            await asyncio.sleep(0.03)
        assert table.row_count >= 1, table.row_count
        summary = str(screen.query_one("#proc-summary").content)
        print("summary:", summary)
        screen.action_close()
    print("processes screen ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=60))
    print("all ok")
