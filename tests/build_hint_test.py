"""Build form preview line must follow the selected engine."""

import asyncio
import tempfile

import _isolate

_isolate.self_check()

from textual.widgets import Select, Static  # noqa: E402

from switcher.app import BuildForm, SwitcherApp  # noqa: E402
from switcher.config import Config  # noqa: E402


async def main() -> None:
    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(BuildForm())
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm), form

        preview = form.query_one("#path-preview", Static)
        auto_text = str(preview.content)
        print("auto:", auto_text)
        assert "llama-server" in auto_text and "strata-poly" in auto_text, auto_text

        form.query_one("#engine", Select).value = "strata"
        await pilot.pause()
        strata_text = str(preview.content)
        print("strata:", strata_text)
        assert "strata-poly" in strata_text, strata_text
        assert "llama-server" not in strata_text, strata_text

        form.query_one("#engine", Select).value = "llama.cpp"
        await pilot.pause()
        llama_text = str(preview.content)
        print("llama:", llama_text)
        assert "llama-server" in llama_text, llama_text
        assert "strata" not in llama_text, llama_text
        form._close(None)
    print("build preview per engine ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _d:
        asyncio.run(asyncio.wait_for(main(), timeout=60))
    print("all ok")
