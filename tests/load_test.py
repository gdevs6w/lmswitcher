"""Regression tests for the "ScreenStackError / hang on Cancel" bug.

Root causes that were fixed:
1. `discover()` did an unbounded recursive `rglob("*")` on every keystroke in
   the path input, freezing the UI thread. It is now depth/entry limited.
2. Path preview ran synchronously on the UI thread on every change. It is now
   debounced and executed via `asyncio.to_thread`.
3. A timer/work callback could fire after the modal was dismissed. Both now
   check `_closed` and the preview update is guarded.
4. `dismiss()` could be called twice. `_close()` is now idempotent.

Test harness note: do not call `pilot.pause()` right after dismissing a modal
screen -- Textual's `wait_for_idle` can block while the screen is being
removed. Use `run_test` exit or plain `await asyncio.sleep(0)` instead.
"""

import asyncio
import tempfile
import time
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.widgets import Input  # noqa: E402

from switcher.app import BuildForm, SwitcherApp  # noqa: E402
from switcher.discovery import discover  # noqa: E402


def make_tree(root: Path, files: int = 2000) -> None:
    for i in range(files):
        d = root / f"dir{i // 100}" / f"sub{i % 100}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"f{i}.txt").write_text("", encoding="utf-8")
    (root / "build" / "bin").mkdir(parents=True, exist_ok=True)
    (root / "build" / "bin" / "llama-server.exe").write_text("", encoding="utf-8")


def test_discover_is_fast(tmp: Path) -> None:
    root = tmp / "big"
    make_tree(root)
    start = time.perf_counter()
    result = discover(str(root))
    elapsed = time.perf_counter() - start
    print(f"discover: {result} in {elapsed:.3f}s")
    # The engine is a folder: discover returns that root plus the relative path.
    assert result and result[0] == str(root), result
    assert result[1].endswith("llama-server.exe"), result
    assert elapsed < 5, elapsed


async def test_repeated_close_is_safe(tmp: Path) -> None:
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm)
        form._close(None)
        form._close(None)
        form.action_cancel()
        form._submit()
        form._update_preview()
    print("repeated close ok")


async def test_preview_then_add(tmp: Path) -> None:
    root = tmp / "big"
    make_tree(root)
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        form = app.screen
        assert isinstance(form, BuildForm)
        form.query_one("#path", Input).value = str(root)
        deadline = time.perf_counter() + 10
        text = ""
        while time.perf_counter() < deadline:
            text = str(form.query_one("#path-preview").content)
            if "llama-server.exe" in text:
                break
            await asyncio.sleep(0.02)
        assert "llama-server.exe" in text, text
        form._submit()
        for _ in range(200):
            if app.config.builds:
                break
            await asyncio.sleep(0.02)
    assert app.config.builds and app.config.builds[0].binary.endswith("llama-server.exe")
    print("preview then add ok")


async def test_cancel_while_typing(tmp: Path) -> None:
    root = tmp / "big"
    make_tree(root)
    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        form = app.screen
        form.query_one("#path", Input).value = str(root)
        form._close(None)
    print("cancel while typing ok")


async def main(tmp: Path) -> None:
    test_discover_is_fast(tmp)
    await test_repeated_close_is_safe(tmp)
    await test_preview_then_add(tmp)
    await test_cancel_while_typing(tmp)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
