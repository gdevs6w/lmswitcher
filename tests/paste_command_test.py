"""Paste a full command line -> new profile, pre-filled from its arguments."""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from textual.events import Paste  # noqa: E402
from textual.widgets import Input  # noqa: E402

from switcher.app import ProfileForm, SwitcherApp  # noqa: E402
from switcher.config import Build, Config  # noqa: E402
from switcher.drop import is_command_paste, parse_command  # noqa: E402


def test_parse_command_shapes() -> None:
    parsed = parse_command(r"llama-server.exe -m C:\models\a.gguf -c 8192 --port 9000")
    assert parsed is not None, parsed
    assert parsed.executable == "llama-server.exe", parsed.executable
    assert parsed.args == [r"-m", r"C:\models\a.gguf", "-c", "8192", "--port", "9000"], parsed.args

    quoted = parse_command(r'"C:\llama\llama-server.exe" --model "C:\my models\x.gguf" -ngl 99')
    assert quoted is not None
    assert quoted.executable == r"C:\llama\llama-server.exe", quoted.executable
    assert r"C:\my models\x.gguf" in quoted.args, quoted.args

    pwsh = parse_command(r"& 'C:\llama\llama-server.exe' -m 'C:\m\a.gguf'")
    assert pwsh is not None
    assert pwsh.executable == r"C:\llama\llama-server.exe", pwsh.executable
    assert pwsh.args == ["-m", r"C:\m\a.gguf"], pwsh.args

    posix = parse_command("./build/bin/llama-server -m /models/a.gguf --ctx-size 4096")
    assert posix is not None and posix.executable == "./build/bin/llama-server", posix

    equals_port = parse_command("llama-server.exe -m a.gguf --port=8080 --temp 0.7")
    assert equals_port is not None and equals_port.args[:2] == ["-m", "a.gguf"], equals_port

    # A bare path is NOT a command; it stays on the drop path.
    assert parse_command(r"C:\models\a.gguf") is None
    assert parse_command(r"C:\some\folder") is None
    assert not is_command_paste(r"C:\models\a.gguf")
    assert is_command_paste("llama-server.exe -m a.gguf")
    # Exe but no flags: not a command either.
    assert not is_command_paste("llama-server.exe")
    print("parse_command ok")


async def test_paste_command_opens_filled_form(tmp: Path) -> None:
    build = Build(name="eng", path=str(tmp), binary="llama-server.exe", engine="llama.cpp")
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.query_one("#build-list").index = 1
        await pilot.pause(0.05)

        app.post_message(
            Paste(r"llama-server.exe -m C:\models\qwen3.gguf -c 8192 --port 9123 --jinja")
        )
        for _ in range(100):
            if isinstance(app.screen, ProfileForm):
                break
            await asyncio.sleep(0.02)
        form = app.screen
        assert isinstance(form, ProfileForm), type(form).__name__
        # The form fills itself in `on_mount`; wait for that before reading fields.
        for _ in range(100):
            if form.query_one("#name", Input).value:
                break
            await asyncio.sleep(0.02)

        name = form.query_one("#name", Input).value
        command = form.query_one("#command", Input).value
        port = form.query_one("#port", Input).value
        print("name:", name, "| port:", port, "| command:", command)
        assert name == "qwen3", name
        assert port == "9123", port
        assert "-m" in command and "--jinja" in command, command
        # The executable is not part of a profile's arguments.
        assert "llama-server" not in command, command
        # The port goes to its own field, not the argument string.
        assert "--port" not in command, command

        form._submit()
        for _ in range(100):
            if build.profiles:
                break
            await asyncio.sleep(0.02)
        profile = build.profiles[0]
        assert profile.name == "qwen3", profile.name
        assert profile.port == 9123, profile.port
        assert "--jinja" in profile.command, profile.command
    print("paste command -> profile ok")


async def test_plain_paste_still_not_a_command(tmp: Path) -> None:
    """A pasted model path must not be treated as a command (no form spam)."""
    build = Build(name="eng", path=str(tmp), binary="llama-server.exe")
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        app.post_message(Paste(r"C:\models\a.gguf"))
        await pilot.pause(0.3)
        # Not a command: the plain model-drop path runs, no ProfileForm modal.
        assert not isinstance(app.screen, ProfileForm), type(app.screen).__name__
    print("plain paste not a command ok")


async def main(tmp: Path) -> None:
    test_parse_command_shapes()
    (tmp / "a").mkdir(parents=True, exist_ok=True)
    await test_paste_command_opens_filled_form(tmp / "a")
    (tmp / "b").mkdir(parents=True, exist_ok=True)
    await test_plain_paste_still_not_a_command(tmp / "b")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
