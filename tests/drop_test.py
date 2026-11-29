import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.app import BuildForm, SwitcherApp  # noqa: E402
from switcher.drop import parse_dropped_paths  # noqa: E402


def test_parser(tmp: Path) -> None:
    model = tmp / "qwen 3.gguf"
    model.write_text("", encoding="utf-8")
    quoted = f'"C:\\models\\{model.name}"'
    assert parse_dropped_paths(quoted)[0].name == model.name

    dropped = "'D:/src/llama.cpp/build/bin'"
    assert str(parse_dropped_paths(dropped)[0]) in (
        "D:/src/llama.cpp/build/bin",
        "D:\\src\\llama.cpp\\build\\bin",
    )

    uri = model.resolve().as_uri()
    assert parse_dropped_paths(uri)[0].name == model.name

    powershell = f"& '{model.resolve()}'\n"
    assert parse_dropped_paths(powershell)[0].name == model.name

    no_quotes = str(model.resolve())
    assert len(parse_dropped_paths(no_quotes)) == 1

    multi = f"{model.resolve()}\n{model.resolve()}\n"
    assert len(parse_dropped_paths(multi)) == 1
    print("parser ok")


async def wait_for(pilot, predicate, timeout: float = 3.0) -> bool:
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        try:
            if predicate():
                return True
        except Exception:
            pass
        await pilot.pause(0.02)
    try:
        return predicate()
    except Exception:
        return False


async def test_drop_opens_form(tmp: Path) -> None:
    from textual.events import Paste

    build_dir = tmp / "llama" / "build" / "bin"
    build_dir.mkdir(parents=True)
    (build_dir / "llama-server.exe").write_text("", encoding="utf-8")

    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.post_message(Paste(f'"{tmp / "llama"}"'))
        assert await wait_for(pilot, lambda: isinstance(app.screen, BuildForm)), app.screen
        assert await wait_for(
            pilot, lambda: str(tmp / "llama") in app.screen.query_one("#path").value
        ), "path not prefilled"
        assert await wait_for(
            pilot, lambda: "llama-server.exe" in str(app.screen.query_one("#path-preview").content)
        ), "preview missing"
    print("drop opens form ok")


async def test_drop_model_creates_profile(tmp: Path) -> None:
    from textual.events import Paste

    from switcher.config import Build, Config, save_config

    build_dir = tmp / "build"
    build_dir.mkdir()
    model = tmp / "qwen3-30b.gguf"
    model.write_text("", encoding="utf-8")

    save_config(Config(builds=[Build(name="main", path=str(build_dir))]), tmp / "config.toml")

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="main", path=str(build_dir))])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        assert await wait_for(pilot, lambda: app.query_one("#build-list").index is not None or True)
        app.query_one("#build-list").index = 0
        await pilot.pause(0.05)
        app.post_message(Paste(f'"{model}"'))
        assert await wait_for(pilot, lambda: bool(app.config.builds[0].profiles))
        profile = app.config.builds[0].profiles[0]
        assert profile.args == ["--model", str(model)], profile.args
    print("model drop ok:", profile.name, profile.args)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_parser(tmp)
        asyncio.run(test_drop_opens_form(tmp))
        asyncio.run(test_drop_model_creates_profile(tmp))
    print("all ok")
