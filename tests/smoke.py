import asyncio
import tempfile
from pathlib import Path

from switcher.config import Build, Config, Profile, load_config, save_config
from switcher.discovery import discover


def test_config_roundtrip(tmp: Path) -> None:
    path = tmp / "config.toml"
    cfg = Config(
        builds=[
            Build(
                name="main",
                path="D:/llama",
                profiles=[Profile(name="q", args=["-m", "a.gguf"], port=9090)],
            )
        ]
    )
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.builds[0].name == "main"
    assert loaded.builds[0].profiles[0].args == ["-m", "a.gguf"]
    assert loaded.builds[0].profiles[0].port == 9090
    print("config roundtrip ok")


def test_discovery(tmp: Path) -> tuple[Path, str]:
    build = tmp / "llama" / "build" / "bin"
    build.mkdir(parents=True)
    (build / "llama-server.exe").write_text("", encoding="utf-8")
    found = discover(str(tmp / "llama"))
    assert found is not None
    print("discovery ok:", found)
    return Path(found[0]), found[1]


async def test_app() -> None:
    from switcher.app import SwitcherApp

    app = SwitcherApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.query_one("#build-list").index is None
    print("app compose ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_config_roundtrip(tmp)
        test_discovery(tmp)
        asyncio.run(test_app())
    print("all ok")
