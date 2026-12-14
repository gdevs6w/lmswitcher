import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Config, Profile, load_config, save_config  # noqa: E402
from switcher.discovery import discover  # noqa: E402


def test_config_roundtrip(tmp: Path) -> None:
    path = tmp / "config.toml"
    cfg = Config(
        builds=[
            Build(
                name="main",
                path=str(tmp / "llama"),
                profiles=[Profile(name="q", command="-m a.gguf", port=9090)],
            )
        ]
    )
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.builds[0].name == "main"
    assert loaded.builds[0].profiles[0].command == "-m a.gguf"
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


async def test_app(tmp: Path) -> None:
    from switcher.app import SwitcherApp
    from switcher.config import Build, Config, Profile

    app = SwitcherApp()
    app.config = Config(builds=[Build(name="b", path=str(tmp), profiles=[Profile(name="p")])])
    async with app.run_test() as pilot:
        await pilot.pause()
        app._reload_builds()
        await pilot.pause()
        build_list = app.query_one("#build-list")
        profile_list = app.query_one("#profile-list")
        # Row 0 is the "all builds" entry; the first real build is row 1.
        assert build_list.index == 1, build_list.index
        assert profile_list.index == 0, profile_list.index
    print("app compose ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_config_roundtrip(tmp)
        test_discovery(tmp)
        asyncio.run(test_app(tmp))
    print("all ok")
