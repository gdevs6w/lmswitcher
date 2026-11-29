import asyncio
import os
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
os.environ["APPDATA"] = str(tmp_root / "appdata")

from textual.events import Paste  # noqa: E402

from switcher.app import ProfileForm  # noqa: E402
from switcher.config import Config, load_config, save_config  # noqa: E402
from switcher.models import human_size, scan_all, scan_dir  # noqa: E402


def make_models(root: Path) -> None:
    (root / "qwen").mkdir(parents=True, exist_ok=True)
    (root / "qwen" / "qwen3-30b.gguf").write_bytes(b"x" * 2048)
    (root / "llama-8b.gguf").write_bytes(b"x" * 1024)
    (root / "notes.txt").write_text("not a model")
    (root / ".hidden").mkdir(exist_ok=True)
    (root / ".hidden" / "skip.gguf").write_bytes(b"x")


def test_scan(tmp: Path) -> None:
    root = tmp / "models"
    make_models(root)
    found = scan_dir(str(root))
    names = sorted(m.name for m in found)
    print("scan:", names)
    assert names == ["llama-8b.gguf", "qwen3-30b.gguf"], names
    assert all(m.root == str(root) for m in found)
    assert any(m.rel == str(Path("qwen") / "qwen3-30b.gguf") for m in found)
    assert human_size(2048) == "2.0KB"
    print("scan ok")


def test_scan_multiple(tmp: Path) -> None:
    a = tmp / "a"
    b = tmp / "b"
    (a).mkdir()
    (b).mkdir()
    (a / "one.gguf").write_bytes(b"x")
    (b / "two.gguf").write_bytes(b"x")
    models = scan_all([str(a), str(b)])
    assert sorted(m.name for m in models) == ["one.gguf", "two.gguf"]
    assert scan_all([]) == []
    assert scan_all([str(tmp / "missing")]) == []
    print("multi ok")


def test_config_model_dirs(tmp: Path) -> None:
    path = tmp / "c.toml"
    cfg = Config(builds=[], model_dirs=["C:/models", "D:/gguf"])
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.model_dirs == ["C:/models", "D:/gguf"], loaded.model_dirs
    print("config ok")


async def test_models_screen_add_dir(tmp: Path) -> None:
    from textual.widgets import Tree

    from switcher.app import SwitcherApp
    from switcher.models_screen import ModelsScreen

    models_dir = tmp / "models"
    make_models(models_dir)

    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_models()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, ModelsScreen), screen
        screen._add_paths([models_dir])
        for _ in range(100):
            if len(screen.models) == 2:
                break
            await asyncio.sleep(0.03)
        assert len(screen.models) == 2, screen.models
        assert app.config.model_dirs == [str(models_dir)]
        tree = screen.query_one("#model-tree", Tree)
        assert tree.root.children, "tree empty"
        screen.action_close()
    print("models screen ok")


async def test_models_screen_paste(tmp: Path) -> None:
    from switcher.app import SwitcherApp

    models_dir = tmp / "pasted"
    models_dir.mkdir()
    (models_dir / "m.gguf").write_bytes(b"x")

    app = SwitcherApp()
    app.config = Config()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.action_models()
        await pilot.pause()
        app.screen.post_message(Paste(f'"{models_dir}"'))
        for _ in range(100):
            if app.config.model_dirs:
                break
            await asyncio.sleep(0.03)
        assert app.config.model_dirs == [str(models_dir)], app.config.model_dirs
        app.screen.action_close()
    print("paste add ok")


async def test_profile_form_select(tmp: Path) -> None:
    from textual.widgets import Select

    from switcher.app import SwitcherApp
    from switcher.models import ModelFile

    models = [ModelFile(path="C:/m/a.gguf", root="C:/m", rel="a.gguf", size=10)]
    app = SwitcherApp()
    app.config = Config()
    captured: list[object] = []
    async with app.run_test() as pilot:
        await pilot.pause()
        app.push_screen(ProfileForm(models), captured.append)
        await pilot.pause()
        form = app.screen
        assert isinstance(form, ProfileForm), form
        form.query_one("#name").value = "test"
        select = form.query_one("#model", Select)
        select.value = "C:/m/a.gguf"
        await pilot.pause()
        form._submit()
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.03)
    assert captured and captured[0] is not None
    profile = captured[0]
    assert profile.args[:2] == ["-m", "C:/m/a.gguf"], profile.args
    assert profile.name == "test"
    print("profile form select ok")


async def main(tmp: Path) -> None:
    test_scan(tmp)
    test_scan_multiple(tmp)
    test_config_model_dirs(tmp)
    await test_models_screen_add_dir(tmp)
    await test_models_screen_paste(tmp)
    await test_profile_form_select(tmp)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=120))
    print("all ok")
    print("tmp:", tmp_root)
