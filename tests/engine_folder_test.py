"""Engine-as-a-folder: config v2 and relative executable paths.

Covers the guarantees the folder layout added:
  * a build is a folder (`path`) plus an executable inside it (`exe`);
  * `exe` may be a relative path with subfolders (`build/bin/llama-server.exe`);
  * a bare name still resolves (v1 configs and flat release folders);
  * an old `binary` key loads, a new config is written with `version` + `exe`.
"""

import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Config, load_config, save_config  # noqa: E402
from switcher.discovery import discover, list_binaries, resolve_binary  # noqa: E402


def test_relative_exe_resolves(tmp: Path) -> None:
    root = tmp / "llama"
    (root / "build" / "bin").mkdir(parents=True)
    exe = root / "build" / "bin" / "llama-server.exe"
    exe.write_text("", encoding="utf-8")

    assert resolve_binary(str(root), "build/bin/llama-server.exe") == exe
    assert resolve_binary(str(root), r"build\bin\llama-server.exe") == exe
    # A bare name still searches, so old configs keep working.
    assert resolve_binary(str(root), "llama-server.exe") == exe
    # Discover returns the folder + the path inside it.
    found = discover(str(root))
    assert found == (str(root), str(Path("build") / "bin" / "llama-server.exe")), found
    assert "build" in list_binaries(str(root))[0]
    print("relative exe resolves ok")


def test_v1_config_upgrades(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "config.toml"
    path.write_text(
        """
[[build]]
name = "old"
path = "D:/src/llama.cpp"
binary = "llama-server.exe"
engine = "llama.cpp"

[[build.profile]]
name = "p"
command = "--ctx-size 8192"
port = 8080
""",
        encoding="utf-8",
    )
    config = load_config(path)
    build = config.builds[0]
    assert build.binary == "llama-server.exe", build.binary

    save_config(config, path)
    text = path.read_text(encoding="utf-8")
    assert "version = 2" in text, text
    assert "exe = " in text and "binary =" not in text, text
    # Round-trips back to the same value through the v2 key.
    again = load_config(path)
    assert again.builds[0].binary == "llama-server.exe"
    print("v1 -> v2 upgrade ok")


def test_v2_roundtrip_with_subfolder(tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "config.toml"
    cfg = Config(
        builds=[Build(name="b", path="D:/eng", binary="build/bin/llama-server.exe")]
    )
    save_config(cfg, path)
    back = load_config(path)
    assert back.builds[0].path == "D:/eng"
    assert back.builds[0].binary == "build/bin/llama-server.exe"
    print("v2 subfolder roundtrip ok")


def main(tmp: Path) -> None:
    test_relative_exe_resolves(tmp / "a")
    test_v1_config_upgrades(tmp / "b")
    test_v2_roundtrip_with_subfolder(tmp / "c")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
    print("all ok")
