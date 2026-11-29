"""Engines are data: a user engines.toml must add one without Python changes."""

import os
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
user_config = tmp_root / "appdata" / "switcher"
os.environ["APPDATA"] = str(tmp_root / "appdata")
os.environ["SWITCHER_CACHE_DIR"] = str(tmp_root / "cache")

USER_TOML = """
[[engine]]
family = "fakengine"
label = "fakengine"
binaries = ["fak-engine"]
seed = "llama"
markers = ["ctx-size"]
path_markers = ["fak"]
needs_host_port = true
server_flag = ""
version_files = ["--version"]
health_path = "/v1/health"
process_names = ["fak-engine"]
"""


def test_builtin_are_data() -> None:
    from switcher.engines import all_engines

    families = [spec.family for spec in all_engines()]
    print("builtin families:", families)
    assert "llama.cpp" in families
    assert "strata" in families
    print("builtin ok")


def test_user_engine_added(tmp: Path) -> None:
    from switcher.engines import (
        all_engines,
        detect_engine,
        engine_choices,
        engine_spec,
        process_names,
        reload_engines,
    )

    before = {spec.family for spec in all_engines()}
    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(USER_TOML, encoding="utf-8")
    reload_engines()

    after = {spec.family for spec in all_engines()}
    print("after user toml:", sorted(after))
    assert "fakengine" in after, after
    assert before <= after, (before, after)

    spec = engine_spec("fakengine")
    assert spec is not None
    assert spec.binaries == ("fak-engine",)
    assert spec.health_path == "/v1/health"
    assert ("fakengine", "fakengine") in engine_choices()
    assert detect_engine("C:/x/fak-build").family == "fakengine"
    assert "fak-engine" in process_names()
    print("user engine ok")


def test_user_engine_overrides(tmp: Path) -> None:
    from switcher.engines import engine_spec, reload_engines

    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(
        USER_TOML
        + """
[[engine]]
family = "llama.cpp"
label = "llama.cpp (patched)"
binaries = ["llama-server"]
seed = "llama"
markers = ["ctx-size"]
path_markers = ["llama"]
needs_host_port = true
server_flag = ""
version_files = ["--version"]
process_names = ["llama-server"]
""",
        encoding="utf-8",
    )
    reload_engines()
    spec = engine_spec("llama.cpp")
    assert spec is not None
    assert spec.label == "llama.cpp (patched)", spec.label
    print("override ok")
    (user_config / "engines.toml").unlink()


def test_user_engine_drives_command(tmp: Path) -> None:
    """A pure-data engine end to end: lookup, flags, version, argv."""
    from switcher.config import Build, Profile
    from switcher.engines import reload_engines
    from switcher.runner import ServerProcess, plan
    from switcher.spec import build_argv

    launch = tmp / "fak-build"
    launch.mkdir(parents=True)
    (launch / "fak-engine.exe").write_text("", encoding="utf-8")

    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(USER_TOML, encoding="utf-8")
    reload_engines()

    build = Build(name="fak", path=str(launch), binary="fak-engine.exe")
    profile = Profile(name="p", port=9000, flags={"model": "m.gguf", "ctx-size": 4096})
    engine, spec = plan(build, profile)
    assert engine is not None and engine.family == "fakengine", engine
    argv = build_argv(engine, spec)
    print("fak argv:", argv)
    assert argv[0].endswith("fak-engine.exe")
    assert "--ctx-size" in argv and "4096" in argv
    assert "--port" in argv and "9000" in argv
    _, problems = ServerProcess(build, profile).preview()
    assert problems == [], problems
    print("user engine command ok")
    (user_config / "engines.toml").unlink()


if __name__ == "__main__":
    test_builtin_are_data()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_user_engine_added(tmp / "a")
        test_user_engine_overrides(tmp / "b")
        test_user_engine_drives_command(tmp / "c")
    print("all ok")
