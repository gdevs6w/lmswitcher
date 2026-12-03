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
command = "{binary} {args}"
version_files = ["--version"]
health_path = "/v1/health"
process_names = ["fak-engine"]
command_hint = "-c 4096"
"""


def test_builtin_are_data() -> None:
    from switcher.engines import all_engines

    families = {spec.family: spec for spec in all_engines()}
    print("builtin families:", sorted(families))
    assert "llama.cpp" in families
    assert "strata" in families
    # How an engine starts is data, not a boolean in code.
    assert families["llama.cpp"].command == "{binary} {args}"
    assert families["llama.cpp"].log_flag == "log-file"
    assert families["strata"].wrapper_command, "strata starts through its wrapper"
    assert families["strata"].needs_config
    assert not families["strata"].takes_engine_args
    assert families["strata"].health == "ready-file"
    assert "parallel" in families["strata"].wrapper_flags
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
    assert detect_engine(str(tmp / "fak-build")).family == "fakengine"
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
command = "{binary} {args}"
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


def test_bad_placeholder_is_rejected(tmp: Path) -> None:
    from switcher.engines import reload_engines

    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(
        USER_TOML.replace("{binary} {args}", "{binary} {typo}"), encoding="utf-8"
    )
    try:
        reload_engines()
    except RuntimeError as exc:
        print("rejected:", exc)
        assert "typo" in str(exc)
    else:
        raise AssertionError("an unknown placeholder must be rejected at load time")
    finally:
        (user_config / "engines.toml").unlink()
    print("bad placeholder ok")


def test_bad_health_is_rejected(tmp: Path) -> None:
    from switcher.engines import reload_engines

    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(
        USER_TOML.replace(
            'command = "{binary} {args}"',
            'command = "{binary} {args}"\nhealth = "magic"',
        ),
        encoding="utf-8",
    )
    try:
        reload_engines()
    except RuntimeError as exc:
        print("rejected:", exc)
        assert "health" in str(exc)
    else:
        raise AssertionError("an unknown health mode must be rejected at load time")
    finally:
        (user_config / "engines.toml").unlink()
    print("bad health ok")


def test_user_engine_drives_command(tmp: Path) -> None:
    """A pure-data engine end to end: lookup, flags, version, argv."""
    from switcher.config import Build, Profile
    from switcher.engines import reload_engines
    from switcher.runner import ServerProcess, build_argv, plan

    launch = tmp / "fak-build"
    launch.mkdir(parents=True)
    (launch / "fak-engine.exe").write_text("", encoding="utf-8")

    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "engines.toml").write_text(USER_TOML, encoding="utf-8")
    reload_engines()

    build = Build(name="fak", path=str(launch), binary="fak-engine.exe")
    profile = Profile(name="p", port=9000, command="--model m.gguf --ctx-size 4096")
    engine, spec = plan(build, profile)
    assert engine is not None and engine.family == "fakengine", engine
    argv = build_argv(engine, spec, profile)
    print("fak argv:", argv)
    assert argv[0].endswith("fak-engine.exe")
    assert "--ctx-size" in argv and "4096" in argv
    # the profile's port is applied to an engine whose seed knows --port
    assert argv[argv.index("--port") + 1] == "9000", argv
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
        test_bad_placeholder_is_rejected(tmp / "c")
        test_bad_health_is_rejected(tmp / "c2")
        test_user_engine_drives_command(tmp / "d")
    print("all ok")
