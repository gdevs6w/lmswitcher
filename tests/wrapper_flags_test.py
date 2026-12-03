"""Engine flags the strata wrapper cannot take must go into the run config."""

import json
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Profile  # noqa: E402
from switcher.engines import engine_spec  # noqa: E402
from switcher.runner import ServerProcess, engine_flag_problems, plan  # noqa: E402
from switcher.wrapper import (  # noqa: E402
    engine_flags,
    merge_user_args,
    set_engine_args,
    unapplied_flags,
)


def make_tree(root: Path) -> Path:
    terminal = root / "terminal"
    (terminal / "serve").mkdir(parents=True)
    (terminal / "serve" / "server.py").write_text("# stub\n", encoding="utf-8")
    scripts = terminal / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "python.exe").write_text("", encoding="utf-8")
    (terminal / "engine-poly").mkdir()
    (terminal / "engine-poly" / "strata-poly.exe").write_text("", encoding="utf-8")
    (terminal / "strata-a.json").write_text(
        json.dumps(
            {
                "display_name": "Model A",
                "port": 8080,
                "args": ["--model", "a.gguf", "--max-context", "32768"],
                "args_written": ["--model", "a.gguf", "--max-context", "32768"],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_engine_flags_detected(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="p", port=8080, command="--max-context 70000 --parallel 4")
    engine, spec = plan(build, profile)
    assert engine is not None
    assert "parallel" in engine.wrapper_flags, "wrapper flags come from the engine data"
    tokens = engine_flags(engine, spec.args)
    print("engine tokens:", tokens)
    # `--max-context` is the engine's; `--parallel` is the wrapper's own flag.
    assert tokens == ["--max-context", "70000"], tokens
    print("engine flag detection ok")


def test_problems_warn_before_start(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    cfg = root / "terminal" / "strata-a.json"
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="p", port=8080, config=str(cfg), command="--max-context 70000")
    engine, spec = plan(build, profile)
    problems = engine_flag_problems(engine, spec, profile)
    print("problems:", problems)
    assert problems and "max-context" in problems[0], problems
    assert "user_args" in problems[0], problems
    # preview surfaces the same warning without refusing to start
    cmd, preview_problems = ServerProcess(build, profile).preview()
    assert cmd, "the wrapper command is still built"
    assert any("max-context" in p for p in preview_problems), preview_problems
    print("warning ok")


def test_set_user_args(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    cfg = root / "terminal" / "strata-a.json"
    assert set_engine_args(cfg, ["--max-context", "70000"])
    data = json.loads(cfg.read_text(encoding="utf-8"))
    print("user_args:", data["user_args"])
    assert data["user_args"] == ["--max-context", "70000"]
    # the generated args are untouched: the wrapper merges user_args on top
    assert data["args"] == ["--model", "a.gguf", "--max-context", "32768"]
    print("write ok")


def test_user_args_replace_same_flag(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    cfg = root / "terminal" / "strata-a.json"
    set_engine_args(cfg, ["--max-context", "70000", "--vram-pool"])
    set_engine_args(cfg, ["--max-context", "90000"])
    data = json.loads(cfg.read_text(encoding="utf-8"))
    print("user_args:", data["user_args"])
    assert data["user_args"] == ["--vram-pool", "--max-context", "90000"], data["user_args"]
    merged = merge_user_args(["--max-context", "1"], ["--max-context", "2"])
    assert merged == ["--max-context", "2"], merged
    print("replace ok")


def test_missing_config_is_not_written(tmp: Path) -> None:
    missing = tmp / "nope.json"
    assert set_engine_args(missing, ["--max-context", "1"]) is False
    print("missing config ok")


def test_llama_cpp_takes_args_directly(tmp: Path) -> None:
    """A plain engine has no wrapper, so nothing needs moving."""
    spec = engine_spec("llama.cpp")
    assert "{args}" in spec.command
    build = Build(name="l", path=str(tmp), binary="llama-server.exe", engine="llama.cpp")
    profile = Profile(name="p", command="--ctx-size 8192")
    engine, launch = plan(build, profile)
    assert engine is None or engine_flag_problems(engine, launch, profile) == []
    print("plain engine ok")


def test_unapplied_flags(tmp: Path) -> None:
    root = make_tree(tmp / "poly")
    build = Build(name="poly", path=str(root), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="p", command="--max-context 70000 --port 9000")
    engine, spec = plan(build, profile)
    flags = unapplied_flags(engine, spec.args)
    print("unapplied:", flags)
    assert flags == ["max-context"], flags
    print("unapplied ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_engine_flags_detected(tmp / "a")
        test_problems_warn_before_start(tmp / "b")
        test_set_user_args(tmp / "c")
        test_user_args_replace_same_flag(tmp / "d")
        test_missing_config_is_not_written(tmp / "e")
        test_llama_cpp_takes_args_directly(tmp / "f")
        test_unapplied_flags(tmp / "g")
    print("all ok")
