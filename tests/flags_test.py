import sys
import tempfile
from pathlib import Path

from switcher.config import Build, Profile
from switcher.engines import Engine, engine_spec, load_engine, load_seed
from switcher.flags import merge_specs, parse_help
from switcher.runner import ServerProcess, plan
from switcher.spec import build_argv, check, errors, render_flags, resolve

FAKE_HELP = """
----- common params -----
 -h, --help                                      show this help message and exit
 -m, --model FNAME                               model path
 -a, --alias STRING                              set alias
 -c, --ctx-size N                                size of the prompt context (default: 4096)
 -ngl, --gpu-layers, --n-gpu-layers N            number of layers to store in VRAM
 -fa, --flash-attn [on|off|auto]                 enable flash attention
 --jinja                                         use jinja chat template
 -t, --threads N                                 number of CPU threads
 --host HOST                                     host to listen on (default: 127.0.0.1)
 --port PORT                                     port (default: 8080)
 --temp N                                        sampling temperature
 --rope-freq-base N                              RoPE base frequency
 -ctk, --cache-type-k TYPE                       KV cache data type for K
 --no-mmap                                       do not memory-map model
 --metrics                                       expose prometheus metrics
"""


def test_parse_help() -> None:
    specs = parse_help(FAKE_HELP)
    assert "model" in specs and specs["model"].value_type == "path"
    assert specs["model"].aliases == ("-m",)
    assert "ctx-size" in specs and specs["ctx-size"].value_type == "int"
    assert specs["gpu-layers"].aliases == ("-ngl", "--n-gpu-layers")
    assert specs["gpu-layers"].value_type == "int"
    assert specs["flash-attn"].optional_value and specs["flash-attn"].kind == "bool"
    assert specs["jinja"].kind == "bool"
    assert specs["no-mmap"].kind == "bool"
    assert specs["metrics"].kind == "bool"
    # placeholder `N` is ambiguous: parsed as int, corrected by the seed on merge
    assert specs["temp"].value_type == "int"
    merged = merge_specs(load_seed("llama"), specs)
    assert merged["temp"].value_type == "float", merged["temp"]
    assert merged["metrics"].kind == "bool"
    print("parse_help ok:", len(specs))


def test_render() -> None:
    parsed = parse_help(FAKE_HELP)
    specs = dict(load_seed("llama"))
    # `--help` is authoritative for existence; keep its parsed entries too.
    for name, spec in parsed.items():
        specs.setdefault(name, spec)
    engine = Engine(family="llama.cpp", binary=Path("llama-server"), specs=specs)
    spec = resolve(
        preset="fast",
        profile_flags={"model": "a.gguf", "ctx-size": 8192, "gpu-layers": 99, "jinja": True},
        engine=engine,
    )
    argv = render_flags(engine, spec)
    print("argv:", argv)
    assert argv[:2] == ["--model", "a.gguf"]
    assert "--jinja" in argv
    assert "--flash-attn" in argv
    assert argv[argv.index("--ctx-size") + 1] == "8192"
    assert argv[argv.index("--gpu-layers") + 1] == "99"
    assert argv.index("--port") < argv.index("--threads") if "--threads" in argv else True
    print("render ok")


def test_layers_override() -> None:
    spec = resolve(
        engine_defaults={"ctx-size": 2048},
        preset="fast",
        profile_flags={"ctx-size": 8192, "flash-attn": None},
        cli_flags={"ctx-size": 16384},
    )
    assert spec.flags["ctx-size"] == 16384
    assert "flash-attn" not in spec.flags, spec.flags
    assert spec.flags["batch-size"] == 4096
    print("layers ok")


def test_validation() -> None:
    engine = Engine(family="llama.cpp", binary=Path("llama-server"), specs=parse_help(FAKE_HELP))
    spec = resolve(profile_flags={"ctxx-size": 100, "ctx-size": "not-int"})
    problems = check(engine, spec)
    rendered = [p.render() for p in problems]
    print("problems:", rendered)
    assert any("--ctxx-size" in r for r in rendered)
    assert any("ctx-size" in r for r in rendered)
    assert any("did you mean" in r for r in rendered)
    assert len(errors(problems)) == 2
    print("validation ok")


def test_seed_has_common_flags() -> None:
    seed = load_seed("llama")
    for name in ("model", "ctx-size", "gpu-layers", "flash-attn", "host", "port"):
        assert name in seed, name
    assert seed["flash-attn"].kind == "bool"
    print("seed ok")


def make_fake_binary(tmp: Path) -> Path:
    """A real, startable executable plus engine metadata beside it.

    Windows only starts PE images and handles `--help` itself, before any of
    our code runs, so a fake engine cannot answer `--help`. What it *can* do is
    be a working executable next to a `build-info.cpp`, which is a real version
    source; the `--help` parser is covered by `test_parse_help` directly.
    """
    (tmp / "build-info.cpp").write_text(
        'int LLAMA_BUILD_NUMBER = 4723;\nchar const *LLAMA_COMMIT = "abc123";\n',
        encoding="utf-8",
    )
    if sys.platform == "win32":
        import shutil

        launcher = tmp / "llama-server.exe"
        shutil.copy2(sys.executable, launcher)
        return launcher
    launcher = tmp / "llama-server"
    launcher.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    launcher.chmod(0o755)
    return launcher


def test_engine_from_binary(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    engine = load_engine(engine_spec("llama.cpp"), str(tmp), script.name)
    assert engine is not None
    # A real `llama-server` would answer --help; this fixture cannot, so the
    # seed is the fallback, which is exactly the documented behaviour.
    assert engine.source in ("help", "seed"), engine.source
    assert engine.supports("ctx-size")
    assert not engine.supports("definitely-not-a-flag")
    assert engine.version == "4723", engine.version
    print("engine ok:", engine.binary.name, engine.version, len(engine.specs))


def test_plan_and_preview(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(
        name="p",
        flags={"model": "C:/m/a.gguf", "ctx-size": 8192, "flash-attn": True},
        port=9090,
    )
    engine, spec = plan(build, profile)
    assert engine is not None
    argv = build_argv(engine, spec)
    print("plan argv:", argv)
    assert str(script) in argv[0]
    assert "--ctx-size" in argv and "8192" in argv
    assert "--flash-attn" in argv
    assert "--port" in argv and "9090" in argv
    server = ServerProcess(build, profile)
    cmd, problems = server.preview()
    assert cmd == argv, (cmd, argv)
    assert problems == [], problems
    print("plan/preview ok")


def test_legacy_args_migrated(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="legacy", args=["-m", "old.gguf", "-c", "4096", "--jinja"], port=8081)
    server = ServerProcess(build, profile)
    cmd = server.command()
    print("legacy argv:", cmd)
    assert "--model" in cmd and "old.gguf" in cmd
    assert "--ctx-size" in cmd and "4096" in cmd
    assert "--jinja" in cmd
    assert "--port" in cmd and "8081" in cmd
    print("legacy ok")


def test_unknown_flag_blocks_start(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="bad", flags={"totally-bogus": 1})
    server = ServerProcess(build, profile)
    try:
        server.command()
    except ValueError as exc:
        print("blocked:", exc)
        assert "totally-bogus" in str(exc)
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_parse_help()
    test_render()
    test_layers_override()
    test_validation()
    test_seed_has_common_flags()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_engine_from_binary(tmp)
        test_plan_and_preview(tmp)
        test_legacy_args_migrated(tmp)
        test_unknown_flag_blocks_start(tmp)
    print("all ok")
