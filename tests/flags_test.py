import sys
import tempfile
from pathlib import Path

from switcher.config import Build, Profile
from switcher.engines import Engine, engine_spec, load_engine, load_seed
from switcher.flags import merge_specs, parse_help
from switcher.runner import ServerProcess, build_argv, plan
from switcher.spec import (
    check,
    errors,
    iter_flags,
    join_command,
    quote,
    render_template,
    resolve,
    split_command,
    unquote,
)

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


def test_parse_help_long_flag_in_second_column() -> None:
    """llama.cpp puts the long option in the next column after `-c,`."""
    text = "-c,    --ctx-size N    size of the prompt context\n"
    specs = parse_help(text)
    print("merged:", specs)
    assert "ctx-size" in specs, specs
    assert specs["ctx-size"].aliases == ("-c",), specs
    print("long flag column ok")


def test_wrapped_description_is_joined() -> None:
    text = (
        "    --vram-pool            claim the card's VRAM once at load (what is free but for the\n"
        "                           reserve above), keep it for the whole run\n"
        "    --port PORT            port (default: 8080)\n"
    )
    specs = parse_help(text)
    spec = specs["vram-pool"]
    print("wrapped help:", spec.help)
    assert spec.help == (
        "claim the card's VRAM once at load (what is free but for the reserve above), "
        "keep it for the whole run"
    ), spec.help
    assert spec.raw_help.count("\n") == 1, spec.raw_help
    assert specs["port"].help == "port (default: 8080)", specs["port"].help
    print("wrapped help ok")


def test_help_regex_override() -> None:
    text = "  --ctx-size=N    context size\n"
    pattern = r"^\s*(?P<flags>--\S+)\s+(?P<desc>.+)$"
    specs = parse_help(text, pattern)
    assert "ctx-size" in specs, specs
    assert specs["ctx-size"].help == "context size"
    print("help regex ok")


def test_split_keeps_windows_paths(tmp: Path) -> None:
    # On Windows `tmp` already contains backslashes, which must survive the split.
    model = tmp / "qwen.gguf"
    spaced = tmp / "my model.gguf"
    assert split_command(f"--model {model} -c 8192") == [
        "--model",
        str(model),
        "-c",
        "8192",
    ]
    assert split_command(f'--model "{spaced}"') == [
        "--model",
        str(spaced),
    ]
    print("split ok")


def test_quoting_round_trips() -> None:
    """Display text and argv must be inverse operations, or saves grow quotes."""
    tokens = [
        "C:\\models\\a.gguf",
        "C:\\models\\my model.gguf",
        'C:\\dir with space\\"quoted".gguf',
        "",
    ]
    for token in tokens:
        text = join_command(["--model", token])
        assert split_command(text) == ["--model", token], (token, text)
    assert quote('a"b') == '"a""b"'
    assert split_command('"a""b"') == ['a"b']
    # Explorer's "Copy as path" wraps the path in quotes.
    spaced = "C:\\models\\my model.gguf"
    assert unquote(f'"{spaced}"') == spaced
    print("quote round-trip ok")


def test_iter_flags_keeps_short_alias_and_negatives() -> None:
    """A bare bool must not swallow the next flag, and negative numbers are values."""
    pairs = iter_flags(["--jinja", "-m", "C:\\a b\\x.gguf", "--ctx-size", "8192"])
    assert ("jinja", None) in pairs, pairs
    assert ("m", "C:\\a b\\x.gguf") in pairs, pairs
    assert ("ctx-size", "8192") in pairs, pairs

    pairs = iter_flags(["--temp", "-0.5", "--top-k", "-1", "--no-mmap"])
    assert ("temp", "-0.5") in pairs, pairs
    assert ("top-k", "-1") in pairs, pairs
    assert ("no-mmap", None) in pairs, pairs
    print("iter_flags ok")


def test_render_template() -> None:
    argv = render_template(
        "{binary} {args} --port {port}",
        {"binary": "llama-server", "args": ["--model", "a.gguf"], "port": 8080},
    )
    assert argv == ["llama-server", "--model", "a.gguf", "--port", "8080"], argv
    # an empty placeholder fills nothing at all
    assert render_template("{binary} {args}", {"binary": "b", "args": []}) == ["b"]
    print("render template ok")


def test_alias_canonicalised() -> None:
    engine = Engine(family="llama.cpp", binary=Path("llama-server"), specs=parse_help(FAKE_HELP))
    spec = resolve(["-c", "8192", "-ngl", "99", "--jinja"], engine=engine)
    assert spec.args == ["--ctx-size", "8192", "--gpu-layers", "99", "--jinja"], spec.args
    assert not errors(check(engine, spec))
    print("alias ok")


def test_validation() -> None:
    engine = Engine(family="llama.cpp", binary=Path("llama-server"), specs=parse_help(FAKE_HELP))
    spec = resolve(["--ctxx-size", "100", "--ctx-size", "not-int"])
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
    for name in ("model", "log-file", "ctx-size", "gpu-layers", "flash-attn", "host", "port"):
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
    assert engine.supports("ctx-size")
    assert not engine.supports("definitely-not-a-flag")
    assert engine.version == "4723", engine.version
    print("engine ok:", engine.binary.name, engine.version, len(engine.specs))


def test_plan_and_preview(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(
        name="p",
        command=f"--model {tmp / 'a.gguf'} --ctx-size 8192 --flash-attn",
        port=9090,
    )
    engine, spec = plan(build, profile)
    assert engine is not None
    argv = build_argv(engine, spec, profile)
    print("plan argv:", argv)
    assert str(script) in argv[0]
    assert "--ctx-size" in argv and "8192" in argv
    assert "--flash-attn" in argv
    # the profile's port is applied to a plain engine that understands --port
    assert argv[argv.index("--port") + 1] == "9090", argv
    server = ServerProcess(build, profile)
    cmd, problems = server.preview()
    assert cmd == argv, (cmd, argv)
    assert problems == [], problems
    print("plan/preview ok")


def test_starter_adds_log_file(tmp: Path) -> None:
    """The starter writes its own log, so a restarted TUI can still show it."""
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="p", command=f"--model {tmp / 'a.gguf'} --ctx-size 8192", port=9091)
    server = ServerProcess(build, profile)
    cmd = server.command()
    print("log argv:", cmd[-2:])
    assert "--log-file" in cmd, cmd
    path = Path(cmd[cmd.index("--log-file") + 1])
    assert path.name.startswith("llama.cpp-"), path
    assert server.log_file == path, server.log_file
    # The path is stable, so the dry run shows exactly what start will use.
    preview, problems = ServerProcess(build, profile).preview()
    assert preview == cmd, (preview, cmd)
    assert problems == [], problems
    print("starter log file ok")


def test_direct_run_keeps_log_on_console(tmp: Path) -> None:
    """An attached run must not redirect the engine away from the terminal."""
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="p", command=f"--model {tmp / 'a.gguf'}", port=9093)
    server = ServerProcess(build, profile)
    cmd = server.command(log_to_file=False)
    print("direct argv:", cmd[-2:])
    assert "--log-file" not in cmd, cmd
    assert server.log_file is None, server.log_file
    print("direct run keeps log on console ok")


def test_profile_log_file_wins(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    own = tmp / "mine.log"
    profile = Profile(name="p", command=f"--log-file {own}", port=9092)
    server = ServerProcess(build, profile)
    cmd = server.command()
    print("own log argv:", cmd[-2:])
    assert cmd.count("--log-file") == 1, cmd
    assert str(own) in cmd
    assert server.log_file is None, "the user's log file must not be truncated"
    print("profile log file wins ok")


def test_alias_command_works(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="short", command="-m old.gguf -c 4096 --jinja", port=8081)
    cmd = ServerProcess(build, profile).command()
    print("alias argv:", cmd)
    assert "--model" in cmd and "old.gguf" in cmd
    assert "--ctx-size" in cmd and "4096" in cmd
    assert "--jinja" in cmd
    print("alias command ok")


def test_unknown_flag_blocks_start(tmp: Path) -> None:
    script = make_fake_binary(tmp)
    build = Build(name="fake", path=str(script), binary=script.name, engine="llama.cpp")
    profile = Profile(name="bad", command="--totally-bogus 1")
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
    test_parse_help_long_flag_in_second_column()
    test_wrapped_description_is_joined()
    test_help_regex_override()
    test_quoting_round_trips()
    test_iter_flags_keeps_short_alias_and_negatives()
    test_render_template()
    test_alias_canonicalised()
    test_validation()
    test_seed_has_common_flags()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_split_keeps_windows_paths(tmp)
        test_engine_from_binary(tmp)
        test_plan_and_preview(tmp)
        test_starter_adds_log_file(tmp)
        test_direct_run_keeps_log_on_console(tmp)
        test_profile_log_file_wins(tmp)
        test_alias_command_works(tmp)
        test_unknown_flag_blocks_start(tmp)
    print("all ok")
