"""Strata-specific detection tests, driven by the real PolyStrata layout."""

import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher.config import Build, Profile  # noqa: E402
from switcher.discovery import discover_with  # noqa: E402
from switcher.engines import (  # noqa: E402
    detect_engine,
    engine_spec,
    find_launcher,
    load_engine,
    load_seed,
)
from switcher.flags import parse_help  # noqa: E402
from switcher.runner import ServerProcess, build_argv, plan  # noqa: E402
from switcher.spec import check, errors  # noqa: E402

STRATA_HELP = """usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])

  --max-context N        tokens the attention caches hold (default 8192)
  --threads N            CPU threads for the experts
  --vram-reserve-mib N   VRAM left free beside the expert cache
  --vram-pool            claim the card's VRAM once at load
  --layer-split S        the model's layers across the CUDA devices
  --no-gpu-experts       keep every routed expert on the CPU
  --kv-whole             give the attention caches VRAM for the whole context
  --kv fmt               the K and V attention caches' format
  --prompt-batch N       prompt tokens read at a time (default 1024)
  --batch N              N answers written together
  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens
  --prompt-int8          Inkling 2 on an RTX 20
"""


def test_parse_strata_help() -> None:
    specs = parse_help(STRATA_HELP)
    assert "max-context" in specs, sorted(specs)
    assert specs["max-context"].value_type == "int"
    assert "vram-pool" in specs and specs["vram-pool"].kind == "bool"
    assert "no-gpu-experts" in specs and specs["no-gpu-experts"].kind == "bool"
    # multiple flags on one line
    assert "temperature" in specs and "top-k" in specs and "seed" in specs
    print("strata help parse ok:", len(specs))


def test_strata_seed_has_no_llama_flags() -> None:
    seed = load_seed("strata")
    for bad in ("ctx-size", "gpu-layers", "flash-attn", "host", "port"):
        assert bad not in seed, bad
    for good in ("model", "serve", "max-context", "kv", "batch"):
        assert good in seed, good
    print("strata seed ok")


def make_strata_dir(tmp: Path) -> Path:
    d = tmp / "strata-poly-windows-x64-be429311cde9fc84"
    d.mkdir(parents=True)
    (d / "BUILD.json").write_text(
        '{"source":"release","version":"0.1.66","archs":[75,80,86,89,120],"cuda":"13.0"}',
        encoding="utf-8",
    )
    (d / "strata-poly.exe").write_text("", encoding="utf-8")
    (d / "strata-vision.exe").write_text("", encoding="utf-8")
    return d


def test_discover_strata(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    found = discover_with(str(d), engine_spec("strata").binaries)
    assert found is not None, "strata binary not discovered"
    assert found[1] == "strata-poly.exe", found
    print("discover strata ok:", found)


def test_detect_engine_from_path(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    spec = detect_engine(str(d))
    assert spec is not None and spec.family == "strata", spec
    print("detect engine ok:", spec.family)


def test_build_json_version(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    engine = load_engine(engine_spec("strata"), str(d), "strata-poly.exe")
    assert engine is not None
    assert engine.version == "0.1.66", engine.version
    print("build.json version ok")


def test_strata_engine_specs(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    engine = load_engine(engine_spec("strata"), str(d), "strata-poly.exe")
    assert engine is not None
    assert engine.family == "strata"
    assert engine.wrapper_command, "strata declares a wrapper template"
    assert find_launcher(engine) is None, "no wrapper script in this build"
    assert engine.supports("max-context")
    assert not engine.supports("ctx-size")
    print("strata engine ok:", engine.source, engine.version)


def test_strata_command_has_serve_not_port(tmp: Path) -> None:
    """Without the wrapper present, strata runs the engine directly.

    The wrapper (serve/server.py) is the real HTTP server; when it is missing
    the engine is still launched on its own, and it must not get a --port it
    does not understand.
    """
    d = make_strata_dir(tmp)
    build = Build(
        name="poly",
        path=str(d),
        binary="strata-poly.exe",
        engine="strata",
    )
    profile = Profile(
        name="p",
        port=8080,
        command=f"--model {tmp / 'a.gguf'} --max-context 16384 --vram-pool",
    )
    engine, spec = plan(build, profile)
    assert engine is not None and engine.family == "strata"
    argv = build_argv(engine, spec, profile)
    print("strata argv:", argv)
    assert "--serve" in argv, argv
    assert "--port" not in argv and "--host" not in argv, argv
    assert argv[argv.index("--max-context") + 1] == "16384"
    assert "--vram-pool" in argv
    assert not errors(check(engine, spec))
    print("strata command ok")


def test_llama_flag_rejected_for_strata(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    build = Build(name="poly", path=str(d), binary="strata-poly.exe", engine="strata")
    profile = Profile(name="bad", command="--gpu-layers 99")
    server = ServerProcess(build, profile)
    try:
        server.command()
    except ValueError as exc:
        print("rejected:", exc)
        assert "gpu-layers" in str(exc)
        return
    raise AssertionError("strata should reject llama.cpp-only flags")


def test_engine_selection(tmp: Path) -> None:
    assert detect_engine(str(tmp / "strata-poly-win")).family == "strata"
    assert detect_engine(str(tmp / "llama.cpp" / "build")).family == "llama.cpp"
    assert detect_engine(str(tmp / "whatever")) is None
    print("engine selection ok")


if __name__ == "__main__":
    test_parse_strata_help()
    test_strata_seed_has_no_llama_flags()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_engine_selection(tmp / "sel")
        test_discover_strata(tmp / "a")
        test_detect_engine_from_path(tmp / "a2")
        test_build_json_version(tmp / "b")
        test_strata_engine_specs(tmp / "c")
        test_strata_command_has_serve_not_port(tmp / "d")
        test_llama_flag_rejected_for_strata(tmp / "e")
    print("all ok")
