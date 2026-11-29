"""Strata-specific detection tests, driven by the real PolyStrata layout."""

import os
import tempfile
from pathlib import Path

tmp_root = Path(tempfile.mkdtemp())
os.environ["APPDATA"] = str(tmp_root / "appdata")
os.environ["SWITCHER_CACHE_DIR"] = str(tmp_root / "cache")

from switcher.config import Build, Profile  # noqa: E402
from switcher.discovery import discover_with  # noqa: E402
from switcher.engines import (  # noqa: E402
    StrataAdapter,
    adapter_for,
    load_engine,
    version_from_build_json,
)
from switcher.flags import STRATA_SPECS, parse_help  # noqa: E402
from switcher.runner import ServerProcess, plan  # noqa: E402
from switcher.spec import build_argv, check, errors  # noqa: E402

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
    for bad in ("ctx-size", "gpu-layers", "flash-attn", "host", "port"):
        assert bad not in STRATA_SPECS, bad
    for good in ("model", "serve", "max-context", "kv", "batch"):
        assert good in STRATA_SPECS, good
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
    found = discover_with(str(d), StrataAdapter.binary_names)
    assert found is not None, "strata binary not discovered"
    assert found[1] == "strata-poly.exe", found
    print("discover strata ok:", found)


def test_build_json_version(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    assert version_from_build_json(d) == "0.1.66"
    print("build.json version ok")


def test_strata_engine_specs(tmp: Path) -> None:
    d = make_strata_dir(tmp)
    # no runnable binary -> load_engine must still work from the adapter seed
    engine = load_engine(StrataAdapter(), str(d), "strata-poly.exe", "strata")
    assert engine is not None
    assert engine.family == "strata"
    assert engine.needs_host_port is False
    assert engine.supports("max-context")
    assert not engine.supports("ctx-size")
    print("strata engine ok:", engine.source, engine.version)


def test_strata_command_has_serve_not_port(tmp: Path) -> None:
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
        flags={"model": "C:/m/a.gguf", "max-context": 16384, "vram-pool": True},
    )
    engine, spec = plan(build, profile)
    assert engine is not None and engine.family == "strata"
    argv = build_argv(engine, spec)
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
    profile = Profile(name="bad", flags={"gpu-layers": 99})
    server = ServerProcess(build, profile)
    try:
        server.command()
    except ValueError as exc:
        print("rejected:", exc)
        assert "gpu-layers" in str(exc)
        return
    raise AssertionError("strata should reject llama.cpp-only flags")


def test_adapter_selection() -> None:
    assert adapter_for(["strata"], "strata-poly", "auto").family == "strata"
    assert adapter_for([], "strata-poly.exe", "auto").family == "strata"
    assert adapter_for(["llama.cpp"], "llama-server", "auto").family == "llama.cpp"
    # explicit wins
    assert adapter_for([], "whatever", "strata").family == "strata"
    print("adapter selection ok")


if __name__ == "__main__":
    test_parse_strata_help()
    test_strata_seed_has_no_llama_flags()
    test_adapter_selection()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_discover_strata(tmp / "a")
        test_build_json_version(tmp / "b")
        test_strata_engine_specs(tmp / "c")
        test_strata_command_has_serve_not_port(tmp / "d")
        test_llama_flag_rejected_for_strata(tmp / "e")
    print("all ok")
