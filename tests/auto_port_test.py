"""Auto-port allocation reaches both the direct and the wrapper launch."""

import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher import runner  # noqa: E402
from switcher.config import Build, Config, Profile, load_config, save_config  # noqa: E402
from switcher.engines import Engine  # noqa: E402
from switcher.flags import FlagSpec  # noqa: E402
from switcher.ports import is_free  # noqa: E402
from switcher.spec import resolve, split_command  # noqa: E402

LLAMA = Engine(
    family="llama.cpp",
    binary=Path("llama-server.exe"),
    specs={
        "port": FlagSpec("port", aliases=("-p",), value_type="int"),
        "model": FlagSpec("model", aliases=("-m",), value_type="path"),
    },
    command="{binary} {args}",
)


def command_for(engine: Engine, profile: Profile) -> list[str]:
    """Build the argv without touching engine detection or the filesystem."""
    build = Build(name="b", path=".", binary=str(engine.binary))

    def fake_plan(_build, _profile):
        spec = resolve(
            split_command(profile.command),
            env={**build.env, **profile.env},
            engine=engine,
        )
        return engine, spec

    original = runner.plan
    runner.plan = fake_plan
    try:
        return runner.ServerProcess(build, profile, auto_port=True).command()
    finally:
        runner.plan = original


def port_in(argv: list[str]) -> int:
    return int(argv[argv.index("--port") + 1])


def test_direct_llama_gets_a_free_port() -> None:
    profile = Profile(name="p", port=8080)
    argv = command_for(LLAMA, profile)
    chosen = port_in(argv)
    assert chosen != 0
    assert is_free(chosen), chosen
    print("llama auto port ok:", chosen)


def test_explicit_port_is_kept() -> None:
    profile = Profile(name="p", port=8080, command="--port 9099")
    argv = command_for(LLAMA, profile)
    assert port_in(argv) == 9099, argv
    assert "--port" in argv
    print("explicit port ok")


def test_strata_wrapper_gets_a_free_port(tmp: Path) -> None:
    root = tmp / "poly"
    (root / "terminal" / "serve").mkdir(parents=True)
    (root / "terminal" / "serve" / "server.py").write_text("", encoding="utf-8")
    config = root / "terminal" / "strata-a.json"
    config.write_text("{}", encoding="utf-8")
    engine = Engine(
        family="strata",
        binary=root / "strata-poly.exe",
        root=root,
        wrapper_command=(
            "{python} {launcher} --engine strata --config {config} "
            "--port {port} --ready-file {ready}"
        ),
        launcher="{root}/terminal/serve/server.py",
        needs_config=True,
        takes_engine_args=False,
    )
    profile = Profile(name="p", port=8080, config=str(config))
    argv = command_for(engine, profile)
    chosen = port_in(argv)
    assert is_free(chosen), chosen
    assert str(config) in argv, argv
    print("strata auto port ok:", chosen)


def test_proxy_config_round_trip(tmp: Path) -> None:
    path = tmp / "config.toml"
    config = Config()
    config.proxy.enabled = True
    config.proxy.listen_port = 18090
    config.proxy.route = "active"
    save_config(config, path)
    back = load_config(path)
    assert back.proxy.enabled is True
    assert back.proxy.listen_port == 18090
    assert back.proxy.route == "active"
    old = tmp / "old.toml"
    old.write_text("version = 2\n", encoding="utf-8")
    assert load_config(old).proxy == Config().proxy
    print("proxy config ok")


if __name__ == "__main__":
    test_direct_llama_gets_a_free_port()
    test_explicit_port_is_kept()
    with tempfile.TemporaryDirectory() as d:
        test_strata_wrapper_gets_a_free_port(Path(d) / "a")
        test_proxy_config_round_trip(Path(d) / "b")
    print("all ok")
