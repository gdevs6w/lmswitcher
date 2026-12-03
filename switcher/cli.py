from __future__ import annotations

import argparse
import sys

from .config import config_path, find_build, find_profile, load_config
from .runner import ServerProcess, describe_command


def cmd_tui(_: argparse.Namespace) -> int:
    from .app import run_app

    run_app()
    return 0


def cmd_list(_: argparse.Namespace) -> int:
    config = load_config()
    if not config.builds and not config.model_dirs:
        print(f"No builds yet. Config: {config_path()}")
        return 0
    for build in config.builds:
        tags = f"  [{' '.join(build.tags)}]" if build.tags else ""
        print(f"{build.name}{tags}  [{build.path}] ({build.binary})")
        for profile in build.profiles:
            port = f":{profile.port}"
            command = profile.command or (profile.config and f"(config {profile.config})") or ""
            print(f"    {profile.name} {port}  {command}")
    if config.model_dirs:
        from .models import scan_all

        models = scan_all(config.model_dirs)
        print(f"\nmodel folders ({len(models)} models):")
        for root in config.model_dirs:
            count = sum(1 for m in models if m.root == root)
            print(f"    {root}  ({count})")
    return 0


def cmd_run(ns: argparse.Namespace) -> int:
    config = load_config()
    try:
        build = find_build(config, ns.build)
        profile = find_profile(build, ns.profile)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    server = ServerProcess(build, profile)
    try:
        cmd = server.start()
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    print(describe_command(cmd))
    try:
        for line in iter(server.lines.get, None):
            print(line, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="switcher", description="Switch llama.cpp / strata builds"
    )
    parser.set_defaults(func=cmd_tui)
    sub = parser.add_subparsers(dest="command")

    p_tui = sub.add_parser("tui", help="Launch the TUI (default)")
    p_tui.set_defaults(func=cmd_tui)

    p_list = sub.add_parser("list", help="List builds and profiles")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="Run a profile headless")
    p_run.add_argument("build")
    p_run.add_argument("profile")
    p_run.set_defaults(func=cmd_run)

    ns = parser.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
