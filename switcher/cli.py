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


def _run_selected(build, profile) -> int:
    """Run one profile attached to this console; Ctrl+C stops the server."""
    server = ServerProcess(build, profile)
    try:
        cmd = server.start()
    except Exception as exc:
        print(f"{build.name} / {profile.name}: {exc}", file=sys.stderr)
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


def cmd_run(ns: argparse.Namespace) -> int:
    config = load_config()
    try:
        build = find_build(config, ns.build)
        profile = find_profile(build, ns.profile)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    return _run_selected(build, profile)


def cmd_quick(ns: argparse.Namespace) -> int:
    from .quickpick import pick, run_view
    from .runner import run_attached

    config = load_config()
    if not config.builds:
        print(f"No builds yet. Config: {config_path()}")
        return 0
    running: dict[tuple[str, str], ServerProcess] = {}
    notice = ""
    while True:
        chosen = pick(config, query=ns.select or "", notice=notice)
        notice = ""
        if chosen is None:
            return 0
        build, profile, live, mode = chosen
        key = (build.name, profile.name)
        server = running.get(key)
        if server is not None and not server.running:
            running.pop(key, None)
            server = None  # it exited since; start a fresh one
        if mode == "direct":
            # A plain attached run: the engine owns this console and Ctrl+C.
            if server is not None or live is not None:
                # Already running (possibly from another session): don't spawn a
                # duplicate, just point at the stop key.
                notice = f"{profile.name} is already running — press del to stop it"
                continue
            run_attached(build, profile)
            continue
        if server is None and live is not None:
            # Already running (possibly from another session): don't spawn a
            # duplicate, just point at the stop key.
            notice = f"{profile.name} is already running — press del to stop it"
            continue
        # Re-open a running server instead of spawning a duplicate; quitting the
        # view leaves the server running.
        server = run_view(build, profile, server=server)
        running[key] = server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="switcher", description="Switch llama.cpp / strata builds"
    )
    parser.add_argument(
        "-s",
        "--select",
        nargs="?",
        const="",
        default=None,
        metavar="FILTER",
        help="quick menu: pick a profile grouped by build and run it "
        "(optional filter to preselect)",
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
    if ns.select is not None:
        return cmd_quick(ns)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
