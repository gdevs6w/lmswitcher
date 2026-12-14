"""Quick-pick menu: choose a profile grouped by build with the arrow keys.

Used by ``switcher -s`` -- a minimal alternative to the full TUI for the
common case "run one of my saved profiles". No extra dependencies: raw key
reading via msvcrt (Windows) or termios (POSIX).
"""

from __future__ import annotations

import os
import queue
import shutil
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass

from .config import Build, Profile

HELP = "up/down move  enter run  ctrl+r run here  del stop  type to filter  esc quit"

#: How many log lines the run view keeps scrollable.
SCROLLBACK = 5000


@dataclass
class Row:
    kind: str  # "header" | "item"
    text: str
    build: Build | None = None
    profile: Profile | None = None


def running_by_profile(builds: list[Build], servers) -> dict[int, object]:
    """Map each live server to the profile it belongs to.

    Reuses the TUI's own resolution (run config, then model, then a unique
    port), so the compact picker and the full TUI never disagree.
    """
    from .processes import profile_for_server

    by_build = {build.name: build for build in builds}
    mapping: dict[int, object] = {}
    for server in servers:
        build = by_build.get(getattr(server, "build_name", None) or "")
        if build is None:
            continue
        profile = profile_for_server(build, server)
        if profile is not None:
            mapping[id(profile)] = server
    return mapping


def rows(
    builds: list[Build], query: str = "", running: dict[int, object] | None = None
) -> list[Row]:
    """Flatten builds into selectable rows, grouped by build.

    A build header is kept when the build itself matches the query (all its
    profiles show) or when at least one of its profiles matches. Builds with
    no visible rows are skipped entirely. `running` (id(profile) -> server)
    marks the profiles whose server is already up.
    """
    needle = query.strip().lower()
    out: list[Row] = []
    for build in builds:
        build_hit = not needle or needle in build.name.lower()
        profiles = [
            p for p in build.profiles if build_hit or needle in p.name.lower()
        ]
        if not profiles:
            continue
        tags = f"  [{', '.join(build.tags)}]" if build.tags else ""
        out.append(Row("header", f"{build.name}{tags}"))
        for profile in profiles:
            detail = f":{profile.port}"
            if profile.config:
                detail += f"  {profile.config}"
            marker = ""
            if running and id(profile) in running:
                status = getattr(running[id(profile)], "status", "running")
                marker = f"  ● {status}"
            out.append(Row("item", f"{profile.name}  {detail}{marker}", build, profile))
    return out


def _first_item(rows: list[Row]) -> int:
    for i, row in enumerate(rows):
        if row.kind == "item":
            return i
    return 0


def _move(rows: list[Row], cursor: int, step: int) -> int:
    if not rows:
        return 0
    i = cursor
    while True:
        i = (i + step) % len(rows)
        if rows[i].kind == "item":
            return i


def _draw(rows: list[Row], cursor: int, query: str, notice: str = "") -> None:
    out = ["\033[H\033[2J"]  # home + clear
    out.append(f"\033[1mquick pick\033[0m  \033[2m{HELP}\033[0m")
    if query:
        out.append(f"filter: \033[1m{query}\033[0m")
    if notice:
        out.append(f"\033[33m{notice}\033[0m")
    out.append("")
    for i, row in enumerate(rows):
        if row.kind == "header":
            out.append(f"\033[1;36m{row.text}\033[0m")
        elif i == cursor:
            out.append(f" \033[7m> {row.text}\033[0m")
        else:
            out.append(f"   {row.text}")
    if not rows:
        out.append("\033[2mnothing matches\033[0m")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


@contextmanager
def _raw_mode():
    """Raw stdin for the whole block (POSIX); a no-op on Windows."""
    if os.name == "nt":
        yield
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _poll_key(timeout: float = 0.0) -> str | None:
    """One key press, or None if nothing arrived within `timeout` seconds."""
    if os.name == "nt":
        import msvcrt

        if not msvcrt.kbhit():
            import time

            if timeout:
                time.sleep(timeout)
                if not msvcrt.kbhit():
                    return None
            else:
                return None
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # two-byte arrow/function key
            scan = msvcrt.getwch()
            return {
                "H": "up",
                "P": "down",
                "S": "del",
                "I": "pgup",
                "Q": "pgdn",
                "G": "home",
                "O": "end",
            }.get(scan, "")
        return ch
    import select

    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], timeout)[0]:
        return None
    ch = sys.stdin.read(1)
    if ch == "\x1b":
        if select.select([fd], [], [], 0.02)[0]:
            seq = sys.stdin.read(2)
            key = {"[A": "up", "[B": "down", "[H": "home", "[F": "end"}.get(seq)
            if key is not None:
                return key
            if seq in ("[5", "[6", "[1", "[4"):
                return {
                    "[5~": "pgup",
                    "[6~": "pgdn",
                    "[1~": "home",
                    "[4~": "end",
                }.get(seq + sys.stdin.read(1), "")
            return ""
        return "\x1b"
    return ch


RUN_HELP = "up/down pgup/pgdn scroll  q/esc back (server stays)  s stop"


def _wrap(text: str, width: int) -> list[str]:
    """Split `text` into chunks that each fit on one terminal line."""
    if width <= 0:
        width = 1
    return [text[i : i + width] for i in range(0, len(text), width)] or [""]


def _draw_run(
    build: Build,
    profile: Profile,
    port: int,
    cmd_lines: list[str],
    tail: list[str],
    cols: int,
    height: int,
    status: str,
) -> None:
    """Redraw the fixed run frame in place: no scrolling, no flooding."""
    header = f"{build.name} / {profile.name}  :{port}"
    width = max(1, cols - 1)  # keep one column free so lines never auto-wrap
    frame = [
        header,
        *cmd_lines,
        "-" * width,
        *tail,
    ]
    # Pad to the full height so stale lines from a previous frame vanish.
    while len(frame) < height - 1:
        frame.append("")
    frame.append(f"\033[2m{status}  {RUN_HELP}\033[0m")
    out = ["\033[H"]  # cursor home; every line is erased to its end
    for line in frame[:height]:
        out.append(line[:width] + "\033[K")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def run_view(build: Build, profile: Profile, server=None, *, auto_port: bool = False):
    """Show a profile inside one fixed frame with the live log tail.

    Starts `server` when none is given. Returns on quit (the server keeps
    running, detached) or when the server exits. Returns the ServerProcess so
    the caller can re-open the same one instead of spawning a duplicate.
    """
    from .runner import ServerProcess, describe_command

    reattach = server is not None
    if server is None:
        server = ServerProcess(build, profile, auto_port=auto_port)
    else:
        server.attach()

    cols, height = shutil.get_terminal_size((80, 24))
    width = max(1, cols - 1)

    # Start out of the drawing loop: probing the engine (`--help`) and a cold
    # spawn can take seconds; the frame must appear at once.
    ready = threading.Event()
    abort = threading.Event()
    left = threading.Event()
    failure: list[Exception] = []
    if reattach:
        ready.set()
    else:

        def _start() -> None:
            try:
                server.start()
            except Exception as exc:  # reported inside the frame
                failure.append(exc)
            finally:
                ready.set()
                if abort.is_set():
                    server.stop_async()
                elif left.is_set():
                    server.detach()  # the view closed mid-start; let it run

        threading.Thread(target=_start, daemon=True).start()

    def command_lines() -> list[str]:
        if not ready.is_set():
            return ["starting server..."]
        if failure:
            return [f"cannot start: {failure[0]}"]
        return _wrap(describe_command(server.command_argv), width)

    cmd_lines = command_lines()
    # Header, wrapped command, separator and status take fixed rows; the rest
    # is the visible window into the scrollback.
    tail_max = max(1, height - len(cmd_lines) - 3)
    seeded: list[str] = []
    if reattach and server.tail_path is not None:
        from .processes import read_tail

        prior, _ = read_tail(str(server.tail_path), lines=SCROLLBACK)
        seeded = [line.rstrip()[:width] for line in prior]
    sys.stdout.write("\033[?1049h\033[2J\033[H")  # alternate screen buffer
    try:
        with _raw_mode():
            history: list[str] = list(seeded)
            follow = True
            started = reattach
            anchor = max(0, len(history) - tail_max)

            def max_anchor() -> int:
                return max(0, len(history) - tail_max)

            exited = False
            dirty = True
            while True:
                if not started and ready.is_set():
                    started = True
                    cmd_lines = command_lines()
                    tail_max = max(1, height - len(cmd_lines) - 3)
                    if failure:
                        _draw_run(
                            build,
                            profile,
                            server.port,
                            cmd_lines,
                            [],
                            cols,
                            height,
                            "start failed",
                        )
                        while _poll_key(0.1) not in ("\x03", "\x1b", "q", "\r"):
                            pass
                        break
                    if follow:
                        anchor = max_anchor()
                    dirty = True
                if started and not exited:
                    try:
                        line = server.lines.get(timeout=0.05)
                    except queue.Empty:
                        line = ""
                    if line is None:
                        exited = True
                        history.append("-- server exited --")
                        if follow:
                            anchor = max_anchor()
                        dirty = True
                    elif line:
                        history.append(line.rstrip()[:width])
                        if len(history) > SCROLLBACK:
                            drop = len(history) - SCROLLBACK
                            del history[:drop]
                            if not follow:
                                anchor = max(0, anchor - drop)
                        if follow:
                            anchor = max_anchor()
                        dirty = True
                # When the server has exited (or is still starting) there are no
                # new lines, so wait a little instead of spinning.
                key = _poll_key(0.05 if (exited or not started) else 0)
                if key in ("\x03", "\x1b", "q"):
                    break
                if key == "s":
                    if not exited:
                        if started:
                            server.stop_async()
                        else:
                            abort.set()  # stop it the moment the spawn lands
                    break
                if key == "up":
                    follow = False
                    anchor = max(0, anchor - 1)
                    dirty = True
                elif key == "down":
                    end = max_anchor()
                    anchor = min(end, anchor + 1)
                    follow = anchor >= end
                    dirty = True
                elif key == "pgup":
                    follow = False
                    anchor = max(0, anchor - tail_max)
                    dirty = True
                elif key == "pgdn":
                    end = max_anchor()
                    anchor = min(end, anchor + tail_max)
                    follow = anchor >= end
                    dirty = True
                elif key == "home":
                    follow = False
                    anchor = 0
                    dirty = True
                elif key == "end":
                    follow = True
                    anchor = max_anchor()
                    dirty = True
                if dirty:
                    status = "starting" if not started else ("exited" if exited else "running")
                    if not follow:
                        status += "  (scrolled: End=follow)"
                    _draw_run(
                        build,
                        profile,
                        server.port,
                        cmd_lines,
                        history[anchor : anchor + tail_max],
                        cols,
                        height,
                        status,
                    )
                    dirty = False
    finally:
        if server.running:
            server.detach()  # keep it alive; quit only closes the view
        elif not ready.is_set():
            left.set()  # start still in flight; let it run detached
        sys.stdout.write("\033[?1049l")  # leave the alternate screen
        sys.stdout.flush()
    return server


def pick(
    config, query: str = "", notice: str = ""
) -> tuple[Build, Profile, object | None, str] | None:
    """Show the menu; return (build, profile, live server, mode) or None on quit.

    `mode` is "view" for the framed log view (Enter) or "direct" for a plain
    attached run (Ctrl+R) that streams into this console and takes Ctrl+C
    itself. Server status is a snapshot taken when the menu opens; scanning and
    stopping run in background threads, so the menu appears and stays responsive
    even on a slow process list. Delete (or Ctrl+K) stops the highlighted server.
    """
    from .processes import list_servers, stop_process

    builds = config.builds
    if os.name == "nt":
        os.system("")  # enable ANSI/VT processing in the Windows console
    current = query
    running: dict[int, object] = {}
    table = rows(builds, current, running)
    cursor = _first_item(table)
    notice_text = notice

    result: dict[str, list] = {}
    job: list[threading.Thread | None] = [None]

    def start_job(pre=None) -> None:
        """Run `pre` (e.g. stop) and then rescan, off the drawing loop."""

        def work() -> None:
            if pre is not None:
                pre()
            result["servers"] = list_servers(config)

        job[0] = threading.Thread(target=work, daemon=True)
        job[0].start()

    start_job()
    # Draw on the alternate screen buffer so redraws never spill into the
    # scrollback (otherwise every keystroke flooded the console buffer).
    sys.stdout.write("\033[?1049h\033[2J\033[H")
    sys.stdout.flush()
    try:
        with _raw_mode():
            dirty = True
            while True:
                if dirty:
                    _draw(table, cursor, current, notice_text)
                    notice_text = ""
                    dirty = False
                # A finished background scan refreshes the status markers.
                if job[0] is not None and not job[0].is_alive():
                    job[0] = None
                    selected = (
                        table[cursor].profile
                        if table and 0 <= cursor < len(table)
                        else None
                    )
                    running = running_by_profile(builds, result.get("servers", []))
                    table = rows(builds, current, running)
                    if selected is not None:
                        cursor = next(
                            (i for i, r in enumerate(table) if r.profile is selected),
                            cursor,
                        )
                    cursor = min(cursor, max(0, len(table) - 1))
                    dirty = True
                key = _poll_key(0.05)
                if not key:
                    continue
                if key in ("\x03", "\x1b", "q"):  # ctrl-c, esc, q
                    return None
                if key == "\r":
                    if table and table[cursor].kind == "item":
                        row = table[cursor]
                        return row.build, row.profile, running.get(id(row.profile)), "view"
                    continue
                if key == "\x12":  # ctrl+r: run here, attached to this console
                    if table and table[cursor].kind == "item":
                        row = table[cursor]
                        if running.get(id(row.profile)) is not None:
                            notice_text = (
                                f"{row.profile.name} is already running — press del to stop it"
                            )
                            dirty = True
                            continue
                        return row.build, row.profile, None, "direct"
                    continue
                if not table:
                    continue
                if key == "up":
                    cursor = _move(table, cursor, -1)
                    dirty = True
                elif key == "down":
                    cursor = _move(table, cursor, 1)
                    dirty = True
                elif key in ("del", "\x0b"):  # delete or ctrl+k: stop the server
                    row = table[cursor]
                    server = running.get(id(row.profile)) if row.kind == "item" else None
                    if server is None:
                        notice_text = "not running"
                    else:
                        pid = server.pid
                        # Drop the marker now; the real stop runs in the background.
                        running.pop(id(row.profile), None)
                        table = rows(builds, current, running)
                        cursor = next(
                            (i for i, r in enumerate(table) if r.profile is row.profile),
                            _first_item(table),
                        )
                        notice_text = f"stopping {row.profile.name}..."
                        # Stop, then rescan, in one background job so the scan
                        # doesn't see the process before it is actually gone.
                        start_job(lambda pid=pid: stop_process(pid))
                    dirty = True
                elif key in ("\x08", "\x7f"):  # backspace
                    if current:
                        current = current[:-1]
                        table = rows(builds, current, running)
                        cursor = _first_item(table)
                        dirty = True
                elif key.isprintable():
                    current += key
                    table = rows(builds, current, running)
                    cursor = _first_item(table)
                    dirty = True
    finally:
        sys.stdout.write("\033[?1049l")  # leave the alternate screen
        sys.stdout.flush()
