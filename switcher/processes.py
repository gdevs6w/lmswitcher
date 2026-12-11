"""Discover running engine processes and map them back to known builds.

Used by the "processes" screen: scan tracked build folders + model folders,
then look at live processes to answer "what is running, on which port, from
which binary".
"""

from __future__ import annotations

import json
import re
import socket
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a hard dependency of the UI
    psutil = None  # type: ignore[assignment]

from .config import Build, Config, Profile
from .discovery import resolve_binary
from .engines import Engine, EngineSpec, config_port, launcher_names, process_names
from .spec import split_command


def _process_names() -> set[str]:
    names = process_names()
    # Variants seen in the wild: `llama_server`, `strata_server`.
    return names | {name.replace("-", "_") for name in names}


def _looks_like_wrapper(cmdline: list[str], launchers: set[str] | None = None) -> bool:
    """A wrapper engine runs as `python .../server.py`, not under its engine name.

    Without this the strata HTTP server is invisible: the process is
    `python.exe`, so it never matches `process_names()`.
    """
    if launchers is None:
        launchers = launcher_names()
    if not launchers:
        return False
    for token in cmdline:
        name = Path(token.replace("\\", "/")).name.lower()
        if name in launchers:
            return True
    return False


_PORT_ARG_RE = re.compile(r"(?:--port|-p)[ =](\d+)")


@dataclass
class RunningServer:
    pid: int
    exe: str
    name: str
    build_name: str | None = None
    port: int | None = None
    listening: bool = False
    status: str = "running"
    cmdline: list[str] = field(default_factory=list)
    log_path: str | None = None


@dataclass
class ScannedBuild:
    name: str
    found: bool
    engine: str | None = None


def arg_value(args: list[str], *flags: str) -> str | None:
    """Value of `--flag value` or `--flag=value` in a token list."""
    for index, token in enumerate(args):
        if token in flags and index + 1 < len(args):
            return args[index + 1]
        for flag in flags:
            if token.startswith(flag + "="):
                return token.split("=", 1)[1]
    return None


def same_path(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    return str(Path(left).expanduser()).lower() == str(Path(right).expanduser()).lower()


def profile_port(profile: Profile) -> int:
    """The port a profile listens on: its field, else the run config's."""
    if profile.port:
        return profile.port
    if profile.config:
        return config_port(Path(profile.config)) or 0
    return 0


def profile_for_server(build: Build, server: RunningServer) -> Profile | None:
    """Which profile of `build` this process is running, if it can be told.

    Shared by the TUI and the compact picker: match the run config first, then
    the model, and fall back to a port only when it identifies a single profile.
    """
    server_model = arg_value(server.cmdline, "--model", "-m")
    server_config = arg_value(server.cmdline, "--config", "-config")
    port_matches: list[Profile] = []
    for profile in build.profiles:
        args = split_command(profile.command)
        model = arg_value(args, "--model", "-m")
        if profile.config and server_config and same_path(profile.config, server_config):
            return profile
        if model and server_model and same_path(model, server_model):
            return profile
        if server.port and profile_port(profile) == server.port:
            port_matches.append(profile)
    return port_matches[0] if len(port_matches) == 1 else None


def _proc_name(proc: psutil.Process) -> str:
    try:
        return Path(proc.name()).stem.lower()
    except (psutil.Error, OSError):
        return ""


def _is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.15)
        return sock.connect_ex((host, port)) == 0


def check_health(port: int, path: str = "/health", timeout: float = 0.4) -> bool:
    """True when the engine's HTTP API answers 2xx on this port."""
    if not port:
        return False
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def ready_file_path(family: str, port: int) -> Path:
    """Where a wrapper publishes its instance record."""
    return Path(tempfile.gettempdir()) / "switcher" / f"{family}-{port or 0}.ready.json"


def capture_log_path(family: str, port: int) -> Path:
    """Where a directly-started engine's stdout/stderr are captured.

    Unlike the engine's own ``--log-file``, this file is written by the OS
    redirect, so it exists even for engines that have no log flag. Because the
    output goes to a file (not a pipe owned by the switcher), the server keeps
    running after the switcher exits, and the log survives for reattachment.
    """
    family = re.sub(r"[^A-Za-z0-9._-]+", "_", family or "engine") or "engine"
    return (
        Path(tempfile.gettempdir())
        / "switcher"
        / "logs"
        / f"{family}-{port or 0}.stdout.log"
    )


def _pid_alive(pid: int) -> bool:
    if psutil is None:
        return True
    try:
        return psutil.pid_exists(pid)
    except psutil.Error:
        return False


def _ready_state(family: str, port: int, pid: int | None) -> bool | None:
    """Ready-file state: True/False, or None when the file is unusable."""
    path = ready_file_path(family, port)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("api_state") != "ready":
        return False
    ready_pid = data.get("pid")
    if isinstance(ready_pid, int):
        if pid is not None and ready_pid != pid:
            return None
        if not _pid_alive(ready_pid):
            return None
    return True


def check_engine_health(
    engine: Engine | EngineSpec | None, port: int, pid: int | None = None
) -> bool:
    """Ask the engine's declared health source, not one hardcoded convention."""
    if engine is None:
        return check_health(port)
    if engine.health == "none":
        return True
    if engine.health == "ready-file":
        ready = _ready_state(engine.family, port, pid)
        if ready is not None:
            return ready
        # The wrapper was not started with --ready-file (their own run-*.bat,
        # for example), so fall back to the HTTP endpoint.
    return check_health(port, engine.health_path)


def _port_from_cmdline(cmdline: list[str]) -> int | None:
    for index, token in enumerate(cmdline):
        match = _PORT_ARG_RE.match(token)
        if match:
            return int(match.group(1))
        if token in ("--port", "-p") and index + 1 < len(cmdline):
            try:
                return int(cmdline[index + 1])
            except ValueError:
                return None
    return None


def _matches_build(exe: str, build_path: str) -> bool:
    try:
        return (
            str(Path(exe).resolve())
            .lower()
            .startswith(str(Path(build_path).expanduser().resolve()).lower())
        )
    except OSError:
        return False


def _cmdline_inside(cmdline: list[str], build_path: str) -> bool:
    """A wrapper script lives inside the build, even when `exe` is python.exe."""
    try:
        root = str(Path(build_path).expanduser().resolve()).lower()
    except OSError:
        return False
    for token in cmdline:
        if not token or token.startswith("-"):
            continue
        try:
            if str(Path(token).resolve()).lower().startswith(root):
                return True
        except OSError:
            continue
    return False


def _build_name_for(exe: str, cmdline: list[str], builds: list) -> str | None:
    for build in builds:
        if exe and _matches_build(exe, build.path):
            return build.name
    for build in builds:
        if _cmdline_inside(cmdline, build.path):
            return build.name
    return None


def scan_builds(config: Config) -> list[ScannedBuild]:
    from .engines import find_binary
    from .runner import resolve_engine_spec

    scanned: list[ScannedBuild] = []
    for build in config.builds:
        spec = resolve_engine_spec(build, explicit_ok=True)
        found = False
        if spec is not None:
            found = find_binary(spec, build.path, build.binary) is not None
        elif build.binary:
            found = resolve_binary(build.path, build.binary) is not None
        scanned.append(
            ScannedBuild(
                name=build.name,
                found=found,
                engine=spec.family if spec is not None else None,
            )
        )
    return scanned


def list_servers(config: Config) -> list[RunningServer]:
    """Live engine processes, annotated with the build they belong to.

    Two passes on purpose: reading `cmdline`/`exe` costs a syscall per process
    (~20 ms for 350 processes, every 2 s), so they are only read for processes
    whose name can plausibly be an engine. Loopback HTTP servers run as
    `python.exe`, so python processes are candidates too and are confirmed by
    their command line in the second pass.
    """
    if psutil is None:
        return []
    from .runner import resolve_engine_spec

    specs = {build.name: resolve_engine_spec(build) for build in config.builds}
    servers: list[RunningServer] = []
    names = _process_names()
    launchers = launcher_names()
    candidates = names | {"python", "python3", "pythonw"}
    for proc in psutil.process_iter(["pid", "name"]):
        name = _proc_name(proc)
        if name not in candidates:
            continue
        try:
            # One round-trip to the process instead of two: `cmdline()` and
            # `exe()` each fetch the whole process info separately.
            proc.oneshot()
            info = proc.info
            cmdline = list(proc.cmdline())
            exe = proc.exe()
        except (psutil.Error, OSError):
            continue
        if name not in names and not (
            _looks_like_wrapper(cmdline, launchers) and _port_from_cmdline(cmdline) is not None
        ):
            continue
        port = _port_from_cmdline(cmdline)
        build_name = _build_name_for(exe, cmdline, config.builds)
        spec = specs.get(build_name) if build_name else None
        listening = bool(port and _is_port_listening(port))
        status = "listening" if listening else ("starting" if port else "running")
        servers.append(
            RunningServer(
                pid=info["pid"],
                exe=exe,
                name=info.get("name") or name,
                build_name=build_name,
                port=port,
                listening=listening,
                status=status,
                cmdline=cmdline,
                log_path=log_path_for(cmdline, spec),
            )
        )
    servers.sort(key=lambda s: (s.build_name or "~", s.pid))
    return servers


def _arg_after(cmdline: list[str], flag: str) -> str | None:
    """Value of `--flag value` or `--flag=value` in a command line."""
    for index, token in enumerate(cmdline):
        if token == flag and index + 1 < len(cmdline):
            return cmdline[index + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def log_path_for(
    cmdline: list[str], engine: Engine | EngineSpec | None = None
) -> str | None:
    """Where this process writes its log, when it writes one.

    The engine decides which flag (if any) names the file and whether a run
    config carries the path; without an engine, the old common conventions are
    still accepted for externally started processes.
    """
    if engine is not None:
        flags = [f"--{engine.log_flag}"] if engine.log_flag else []
        config_key = engine.log_config_key
    else:
        flags = ["--log", "--log-file"]
        config_key = "log"
    for flag in flags:
        direct = _arg_after(cmdline, flag)
        if direct:
            candidate = Path(direct)
            if candidate.is_file():
                return str(candidate)
    if config_key:
        for flag in ("--config", "-config"):
            config = _arg_after(cmdline, flag)
            if not config:
                continue
            from .engines import read_run_config

            log = read_run_config(Path(config)).get(config_key)
            if isinstance(log, str) and Path(log).is_file():
                return log
    # Last resort: engines without a log flag have their stdout captured to a
    # well-known file by the redirect, so a server that outlived the switcher
    # still has a log to reattach to.
    if engine is not None and not engine.log_flag:
        port = _port_from_cmdline(cmdline)
        if port:
            captured = capture_log_path(engine.family, port)
            if captured.is_file():
                return str(captured)
    return None


def read_tail(path: str, lines: int = 200) -> tuple[list[str], int]:
    """The last `lines` lines of a file and the offset just after them."""
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as handle:
            start = max(0, size - 64_000)
            handle.seek(start)
            data = handle.read()
        text = data.decode("utf-8", "replace")
        rows = text.splitlines()
        if start > 0 and rows:
            rows = rows[1:]
        return rows[-lines:], size
    except OSError:
        return [], 0


def read_since(path: str, offset: int) -> tuple[list[str], int]:
    """New lines written after `offset` (the incomplete last one is held back)."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset
    if not data:
        return [], offset
    end = offset + len(data)
    text = data.decode("utf-8", "replace")
    if text and not text.endswith("\n"):
        # Keep the partial line for the next poll.
        cut = text.rfind("\n")
        if cut == -1:
            return [], offset
        text = text[: cut + 1]
        end = offset + len(text.encode("utf-8"))
    return text.splitlines(), end


def stop_process(pid: int, timeout: float = 5.0) -> bool:
    if psutil is None:
        return False
    try:
        proc = psutil.Process(pid)
    except psutil.Error:
        return False
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except psutil.TimeoutExpired:
        proc.kill()
    except psutil.Error:
        return False
    return True
