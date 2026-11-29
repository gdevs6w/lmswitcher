"""Discover running engine processes and map them back to known builds.

Used by the "processes" screen: scan tracked build folders + model folders,
then look at live processes to answer "what is running, on which port, from
which binary".
"""

from __future__ import annotations

import os
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a hard dependency of the UI
    psutil = None  # type: ignore[assignment]

from .config import Config
from .discovery import resolve_binary

#: Process names we consider engine servers (without extension).
PROCESS_NAMES = {
    "llama-server",
    "llama_server",
    "server",
    "strata",
    "strata-server",
    "strata_server",
    "llama-cli",
}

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


@dataclass
class ScannedBuild:
    name: str
    path: str
    binary: str
    found: bool
    engine: str | None = None
    version: str | None = None


def _proc_name(proc: psutil.Process) -> str:
    try:
        return Path(proc.name()).stem.lower()
    except (psutil.Error, OSError):
        return ""


def _is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.15)
        return sock.connect_ex((host, port)) == 0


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


def scan_builds(config: Config) -> list[ScannedBuild]:
    scanned: list[ScannedBuild] = []
    for build in config.builds:
        binary = resolve_binary(build.path, build.binary)
        scanned.append(
            ScannedBuild(
                name=build.name,
                path=build.path,
                binary=build.binary,
                found=binary is not None,
                engine=build.tags[0] if build.tags else None,
            )
        )
    return scanned


def list_servers(config: Config) -> list[RunningServer]:
    """Live engine processes, annotated with the build they belong to."""
    if psutil is None:
        return []
    servers: list[RunningServer] = []
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        name = _proc_name(proc)
        if name not in PROCESS_NAMES:
            continue
        try:
            info = proc.info
            cmdline = list(info.get("cmdline") or [])
            exe = info.get("exe") or (cmdline[0] if cmdline else "")
        except (psutil.Error, OSError):
            continue
        port = _port_from_cmdline(cmdline)
        build_name = None
        for build in config.builds:
            if exe and _matches_build(exe, build.path):
                build_name = build.name
                break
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
            )
        )
    servers.sort(key=lambda s: (s.build_name or "~", s.pid))
    return servers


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


def current_os_user() -> str:
    return os.environ.get("USERNAME") or os.environ.get("USER") or ""
