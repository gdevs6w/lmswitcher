from __future__ import annotations

import asyncio
import os
import queue
import shlex
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

from .config import Build, Profile
from .engines import Engine, adapter_for, load_engine_cached, workdir_for
from .spec import LaunchSpec, build_argv, check, errors, resolve


def engine_for(build: Build) -> Engine | None:
    engine = getattr(build, "engine", "auto")
    adapter = adapter_for(build.tags, build.binary, engine)
    return load_engine_cached(adapter, build.path, build.binary, engine)


def _profile_flag_dict(profile: Profile) -> dict[str, object]:
    """Convert the legacy `args` list into named flags when no dict is set."""
    if profile.flags:
        return dict(profile.flags)
    flags: dict[str, object] = {}
    argv = list(profile.args)
    index = 0
    while index < len(argv):
        token = argv[index]
        if token.startswith("-"):
            name = token.lstrip("-")
            has_next = index + 1 < len(argv) and not argv[index + 1].startswith("--")
            if has_next and not token.startswith("--no-"):
                flags[name] = argv[index + 1]
                index += 2
                continue
            flags[name] = True
        index += 1
    return flags


def _raw_argv(build: Build, profile: Profile) -> list[str] | None:
    """For non-llama binaries: exec the binary with the profile args verbatim."""
    root = Path(build.path).expanduser()
    if root.is_file():
        binary = root
    else:
        candidate = root / build.binary
        if candidate.is_file():
            binary = candidate
        elif (candidate.parent / (build.binary + ".exe")).is_file():
            binary = candidate.parent / (build.binary + ".exe")
        else:
            return None
    return [str(binary), *profile.args, *profile.extra_args]


def _coerce(spec: dict[str, object], engine: Engine | None) -> dict[str, object]:
    if engine is None:
        return spec
    out: dict[str, object] = {}
    for name, value in spec.items():
        canonical = engine.canonical(name) or name
        fspec = engine.spec(canonical)
        if fspec is None or not isinstance(value, str):
            out[canonical] = value
            continue
        if fspec.value_type == "int":
            try:
                out[canonical] = int(value)
                continue
            except ValueError:
                pass
        elif fspec.value_type == "float":
            try:
                out[canonical] = float(value)
                continue
            except ValueError:
                pass
        out[canonical] = value
    return out


def plan(build: Build, profile: Profile) -> tuple[Engine | None, LaunchSpec]:
    engine = engine_for(build)
    flags = _coerce(_profile_flag_dict(profile), engine)
    spec = resolve(
        profile_flags=flags,
        env={**build.env, **profile.env},
        extra_args=profile.extra_args,
        engine=engine,
    )
    # Only inject host/port for engines that actually accept them. Strata
    # toggles server mode with --serve and has no --port/--host at all.
    if _looks_like_server(engine, flags):
        if engine is not None and not engine.needs_host_port:
            if engine.supports("serve") and not any(name == "serve" for name in spec.flags):
                spec.flags["serve"] = True
        else:
            if "port" not in spec.flags and profile.port:
                spec.flags["port"] = profile.port
            if "host" not in spec.flags:
                spec.flags["host"] = "127.0.0.1"
    return engine, spec


def _looks_like_server(engine: Engine | None, flags: dict[str, object]) -> bool:
    if engine is None:
        return False
    if engine.family in ("llama.cpp", "strata"):
        return True
    return "port" in engine.specs or "host" in engine.specs


class ServerProcess:
    def __init__(self, build: Build, profile: Profile) -> None:
        self.build = build
        self.profile = profile
        self.engine: Engine | None = None
        self.spec: LaunchSpec | None = None
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    @property
    def port(self) -> int:
        if self.spec is not None and "port" in self.spec.flags:
            try:
                return int(self.spec.flags["port"])
            except (TypeError, ValueError):
                pass
        return self.profile.port

    def command(self) -> list[str]:
        engine, spec = plan(self.build, self.profile)
        self.engine, self.spec = engine, spec
        if engine is None:
            raw = _raw_argv(self.build, self.profile)
            if raw is None:
                raise FileNotFoundError(f"{self.build.binary} not found under {self.build.path}")
            return raw
        problems = errors(check(engine, spec))
        if problems:
            raise ValueError("; ".join(p.render() for p in problems))
        return build_argv(engine, spec)

    def preview(self) -> tuple[list[str], list[str]]:
        """Command for display before running, plus non-fatal problems."""
        engine, spec = plan(self.build, self.profile)
        if engine is None:
            raw = _raw_argv(self.build, self.profile)
            if raw is None:
                return [], [f"{self.build.binary} not found under {self.build.path}"]
            return raw, []
        return build_argv(engine, spec), [p.render() for p in check(engine, spec)]

    def workdir(self) -> str:
        return workdir_for(self.build.path)

    def start(self) -> list[str]:
        cmd = self.command()
        env = dict(os.environ)
        if self.spec is not None:
            env.update(self.spec.env)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.workdir(),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return cmd

    def _pump(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.lines.put(line.rstrip("\r\n"))
        code = proc.wait()
        self.lines.put(f"[process exited with code {code}]")
        self.lines.put(None)

    def drain(self) -> list[str]:
        out = []
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return out
            if line is not None:
                out.append(line)

    def stop(self, timeout: float = 5.0) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        self.proc = None

    def health(self) -> bool:
        path = self.engine_health_path()
        url = f"http://127.0.0.1:{self.port}{path}"
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                return 200 <= response.status < 300
        except Exception:
            return False

    def engine_health_path(self) -> str:
        if self.engine is not None:
            adapter = adapter_for([self.engine.family], self.build.binary)
            return adapter.health_path
        return "/health"

    async def health_async(self) -> bool:
        return await asyncio.to_thread(self.health)


def describe_command(cmd: list[str]) -> str:
    return shlex.join(cmd)
