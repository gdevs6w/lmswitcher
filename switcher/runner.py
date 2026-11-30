from __future__ import annotations

import asyncio
import json
import os
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

from .config import Build, Profile
from .engines import (
    AUTO_ENGINE,
    Engine,
    all_engines,
    config_port,
    detect_engine,
    engine_spec,
    find_binary,
    find_launcher,
    find_project_root,
    find_python,
    load_engine_cached,
    uses_config,
    workdir_for,
)
from .spec import LaunchSpec, build_argv, check, errors, resolve


def resolve_engine_spec(build: Build, explicit_ok: bool = False):
    """Pinned engine family, else the install path, else whichever finds a binary."""
    family = getattr(build, "engine", AUTO_ENGINE)
    if family and family != AUTO_ENGINE:
        spec = engine_spec(family)
        if spec is not None:
            return spec
    spec = detect_engine(build.path, build.binary)
    if spec is not None:
        return spec
    if not explicit_ok:
        return None
    for candidate in all_engines():
        if find_binary(candidate, build.path, build.binary) is not None:
            return candidate
    return None


def engine_for(build: Build) -> Engine | None:
    spec = resolve_engine_spec(build)
    if spec is None:
        return None
    explicit = getattr(build, "engine", AUTO_ENGINE) not in (AUTO_ENGINE, "", None)
    return load_engine_cached(spec, build.path, build.binary, explicit)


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
    if engine is not None and uses_config(engine):
        # Wrapper script engines (strata) take a run config, not engine flags.
        # The config carries the model, context and every tuned argument.
        if profile.config and "config" not in spec.flags:
            spec.flags["config"] = profile.config
        if "engine" not in spec.flags:
            spec.flags["engine"] = engine.family
        port = config_port(Path(profile.config)) if profile.config else None
        spec.flags["port"] = port or profile.port
        return engine, spec
    if engine is not None:
        if engine.needs_host_port:
            if "port" not in spec.flags and profile.port:
                spec.flags["port"] = profile.port
            if "host" not in spec.flags:
                spec.flags["host"] = "127.0.0.1"
        elif (
            engine.server_flag
            and engine.supports(engine.server_flag)
            and engine.server_flag not in spec.flags
        ):
            spec.flags[engine.server_flag] = True
    return engine, spec


def launcher_argv(engine: Engine, spec: LaunchSpec) -> list[str] | None:
    """argv for a wrapper-script engine (strata's serve/server.py), or None."""
    script = find_launcher(engine)
    if script is None or engine.root is None:
        return None
    project = find_project_root(engine.root) or engine.root
    python = find_python(project) or find_python(engine.root)
    if python is None:
        return None
    argv = [str(python), str(script), "--engine", str(spec.flags.get("engine", engine.family))]
    if spec.flags.get("config"):
        argv += ["--config", str(spec.flags["config"])]
    if spec.flags.get("port"):
        argv += ["--port", str(spec.flags["port"])]
    # The wrapper writes this file once the API is bound, which is the only
    # reliable "it is up" signal (their ready.py documents the format).
    ready = ready_file_path(engine, spec)
    if ready is not None:
        argv += ["--ready-file", str(ready)]
    return [*argv, *spec.extra_args]


def project_root(engine: Engine | None) -> Path | None:
    """The directory a wrapper engine must start in (its imports live there)."""
    if engine is None or not uses_config(engine) or engine.root is None:
        return None
    return find_project_root(engine.root) or engine.root


def ready_file_path(engine: Engine, spec: LaunchSpec) -> Path | None:
    """Where the wrapper should publish its instance record, if anywhere.

    The wrapper refuses to overwrite an existing file (their ready.py preflight),
    so a stale one from a killed run is removed first.
    """
    if engine.root is None:
        return None
    port = spec.flags.get("port") or "0"
    path = Path(tempfile.gettempdir()) / "switcher" / f"{engine.family}-{port}.ready.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
    except OSError:
        return None
    return path


def check_ready(path: Path) -> dict | None:
    """Read a ready file published by the wrapper, if it is fresh and complete."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("api_state") != "ready":
        return None
    pid = data.get("pid")
    if isinstance(pid, int):
        try:
            import psutil

            if not psutil.pid_exists(pid):
                return None
        except ImportError:
            pass
    return data


class ServerProcess:
    def __init__(self, build: Build, profile: Profile) -> None:
        self.build = build
        self.profile = profile
        self.engine: Engine | None = None
        self.spec: LaunchSpec | None = None
        self.proc: subprocess.Popen | None = None
        self.ready_file: Path | None = None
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
        if uses_config(engine):
            argv = launcher_argv(engine, spec)
            if argv is None:
                raise FileNotFoundError(
                    f"{engine.family} needs {engine.launcher} and its venv under {engine.root}"
                )
            if not spec.flags.get("config"):
                raise ValueError(f"{engine.family} needs a run config (strata-*.json)")
            missing = Path(str(spec.flags["config"]))
            if not missing.is_file():
                raise ValueError(f"run config not found: {missing}")
            return argv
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
        if uses_config(engine):
            problems: list[str] = []
            argv = launcher_argv(engine, spec)
            if argv is None:
                problems.append(f"launcher or venv missing under {engine.root}")
                argv = []
            if not spec.flags.get("config"):
                problems.append("no run config chosen (strata-*.json)")
            elif not Path(str(spec.flags["config"])).is_file():
                problems.append(f"run config not found: {spec.flags['config']}")
            return argv, problems
        return build_argv(engine, spec), [p.render() for p in check(engine, spec)]

    def workdir(self) -> str:
        # Wrapper-script engines import their own packages relative to the
        # project root, so they must start there, not next to the binary.
        root = project_root(self.engine)
        if root is not None:
            return str(root)
        return workdir_for(self.build.path)

    def start(self) -> list[str]:
        cmd = self.command()
        self.ready_file = (
            ready_file_path(self.engine, self.spec)
            if self.engine is not None and uses_config(self.engine) and self.spec is not None
            else None
        )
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
            return self.engine.health_path
        return "/health"

    async def health_async(self) -> bool:
        return await asyncio.to_thread(self.health)


def describe_command(cmd: list[str]) -> str:
    return shlex.join(cmd)
