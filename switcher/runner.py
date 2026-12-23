from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import subprocess
import sys
import threading
import time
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
    preview_engine,
    workdir_for,
)
from .logio import capture_log_path, engine_log_path, read_since, ready_file_path
from .ports import free_port
from .processes import check_engine_health
from .spec import (
    LaunchSpec,
    check,
    errors,
    iter_flags,
    join_command,
    render_template,
    resolve,
    split_command,
)
from .wrapper import engine_flags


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


def preview_engine_for(build: Build) -> Engine | None:
    """Seed-only engine for the first paint: no `--help`/`--version` probe."""
    spec = resolve_engine_spec(build)
    if spec is None:
        return None
    explicit = getattr(build, "engine", AUTO_ENGINE) not in (AUTO_ENGINE, "", None)
    return preview_engine(spec, build.path, build.binary, explicit)


def _wrapper_present(engine: Engine) -> bool:
    return bool(engine.wrapper_command) and find_launcher(engine) is not None


def _needs_config(engine: Engine) -> bool:
    return _wrapper_present(engine) and engine.needs_config


def _takes_engine_args(engine: Engine) -> bool:
    """Do the engine's own flags reach it as argv?

    `takes_engine_args` describes an engine that is *started by a wrapper*: the
    wrapper template decides where `{args}` goes. Started directly the engine
    gets its flags on the command line by definition, so the wrapper's rule must
    not leak into the direct run (strata without its launcher used to drop
    `--port` exactly that way).
    """
    if not _wrapper_present(engine):
        return True
    return engine.takes_engine_args


def plan(build: Build, profile: Profile) -> tuple[Engine | None, LaunchSpec]:
    """The profile's own command; the port is applied where the argv is built."""
    engine = engine_for(build)
    spec = resolve(
        split_command(profile.command),
        env={**build.env, **profile.env},
        engine=engine,
    )
    return engine, spec


def engine_flag_problems(engine: Engine, spec: LaunchSpec, profile: Profile) -> list[str]:
    """Warn when the engine cannot take the flags the profile asks for.

    A wrapper-script engine (strata) parses its own command line strictly and
    starts the engine from its run config, so `--max-context` passed to it is an
    "unrecognized arguments" error, not an engine option. Port is the same
    mistake in the other direction: the HTTP API belongs to the wrapper, so the
    bare engine cannot listen on it.
    """
    if not _takes_engine_args(engine):
        tokens = engine_flags(engine, spec.args)
        if tokens:
            flags = [flag for flag, _ in iter_flags(tokens)]
            names = ", ".join("--" + flag for flag in flags)
            if not _wrapper_present(engine):
                return [
                    f"{names}: {engine.family} starts from its run config, and its "
                    f"launcher was not found under this build"
                ]
            hint = ""
            if profile.config:
                hint = "; add them to the run config's user_args (press w in the TUI)"
            return [
                f"{names}: {engine.family} starts from its run config, "
                f"so the wrapper will not receive them{hint}"
            ]
    # `--port` is the address of the HTTP API, which only a wrapper provides.
    # Passing it to the bare engine is wrong; refusing it in the profile is
    # clearer than silently accepting it and having nothing answer on the port.
    if not _wrapper_present(engine) and port_of(spec):
        return [
            f"--port: {engine.family} started directly exposes no HTTP API here; "
            f"run it through its launcher to serve on a port"
        ]
    return []


def effective_port(spec: LaunchSpec, profile: Profile) -> int:
    """Explicit `--port` in the command, else the profile's, else the run config's."""
    if port_of(spec):
        return port_of(spec)
    if profile.port:
        return profile.port
    return config_port(Path(profile.config)) if profile.config else 0


def _ready_file(engine: Engine, port: int, *, prepare: bool = False) -> Path | None:
    """Where the wrapper should publish its instance record, if anywhere.

    The wrapper refuses to overwrite an existing file (their ready.py preflight),
    so a stale one from a killed run is removed first. `prepare` is false for a
    dry preview: showing the command must not delete the live instance record.
    """
    if engine.root is None:
        return None
    path = ready_file_path(engine.family, port)
    if not prepare:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
    except OSError:
        return None
    return path


def _log_file(engine: Engine, port: int) -> Path | None:
    """A stable file the engine writes to, so a TUI restart can reattach.

    The path must not depend on the pid: the new TUI only sees the process
    command line, and `--log-file <path>` has to lead back to the same file.
    """
    if not engine.log_flag:
        return None
    path = engine_log_path(engine.family, port)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return path


def _log_path_in(argv: list[str], engine: Engine) -> Path | None:
    """The log path already present in argv, if the profile set one itself."""
    flag = engine.log_flag
    if not flag:
        return None
    name = engine.canonical(flag) or flag
    for index, token in enumerate(argv):
        if token == "--" + name and index + 1 < len(argv):
            return Path(argv[index + 1])
        if token.startswith("--" + name + "="):
            return Path(token.split("=", 1)[1])
    return None


def _with_log_file(argv: list[str], engine: Engine, port: int) -> list[str]:
    """Add the engine's own log-file flag unless the profile already has one."""
    if _wrapper_present(engine) or _log_path_in(argv, engine) is not None:
        return argv
    path = _log_file(engine, port)
    if path is None:
        return argv
    name = engine.canonical(engine.log_flag) or engine.log_flag
    return [*argv, "--" + name, str(path)]


def _auto_log_file(engine: Engine, argv: list[str], port: int) -> Path | None:
    """The file the starter added itself, so it may be truncated before a run.

    A path the user put in the profile is left alone: they may want to keep it.
    """
    path = _log_file(engine, port)
    declared = _log_path_in(argv, engine)
    if path is None or declared is None:
        return None
    return path if str(declared).lower() == str(path).lower() else None


def _python_for(engine: Engine) -> Path | None:
    if engine.root is None:
        return None
    project = find_project_root(engine.root, engine.launcher) or engine.root
    return find_python(project) or find_python(engine.root)


def build_argv(
    engine: Engine,
    spec: LaunchSpec,
    profile: Profile,
    *,
    prepare: bool = False,
    log_to_file: bool = True,
    port: int | None = None,
) -> list[str]:
    """Expand the engine's command template into an argv list.

    `log_to_file` is false for a direct run: the engine writes to the terminal
    we share with it, so redirecting its log to a file would hide the output.
    `port` overrides the profile's own port (auto-port allocation); it reaches
    both the wrapper template's `{port}` and the appended `--port`.
    """
    wrapper = find_launcher(engine)
    if port is None:
        port = effective_port(spec, profile)
    values = {
        "binary": str(engine.binary) if engine.binary is not None else "",
        "args": spec.args,
        "port": port,
        "host": "127.0.0.1",
        "root": str(engine.root) if engine.root is not None else "",
        "python": str(_python_for(engine) or ""),
        "launcher": str(wrapper) if wrapper is not None else "",
        "config": profile.config,
        "ready": str(_ready_file(engine, port, prepare=prepare) or ""),
    }
    if _wrapper_present(engine):
        argv = render_template(engine.wrapper_command, values)
    else:
        argv = render_template(engine.command, values)
        if port and engine.supports("port"):
            argv = _with_port(argv, port)
        if log_to_file:
            argv = _with_log_file(argv, engine, port)
    return argv


def _with_port(argv: list[str], port: int) -> list[str]:
    """Append `--port N` unless the command already carries a port."""
    if any(token in ("--port", "-p") or token.startswith("--port=") for token in argv):
        return argv
    return [*argv, "--port", str(port)]


def port_of(spec: LaunchSpec) -> int:
    """The `--port` in a rendered command, else 0."""
    args = spec.args
    for index, token in enumerate(args):
        if token in ("--port", "-p") and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return 0
        if token.startswith("--port="):
            try:
                return int(token.split("=", 1)[1])
            except ValueError:
                return 0
    return 0


def _raw_argv(build: Build, profile: Profile) -> list[str] | None:
    """For binaries that are not a known engine: exec them with the args as-is."""
    from .discovery import resolve_binary

    root = Path(build.path).expanduser()
    if root.is_file():
        binary = root
    else:
        found = resolve_binary(build.path, build.binary) if build.binary else None
        if found is None:
            return None
        binary = found
    return [str(binary), *split_command(profile.command)]


def project_root(engine: Engine | None) -> Path | None:
    """The directory a wrapper engine must start in (its imports live there)."""
    if engine is None or engine.root is None or find_launcher(engine) is None:
        return None
    return find_project_root(engine.root, engine.launcher) or engine.root


class ServerProcess:
    def __init__(self, build: Build, profile: Profile, *, auto_port: bool = False) -> None:
        self.build = build
        self.profile = profile
        #: Pick a free port instead of the profile's (the proxy feature).
        self.auto_port = auto_port
        #: The port this run actually used, once `command` resolved it.
        self._resolved_port = 0
        self.engine: Engine | None = None
        self.spec: LaunchSpec | None = None
        self.proc: subprocess.Popen | None = None
        self.ready_file: Path | None = None
        #: Log file the starter added itself (only when the engine supports one).
        self.log_file: Path | None = None
        #: Engine's own `--log-file` from the command, when it has one.
        self.engine_log: Path | None = None
        #: File `_pump` tails: the engine log, else the captured stdout.
        self.tail_path: Path | None = None
        #: Captured stdout/stderr. Tailed as well, because startup errors (an
        #: argument the binary rejects, a model it cannot open) land here even
        #: when the engine also has its own `--log-file`.
        self.capture_path: Path | None = None
        #: Command line used to launch, kept for display.
        self.command_argv: list[str] = []
        #: Where `_pump` starts reading the tail file (0 for a fresh capture).
        self._tail_start = 0
        #: While set, output is read but discarded (nobody is watching).
        self._detached = False
        self.lines: queue.Queue[str | None] = queue.Queue()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    @property
    def port(self) -> int:
        if self._resolved_port:
            return self._resolved_port
        if self.spec is not None:
            port = effective_port(self.spec, self.profile)
            if port:
                return port
        return self.profile.port

    def _check(self, engine: Engine, spec: LaunchSpec) -> None:
        if not _wrapper_present(engine):
            problems = errors(check(engine, spec))
            if problems:
                raise ValueError("; ".join(problem.render() for problem in problems))
        if _needs_config(engine) and not self.profile.config:
            raise ValueError(f"{engine.family} needs a run config ({engine.family}-*.json)")
        if self.profile.config and not Path(self.profile.config).is_file():
            raise ValueError(f"run config not found: {self.profile.config}")
        if engine.binary is None and not _wrapper_present(engine):
            raise FileNotFoundError(f"{engine.family} binary not found under {self.build.path}")

    def command(self, *, prepare: bool = False, log_to_file: bool = True) -> list[str]:
        engine, spec = plan(self.build, self.profile)
        self.engine, self.spec = engine, spec
        self._resolved_port = 0
        self.log_file = None
        self.engine_log = None
        if engine is None:
            raw = _raw_argv(self.build, self.profile)
            if raw is None:
                raise FileNotFoundError(f"{self.build.binary} not found under {self.build.path}")
            return raw
        self._check(engine, spec)
        # An explicit `--port` in the profile wins: the user asked for that
        # address, and a hot swap cannot move a server that pins its own port.
        port = effective_port(spec, self.profile)
        if self.auto_port and not port_of(spec):
            port = free_port(port or 8080)
        self._resolved_port = port
        cmd = build_argv(
            engine,
            spec,
            self.profile,
            prepare=prepare,
            log_to_file=log_to_file,
            port=port,
        )
        if log_to_file:
            self.log_file = _auto_log_file(engine, cmd, port)
        if engine.log_flag:
            self.engine_log = _log_path_in(cmd, engine)
        return cmd

    def preview(self) -> tuple[list[str], list[str]]:
        """Command for display before running, plus non-fatal problems."""
        engine, spec = plan(self.build, self.profile)
        if engine is None:
            raw = _raw_argv(self.build, self.profile)
            if raw is None:
                return [], [f"{self.build.binary} not found under {self.build.path}"]
            return raw, []
        problems: list[str] = []
        if not _wrapper_present(engine):
            problems = [p.render() for p in check(engine, spec)]
        problems += engine_flag_problems(engine, spec, self.profile)
        if self.profile.config and not Path(self.profile.config).is_file():
            problems.append(f"run config not found: {self.profile.config}")
        if _needs_config(engine) and not self.profile.config:
            problems.append(f"{engine.family} needs a run config ({engine.family}-*.json)")
        if engine.binary is None and not _wrapper_present(engine):
            problems.append(f"{engine.family} binary not found under {self.build.path}")
        return build_argv(engine, spec, self.profile), problems

    def workdir(self) -> str:
        # Wrapper-script engines import their own packages relative to the
        # project root, so they must start there, not next to the binary.
        root = project_root(self.engine)
        if root is not None:
            return str(root)
        return workdir_for(self.build.path)

    def _capture_path(self) -> Path:
        """Dedicated file the spawned process writes its stdout/stderr to.

        Separate from any engine ``--log-file`` on purpose: two writers on one
        file would interleave. Writing to a file instead of a pipe is what lets
        the server outlive the switcher -- a pipe is closed when we exit
        (SIGPIPE on POSIX), while a file just keeps growing.
        """
        family = self.engine.family if self.engine is not None else (self.build.name or "raw")
        return capture_log_path(family, self.port)

    def start(self) -> list[str]:
        cmd = self.command(prepare=True)
        self.command_argv = cmd
        self.ready_file = (
            _ready_file(self.engine, self.port, prepare=True)
            if self.engine is not None and _wrapper_present(self.engine) and self.spec is not None
            else None
        )
        capture = self._capture_path()
        self.capture_path = capture
        capture.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            capture.unlink(missing_ok=True)
        if self.log_file is not None:
            with contextlib.suppress(OSError):
                self.log_file.unlink(missing_ok=True)
        # Show the engine's own log when it has one; otherwise the captured stdout.
        self.tail_path = self.engine_log if self.engine_log is not None else capture
        self._tail_start = 0
        if self.tail_path is not None:
            with contextlib.suppress(OSError):
                self._tail_start = self.tail_path.stat().st_size
        env = dict(os.environ)
        if self.spec is not None:
            env.update(self.spec.env)
        if sys.platform == "win32":
            # No console window; a new process group keeps the child off the
            # console's Ctrl+C so it survives the switcher closing.
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            flags = 0
        with open(capture, "ab", buffering=0) as sink:
            self.proc = subprocess.Popen(
                cmd,
                cwd=self.workdir(),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=sys.platform != "win32",
                creationflags=flags,
            )
        threading.Thread(target=self._pump, daemon=True).start()
        return cmd

    def _pump(self) -> None:
        """Tail the capture file into `self.lines` while the process runs.

        The child no longer writes into a pipe we own (that would tie its
        lifetime to ours), so its output is read back from the file it writes.
        """
        proc = self.proc
        if proc is None:
            return
        path = self.tail_path
        offset = self._tail_start
        capture = self.capture_path if self.capture_path != path else None
        capture_offset = 0
        # Some engines (llama.cpp among them) write the same log lines both to
        # stderr and to `--log-file`. Tailing both duplicated every message in
        # the console, so capture is read only until the engine log starts
        # growing: after that the log file is the single source. If the engine
        # dies before logging anything, the final capture read still surfaces
        # the startup error.
        capture_only = capture is not None
        log_start = self._tail_start

        def log_started() -> bool:
            if path is None:
                return False
            try:
                return path.stat().st_size > log_start
            except OSError:
                return False

        while proc.poll() is None:
            if capture is not None and capture_only:
                if log_started():
                    capture_only = False
                else:
                    capture_offset = self._read_new(capture, capture_offset)
            if path is not None:
                offset = self._read_new(path, offset)
            time.sleep(0.1)
        if capture is not None and capture_only:
            self._read_new(capture, capture_offset, final=True)
        if path is not None:
            self._read_new(path, offset, final=True)
        code = proc.returncode
        self._emit(f"[process exited with code {code}]")
        self._emit(None)

    def _emit(self, line: str | None) -> None:
        if self._detached:
            return
        self.lines.put(line)

    def _read_new(self, path: Path, offset: int, *, final: bool = False) -> int:
        """Push whatever the file gained since `offset`; return the new offset."""
        lines, end = read_since(str(path), offset, final=final)
        for line in lines:
            self._emit(line)
        return end

    def detach(self) -> None:
        """Stop feeding `lines`: nobody is watching, the server keeps running."""
        self._detached = True

    def attach(self) -> None:
        """Resume feeding `lines` (e.g. the compact view opened the server again)."""
        self._detached = False
        while True:
            try:
                self.lines.get_nowait()
            except queue.Empty:
                break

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

    def stop_async(self, timeout: float = 5.0) -> None:
        """Terminate off the caller's thread so a UI never freezes on it."""
        proc = self.proc
        self.proc = None
        if proc is None or proc.poll() is not None:
            return

        def _stop() -> None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2)

        threading.Thread(target=_stop, daemon=True).start()

    def health(self) -> bool:
        return check_engine_health(self.engine, self.port, self.pid)

    async def health_async(self) -> bool:
        return await asyncio.to_thread(self.health)


def describe_command(cmd: list[str]) -> str:
    return join_command(cmd)


def run_attached(build: Build, profile: Profile, *, auto_port: bool = False) -> int:
    """Run a profile in this terminal instead of behind the detached switcher.

    The child shares our stdin/stdout/stderr and our console process group, so
    its log streams straight through and Ctrl+C reaches the engine directly.
    No capture file is written and no ``--log-file`` is added, since that would
    send the log to the file instead of the screen. Returns the exit status
    (130 when stopped with Ctrl+C).
    """
    server = ServerProcess(build, profile, auto_port=auto_port)
    try:
        cmd = server.command(prepare=True, log_to_file=False)
    except Exception as exc:
        print(f"{build.name} / {profile.name}: {exc}", file=sys.stderr)
        return 1
    server.command_argv = cmd
    env = dict(os.environ)
    if server.spec is not None:
        env.update(server.spec.env)
    if os.name == "nt":
        os.system("")  # enable ANSI/VT processing in the Windows console
    print(describe_command(cmd), flush=True)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=server.workdir(),
            env=env,
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
    except OSError as exc:
        print(f"{build.name} / {profile.name}: {exc}", file=sys.stderr)
        return 1
    try:
        while proc.poll() is None:
            # A short timeout, not a blocking wait: control returns to Python
            # often enough for Ctrl+C to interrupt this loop.
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=0.25)
    except KeyboardInterrupt:
        # The console delivered Ctrl+C to the engine as well; give it a moment
        # to shut down, then make sure it is gone.
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=3)
        return 130
    return proc.returncode or 0
