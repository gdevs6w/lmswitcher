"""Standalone HTTP proxy in front of the engine servers.

It listens on one stable address (`[proxy] listen_host:listen_port`) and
forwards each request to a live engine. The upstream is either the *active*
server recorded in a small JSON state file, or -- when routing by model -- the
server whose profile runs the model named in the request body.

The proxy is a detached process on purpose: engines outlive the TUI, so the
address clients use must outlive it too. `switcher proxy ...` controls it, and
the TUI starts/stops the same daemon.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a hard dependency of the UI
    psutil = None  # type: ignore[assignment]

#: Headers that describe one connection and must not be forwarded.
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

#: A prompt body is small; anything this large is a mistake, not a payload.
MAX_BODY = 64 * 1024 * 1024

#: Generation can take a while; a dead upstream still ends at the read timeout.
UPSTREAM_TIMEOUT = 1800.0

CHUNK = 64 * 1024


# --------------------------------------------------------------------------- #
# runtime state
# --------------------------------------------------------------------------- #


def state_dir() -> Path:
    from .logio import temp_dir

    return temp_dir()


def state_path() -> Path:
    """The active upstream, written by the TUI/CLI and read by the proxy."""
    return state_dir() / "proxy.json"


def pid_path() -> Path:
    """The daemon's pid; only the proxy writes it."""
    return state_dir() / "proxy.pid"


def log_path() -> Path:
    return state_dir() / "proxy.log"


_STATE_CACHE: dict[str, tuple[int, int, dict]] = {}


def read_state() -> dict:
    path = state_path()
    try:
        stat = path.stat()
    except OSError:
        _STATE_CACHE.pop(str(path), None)
        return {}
    key = str(path)
    cached = _STATE_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    result = data if isinstance(data, dict) else {}
    _STATE_CACHE[key] = (stat.st_mtime_ns, stat.st_size, result)
    return result


def write_state(data: dict) -> Path:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    _STATE_CACHE.pop(str(path), None)
    return path


@dataclass(frozen=True)
class Upstream:
    host: str
    port: int
    build: str = ""
    profile: str = ""
    models: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        name = "/".join(part for part in (self.build, self.profile) if part)
        return f"{name} :{self.port}" if name else f":{self.port}"

    def to_dict(self) -> dict:
        return {
            "build": self.build,
            "profile": self.profile,
            "host": self.host,
            "port": self.port,
            "models": list(self.models),
        }

    @classmethod
    def from_dict(cls, raw: object) -> Upstream | None:
        if not isinstance(raw, dict):
            return None
        try:
            port = int(raw.get("port") or 0)
        except (TypeError, ValueError):
            return None
        if not 0 < port < 65536:
            return None
        models = raw.get("models")
        return cls(
            host=str(raw.get("host") or "127.0.0.1"),
            port=port,
            build=str(raw.get("build") or ""),
            profile=str(raw.get("profile") or ""),
            models=tuple(str(m) for m in models) if isinstance(models, list) else (),
        )


def active_upstream() -> Upstream | None:
    return Upstream.from_dict(read_state().get("active"))


def set_active(
    build: str,
    profile: str,
    port: int,
    *,
    host: str = "127.0.0.1",
    models: tuple[str, ...] = (),
) -> Upstream:
    upstream = Upstream(host=host, port=int(port), build=build, profile=profile, models=models)
    state = read_state()
    state["active"] = upstream.to_dict()
    state["updated"] = time.time()
    write_state(state)
    return upstream


def clear_active() -> None:
    state = read_state()
    state.pop("active", None)
    state["updated"] = time.time()
    write_state(state)


# --------------------------------------------------------------------------- #
# live upstreams and routing
# --------------------------------------------------------------------------- #


def _model_names(value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    raw = value.strip().strip("\"'")
    if not raw:
        return []
    path = Path(raw)
    return [raw, path.name, path.stem]


def _add_models(names: list[str], value: object) -> None:
    for name in _model_names(value):
        if name.lower() not in {known.lower() for known in names}:
            names.append(name)


def models_for(profile, config_path: str, cmdline: list[str]) -> tuple[str, ...]:
    """Every name a request may use to address this server.

    llama.cpp takes the model and an alias on its command line; strata keeps
    the model inside its JSON run config. All of them are matched, including
    the bare file stem, because clients usually send the model name only.
    """
    from .processes import arg_value
    from .spec import split_command

    names: list[str] = []
    for value in (
        arg_value(cmdline, "--model", "-m"),
        arg_value(cmdline, "--alias", "-a"),
    ):
        _add_models(names, value)
    if profile is not None:
        args = split_command(profile.command)
        for value in (
            arg_value(args, "--model", "-m"),
            arg_value(args, "--alias", "-a"),
        ):
            _add_models(names, value)
    if config_path:
        from .engines import read_run_config

        run_config = read_run_config(Path(config_path))
        for key in ("model", "model_path", "alias", "model_name"):
            _add_models(names, run_config.get(key))
    return tuple(names)


def live_upstreams(config) -> list[Upstream]:
    """Servers the process scan can see, with the models they serve."""
    from .processes import list_servers, profile_for_server

    builds = {build.name: build for build in config.builds}
    seen: set[int] = set()
    upstreams: list[Upstream] = []
    for server in list_servers(config):
        if not server.port or server.port in seen:
            continue
        seen.add(server.port)
        build = builds.get(server.build_name or "")
        profile = profile_for_server(build, server) if build is not None else None
        config_file = profile.config if profile is not None else ""
        upstreams.append(
            Upstream(
                host="127.0.0.1",
                port=server.port,
                build=server.build_name or "",
                profile=profile.name if profile is not None else "",
                models=models_for(profile, config_file, server.cmdline),
            )
        )
    return upstreams


def _body_model(body: bytes) -> str | None:
    if not body:
        return None
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    model = data.get("model")
    return model.strip() if isinstance(model, str) and model.strip() else None


def _matches(upstream: Upstream, model: str) -> bool:
    needle = model.strip().strip("\"'").lower()
    if not needle:
        return False
    wanted = Path(needle).stem
    for name in upstream.models:
        known = name.lower()
        if known == needle or Path(known).stem == wanted:
            return True
    return False


def choose_upstream(
    routes: list[Upstream],
    active: Upstream | None,
    body: bytes = b"",
    route_mode: str = "model",
) -> Upstream | None:
    """Pick the server for one request.

    The model field wins when routing by model: that is what makes one URL
    able to talk to several models. Otherwise the manually selected server is
    used, and a single running server is an unambiguous fallback.
    """
    if route_mode == "model":
        model = _body_model(body)
        if model is not None:
            for upstream in routes:
                if _matches(upstream, model):
                    return upstream
    if active is not None:
        return active
    if len(routes) == 1:
        return routes[0]
    return None


class Router:
    """The proxy's view of the world: live servers and the active choice."""

    def __init__(self, loader=None, refresh_seconds: float = 2.0) -> None:
        self._loader = loader or _load_from_config
        self._refresh_seconds = max(0.2, refresh_seconds)
        self._lock = threading.Lock()
        self._routes: list[Upstream] = []
        self._route_mode = "model"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def refresh(self) -> None:
        routes, mode = self._loader()
        with self._lock:
            self._routes = routes
            self._route_mode = mode

    def start(self) -> Router:
        self.refresh()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self._refresh_seconds):
            with contextlib.suppress(Exception):
                self.refresh()

    def stop(self) -> None:
        self._stop.set()

    def pick(self, body: bytes = b"") -> Upstream | None:
        with self._lock:
            routes = list(self._routes)
            mode = self._route_mode
        # The active choice is a tiny file and a switch must apply at once,
        # so it is read per request instead of waiting for the next refresh.
        return choose_upstream(routes, active_upstream(), body, mode)

    def snapshot(self) -> tuple[list[Upstream], Upstream | None, str]:
        with self._lock:
            routes = list(self._routes)
            mode = self._route_mode
        return routes, active_upstream(), mode


def _load_from_config() -> tuple[list[Upstream], str]:
    from .config import load_config

    config = load_config()
    return live_upstreams(config), config.proxy.route


# --------------------------------------------------------------------------- #
# the HTTP proxy
# --------------------------------------------------------------------------- #


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # body ends at connection close; no re-chunking
    server_version = "switcher-proxy"

    @property
    def router(self) -> Router:
        return self.server.router  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._handle("OPTIONS")

    def _handle(self, method: str) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/switcher/"):
            self._control(path)
            return
        body = self._read_body()
        if body is None:
            return
        upstream = self.router.pick(body)
        if upstream is None:
            self._json(503, {"error": "no server is running or selected"})
            return
        self._forward(method, body, upstream)

    # ------------------------------------------------------------- control

    def _control(self, path: str) -> None:
        if not self._is_loopback():
            self._json(403, {"error": "control endpoints are loopback only"})
            return
        if path == "/switcher/status":
            if self.command not in ("GET", "HEAD"):
                self._json(405, {"error": "use GET"})
                return
            routes, active, mode = self.router.snapshot()
            host, port = self.server.server_address[:2]  # type: ignore[attr-defined]
            self._json(
                200,
                {
                    "pid": os.getpid(),
                    "listen": {"host": host, "port": port},
                    "route": mode,
                    "active": active.to_dict() if active else None,
                    "upstreams": [route.to_dict() for route in routes],
                },
            )
            return
        if path == "/switcher/active":
            if self.command != "POST":
                self._json(405, {"error": "use POST"})
                return
            body = self._read_body()
            if body is None:
                return
            try:
                data = json.loads(body or b"{}")
            except ValueError:
                self._json(400, {"error": "invalid JSON"})
                return
            if not isinstance(data, dict):
                self._json(400, {"error": "expected a JSON object"})
                return
            try:
                port = int(data.get("port") or 0)
            except (TypeError, ValueError):
                port = 0
            if not 0 < port < 65536:
                self._json(400, {"error": "port is required"})
                return
            models = data.get("models")
            upstream = set_active(
                str(data.get("build") or ""),
                str(data.get("profile") or ""),
                port,
                host=str(data.get("host") or "127.0.0.1"),
                models=tuple(str(m) for m in models) if isinstance(models, list) else (),
            )
            self.router.refresh()
            self._json(200, {"active": upstream.to_dict()})
            return
        if path == "/switcher/clear":
            if self.command != "POST":
                self._json(405, {"error": "use POST"})
                return
            self._read_body()
            clear_active()
            self._json(200, {"active": None})
            return
        self._json(404, {"error": "unknown control endpoint"})

    def _is_loopback(self) -> bool:
        address = self.client_address[0]
        return address in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")

    # ------------------------------------------------------------ forwarding

    def _read_body(self) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return b""
        if length > MAX_BODY:
            self._json(413, {"error": "request body is too large"})
            return None
        return self.rfile.read(length)

    def _forward(self, method: str, body: bytes, upstream: Upstream) -> None:
        headers = {
            name: value
            for name, value in self.headers.items()
            if name.lower() not in HOP_BY_HOP and name.lower() not in ("host", "content-length")
        }
        headers["Host"] = f"{upstream.host}:{upstream.port}"
        if body or method in ("POST", "PUT", "PATCH"):
            headers["Content-Length"] = str(len(body))

        connection = http.client.HTTPConnection(
            upstream.host, upstream.port, timeout=UPSTREAM_TIMEOUT
        )
        try:
            connection.request(method, self.path, body=body or None, headers=headers)
            response = connection.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            self._json(
                502,
                {"error": f"upstream {upstream.label} is unavailable", "detail": str(exc)},
            )
            return

        self.send_response(response.status, response.reason)
        for name, value in response.getheaders():
            lowered = name.lower()
            if lowered in HOP_BY_HOP or lowered in ("content-length", "server", "date"):
                continue
            self.send_header(name, value)
        length = response.getheader("Content-Length")
        if length is not None:
            self.send_header("Content-Length", length)
        self.send_header("X-Switcher-Upstream", upstream.label)
        self.end_headers()

        if method == "HEAD":
            response.read()
            connection.close()
            return
        try:
            # `read1` returns as soon as some bytes are available. `read(n)`
            # would wait for n bytes and break SSE, whose chunks are small.
            while True:
                chunk = response.read1(CHUNK)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            connection.close()

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, router: Router) -> None:
        self.router = router
        super().__init__(address, ProxyHandler)


# --------------------------------------------------------------------------- #
# daemon lifecycle
# --------------------------------------------------------------------------- #


def proxy_url(config) -> str:
    return f"http://{config.proxy.listen_host}:{config.proxy.listen_port}"


def _pid_alive(pid: int) -> bool:
    if psutil is None:
        return True
    try:
        return psutil.pid_exists(pid)
    except psutil.Error:
        return False


def _looks_like_proxy(pid: int) -> bool:
    if psutil is None:
        return True
    try:
        cmdline = " ".join(psutil.Process(pid).cmdline()).lower()
    except psutil.Error:
        return False
    return "switcher" in cmdline and "proxy" in cmdline


def running_proxy_pid() -> int | None:
    try:
        pid = int(pid_path().read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if pid <= 0 or not _pid_alive(pid):
        return None
    return pid


def _write_pid() -> None:
    path = pid_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(os.getpid()), encoding="utf-8")


def _clear_pid() -> None:
    with contextlib.suppress(OSError):
        pid_path().unlink(missing_ok=True)


def _port_answers(host: str, port: int) -> bool:
    from .ports import port_answers

    return port_answers(host, port, timeout=0.2)


def spawn_proxy(config, *, wait: float = 5.0) -> tuple[int, str]:
    """Ensure the detached proxy runs; return (pid, url)."""
    pid = running_proxy_pid()
    if pid is not None:
        return pid, proxy_url(config)
    state_dir().mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "switcher",
        "proxy",
        "run",
        "--host",
        config.proxy.listen_host,
        "--port",
        str(config.proxy.listen_port),
    ]
    options: dict = {}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    with open(log_path(), "ab", buffering=0) as sink:
        subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parent.parent),
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            **options,
        )
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        pid = running_proxy_pid()
        if pid is not None and _port_answers(config.proxy.listen_host, config.proxy.listen_port):
            return pid, proxy_url(config)
        time.sleep(0.05)
    raise RuntimeError(f"proxy did not start; see {log_path()}")


def stop_proxy(timeout: float = 5.0) -> bool:
    pid = running_proxy_pid()
    if pid is None:
        _clear_pid()
        return False
    if not _looks_like_proxy(pid):
        # A reused pid is not ours; never kill an unrelated process.
        _clear_pid()
        return False
    try:
        process = psutil.Process(pid)
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except psutil.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    except (psutil.Error, OSError):
        _clear_pid()
        return False
    finally:
        _clear_pid()
    return True


def serve(config, host: str | None = None, port: int | None = None) -> int:
    """Blocking proxy loop (`switcher proxy run`)."""
    host = host or config.proxy.listen_host
    port = port or config.proxy.listen_port
    router = Router().start()
    try:
        server = ProxyServer((host, port), router)
    except OSError as exc:
        router.stop()
        other = running_proxy_pid()
        if other is not None:
            print(f"proxy already running on {proxy_url(config)} (pid {other})")
            return 0
        raise SystemExit(f"cannot listen on {host}:{port}: {exc}") from exc
    _write_pid()
    print(f"proxy listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        router.stop()
        _clear_pid()
    return 0
