"""Proxy routing, state and HTTP forwarding (including SSE streaming)."""

import http.client
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import _isolate

_isolate.self_check()

from switcher import proxy  # noqa: E402
from switcher.ports import free_port  # noqa: E402


class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def do_GET(self) -> None:  # noqa: N802
        body = json.dumps({"upstream": self.server.marker, "path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        self.wfile.write(
            json.dumps({"upstream": self.server.marker, "echo": data.decode()}).encode() + b"\n"
        )
        self.wfile.flush()
        time.sleep(self.server.delay)
        self.wfile.write(b'{"done": true}\n')
        self.wfile.flush()

    def log_message(self, *args) -> None:
        pass


def start_upstream(marker: str, delay: float = 0.0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    server.marker = marker
    server.delay = delay
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def start_proxy(loader) -> tuple[proxy.ProxyServer, int]:
    router = proxy.Router(loader=loader, refresh_seconds=999)
    router.refresh()
    server = proxy.ProxyServer(("127.0.0.1", 0), router)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def request(port: int, method: str, path: str, body: dict | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    payload = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    connection.request(method, path, body=payload, headers=headers)
    return connection, connection.getresponse()


def test_choose_upstream() -> None:
    a = proxy.Upstream("127.0.0.1", 18001, "b1", "p1", ("qwen3-30b", "qwen3"))
    b = proxy.Upstream("127.0.0.1", 18002, "b2", "p2", ("llama-3",))
    routes = [a, b]
    body = json.dumps({"model": "llama-3"}).encode()
    assert proxy.choose_upstream(routes, a, body) is b
    assert proxy.choose_upstream(routes, a, b"") is a
    assert proxy.choose_upstream(routes, None, b"") is None
    assert proxy.choose_upstream([a], None, b"") is a
    assert proxy.choose_upstream(routes, a, body, "active") is a
    print("choose_upstream ok")


def test_state_round_trip(tmp: Path) -> None:
    proxy.state_dir = lambda: tmp / "state"  # type: ignore[assignment]
    proxy.clear_active()
    assert proxy.active_upstream() is None
    upstream = proxy.set_active("b", "p", 18003, models=("m",))
    assert upstream.label == "b/p :18003", upstream.label
    back = proxy.active_upstream()
    assert back == upstream, back
    proxy.state_path().write_text("{not json", encoding="utf-8")
    assert proxy.active_upstream() is None
    print("state ok")


def test_forwarding_and_control(tmp: Path) -> None:
    proxy.state_dir = lambda: tmp / "state"  # type: ignore[assignment]
    a = start_upstream("a")
    b = start_upstream("b")
    routes = [
        proxy.Upstream("127.0.0.1", a.server_address[1], "ba", "pa", ("model-a",)),
        proxy.Upstream("127.0.0.1", b.server_address[1], "bb", "pb", ("model-b",)),
    ]
    state = {"routes": routes}
    server, port = start_proxy(lambda: (state["routes"], "model"))
    try:
        proxy.set_active("ba", "pa", routes[0].port, models=("model-a",))
        connection, response = request(port, "GET", "/v1/models")
        payload = json.loads(response.read())
        connection.close()
        assert response.status == 200, response.status
        assert payload["upstream"] == "a", payload
        assert response.getheader("X-Switcher-Upstream") == "ba/pa :" + str(routes[0].port)

        connection, response = request(port, "POST", "/v1/chat/completions", {"model": "model-b"})
        first = response.readline()
        second = response.readline()
        connection.close()
        assert json.loads(first)["upstream"] == "b", first
        assert json.loads(second)["done"] is True, second

        connection, response = request(port, "GET", "/switcher/status")
        status = json.loads(response.read())
        connection.close()
        assert status["listen"]["port"] == port, status
        assert {item["build"] for item in status["upstreams"]} == {"ba", "bb"}, status
        assert status["active"]["build"] == "ba", status

        proxy.set_active("gone", "gone", free_port(1, span=50))
        connection, response = request(port, "GET", "/v1/models")
        response.read()
        connection.close()
        assert response.status == 502, response.status

        proxy.clear_active()
        state["routes"] = []
        server.router.refresh()
        connection, response = request(port, "GET", "/v1/models")
        response.read()
        connection.close()
        assert response.status == 503, response.status
    finally:
        server.shutdown()
        server.server_close()
        server.router.stop()
        a.shutdown()
        a.server_close()
        b.shutdown()
        b.server_close()
    print("forwarding ok")


def test_streaming_is_incremental(tmp: Path) -> None:
    proxy.state_dir = lambda: tmp / "state"  # type: ignore[assignment]
    slow = start_upstream("slow", delay=0.7)
    route = proxy.Upstream("127.0.0.1", slow.server_address[1], "b", "p", ("model",))
    server, port = start_proxy(lambda: ([route], "model"))
    try:
        proxy.set_active("b", "p", route.port, models=("model",))
        connection, response = request(port, "POST", "/v1/chat", {"model": "model"})
        started = time.perf_counter()
        first = response.readline()
        first_after = time.perf_counter() - started
        response.readline()
        connection.close()
        assert json.loads(first)["upstream"] == "slow", first
        assert first_after < 0.5, first_after
    finally:
        server.shutdown()
        server.server_close()
        server.router.stop()
        slow.shutdown()
        slow.server_close()
    print("streaming ok")


if __name__ == "__main__":
    test_choose_upstream()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        test_state_round_trip(root / "a")
        test_forwarding_and_control(root / "b")
        test_streaming_is_incremental(root / "c")
    print("all ok")
