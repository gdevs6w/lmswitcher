"""Free TCP ports for servers started behind the proxy.

A port is picked before the engine is spawned: bind, read the number, close.
The gap between close and the child's own bind cannot be removed without
passing the listening socket into the child, which engines do not support, so
this is best-effort by design.
"""

from __future__ import annotations

import socket
from collections.abc import Iterable

HOST = "127.0.0.1"


def port_answers(host: str, port: int, timeout: float = 0.2) -> bool:
    """True when something accepts TCP connections at host:port."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


def is_free(port: int, host: str = HOST) -> bool:
    if not 0 < port < 65536:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def free_port(
    preferred: int = 8080,
    *,
    host: str = HOST,
    span: int = 200,
    avoid: Iterable[int] = (),
) -> int:
    """A bindable port, preferring `preferred` and the ones just above it."""
    taken = {int(port) for port in avoid}
    start = preferred if 0 < preferred < 65536 else 8080
    end = min(65535, start + max(1, span))
    for port in range(start, end + 1):
        if port not in taken and is_free(port, host):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])
