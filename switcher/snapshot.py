"""Short-lived caches shared between the TUI tabs and periodic ticks.

The same questions (`what servers are running`, `is this port healthy`) were
asked by the 1 s and 2 s ticks and by several screens at once. A one-second
snapshot turns that into one scan per burst; manual refreshes pass force=True.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from .config import Config

SERVERS_TTL = 1.0
HEALTH_TTL = 1.5

_lock = threading.Lock()
_server_cache: dict[tuple, tuple[float, list]] = {}
_server_inflight: dict[tuple, threading.Event] = {}
_health_cache: dict[tuple, tuple[float, bool]] = {}


def _server_key(config: Config) -> tuple:
    return tuple(
        (
            build.name,
            build.path,
            build.binary,
            getattr(build, "engine", "auto"),
        )
        for build in config.builds
    )


def servers(
    config: Config,
    fetch: Callable[[Config], list] | None = None,
    *,
    ttl: float = SERVERS_TTL,
    force: bool = False,
) -> list:
    """`fetch(config)` memoized briefly, single-flight within the process.

    A monkeypatched fetch (a test double or a custom source) bypasses the
    cache: every call must reach the replacement, exactly like before.
    """
    from . import processes

    if fetch is None:
        fetch = processes.list_servers
    if fetch is not processes.list_servers:
        return fetch(config)

    key = _server_key(config)
    now = time.monotonic()
    with _lock:
        cached = _server_cache.get(key)
        if not force and cached is not None and now - cached[0] < ttl:
            return cached[1]
        event = _server_inflight.get(key)
        if event is None:
            event = threading.Event()
            _server_inflight[key] = event
            owner = True
        else:
            owner = False

    if not owner:
        event.wait(timeout=5.0)
        with _lock:
            cached = _server_cache.get(key)
            if cached is not None:
                return cached[1]
        return fetch(config)

    try:
        result = fetch(config)
    except BaseException:
        with _lock:
            _server_inflight.pop(key, None)
        event.set()
        raise
    with _lock:
        _server_cache[key] = (time.monotonic(), result)
        _server_inflight.pop(key, None)
    event.set()
    return result


def health(key: tuple, probe: Callable[[], bool], *, ttl: float = HEALTH_TTL) -> bool:
    """Cache one health probe result for a short window."""
    now = time.monotonic()
    with _lock:
        cached = _health_cache.get(key)
    if cached is not None and now - cached[0] < ttl:
        return cached[1]
    value = bool(probe())
    with _lock:
        _health_cache[key] = (time.monotonic(), value)
    return value


def invalidate_health(key: tuple | None = None) -> None:
    with _lock:
        if key is None:
            _health_cache.clear()
        else:
            _health_cache.pop(key, None)


def clear() -> None:
    with _lock:
        _server_cache.clear()
        _server_inflight.clear()
        _health_cache.clear()
