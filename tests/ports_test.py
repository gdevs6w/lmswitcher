"""Free-port allocation for the proxy's auto mode."""

import socket

import _isolate

_isolate.self_check()

from switcher.ports import free_port, is_free  # noqa: E402


def test_is_free_sees_a_listener() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        taken = sock.getsockname()[1]
        assert not is_free(taken), taken
        assert is_free(free_port(taken, span=20)), "a fresh port must be bindable"
    print("is_free ok")


def test_free_port_skips_taken_and_avoid() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        taken = sock.getsockname()[1]
        chosen = free_port(taken, span=20)
        assert chosen != taken, chosen
        assert is_free(chosen), chosen
        other = free_port(chosen, span=20, avoid={chosen})
        assert other != chosen, other
        assert is_free(other), other
    print("free_port ok")


if __name__ == "__main__":
    test_is_free_sees_a_listener()
    test_free_port_skips_taken_and_avoid()
    print("all ok")
