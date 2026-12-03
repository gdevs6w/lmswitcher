import sys
import tempfile
from pathlib import Path

from switcher.config import Build, Profile
from switcher.runner import ServerProcess


def test_run_loop(tmp: Path) -> None:
    profile = Profile(
        name="t", command='-c "print(\'loading model\'); print(\'listening\')"', port=1
    )
    build = Build(name="fake", path=sys.executable, binary="python")
    server = ServerProcess(build, profile)
    server.start()
    seen = [line for line in iter(server.lines.get, None)]
    server.stop()
    assert "loading model" in seen, seen
    assert any("exited" in s for s in seen), seen
    print("run loop ok:", seen)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_run_loop(Path(d))
    print("all ok")
