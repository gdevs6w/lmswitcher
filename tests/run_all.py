"""Run every test script in this folder, each in its own process.

Each test file is a standalone script (`if __name__ == "__main__"`) and isolates
its own config, so they must not share a process or an import order.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def scripts() -> list[Path]:
    files = sorted(HERE.glob("*_test.py"))
    extra = [HERE / "run_loop.py", HERE / "smoke.py"]
    return [path for path in [*files, *extra] if path.is_file()]


def main() -> int:
    failed: list[tuple[str, int]] = []
    for path in scripts():
        started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=HERE.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        seconds = time.perf_counter() - started
        status = "ok" if result.returncode == 0 else f"FAILED ({result.returncode})"
        print(f"{path.name:<28} {seconds:6.2f}s  {status}")
        if result.returncode != 0:
            failed.append((path.name, result.returncode))
            tail = (result.stdout or "")[-2000:] + (result.stderr or "")[-4000:]
            print("    " + "\n    ".join(tail.strip().splitlines()[-25:]))

    total = len(scripts())
    if failed:
        print(f"\n{len(failed)}/{total} failed: {', '.join(name for name, _ in failed)}")
        return 1
    print(f"\nall {total} scripts passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
