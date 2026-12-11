"""ParamPool scrolling must keep the viewport inside the mounted row window.

The windowed list mounts only `window_size` rows plus a top/bottom spacer. If the
window is not re-bound as the viewport moves, the viewport can sit over a spacer:
blank lines at the top and flags silently missing. This reproduces the upward
scroll after a downward re-bind, which the old "re-bind after half a window"
rule left uncovered.
"""

import asyncio
import tempfile
from pathlib import Path

import _isolate

_isolate.self_check()

import switcher.runner as runner  # noqa: E402
from switcher.engines import Engine  # noqa: E402
from switcher.flags import FlagSpec  # noqa: E402


def big_engine() -> Engine:
    specs: dict[str, FlagSpec] = {"port": FlagSpec(name="port", value_type="int")}
    for i in range(200):
        specs[f"f{i:03d}"] = FlagSpec(name=f"f{i:03d}", kind="bool")
    return Engine(family="llama.cpp", specs=specs)


runner.engine_for = lambda build: big_engine()  # type: ignore[assignment]

from switcher.app import ParamPool, ProfileDetail, SwitcherApp  # noqa: E402
from switcher.config import Build, Config, Profile  # noqa: E402


def _top(pool: ParamPool) -> int:
    value = pool.top.styles.height
    return int(getattr(value, "value", value) or 0)


def covered(pool: ParamPool, viewport: int) -> bool:
    window = min(pool.window_size, pool.total)
    if window >= pool.total:
        return True
    y = int(pool.scroll_y)
    top = _top(pool)
    return top <= y and y + viewport <= top + window


async def main(tmp: Path) -> None:
    build = Build(name="eng", path=str(tmp), binary="llama-server.exe", engine="llama.cpp")
    profile = Profile(name="p", command="", port=8080)
    build.profiles.append(profile)
    app = SwitcherApp()
    app.config = Config(builds=[build])
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        detail = app.query_one(ProfileDetail)
        detail.load(build, profile)
        await pilot.pause(0.2)
        detail.query_one("#detail-toggle").press()
        for _ in range(60):
            await pilot.pause(0.02)
            if detail._pool_active:
                break
        assert detail._pool_active, "pool should be active for a 200-flag engine"
        pool = detail.query_one(ParamPool)
        viewport = pool.size.height
        print("viewport:", viewport, "window:", pool.window_size, "total:", pool.total)
        assert viewport > 0

        async def jump(y: int) -> None:
            pool.scroll_to(y=y, animate=False, immediate=True)
            for _ in range(30):
                await pilot.pause(0.01)
                if int(pool.scroll_y) == y:
                    break
            await pilot.pause(0.03)

        # Walk down and back up; every position must be fully covered.
        max_y = int(pool.max_scroll_y)
        positions = list(range(0, max_y + 1, 7)) + list(range(max_y, -1, -11))
        for y in positions:
            await jump(y)
            ok = covered(pool, viewport)
            if not ok:
                print(f"UNCOVERED at scroll_y={y}: offset={pool.window_offset} "
                      f"top={_top(pool)}")
            assert ok, y
        print("coverage across", len(positions), "positions ok")

        # The specific regression: down past a re-bind, then a small scroll up.
        await jump(30)
        await jump(20)
        assert covered(pool, viewport), (pool.scroll_y, pool.window_offset, _top(pool))
    print("pool scroll ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(asyncio.wait_for(main(Path(d)), timeout=180))
    print("all ok")
