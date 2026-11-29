"""Set before importing switcher in any test.

Switcher reads its config path from ``SWITCHER_CONFIG`` and the engine cache
from ``SWITCHER_CACHE_DIR``. Without both, a test that constructs ``SwitcherApp``
(which saves config on many actions) would overwrite the developer's real
``%APPDATA%/switcher/config.toml`` -- which is exactly what used to happen.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_isolated_root = Path(tempfile.mkdtemp(prefix="switcher-test-"))

# Config: an explicit file, not a directory derived from APPDATA.
os.environ["SWITCHER_CONFIG"] = str(_isolated_root / "config.toml")
# Engine help cache.
os.environ["SWITCHER_CACHE_DIR"] = str(_isolated_root / "cache")
# Belt and braces, for any code that still derives a path from APPDATA.
os.environ["APPDATA"] = str(_isolated_root / "appdata")
os.environ["XDG_CONFIG_HOME"] = str(_isolated_root / "xdg")

TEST_ROOT = _isolated_root


def cleanup() -> None:
    import shutil

    shutil.rmtree(_isolated_root, ignore_errors=True)


def self_check() -> None:
    """Fail loudly if isolation was not applied before switcher was imported."""
    from switcher.config import config_path

    path = config_path()
    if _isolated_root not in path.parents:
        raise RuntimeError(f"config_path() points at {path}; import tests/_isolate.py first")
