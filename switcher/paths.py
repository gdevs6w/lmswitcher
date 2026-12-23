"""Platform config locations shared by config and user engine data."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def user_config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "switcher"


def user_config_file(name: str) -> Path:
    return user_config_dir() / name
