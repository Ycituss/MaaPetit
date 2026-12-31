"""Separate bundled resources from writable client data on macOS."""
from __future__ import annotations

import os
from pathlib import Path

from obsyc.paths import app_root


def data_directory(root: Path) -> Path:
    configured = os.environ.get("OBSYC_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    # A standalone invocation from a .app follows the desktop client's data
    # location too. Source checkouts and Windows packages remain portable.
    if any(parent.suffix == ".app" for parent in root.parents):
        return Path.home()/"Library/Application Support/MXU"
    return root


def cache_path(*parts: str) -> Path:
    """Where the program keeps what it can make or download again. It can lie outside the program's folder, so it is looked
    up when it is needed."""
    return data_directory(app_root()).joinpath("cache", *parts)
