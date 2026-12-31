"""Application root discovery shared across the agent and MCP server."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def app_root() -> Path:
    """Resolve the Obsyc runtime/repository root directory.

    Search order:
    1. Explicit ``OBSYC_ROOT`` or ``OBSYC_DEV_HOME`` environment variable.
    2. Current working directory if it contains ``interface.json``.
    3. Parent of ``sys.prefix`` / ``sys.executable`` (embedded ``<root>/python/``).
    4. Ancestor of this source file containing ``interface.json`` (editable checkout).
    5. Current working directory fallback.
    """
    for env_var in ("OBSYC_ROOT", "OBSYC_DEV_HOME"):
        if configured := os.environ.get(env_var, "").strip():
            return Path(configured).resolve()

    cwd = Path.cwd().resolve()
    if (cwd / "interface.json").is_file():
        return cwd

    for base in (Path(sys.prefix).resolve().parent, Path(sys.executable).resolve().parents[1]):
        if (base / "interface.json").is_file():
            return base

    for parent in Path(__file__).resolve().parents:
        if (parent / "interface.json").is_file():
            return parent

    return cwd
