"""Obsyc automation agent and local MCP package."""
import os
from pathlib import Path


def resolve_library_dir() -> Path:
    """Locate the ObsycFramework native library directory.

    Portable packages keep the native libraries in <root>/obsycfw rather than
    <site-packages>/obsyc/bin, and importing obsyc.agent runs this package
    before agent/main.py gets to set OBSYCFW_BINARY_PATH.
    """
    env_path = os.environ.get("OBSYCFW_BINARY_PATH")
    if env_path:
        return Path(env_path)
    fallback = Path(__file__).parent / "bin"
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "obsycfw"
        if candidate.is_dir():
            return candidate
    cwd_candidate = Path.cwd() / "obsycfw"
    return cwd_candidate if cwd_candidate.is_dir() else fallback


from .library import Library

Library.open(resolve_library_dir(), agent_server=False)
