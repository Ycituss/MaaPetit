"""Shared paths, write permission and errors for the MCP tools."""
import json

from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

ROOT = app_root()
DATA_DIR = data_directory(ROOT)
CONFIG = DATA_DIR / "config" / "mxu-Obsyc.json"
BACKUPS = DATA_DIR / "config" / "ai-backups"
MANUAL = ROOT / "docs" / "manual.md"
_DEFAULT_MANUAL = MANUAL
PROTOCOL_VERSION = "2025-06-18"
MAX_BACKUPS = 20
ALLOW_WRITE = False


class ToolError(Exception):
    """A problem the AI can explain to the user or correct."""


class InvalidParamsError(Exception):
    """The request parameters cannot be passed to an MCP method."""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
