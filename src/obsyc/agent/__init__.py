"""Obsyc Python automation agent package."""
from .. import resolve_library_dir
from ..library import Library

Library.open(resolve_library_dir(), agent_server=True)
