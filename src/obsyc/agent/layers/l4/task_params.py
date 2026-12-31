"""What the client starts a task with, read before anything is done in the game. Each raises ``ValueError`` with a text for
the player when the task must not start with it."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import re
from typing import Any


def refuse_unknown(params: Mapping[str, Any], known: Collection[str]) -> None:
    """Refuse a name the task has never heard of. Somebody chose something by it, on a page of another version of the
    program or one that is ahead of its task: running on would do something else than what was chosen. What is inside of a
    value is for whoever reads it."""
    unknown = sorted(set(params) - set(known))
    if unknown:
        raise ValueError(f"有认不出的设置「{'、'.join(unknown[:3])}」，客户端和智能体的版本可能不一样，请更新后再试。")


def read_session(params: Mapping[str, Any], task: str = "") -> str:
    """The number by which the page tells the report of this run from those before (``task_report``), and the host a scan
    that it has saved from a new one: every run needs one of its own. ``task`` is what the text calls the task."""
    session = str(params.get("session", ""))
    if not re.fullmatch(r"[a-f0-9]{32}", session):
        raise ValueError(f"{task}缺少有效的会话编号。")
    return session
