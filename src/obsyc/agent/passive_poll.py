"""Generic optional passive frame polling hook attached to the runtime.

A task action may register a side-feature watcher (for example the pond
visit-request approval) through ``runtime.passive_frame_poll``. Shared fishing
phases call ``poll_passive_frame`` at safe frame points without importing the
feature module, so the generic modules keep no reverse dependency on it.
"""
from __future__ import annotations

from obsyc.agent.img_types import Frame


def poll_passive_frame(runtime: object, frame: Frame) -> bool:
    """Run the action-attached passive watcher, if any.

    Returns True when the watcher handled the frame and the caller should
    continue with a fresh frame (for example after a click).
    """
    poll = getattr(runtime, "passive_frame_poll", None)
    if not callable(poll):
        return False
    return bool(poll(frame))


def has_passive_frame_poll(runtime: object) -> bool:
    """Whether the runtime has an action-attached passive frame watcher."""
    return callable(getattr(runtime, "passive_frame_poll", None))
