"""Detailed task messages persisted independently of the UI focus channel."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import json
import os
from threading import Lock

from obsyc.agent.debug_hud import MAX_LOG_MESSAGE_CHARS, emit_log as emit_debug_hud_log
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root

_ACTION = ContextVar("obsyc_message_action", default=None)
_LOCK = Lock()
# The client exports and clears .log files recursively under debug/.
_DIRECTORY = data_directory(app_root()) / "debug/messages"
_HUD_MODEL_CHUNK_CHARS = max(200, MAX_LOG_MESSAGE_CHARS - 200)


def _model_hud_chunks(text: str) -> list[str]:
    """Split a long model summary for the HUD without losing its lines."""
    if len(text) <= _HUD_MODEL_CHUNK_CHARS:
        return [text]
    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        if len(line) > _HUD_MODEL_CHUNK_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                line[start : start + _HUD_MODEL_CHUNK_CHARS]
                for start in range(0, len(line), _HUD_MODEL_CHUNK_CHARS)
            )
            continue
        if current and len(current) + 1 + len(line) > _HUD_MODEL_CHUNK_CHARS:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks or [text]


@contextmanager
def message_scope(action):
    token = _ACTION.set(action)
    try:
        yield
    finally:
        _ACTION.reset(token)


def write_message(text, display):
    """Append before UI delivery, including file-only and stopped-task messages.

    Return False on an IO failure so the caller can keep detail visible rather
    than silently discarding the only human-readable copy.
    """
    now = datetime.now().astimezone()
    action = _ACTION.get()
    hud_chunks = _model_hud_chunks(text) if text.startswith("[模型推理]") else [text]
    for chunk in hud_chunks:
        emit_debug_hud_log(chunk, action=action, detail=not bool(display))
    record = {"timestamp": now.isoformat(timespec="milliseconds"), "pid": os.getpid(),
              "action": action, "message": text, "display": display}
    try:
        with _LOCK:
            _DIRECTORY.mkdir(parents=True, exist_ok=True)
            path = _DIRECTORY / f"{now:%Y%m%d}-{os.getpid()}.log"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False
