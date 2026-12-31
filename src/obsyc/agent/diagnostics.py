"""Bounded in-memory observations; publish evidence only at failure boundaries."""
from __future__ import annotations

from obsyc.agent.runtime_paths import data_directory

from collections import deque
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import re
import time
from uuid import uuid4

import cv2
import numpy as np

from obsyc.agent.file_io import write_json
from obsyc.agent.message_log import write_message
from obsyc.paths import app_root


ROOT = app_root()


@lru_cache(maxsize=1)
def image_policy():
    return json.loads((ROOT / "resource/data/diagnostic_images.json").read_text(encoding="utf-8"))


def game_areas(width, height):
    """The parts of a picture of this size the game may fill: ``(left, top, width, height)`` each.

    First all of it, then its middle, where a game of another shape sits between black bars. Only
    the size counts, not the pixels: a night scene is as dark as a bar, and another window can lie
    over one. Where that misleads ``parse_game_frame``, the task fails, and it is the pictures of
    failures that are sent. The title bar of a macOS window needs no part of its own, the phone's
    box has room for it.
    """
    policy = image_policy()
    areas = [(0, 0, width, height)]
    for across, down in policy["pillarbox_shapes"]:
        inner = height * across // down
        if inner < width:
            areas.append(((width - inner) // 2, 0, inner, height))
    for across, down in policy["letterbox_shapes"]:
        inner = width * down // across
        if inner < height:
            areas.append((0, (height - inner) // 2, width, inner))
    return areas


def _place(area, roi, reference, across, down):
    """Where ``roi``, a box of the reference picture, is in a picture whose ``area`` the game fills.

    On each axis the box keeps its distance to one place: 0 is the left or top edge, 1 the middle,
    2 the right or bottom edge. It is rounded outwards and in whole numbers only, so that the host
    and the client get the very same pixels.
    """
    left, top, width, height = area
    rw, rh = reference
    # The UI's scale, the smaller of the two axes, is n / d.
    n, d = (width, rw) if width * rh <= height * rw else (height, rh)

    def span(anchor, start, length, size, whole):
        first, last = (anchor * size * d + (2 * value - anchor * whole) * n for value in (start, start + length))
        return first // (2 * d), -(-last // (2 * d))

    x1, x2 = span(across, roi[0], roi[2], width, rw)
    y1, y2 = span(down, roi[1], roi[3], height, rh)
    return [left + x1, top + y1, x2 - x1, y2 - y1]


def uid_boxes(width, height, capture_size=None):
    """Where a picture of this size may show the player's UID: ``[left, top, width, height]`` each.

    For every part the game may fill, first the corner of the screen, then the line under the name
    in the title of the in-game phone. The corner box keeps to the right and bottom edges. The
    phone keeps to the left edge and stays halfway down the screen, as recordings at 16:9, 16:10
    and 21:9 show. Its box is larger than the line, because the agent's pictures are squeezed to
    1280x720: that moves the line down on a 16:10 screen and to the left on a 21:9 one.

    ``capture_size`` is the size of the screenshot that was squeezed to 1280x720 for a task. Bars
    that ``parse_game_frame`` missed were squeezed along with the game, so the boxes of the
    screenshot count as well.
    """
    policy = image_policy()
    reference = policy["reference_size"]
    boxes = [_place(area, policy[roi], reference, across, down)
             for area in game_areas(width, height)
             for roi, across, down in (("uid_roi", 2, 2), ("phone_uid_roi", 0, 1))]
    if capture_size is not None and [width, height] == reference:
        across, down = capture_size
        if across * height != down * width:
            for x, y, w, h in uid_boxes(across, down):
                left, top = x * width // across, y * height // down
                right, bottom = -(-(x + w) * width // across), -(-(y + h) * height // down)
                boxes.append([left, top, right - left, bottom - top])
    return boxes


def diagnostic_image(frame, *, roi=None, full_frame=True, phone_closed=False, capture_size=None):
    """Mask in full-frame coordinates before applying an explicit crop. Also returns the masked boxes.

    A picture does not tell whether the phone is open or black bars surround the game, so every
    place the UID may be in is masked in each one. ``phone_closed`` is for a picture the player
    keeps: the game without bars, taken with its phone closed. Only its corner is masked.
    The running task knows the ``capture_size`` (`uid_boxes`). A thread of its own has to pass it.
    """
    if frame is None or not frame.size:
        raise ValueError("诊断截图为空。")
    image = frame.copy()
    height, width = image.shape[:2]
    if full_frame and capture_size is None:
        from obsyc.agent.task_control import active_session  # imports this module in turn

        session = active_session()
        capture_size = session.capture_size if session is not None else None
    masked = uid_boxes(width, height, capture_size) if full_frame else []
    if phone_closed:
        masked = masked[:1]
    for x, y, w, h in masked:
        image[y:y+h, x:x+w] = 0
    if roi is not None:
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
            raise ValueError("诊断裁剪区域超出截图。")
        image = image[y:y+h, x:x+w]
    return image, masked


def save_image(path, frame, *, full_frame=True, phone_closed=False):
    path = Path(path)
    image, _ = diagnostic_image(frame, full_frame=full_frame, phone_closed=phone_closed)
    png = path.suffix.lower() == ".png"
    ok, encoded = cv2.imencode(".png" if png else ".jpg", image,
        [cv2.IMWRITE_PNG_COMPRESSION, 1] if png else [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("诊断截图编码失败。")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid4().hex+".tmp")
    try:
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def brief(value, depth=0):
    """Keep diagnostics JSON-safe and bounded, including native OCR result values."""
    if depth > 5:
        return str(value)[:160]
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        import math
        return round(value, 5) if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value[:600]
    if isinstance(value, dict):
        return {str(key)[:80]: brief(item, depth+1) for key, item in list(value.items())[:24]}
    if isinstance(value, (list, tuple)):
        return [brief(item, depth+1) for item in value[:24]]
    return str(value)[:160]


class FailureEvidence:
    def __init__(self):
        self.frame = None
        self.frame_at = None
        self.generation = None
        self.observations = deque(maxlen=24)
        self.saved = 0
        self.records = deque(maxlen=24)
        self._last_saved = None

    def remember_frame(self, image, generation):
        # One shared reference; never copy screenshots or queue native captures.
        self.frame = image
        self.frame_at = time.monotonic()
        self.generation = generation

    def observe(self, kind, **detail):
        try:
            self.observations.append({"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                                      "kind": kind, **brief(detail)})
        except Exception:
            pass

    def release_frame(self):
        self.frame = None
        self.frame_at = None

    def save(self, stage, reason, *, image=None, details=None, generation=None):
        """Never capture, send input, or raise over the original task failure."""
        try:
            frame = self.frame if image is None else image
            key = (stage, str(reason), id(frame), self.frame_at)
            if key == self._last_saved:
                return None
            now = datetime.now().astimezone()
            label = re.sub(r"[^a-zA-Z0-9_-]", "_", stage)[:72]
            stem = now.strftime("%Y%m%d-%H%M%S-%f")+"-"+label+"-"+uuid4().hex[:8]
            folder = data_directory(ROOT) / "debug/on_error"
            folder.mkdir(parents=True, exist_ok=True)
            record = {"time": now.isoformat(timespec="milliseconds"), "stage": stage,
                      "reason": str(reason)[:1200], "details": brief(details or {}),
                      "observations": list(self.observations), "image_status": "unavailable",
                      "frame_source": "last_observed" if image is None else "provided",
                      "frame_age_ms": round((time.monotonic()-self.frame_at)*1000)
                                      if image is None and self.frame_at is not None else None,
                      "focus_generation": self.generation,
                      "focus_changed": generation is not None and generation != self.generation}
            if frame is not None and frame.size:
                height, width = frame.shape[:2]
                record["frame_size"] = [width, height]
                path = save_image(folder / (stem+".jpg"), frame)
                policy = image_policy()
                record.update(image="on_error/"+path.name, image_status="saved",
                              uid_roi_reference=policy["uid_roi"],
                              phone_uid_roi_reference=policy["phone_uid_roi"], crop_roi=None)
            write_json(folder / (stem+".json"), record)
            # Existing Sentry collection reads .log files and on_error images.
            # Include the same metadata in that channel; JSON is also kept locally.
            write_message("失败现场："+json.dumps(record, ensure_ascii=False, allow_nan=False), None)
            self.saved += 1
            self._last_saved = key
            reference = {"image": record.get("image"), "image_status": record["image_status"],
                         "record": "on_error/"+stem+".json"}
            self.records.append(reference)
            return reference
        except Exception as error:
            write_message(f"失败现场保存未完成：{type(error).__name__}: {error}", None)
            return {"image_status": "save_failed"}

    def republish(self, references):
        """Carry an earlier stage's evidence into the failing task's attachment window."""
        folder = (data_directory(ROOT) / "debug/on_error").resolve()
        for reference in references:
            try:
                path = (data_directory(ROOT) / "debug" / reference["record"]).resolve()
                if path.parent != folder or path.suffix != ".json":
                    continue
                original = json.loads(path.read_text(encoding="utf-8"))
                image = (data_directory(ROOT) / "debug" / original["image"]).resolve()
                if image.parent != folder or image.suffix != ".jpg":
                    continue
                frame = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8),
                                     cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                self.save("daily_deferred_origin", original["reason"], image=frame, details={
                    "source_record": reference["record"], "source_time": original["time"],
                    "source_stage": original["stage"], "source_details": original["details"]})
            except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
                write_message(f"朝夕前置失败现场保留未完成：{type(error).__name__}: {error}", None)
