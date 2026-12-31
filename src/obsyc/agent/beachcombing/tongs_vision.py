"""Shared OpenCV tool-catch vision helpers (赶海 / 捕虫) for 《星布谷地》(Petit Planet).

Kept in a registration-free module so resident assist (`action/assist/kinds/tools.py`)
can import it cleanly without re-running `@agent_action`.

In 《星布谷地》, the yellow teardrop catch prompt only appears when the matching
tool is already equipped and in catch range, so detecting the specific yellow
icon directly (`tongs_catch_icon.png` or `bug_catch_icon.png`) is sufficient
and avoids background-contrast failures on the bottom-right white HUD icon.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.daily.runtime import RESOURCE


# Normalized 1280x720 ROI covering the central character/target region.
CATCH_SEARCH_ROI = (240, 100, 800, 460)

# Verified on 32 real screenshots: true match >= 0.99, cross-tool ~0.75, background <= 0.46.
# Ordered native 1.00x first so early-exit returns immediately on standard 720p captures.
CATCH_ICON_THRESHOLD = 0.82
CATCH_SCALES = (1.00, 0.90, 1.10, 0.82, 1.18)
CATCH_FAST_ROI = (430, 140, 420, 310)

_YELLOW_LOWER = np.array([18, 110, 160], dtype=np.uint8)
_YELLOW_UPPER = np.array([35, 255, 255], dtype=np.uint8)


def extract_yellow_catch_candidates(
    frame: Frame,
    *,
    roi: tuple[int, int, int, int] = CATCH_SEARCH_ROI,
) -> list[tuple[int, int, int, int]]:
    """Extract padded candidate boxes inside `roi` at half resolution (4x faster).

    Returns coordinates `(px0, py0, px1, py1)` relative to `roi` so multiple
    detectors (`TongsVision`, `BugNetVision`) can share a single HSV + connected-components
    pass per frame.
    """
    if frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    half = frame[ry : ry + rh : 2, rx : rx + rw : 2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, _YELLOW_LOWER, _YELLOW_UPPER)
    if int(cv2.countNonZero(yel)) < 55:
        return []
    num, _, stats, _ = cv2.connectedComponentsWithStats(yel)
    boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, num):
        cx, cy, cw, ch, area = (int(v) for v in stats[idx])
        # Full-res target is area 280..4500, size 24..90 x 24..95 -> half-res ~70..1125, 12..45 x 12..48.
        if area < 55 or area > 1350 or cw < 10 or ch < 10 or cw > 48 or ch > 50:
            continue
        aspect = cw / max(1, ch)
        if not (0.60 <= aspect <= 1.45):
            continue
        px0 = max(0, cx * 2 - 12)
        py0 = max(0, cy * 2 - 12)
        px1 = min(rw, (cx + cw) * 2 + 12)
        py1 = min(rh, (cy + ch) * 2 + 12)
        boxes.append((px0, py0, px1, py1))
    return boxes


@dataclass(frozen=True)
class CatchHit:
    icon_score: float


class ToolCatchVision:
    """Fast local OpenCV detector for yellow teardrop catch-ready icons (1280x720)."""

    def __init__(
        self,
        catch_icon_name: str,
        image_root: Path = RESOURCE / "image" / "exploration",
    ):
        self._image_root = image_root
        self._catch_icon_name = catch_icon_name
        self._catch_templates: list[tuple[Frame, Frame]] = []
        self._load_templates()

    def _load_templates(self) -> None:
        catch_path = self._image_root / self._catch_icon_name
        if catch_path.is_file():
            raw_catch = cv2.imdecode(np.fromfile(str(catch_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw_catch is not None and raw_catch.ndim == 3 and raw_catch.shape[2] == 4:
                bgr = np.ascontiguousarray(raw_catch[:, :, :3])
                alpha = np.ascontiguousarray(raw_catch[:, :, 3])
                th, tw = bgr.shape[:2]
                for scale in CATCH_SCALES:
                    sw = max(16, int(round(tw * scale)))
                    sh = max(16, int(round(th * scale)))
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                    tb = bgr if abs(scale - 1.0) < 1e-6 else cv2.resize(bgr, (sw, sh), interpolation=interp)
                    ta = alpha if abs(scale - 1.0) < 1e-6 else cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_NEAREST)
                    m3 = cv2.merge([ta, ta, ta])
                    self._catch_templates.append((np.ascontiguousarray(tb), np.ascontiguousarray(m3)))

    @property
    def ready(self) -> bool:
        return bool(self._catch_templates)

    def detect(
        self,
        frame: Frame,
        *,
        candidates: list[tuple[int, int, int, int]] | None = None,
        roi: tuple[int, int, int, int] = CATCH_SEARCH_ROI,
        fast: bool = False,
    ) -> CatchHit | None:
        """Detect the yellow teardrop catch-ready icon in the central screen (early-exits on match)."""
        if not self._catch_templates or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        boxes = extract_yellow_catch_candidates(frame, roi=roi) if candidates is None else candidates
        if not boxes:
            return None
        crop = frame[ry : ry + rh, rx : rx + rw]
        templates = self._catch_templates[:3] if fast else self._catch_templates
        best_score = 0.0

        for px0, py0, px1, py1 in boxes:
            sub = crop[py0:py1, px0:px1]
            for tpl_bgr, tpl_mask in templates:
                sh, sw = tpl_bgr.shape[:2]
                if sub.shape[0] < sh or sub.shape[1] < sw:
                    continue
                cc_map = cv2.matchTemplate(sub, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
                _, max_val, _, _ = cv2.minMaxLoc(cc_map)
                if not np.isfinite(max_val):
                    continue
                score = float(max_val)
                if score >= CATCH_ICON_THRESHOLD:
                    return CatchHit(icon_score=score)
                if score > best_score:
                    best_score = score

        if best_score < CATCH_ICON_THRESHOLD:
            return None
        return CatchHit(icon_score=best_score)


class TongsVision(ToolCatchVision):
    """Tidal-flat tongs (`赶海`) yellow prompt detector."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "exploration"):
        super().__init__("tongs_catch_icon.png", image_root=image_root)


class BugNetVision(ToolCatchVision):
    """Bug net (`捕虫`) yellow prompt detector."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "exploration"):
        super().__init__("bug_catch_icon.png", image_root=image_root)
