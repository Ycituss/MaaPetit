"""Finding pictures of the game's UI, cut out at 1280x720, on captures the window's shape squeezes.

Every capture is brought to 1280x720. An ultrawide window leaves its UI narrower than the templates on
it, a 16:10 one flatter. ``TemplateDetector`` fits templates, their masks and the regions they are
looked for in to that squeeze, so a detector only names what it looks for, as measured at 1280x720.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np

from obsyc.agent.game_view import hud_roi, panel_roi, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.vision import anisotropic_scale, read_image
from obsyc.paths import app_root

IMAGES = app_root() / "resource" / "image"

type Roi = tuple[int, int, int, int]


@dataclass(frozen=True)
class TemplateHit:
    """Something found on a picture, and where to click for it."""

    kind: str
    click_point: tuple[int, int]
    primary_score: float
    secondary_score: float


def read_template(name: str, flags: int = cv2.IMREAD_GRAYSCALE) -> Frame | None:
    """The template ``name`` (``cooking/cook_start_btn``), grey unless ``flags`` says otherwise. None
    when the file is missing, which a detector reports as not being ready."""
    return read_image(IMAGES / f"{name}.png", flags)


def read_templates(*names: str) -> tuple[Frame, ...]:
    """Those of the templates that are there, grey: one UI element in several languages or states."""
    return tuple(template for name in names if (template := read_template(name)) is not None)


def best_match(crop: Frame, template: Frame, mask: Frame | None = None) -> tuple[float, int, int]:
    """The best score of ``template`` in ``crop`` and its place; 0 when it does not fit in."""
    if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
        return (0.0, 0, 0)
    if mask is not None:
        res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    else:
        res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    return (float(max_val), int(max_loc[0]), int(max_loc[1]))


def match_scores(crop: Frame, template: Frame) -> tuple[float, float, int, int]:
    """How near the colours are, how near the shape is, and where: at the best place of ``template`` in ``crop`` by its shape.
    All 0 when it does not fit in."""
    if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
        return (0.0, 0.0, 0, 0)
    cc_map = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
    lx, ly = int(cc_loc[0]), int(cc_loc[1])
    patch = crop[ly : ly + template.shape[0], lx : lx + template.shape[1]]
    sq_val = float(cv2.matchTemplate(patch, template, cv2.TM_SQDIFF_NORMED)[0, 0])
    return (1.0 - sq_val, float(cc_val), lx, ly)


def fit_template(template: Frame, sx: float, sy: float) -> Frame:
    """``template`` as wide and high as a window squeezed by ``sx`` and ``sy`` shows it."""
    return anisotropic_scale(template, scale_x=sx, scale_y=sy)


def fit_mask(mask: Frame, sx: float, sy: float) -> Frame:
    """The mask of a template, resized in lockstep with it.

    `cv2.matchTemplate(..., mask=...)` requires the mask and template to have exactly
    the same size. Nearest-neighbour keeps the mask binary instead of producing the
    intermediate greys `INTER_AREA` would introduce.
    """
    width, height = max(1, round(mask.shape[1] * sx)), max(1, round(mask.shape[0] * sy))
    return np.ascontiguousarray(cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST))


class TemplateDetector:
    """What every detector of UI templates needs to know about the window.

    The squeeze changes with the window, so it is asked for on every use (``horizontal_scale_fn``,
    ``vertical_scale_fn``); without them the pictures are taken as 16:9. Detectors of one screen can be
    combined into one class (``cooking.vision.CookingVision``)."""

    def __init__(
        self,
        *,
        horizontal_scale_fn: Callable[[], float] | None = None,
        vertical_scale_fn: Callable[[], float] | None = None,
    ):
        self._horizontal_scale_fn = horizontal_scale_fn
        self._vertical_scale_fn = vertical_scale_fn
        self._fitted: dict[tuple[int, float, float], object] = {}

    def horizontal_scale(self) -> float:
        """Ultrawide horizontal squeeze of the frames this detector is fed."""
        if self._horizontal_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.4, float(self._horizontal_scale_fn())))
        except Exception:
            return 1.0

    def vertical_scale(self) -> float:
        """16:10 vertical squeeze of the frames this detector is fed."""
        if self._vertical_scale_fn is None:
            return 1.0
        try:
            return min(1.0, max(0.5, float(self._vertical_scale_fn())))
        except Exception:
            return 1.0

    def _at_squeeze[T](self, templates: T, fit: Callable[[T, float, float], T]) -> T:
        """``templates`` as ``fit`` makes them for the current squeeze, once for every squeeze seen;
        themselves on a 16:9 picture. They are known by their identity: the detector has to keep them."""
        sx, sy = self.horizontal_scale(), self.vertical_scale()
        if sx >= 0.999 and sy >= 0.999:
            return templates
        key = (id(templates), sx, sy)
        if key not in self._fitted:
            self._fitted[key] = fit(templates, sx, sy)
        return cast(T, self._fitted[key])

    def _scaled(self, template: Frame) -> Frame:
        """``template`` at the current squeeze."""
        return self._at_squeeze(template, fit_template)

    def _vertical_union_roi(self, roi: Roi, *, anchors: tuple[int, ...]) -> Roi:
        """Widen a ROI vertically on 16:10 frames to cover its candidate vertical anchors."""
        sy = self.vertical_scale()
        if sy >= 0.999:
            return roi
        x, y, w, h = roi
        top = y
        bottom = y + h
        for anchor_y in anchors:
            _, ay, _, ah = scale_vertical_roi(roi, sy, anchor_y=anchor_y, pad_y=2)
            top = min(top, ay)
            bottom = max(bottom, ay + ah)
        top = max(0, min(719, top))
        bottom = max(top + 1, min(720, bottom))
        return (x, top, w, bottom - top)

    def panel_roi(self, roi: Roi, *, vertical_anchors: tuple[int, ...] = ()) -> Roi:
        """Map a 1280x720 centred-panel ROI onto the squeezed frame."""
        mapped = panel_roi(roi, self.horizontal_scale())
        return self._vertical_union_roi(mapped, anchors=vertical_anchors) if vertical_anchors else mapped

    def hud_roi(self, roi: Roi, *, vertical_anchors: tuple[int, ...] = ()) -> Roi:
        """Map a 1280x720 edge-anchored HUD ROI onto the squeezed frame."""
        mapped = hud_roi(roi, self.horizontal_scale())
        return self._vertical_union_roi(mapped, anchors=vertical_anchors) if vertical_anchors else mapped
