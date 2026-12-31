"""Shared immutable template preparation; keys include file revision and parameters."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.performance import count, measure


@dataclass(frozen=True)
class Template:
    image: Frame
    mask: Frame | None


def read_image(path, flags=cv2.IMREAD_COLOR):
    """Read through Python's filesystem API so Windows Unicode paths work."""
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(encoded, flags) if encoded.size else None
    except (OSError, ValueError, cv2.error):
        return None


@lru_cache(maxsize=64)
def _decode(path, revision, grayscale):
    del revision  # Part of the key: replacing a file invalidates its cached pixels.
    with measure("template.decode"):
        count("template.decodes")
        image = read_image(path, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("任务图像资源缺失。")
        image.setflags(write=False)
        return image


@lru_cache(maxsize=128)
def _prepare(path, revision, scale, scale_x, gray, color, grayscale):
    with measure("template.prepare"):
        count("template.preparations")
        image = _decode(path, revision, grayscale)
        mask = None
        if not grayscale:
            if image.ndim != 3:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.shape[2] == 4:
                mask = (image[:, :, 3] > 128).astype(np.uint8)*255
            image = image[:, :, :3]
        if scale != 1 or scale_x != 1:
            height, width = image.shape[:2]
            target = (max(1, round(width * scale * scale_x)), max(1, round(height * scale)))
            image = cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.resize(mask, target, interpolation=cv2.INTER_NEAREST)
        if color:
            image = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
                                np.array(color[0]), np.array(color[1]))
        elif gray:
            image = cv2.threshold(image if grayscale else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                  gray[0], gray[1], cv2.THRESH_BINARY)[1]
        if color or gray:
            x, y, width, height = cv2.boundingRect(image)
            image = image[y:y+height, x:x+width]
            if mask is not None:
                mask = mask[y:y+height, x:x+width]
        image.setflags(write=False)
        if mask is not None:
            mask.setflags(write=False)
        return Template(image, mask)


def prepared_template(path, *, scale=1, scale_x=1, gray=None, color=None, grayscale=False):
    """Prepare a template for matching.

    `scale` is uniform, `scale_x` only stretches/squeezes the horizontal axis. Ultrawide
    captures are normalized by squeezing the full frame width into 1280, which leaves UI
    glyphs `horizontal_scale < 1` narrower than the 16:9 templates, so `scale_x` restores
    their proportions before matching.
    """
    path = Path(path)
    count("template.requests")
    stat = path.stat()
    return _prepare(str(path), (stat.st_mtime_ns, stat.st_size), scale, scale_x,
                    tuple(gray) if gray else None,
                    tuple(tuple(bound) for bound in color) if color else None, grayscale)


def clear_template_cache():
    _prepare.cache_clear()
    _decode.cache_clear()


def anisotropic_scale(
    image: Frame,
    scale: float = 1.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Frame:
    """Resize a template by `scale` on both axes, `scale_x` horizontally, and `scale_y` vertically.

    Used to bake ultrawide horizontal squeeze (`scale_x < 1`) or 16:10 vertical squeeze
    (`scale_y < 1`) into 1280x720-calibrated templates.
    """
    if abs(scale - 1.0) < 1e-6 and abs(scale_x - 1.0) < 1e-6 and abs(scale_y - 1.0) < 1e-6:
        return image
    height, width = image.shape[:2]
    target = (
        max(1, round(width * scale * scale_x)),
        max(1, round(height * scale * scale_y)),
    )
    if target == (width, height):
        return image
    interpolation = (
        cv2.INTER_AREA
        if scale < 1.0 or scale_x < 1.0 or scale_y < 1.0
        else cv2.INTER_CUBIC
    )
    return np.ascontiguousarray(cv2.resize(image, target, interpolation=interpolation))
