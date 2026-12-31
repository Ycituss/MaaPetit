"""View-scoped bookkeeping for independent cast-aim online learning.

The calibration diagnostic measures a screen-space map, while routine casts
happen in every camera direction around the player.  Absolute reticle
coordinates and per-cast mouse correction ratios are not interchangeable once
the camera yaw changes.  Keep a lightweight direction key (eight sectors from
the player centre to the fish) so a value learned on one side of the camera is
never loaded as the baseline for another side.

This module deliberately has no image-processing dependency.  The sector is
the direction of the already-detected fish shadow, not a claim about terrain,
water depth, or the camera's compass heading.
"""

from __future__ import annotations

import math


# Angle is measured clockwise from screen-right, using the image's +y downward
# convention.  Labels describe the side on which the fish appears.
VIEW_SECTORS = (
    "right",
    "down_right",
    "down",
    "down_left",
    "left",
    "up_left",
    "up",
    "up_right",
)
# Fishing shadows and calibration coordinates are expressed in the normalized
# 1280x720 reference frame even when the physical capture (content_size) is
# larger.  Keep the angular geometry in that one frame; only cache filenames
# are allowed to vary with the actual capture dimensions.
REFERENCE_VIEW_WIDTH = 1280.0
REFERENCE_VIEW_HEIGHT = 720.0
REFERENCE_PIVOT_X = REFERENCE_VIEW_WIDTH * 0.5
REFERENCE_PIVOT_Y = REFERENCE_VIEW_HEIGHT * (420.0 / 720.0)
REFERENCE_DEADZONE_PX = max(24.0, REFERENCE_VIEW_HEIGHT * 0.09)
VIEW_SECTOR_LABELS_ZH = {
    "right": "右",
    "down_right": "右下",
    "down": "下",
    "down_left": "左下",
    "left": "左",
    "up_left": "左上",
    "up": "上",
    "up_right": "右上",
}


def view_sector_for_target(
    target_x: float,
    target_y: float,
    content_size: tuple[int, int],
    *,
    deadzone_ratio: float = 0.09,
) -> str | None:
    """Return the camera-view learning bucket for a fish near screen centre.

    ``target_x``/``target_y`` are normalized-frame coordinates.  The player
    pivot, angular directions and centre dead-zone therefore always use the
    calibration's 1280x720 reference geometry, regardless of the actual capture
    resolution.  ``content_size`` is still accepted for the caller's geometry
    validation, but must not change the sector for the same normalized point.
    A target inside the small centre dead-zone has no reliable direction and
    keeps using the unscoped calibration value.
    """
    width, height = content_size
    if width <= 0 or height <= 0:
        return None
    if not (math.isfinite(target_x) and math.isfinite(target_y)):
        return None
    dx = float(target_x) - REFERENCE_PIVOT_X
    dy = float(target_y) - REFERENCE_PIVOT_Y
    # The reference dead-zone is 64.8px; callers may only enlarge it for their
    # own normalized geometry, never scale it with the physical capture.
    deadzone = max(
        REFERENCE_DEADZONE_PX,
        REFERENCE_VIEW_HEIGHT * deadzone_ratio,
    )
    if math.hypot(dx, dy) < deadzone:
        return None
    angle = math.degrees(math.atan2(dy, dx)) % 360.0
    return VIEW_SECTORS[int(((angle + 22.5) % 360.0) // 45.0)]


def view_gain_filename(
    mode: str,
    content_size: tuple[int, int],
    sector: str,
) -> str:
    """Name a per-view gain file; ``clear_cast_aim_files`` mirrors this format."""
    if sector not in VIEW_SECTORS:
        raise ValueError(f"Unsupported cast-aim view sector: {sector}")
    width, height = content_size
    return f"view-{mode}-{int(width)}x{int(height)}-{sector}.json"
