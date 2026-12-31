from __future__ import annotations
from typing import TypedDict
from obsyc.agent.img_types import Frame

class FishingContourOptions(TypedDict):
    pier_mask: Frame | None
    desired_offset_px: float
    pier_extra_pad_px: float
    allow_pier_only: bool
    lookahead_px: float
    preview_px: float

def fishing_contour_options(
    pier_mask: Frame | None, *, offset: float = 45.0, unified: bool = True, bumped: bool = False,
) -> FishingContourOptions:
    """Both coastal tasks trace the same open-water drop-off, including pier clearance."""
    return {
        "pier_mask": pier_mask,
        "desired_offset_px": max(55.0, offset) + (65.0 if bumped else 0.0),
        "pier_extra_pad_px": 52.0 if unified else 16.0,
        "allow_pier_only": unified,
        "lookahead_px": 135.0 if unified and pier_mask is not None else 165.0,
        "preview_px": 280.0,
    }
