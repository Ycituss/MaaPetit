"""The world with nothing over it, where the player can walk: the only screen with the row of buttons at the top right.

It is known by their names. Two other things look as good and are not:

- the pictures of the buttons, and of the tools at the lower right: they are still there behind a dialog that blurs the world,
  where nobody can walk;
- the hint 显示鼠标 at the lower left: cutscenes show it as well.

The names are white, on whatever the camera sees. On snow OCR misses many of them, unless it is given them larger.
"""

from __future__ import annotations

from obsyc.agent import video_annotations
from obsyc.agent.game_view import hud_roi, scale_vertical_roi
from obsyc.agent.img_types import Frame
from obsyc.agent.shared.screen_text import Read, folded, middle
from obsyc.agent.template_detector import Roi

# From the left to the right; which of them there are depends on where the player is. Then what other languages call some. Not
# 星球建设, which stands there as well: the shop has a shelf of that name, with its title in the same place.
NAMES = ("活动中心", "星海唤舟", "星湾", "络米足迹", "背包", "街市导览", "ルミートレイル", "バッグ", "Footprints", "Backpack")
NAMES_ROI = (810, 0, 470, 120)


def world_buttons(picture: Frame | None, scales: tuple[float, float], read: Read) -> dict[str, tuple[int, int] | None]:
    """The buttons whose names were read, each with the middle of its name; none of them on any other screen. The place is None
    when the name was read in one line with the next: nobody knows where in it it stands."""
    if picture is None:
        return {}
    place = scale_vertical_roi(hud_roi(NAMES_ROI, scales[0]), scales[1], anchor_y=0)
    found: dict[str, tuple[int, int] | None] = {}
    marks: list[tuple[Roi, float]] = []
    # The picture is squeezed: what reads undoes the width of ultrawide screens itself, not the height of 16:10.
    for line in read(picture, place, zoom=2.0, width_scale=scales[1], min_score=0.3):
        said = folded(line.text)
        names = [name for name in NAMES if folded(name) in said]
        found |= {name: middle(line) if said == folded(name) else None for name in names}
        if names and line.box:
            marks.append((line.box, line.score))
    video_annotations.publish_frame_boxes(
        picture, [box for box, _ in marks], label=video_annotations.Label.HUD, scores=[score for _, score in marks])
    return found


def shows_world(picture: Frame | None, scales: tuple[float, float], read: Read) -> bool:
    """Whether the player is in the world and nothing is open."""
    return bool(world_buttons(picture, scales, read))
