"""Return from a chase on the shoal without using the map or replaying key timings."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from obsyc.agent.beachcombing.navigation import sunset_sand_hint
from obsyc.agent.beachcombing_ai import SEG_BEACH_SAND, SEG_DEEP_OCEAN, SEG_SHALLOW_SHOAL
from obsyc.agent.img_types import Frame


@dataclass
class SandReturn:
    """Only count raw terrain on fresh frames. A boundary frame retains the last confirmed state."""

    shallow_frames: int = 0
    dry_frames: int = 0
    returning: bool = False
    after_chase: bool = False
    align_turns: int = 0
    turns: int = 0
    started: float | None = None

    @property
    def pending(self) -> bool:
        return self.after_chase or self.returning or self.align_turns > 0

    def finish_chase(self) -> None:
        # Verify the ground once pitch has been restored. An animal or yellow
        # prompt on the next frame must not override this check.
        self.after_chase = not self.returning
        self.shallow_frames = self.dry_frames = 0

    def observe(self, seg: Frame | None, *, feet_y: int = 144) -> None:
        if seg is None or seg.shape != (192, 320) or not 14 <= feet_y <= 178:
            self.shallow_frames = self.dry_frames = 0
            return
        # Cloaks and cast shadows can cover almost the entire centre. Only
        # substitute the two adjacent strips if both agree on dry sand.
        strip = seg[feet_y - 14:feet_y + 14]
        feet = strip[:, 128:192]
        shallow = np.mean(feet == SEG_SHALLOW_SHOAL) > 0.55
        dry = np.mean(feet == SEG_BEACH_SAND) > 0.60
        if not dry and np.mean((feet == SEG_SHALLOW_SHOAL) | (feet == SEG_DEEP_OCEAN)) < 0.20:
            left = strip[:, 110:135]
            right = strip[:, 185:210]
            dry = min(np.mean(left == SEG_BEACH_SAND), np.mean(right == SEG_BEACH_SAND)) > 0.60
        self.shallow_frames = min(3, self.shallow_frames + 1) if shallow else 0
        self.dry_frames = min(3, self.dry_frames + 1) if dry else 0
        if self.shallow_frames == 3:
            self.returning = True
            self.after_chase = False
            self.align_turns = 0
        elif self.dry_frames == 3:
            self.returning = self.after_chase = False
            self.turns = 0
            self.started = None


def rejoin_yaw(seg: Frame, patrol_dir: str, *, ocean_mask: Frame | None = None) -> float:
    """Turn on dry ground until open water lies on the locked side, clear of the walking lane."""
    water = (seg == SEG_SHALLOW_SHOAL) | (seg == SEG_DEEP_OCEAN)
    if ocean_mask is not None and ocean_mask.size:
        water |= cv2.resize(ocean_mask, (320, 192), interpolation=cv2.INTER_NEAREST) > 0
    # Mirror CCW so that water belongs on the left in both cases.
    sign = 1.0 if patrol_dir == "cw" else -1.0
    if sign < 0:
        water = water[:, ::-1]
    left = float(np.mean(water[79:138, 30:127]))
    right = float(np.mean(water[79:138, 193:290]))
    ahead = float(np.mean(water[82:114, 133:187]))
    if left > 0.14 and left > right + 0.08 and right < 0.45 and ahead < 0.52:
        return 0.0
    if ahead >= 0.52 and left >= right - 0.15:
        return sign * 18.0
    # When facing inland or against the loop, rotate via the dry side.
    return -sign * 24.0


def sand_return_keys(
    seg: Frame | None,
    *,
    ocean_mask: Frame | None,
    pier_mask: Frame | None,
    reef_boxes: Sequence[tuple[float, float, float, float]],
    patrol_dir: str | None,
    frame: Frame | None = None,
) -> tuple[str, ...]:
    """Select one short, clear sandward step. An empty tuple requests a new view."""
    if seg is None or seg.shape != (192, 320):
        return ()
    blocked = seg == SEG_DEEP_OCEAN
    for mask in (ocean_mask, pier_mask):
        if mask is not None and mask.size:
            blocked |= cv2.resize(mask, (320, 192), interpolation=cv2.INTER_NEAREST) > 0
    for x1, y1, x2, y2 in reef_boxes:
        blocked[max(0, int(y1 / 3.75) - 3):int(y2 / 3.75) + 4, max(0, int(x1 / 4) - 5):int(x2 / 4) + 6] = True
    sand = (seg == SEG_BEACH_SAND) & ~blocked
    passable = sand | ((seg == SEG_SHALLOW_SHOAL) & ~blocked)
    landmark = sand
    if frame is not None:
        landmark = sand | (sunset_sand_hint(seg, frame) & ~blocked)
    # Keep the player out of the forward test. The lateral lanes reach down
    # alongside the boots, so a nearby beach can be reached without turning.
    lanes = [
        (("left",), (69, 116, 139, 160), (36, 102, 136, 161)),
        (("right",), (181, 116, 251, 160), (184, 102, 284, 161)),
        (("forward", "left"), (91, 93, 139, 138), (48, 65, 138, 128)),
        (("forward", "right"), (181, 93, 229, 138), (182, 65, 272, 128)),
        (("forward",), (118, 86, 202, 122), (110, 59, 210, 118)),
    ]
    inland = "left" if patrol_dir == "ccw" else "right" if patrol_dir == "cw" else None
    # A distant surf line can clip the forward lane. Take one short step only
    # with a broad beach ahead and clear ground on both sides of the player.
    shore = sand[28:82, 110:210]
    if (
        np.count_nonzero(np.mean(shore, axis=1) > 0.65) >= 12
        and not np.any(blocked[105:150, 115:205])
        and not np.any(np.mean(blocked[86:105, 118:202], axis=1) > 0.65)
        and min(np.mean(passable[105:150, 115:138]), np.mean(passable[105:150, 182:205])) >= 0.85
    ):
        return ("forward",)
    best_score = 0.0
    result: tuple[str, ...] = ()
    distant: tuple[str, ...] = ()
    distant_score = 0.0
    for keys, (x0, y0, x1, y1), (u0, v0, u1, v1) in lanes:
        obstacles = blocked[y0:y1, x0:x1]
        if np.mean(obstacles) > 0.035 or np.mean(passable[y0:y1, x0:x1]) < 0.55:
            continue
        # Even a thin railing can cross the entire lane.
        if np.any(np.mean(obstacles, axis=0) > 0.65) or np.any(np.mean(obstacles, axis=1) > 0.65):
            continue
        area = float(np.mean(sand[v0:v1, u0:u1]))
        if area < 0.12:
            # A pursuit can end on the outer seagrass shelf with the whole beach
            # above the near lanes. Use the distant strip for direction only.
            # The current step still has to clear every near-field check above.
            if np.mean(seg[y0:y1, x0:x1] == SEG_SHALLOW_SHOAL) < 0.55:
                continue
            lateral = "forward" not in keys
            if lateral:
                # Skirt a deep corner or rock along the shelf. Require an
                # unobstructed side and a wide strip of beach on that side.
                if (
                    np.any(obstacles) or np.mean(passable[y0:y1, x0:x1]) < 0.85
                    or np.any(np.mean(blocked[86:116, u0:u1], axis=1) > 0.85)
                ):
                    continue
            elif np.any(blocked[86:y0, x0:x1]):
                continue
            band = landmark[18:81, u0:u1]
            if np.count_nonzero(band) >= 600 and np.count_nonzero(np.mean(band, axis=1) > 0.48) >= 6:
                # A reef or deep-water corner may cut off the centre but leave
                # an open diagonal. Prefer a straight approach when both work.
                score = float(np.mean(band)) + (0.0 if lateral else 2.0 if keys == ("forward",) else 1.0)
                if score > distant_score:
                    distant_score, distant = score, keys
            continue
        score = area + 0.6 * float(np.mean(sand[y0:y1, x0:x1]))
        if inland and inland in keys:
            score += 0.06
        if keys == ("forward",):
            score += 0.16
        if score > best_score:
            best_score, result = score, keys
    return result or distant
