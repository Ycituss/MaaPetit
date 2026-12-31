"""仅在地图引导的林区任务中使用。通过角色两侧的地表光流判断视角是否恢复。"""
from __future__ import annotations

import cv2
import numpy as np

from ..img_types import Frame
from . import Pulse


def visible_score(frame: Frame) -> float:
    """视角评分只衡量角色附近的遮挡，不能用来断定树龄或是否命中。"""
    h, s, _ = cv2.split(cv2.cvtColor(frame[322:470, 585:695], cv2.COLOR_BGR2HSV))
    return 1. - float(((h > 24) & (h < 100) & (s > 38)).mean())


def look_while_walking(steps: tuple[Pulse, ...]) -> tuple[Pulse, ...]:
    """遮挡时在路途中短暂调整俯仰，保持水平朝向，抵达前恢复原角度。"""
    if sum(p.duration_ms for p in steps) < 360 or len(steps) < 3 or any(p.dx or p.dy for p in steps):
        return steps
    first, last = steps[0], steps[-1]
    tilt = min(48, first.duration_ms // 2, last.duration_ms // 2)
    return (Pulse(first.right_ms, first.forward_ms, 0, tilt, first.duration_ms), *steps[1:-1],
            Pulse(last.right_ms, last.forward_ms, 0, -tilt, last.duration_ms))


class SceneTrack:
    """跟踪角色两侧树干及地表角点。剔除固定界面和角色动画，再用往返光流排除误配。"""

    def __init__(self, frame: Frame):
        view = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        self.gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(self.gray)
        mask[78:295, 82:552] = 255
        mask[115:274, 267:373] = 0  # 角色
        mask[:120, :190] = 0
        mask[166:, :164] = 0       # 到账提示
        mask[173:, 396:] = 0       # 交互、体力与工具栏
        # 低饱和树干、棕色树干和地面优先。树叶本身会抖动，不能只跟踪一处树冠。
        hue, saturation, value = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2HSV))
        mask[(value < 15) | ((hue > 36) & (hue < 97) & (saturation > 100))] = 0
        self.points = cv2.goodFeaturesToTrack(self.gray, 128, .009, 7, mask=mask, blockSize=5)

    @property
    def usable(self) -> bool:
        return self.points is not None and len(self.points) >= 10

    def _vectors(self, current: SceneTrack) -> tuple[Frame, Frame] | None:
        if not self.usable or not current.usable:
            return None
        a = self.points
        b, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, current.gray, a, np.empty_like(a), winSize=(21, 21), maxLevel=3)
        if b is None or ok is None:
            return None
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(current.gray, self.gray, b, np.empty_like(b),
                                                   winSize=(21, 21), maxLevel=3)
        if back is None or reverse is None:
            return None
        valid = ((ok[:, 0] > 0) & (reverse[:, 0] > 0)
                 & (np.linalg.norm((back-a)[:, 0], axis=1) <= 1.6))
        if np.count_nonzero(valid) < max(8, len(a) * .22):
            return None
        return a[valid, 0], (a-b)[valid, 0]

    def restored(self, current: SceneTrack) -> bool:
        """角色未移动时，两侧背景都应回到原位；画面变化过大时拒绝继续转向。"""
        pair = self._vectors(current)
        if pair is None:
            return False
        points, shifts = pair
        for mask in (points[:, 0] < 265, points[:, 0] > 375):
            if mask.sum() < 4 or np.median(np.linalg.norm(shifts[mask], axis=1)) > 3:
                return False
        return True

    def pitch_response(self, current: SceneTrack) -> float | None:
        """两侧背景须同向移动。用位移大小判断俯仰限位，不把树叶抖动当成镜头响应。"""
        pair = self._vectors(current)
        if pair is None:
            return None
        points, shifts = pair
        sides = (shifts[points[:, 0] < 265], shifts[points[:, 0] > 375])
        if min(map(len, sides)) < 5:
            return None
        left, right = (np.median(side, axis=0) for side in sides)
        dy = float((left[1] + right[1]) / 2)
        if (abs(left[1] - right[1]) > max(1.4, abs(dy)*.55)
                or abs(left[0] + right[0]) > max(3., abs(dy))):
            return None
        return dy

    def unchanged(self, current: SceneTrack) -> bool:
        """排除角色和通知区域，只有两侧同时静止才允许等一个迟到的帧。"""
        delta = cv2.absdiff(self.gray, current.gray)
        return all(float(np.mean(band > 12)) < .04 for band in (
            delta[120:265, 165:262], delta[80:170, 382:530]))
