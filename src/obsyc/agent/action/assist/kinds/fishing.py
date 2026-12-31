"""Reels in when a fish bites, and writes down what it was."""
from __future__ import annotations

from functools import cached_property
import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.client_events import confirmed, trace_now
from obsyc.agent.coastal_vision import CoastalVision, detect_runtime_reticle
from obsyc.agent.fishing_vision import (
    FishingVision, ReelResult, inspect_catch_toast_rarity, recognize_catch_info, run_reel_loop, wait_for_catch_dialogue_settle,
)
from obsyc.agent.game_view import DisplayProfile
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import TaskStopped

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist


class Fishing(Help):
    """The player casts, also with the game behind other windows. Reeling in takes until the fish is there, up to 45 seconds."""

    name, switch, counts = "fishing", "Obsyc_Assist_Fishing", ("reels",)
    front, behind, cooldown = 0.10, 0.40, 0.80
    hush = 0.0  # a dialogue that has just closed may have been about the last catch
    leaves = Gap.ANEW  # a dialogue may follow that is about the catch

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        hands = self.hands
        self.vision = hands.fishing_vision = FishingVision(
            fullscreen=hands.display_profile == DisplayProfile.FULLSCREEN, horizontal_scale_fn=lambda: hands.capture_horizontal_scale)
        if not self.vision.bite_ready:
            raise Missing("缺少咬钩图标模板（resource/image/fishing/bite_icon.png），自动提竿将跳过。")
        behind = "" if hands.window.capture_requires_foreground else "，支持后台收线"
        self.said = f"自动提竿（咬钩自动收线 + 红线点按防断线{behind}）"
        self.reels = 0

    def look(self, seen: Picture) -> Look:
        """Not while the player eats, for the key would do nothing. But a bite goes before a meal: with the line in the water nobody
        can eat, and the fish would be gone."""
        if self.assist.strength.blocked or self.vision.detect_assist_bite(seen.frame, tab_visible=seen.tab_visible) is None:
            return Look.NOTHING
        self.reels += 1
        self._write_down(self._reel_in(), seen.frame)
        return Look.TOOK_OVER

    @cached_property
    def _reticle(self) -> CoastalVision | None:
        """Shows that the line is in again. Its pictures are read at the first fish."""
        try:
            reticle = CoastalVision()
            return reticle if reticle.reticle_ready else None
        except TaskStopped:
            raise
        except Exception:
            return None

    def _reel_in(self) -> ReelResult:
        hands, reticle, detector = self.hands, self._reticle, self.assist.talk.detector
        return run_reel_loop(
            hands.window, self.vision, capture_frame=hands.take_picture, sleep_fn=hands.pause, is_stopped=lambda: hands.stopped,
            now_fn=wall_time.monotonic, detect_dialogue=detector.detect if detector.ready else None,
            detect_reticle=None if reticle is None else lambda frame: detect_runtime_reticle(reticle, hands, frame),
            reel_timeout=45.0, allow_background=not hands.window.capture_requires_foreground, horizontal_scale=hands.capture_horizontal_scale)

    def _write_down(self, result: ReelResult, before: Frame) -> None:
        harvest, behind = self.assist.harvest, bool(result.used_background)
        # The one that shows the UID best
        frame = next((frame for frame in (*result.catch_toast_frames[:1], result.dialogue_frame) if frame is not None), before)
        harvest.record_assist_fishing_reel(used_background=behind)
        name, radiant = None, False
        if result.outcome in ("caught", "new_catch"):
            started = trace_now()
            name, radiant, looks_new, rarity = self._what_was_it(result)
            # The game shows the same dialogue for a radiant one of a kind that the player has already.
            is_new = result.outcome == "new_catch" and (not radiant or looks_new)
            harvest.record_assist_fishing_catch(
                self.hands, timing=confirmed(started), probe_frame=frame, caught_name=name, rarity=rarity, is_radiant=radiant, is_new=is_new,
                red_events=result.red_events, used_background=behind, now=wall_time.monotonic())
        else:
            harvest.record_assist_fishing_uncaught_reel(
                self.hands, probe_frame=frame, used_background=behind, timed_out=result.outcome in ("timeout", "focus_lost"))
        what = f"{name or ''}{'【焕彩】' if radiant else ''}"
        self.hands.log(
            f"自动提竿第 {self.reels} 次完成（{what + '，' if what else ''}状态：{result.outcome}，红线控线 {result.red_events} 次"
            f"{'，后台收线' if behind else ''}）。", detail=True)

    def _what_was_it(self, result: ReelResult) -> tuple[str | None, bool, bool, str | None]:
        """Its name, whether it is radiant, whether the game calls it new, and how rare it is."""
        hands, detector, rarity = self.hands, self.assist.talk.detector, None
        try:
            rarity, _ = inspect_catch_toast_rarity(result.catch_toast_frames, horizontal_scale=hands.capture_horizontal_scale)
            dialogue = result.dialogue_frame
            if result.outcome == "new_catch" and dialogue is not None and detector.ready:
                dialogue, _ = wait_for_catch_dialogue_settle(hands, detector.detect, dialogue)
            info = recognize_catch_info(hands, dialogue_frame=dialogue, toast_frames=result.catch_toast_frames, live_fallback=False)
            return info.name, info.is_radiant, bool(info.has_new_cue), rarity
        except TaskStopped:
            raise
        except Exception:
            return None, False, False, rarity
