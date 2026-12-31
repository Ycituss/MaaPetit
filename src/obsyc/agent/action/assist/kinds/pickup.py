"""Presses the interact key at the `[F]` prompts that the player chose."""
from __future__ import annotations

from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.action.assist.pickup_prompt import (
    HOLD_SECONDS, PICKUP_LABEL_HARVEST, PICKUP_LABEL_OPEN, PICKUP_LABEL_PICK, PICKUP_LABEL_SNOWBALL, PickupDetector, parse_pickup_keywords,
)
from obsyc.agent.mouse_guard import is_any_key_down

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist

MODES = {"tap": "点按拾取", "hold": "长按拾取", "step_forward": "向前一步拾取"}
STEP_SECONDS, SETTLE_SECONDS = 0.22, 0.06


class Pickup(Help):
    name, switch, counts = "pickup", "Obsyc_Assist_Pickup", ("pickups",)
    front, cooldown = 0.20, 0.24

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.detector = PickupDetector(horizontal_scale_fn=lambda: self.hands.capture_horizontal_scale)
        if not self.detector.ready:
            raise Missing("缺少自动拾取识别模板（resource/image/exploration/），自动拾取将跳过。")
        chosen = self.hands.settings("Obsyc_Assist_PickupFilter")
        mode = str(chosen.get("mode", "tap")).strip().lower()
        self.mode = mode if mode in MODES else "tap"
        # Older settings say what to skip instead.
        snowball = chosen.get("allow_snowball", False) if "allow_snowball" in chosen else not chosen.get("skip_snowball", True)
        labels = tuple(label for label, wanted in (
            (PICKUP_LABEL_PICK, chosen.get("allow_pick", True)), (PICKUP_LABEL_HARVEST, chosen.get("allow_harvest", False)),
            (PICKUP_LABEL_SNOWBALL, snowball), (PICKUP_LABEL_OPEN, chosen.get("allow_open", False)),
        ) if wanted)
        extra = parse_pickup_keywords(chosen.get("whitelist", ""))
        self.detector.configure_filter(exact_labels=labels, blacklist=parse_pickup_keywords(chosen.get("blacklist", "")), extra_whitelist=extra)
        if not labels and not extra:
            raise Missing("自动拾取未启用任何子开关或自定义白名单，将跳过。")
        self.said = f"自动拾取（{'，'.join(self._notes())}）"
        self.pickups = 0

    def _notes(self) -> list[str]:
        def few(words: tuple[str, ...]) -> str:
            return "/".join(words[:3]) + ("…" if len(words) > 3 else "")

        labels = self.detector.exact_labels
        notes = [MODES[self.mode], f"[F] {'/'.join(labels)}" if labels else "仅自定义白名单"]
        if self.detector.blacklist:
            notes.append(f"排除：{few(self.detector.blacklist)}")
        if self.detector.extra_whitelist:
            notes.append(f"补充：{few(self.detector.extra_whitelist)}")
        return notes

    def look(self, seen: Picture) -> Look:
        hit = None if self.assist.talk.hides(seen) else self.detector.detect(seen.frame, runtime=self.hands)
        if hit is None or not seen.usable or not self.press():
            return Look.NOTHING
        self.pickups += 1
        self.tell(self.pickups, 20, f"自动拾取已触发 {self.pickups} 次（{hit.label} / {hit.kind}）。")
        return Look.ACTED

    def press(self) -> bool:
        hands, window = self.hands, self.hands.window
        key = hands.game_keys.get("interact")
        if self.mode == "tap":
            return hands.tap(key)
        pressed = hands.hold(key, HOLD_SECONDS)
        if self.mode == "hold" or not pressed or hands.stopped or not window.foreground():
            return pressed
        forward = hands.game_keys.get("forward")
        if forward.kind != "key" or is_any_key_down((forward.code,)) is False:  # not when the player walks already
            hands.hold(forward, STEP_SECONDS)
        if not hands.stopped and window.foreground():
            hands.pause(SETTLE_SECONDS)
            if not hands.stopped and window.foreground():
                hands.hold(key, HOLD_SECONDS)
        return True
