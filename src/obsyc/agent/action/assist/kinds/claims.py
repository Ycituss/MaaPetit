"""Claims the rewards of the footprints and the album when the player opens them. The page stays open."""
from __future__ import annotations

from abc import abstractmethod
import time as wall_time
from typing import TYPE_CHECKING, Any, ClassVar

from obsyc.agent import claim_assist
from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.img_types import Frame

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist

type Badges = list[tuple[int, int]]


class _Pages:
    """What the two have in common: one search for gift badges on a picture."""

    def __init__(self, assist: Assist) -> None:
        hands = assist.hands
        self.vision = claim_assist.CollectionAssistVision(horizontal_scale_fn=lambda: hands.capture_horizontal_scale)
        self.talk = assist.talk
        self.claims: list[_Claim] = []
        self.seen: Picture | None = None
        self.badges: Badges | None = None

    def look(self, seen: Picture) -> Badges | None:
        """None when no such page can be open."""
        if self.seen is not seen:
            self.seen, self.badges = seen, None
            if not self.talk.open and seen.usable and seen.tab_visible is not True:
                self.badges = self.vision.scan_gift_badges(seen.frame)
            elif seen.tab_visible is True:  # back in the world: the next visit is a new one
                for claim in self.claims:
                    claim.wrong_page = claim.empty_page = None
        return self.badges


class _Claim(Help):
    front, cooldown = 0.60, 1.60
    hush, sees_all = None, True  # ``_Pages`` says when
    HEADER: ClassVar[tuple[int, int, int, int]]
    BODY: ClassVar[tuple[int, int, int, int]]

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        self.pages = assist.shared(_Pages, lambda: _Pages(assist))
        self.vision = self.pages.vision
        if not self.vision.ready:
            raise Missing("缺少橙色礼物角标模板（resource/image/ui/gift_badge.png），足迹手册/万象收藏自动领取将跳过。")
        self.pages.claims.append(self)
        self.claimed = 0
        # How it looked when there was nothing to do here: another page, or one with nothing left to claim
        self.wrong_page: Frame | None = None
        self.empty_page: Frame | None = None
        self.player_left = False

    def counted(self) -> dict[str, float]:
        return {name: self.claimed for name in self.counts}

    def look(self, seen: Picture) -> Look:
        badges = self.pages.look(seen)
        if badges is None or not seen.usable or not self.has_cue(seen, badges):
            return Look.NOTHING
        header, body = self.vision.header_signature(seen.frame, self.HEADER), self.vision.header_signature(seen.frame, self.BODY)
        if self._still(self.wrong_page, header) or self._still(self.empty_page, body):
            return Look.NOTHING
        page = self.which(seen.frame)
        if page is None:
            self.wrong_page = header
            return Look.NOTHING
        self.wrong_page, self.player_left = None, False
        got = self.claim(page)
        if got:
            self.empty_page = None
            self.claimed += got
            self.hands.log(self.what_it_got(got), detail=True)
            return Look.TOOK_OVER
        if not self.player_left and not self._leaves():
            self.empty_page = self.as_it_looks_now(body)
        return Look.IN_VAIN

    def _still(self, before: Frame | None, now: Frame | None) -> bool:
        return before is not None and not self.vision.sig_changed(before, now)

    def _leaves(self) -> bool:
        """Asked all the way through a page. Once the player has left, nothing is known of what was not claimed."""
        if not self.hands.stopped and self.hands.window.foreground():
            return False
        self.player_left = True
        return True

    def _with(self, *also: str) -> dict[str, Any]:
        """What claiming a page does its work with."""
        hands = self.hands
        can = {"scroll_fn": hands.page_scroll, "swipe_fn": hands.page_swipe, "press_key_fn": hands.page_key, "now_fn": wall_time.monotonic}
        return {"capture_fn": hands.take_picture, "click_fn": hands.page_click, "sleep_fn": hands.pause, "is_stopped": self._leaves,
                **{name: can[name] for name in also}}

    @abstractmethod
    def has_cue(self, seen: Picture, badges: Badges) -> bool: ...

    @abstractmethod
    def which(self, frame: Frame) -> str | None: ...

    @abstractmethod
    def claim(self, page: str) -> int: ...

    @abstractmethod
    def what_it_got(self, got: int) -> str: ...

    def as_it_looks_now(self, body: Frame | None) -> Frame | None:
        return body


class Footprints(_Claim):
    name, switch, counts = "footprints", "Obsyc_Assist_Footprints", ("footprints_claims",)
    leaves = Gap.BUSY
    said = "足迹手册自动领取（打开足迹手册时自动领取常驻与每日绕圈奖励）"
    HEADER, BODY = claim_assist.FOOTPRINTS_HEADER_ROI, (40, 68, 1200, 632)
    daily = 0

    def has_cue(self, seen: Picture, badges: Badges) -> bool:
        return self.vision.has_footprints_cue(seen.frame, badges=badges, horizontal_scale=self.hands.capture_horizontal_scale)

    def which(self, frame: Frame) -> str | None:
        found = self.hands.find_text(claim_assist.FOOTPRINTS_HEADER_KEYWORDS, roi=claim_assist.FOOTPRINTS_HEADER_ROI, frame=frame)
        return "footprints" if found is not None else None

    def claim(self, page: str) -> int:
        lasting, self.daily = claim_assist.claim_footprints_current_page(
            self.hands, self.vision.badge_template, resident_mode=True, **self._with("scroll_fn", "swipe_fn", "now_fn"))
        return lasting + self.daily

    def what_it_got(self, got: int) -> str:
        parts = f"（常驻 {got - self.daily} 项，每日绕圈 {self.daily} 次）" if self.daily > 0 else ""
        return f"常驻足迹手册自动领取完成：本次领取 {got} 项{parts}（累计 {self.claimed} 项）。"


class Album(_Claim):
    name, switch, counts = "encyclopedia", "Obsyc_Assist_Encyclopedia", ("encyclopedia_claims",)
    said = "万象收藏自动领取（打开万象收藏或子页时自动领取橙色礼物角标奖励）"
    HEADER, BODY = (20, 15, 270, 75), claim_assist.BADGE_SCAN_ROI

    def has_cue(self, seen: Picture, badges: Badges) -> bool:
        return self.vision.has_encyclopedia_cue(seen.frame, badges=badges)

    def which(self, frame: Frame) -> str | None:
        hands = self.hands
        if claim_assist.is_encyclopedia_main_header(hands, frame):
            return "main"
        if claim_assist.is_encyclopedia_value_header(hands, frame):
            return "value"
        if hands.find_text(claim_assist.ENCYCLOPEDIA_CATEGORY_KEYWORDS, roi=claim_assist.ENCYCLOPEDIA_CATEGORY_HEADER_ROI, frame=frame) is None:
            return None
        if claim_assist.is_encyclopedia_bar_expanded(frame, hands.capture_horizontal_scale):
            return "category"
        return "category" if hands.find_text("收集度", roi=claim_assist.ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None else None

    def claim(self, page: str) -> int:
        hands, badge = self.hands, self.vision.badge_template
        if page == "main":
            return claim_assist.claim_encyclopedia_main_page(
                hands, badge, resident_mode=True, **self._with("scroll_fn", "swipe_fn", "press_key_fn", "now_fn"))
        if page == "value":
            return claim_assist.claim_encyclopedia_collection_value_page(hands, badge, return_to_main=False, **self._with("press_key_fn", "now_fn"))
        return claim_assist.claim_encyclopedia_category_page(hands, badge, return_to_main=False, **self._with("scroll_fn", "swipe_fn", "press_key_fn"))

    def what_it_got(self, got: int) -> str:
        return f"常驻万象收藏自动领取完成：本次领取 {got} 项收藏奖励（累计 {self.claimed} 项）。"

    def as_it_looks_now(self, body: Frame | None) -> Frame | None:
        """Claiming may have turned to another tab."""
        frame = self.hands.take_picture()
        return body if frame is None else self.vision.header_signature(frame, self.BODY)
