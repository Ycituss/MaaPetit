"""What follows ``开始烹饪``: the cutscene, the showcase of the dish and 获得物品, back to the cooking screen."""
from __future__ import annotations

from obsyc.agent.img_types import Frame
from obsyc.agent.shared.cutscene import CutsceneFollower, CutsceneStep

from obsyc.agent.cooking.vision import CookingVision

# Neutral empty-floor point on the 1280x720 cooking screen (between recipe grid x<=421 and
# quantity slider x>=650, below dish card y<=468, and below HQ modal buttons y<=613).
# Advances Stage 2 showcase & Stage 3 `点击屏幕继续` without ever risking closing the
# cooking menu the way a stray Esc press during fade-back does.
SAFE_CONTINUE_CLICK = (590, 660)


class CookingSkipController(CutsceneFollower):
    """Shared 3-stage cooking accelerator gated strictly on the cooking recipe screen.

    Stage 1 (`[Esc] 跳过 ⏭`) is ONLY allowed to trigger after the cooking main screen (`开始烹饪`)
    has been observed, or when the caller clicked it itself (``require_menu_gate=False``).

    Once Stage 1 fires from a verified cooking screen, Stage 2 spams Esc unconditionally across all
    outcome variants (normal proficiency, great success, cooking failure, level-up) until Stage 3
    (`获得物品`) appears for single-press dismissal, returning cleanly to the cooking menu.

    ``phase`` is ``idle``, ``stage2`` or ``reward_closing``."""

    def __init__(
        self,
        vision: CookingVision,
        *,
        require_menu_gate: bool = True,
        cook_menu_arm_window: float = 8.0,
        post_skip_window: float = 10.0,
        reward_close_window: float = 4.0,
        reward_fade_hold: float = 0.70,
        skip_cooldown: float = 0.18,
        stage2_cooldown: float = 0.06,
        stage2_bg_cooldown: float = 0.25,
        reward_cooldown: float = 0.40,
        max_reward_presses: int = 5,
    ):
        super().__init__(vision, require_menu_gate=require_menu_gate, menu_arm_window=cook_menu_arm_window,
                         post_skip_window=post_skip_window, skip_cooldown=skip_cooldown)
        self._vision = vision
        self.reward_close_window = reward_close_window
        self.reward_fade_hold = reward_fade_hold
        self.stage2_cooldown = stage2_cooldown
        self.stage2_bg_cooldown = stage2_bg_cooldown
        self.reward_cooldown = reward_cooldown
        self.max_reward_presses = max_reward_presses
        self._reward_fade_since: float | None = None

    def _disarm_sequence(self) -> None:
        super()._disarm_sequence()
        self._reward_fade_since = None

    def step(
        self,
        frame: Frame,
        now: float,
        *,
        tab_visible: bool = False,
        foreground: bool = True,
        dialogue_active: bool = False,
        allow_standalone_reward: bool = False,
        check_menu_guards: bool = True,
    ) -> CutsceneStep:
        held_back = self._held_back(frame, now, tab_visible=tab_visible, dialogue_active=dialogue_active)
        if held_back is not None:
            return held_back
        if check_menu_guards and self._on_cooking_screen(frame):
            return self._menu_seen(now, "cook_menu")

        # Stage 1: `[Esc] 跳过 ⏭` is strictly gated on prior cooking-menu detection (or active sequence).
        if self.active or self.is_menu_armed(now):
            skip = self._skip_step(frame)
            if skip is not None:
                return skip
        if not self.active:
            if allow_standalone_reward and self.is_menu_armed(now):
                return self._standalone_reward(frame, now)
            self._reward_fade_since = None
            return CutsceneStep("none", "idle")
        if now > self._armed_until:
            return self._done()
        return self._after_the_badge(frame, now, foreground=foreground)

    def _on_cooking_screen(self, frame: Frame) -> bool:
        """The cooking recipe screen (`开始烹饪` or `探索菜肴`), which BOTH arms Stage 1 entry AND
        immediately disarms any active Stage 2/3 state when returning to the stove menu (including
        recipe exploration flows that skip Stage 3 `获得物品` entirely); or what the game asks over it."""
        if self._vision.detect_cook_button(frame) is not None or self._vision.detect_explore_button(frame) is not None:
            return True
        return (self.active or self._menu_armed_until > 0.0) and (
            self._vision.detect_question(frame) is not None)

    def _done(self) -> CutsceneStep:
        self._disarm_sequence()
        return CutsceneStep("none", "done")

    def _press_reward(self, primary_score: float, secondary_score: float) -> CutsceneStep:
        return CutsceneStep("esc", "reward", cooldown=self.reward_cooldown,
                            primary_score=primary_score, secondary_score=secondary_score)

    def _fading_in(self, frame: Frame, now: float) -> CutsceneStep | None:
        """Pause briefly while the golden `获得物品` banner is fading in, so blind Esc does not
        accidentally dismiss Stage 3 before transitioning to `reward_closing`."""
        title_score = self._vision.detect_reward_title(frame)
        if title_score is None:
            self._reward_fade_since = None
            return None
        if self._reward_fade_since is None:
            self._reward_fade_since = now
        if (now - self._reward_fade_since) < self.reward_fade_hold:
            return CutsceneStep("none", "reward_fade", primary_score=title_score)
        return self._press_reward(title_score, 0.0)

    def _standalone_reward(self, frame: Frame, now: float) -> CutsceneStep:
        """`获得物品` without a badge before it: the player skipped the cutscene, or let it run."""
        hit = self._vision.detect_reward(frame)
        if hit is not None:
            self._reward_fade_since = None
            return self._press_reward(hit.primary_score, hit.secondary_score)
        return self._fading_in(frame, now) or CutsceneStep("none", "idle")

    def _after_the_badge(self, frame: Frame, now: float, *, foreground: bool) -> CutsceneStep:
        closing = self.phase == "reward_closing"
        # Stage 3: full `获得物品` + `点击屏幕继续` screen.
        hit = self._vision.detect_reward(frame)
        if hit is not None:
            if closing and self._presses >= self.max_reward_presses:
                return self._done()
            return self._press_reward(hit.primary_score, hit.secondary_score)
        # Once Stage 3 has been pressed, never revert to blind Stage 2 Esc spam.
        if closing:
            return self._done() if self._last_page_gone() else CutsceneStep("none", "reward_closing")
        fading = self._fading_in(frame, now)
        if fading is not None:
            return fading
        # Unconditional Stage 2 rapid Esc acceleration (normal showcase / 大成功 / 烹饪失败 / 升级).
        return CutsceneStep("esc", "stage2", cooldown=self.stage2_cooldown if foreground else self.stage2_bg_cooldown,
                            primary_score=1.0, secondary_score=1.0)

    def on_acted(self, decision: CutsceneStep, now: float) -> None:
        if decision.action != "esc":
            return
        if decision.kind == "skip":
            self._badge_pressed(now, "stage2")
        elif decision.kind == "stage2":
            self.phase = "stage2"
        elif decision.kind == "reward":
            self._last_page_pressed(now, "reward_closing", self.reward_close_window)
            # Keep the cooking-menu gate warm briefly for fast back-to-back dishes
            # (still cleared immediately if the user exits to the 3D world).
            self._menu_armed_until = max(self._menu_armed_until, now + self.menu_arm_window)
        self._reward_fade_since = None
