"""Identify visit menus and wait for manual replies without registering an agent action."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from obsyc.agent.action import visit_dialogue
from obsyc.agent.action.dialogue_choices import (
    ChoiceItem, _FrameState, CHAT_CHOICE_KEYWORDS, EXIT_CHOICE_KEYWORDS, REQUEST_OFFER, SUBMENU_CHOICE_KEYWORDS,
    _is_exit_text, _is_submenu_text,
)
from obsyc.agent.action.visit_overlay import VisitOverlay

# Only a verified navigation entry can bypass OCR of the other buttons.
_VISIT_CHAT = frozenset(map(visit_dialogue.label, (
    *CHAT_CHOICE_KEYWORDS, "闲聊一下", "聊点什么吗", "和你聊聊天",
)))
_VISIT_SUBMENU = frozenset(map(visit_dialogue.label, (
    *SUBMENU_CHOICE_KEYWORDS, "我有事找你", "我有点事找你", "我找你有点事", "我找你有事", "我有事想找你",
)))
_VISIT_EXITS = frozenset(map(visit_dialogue.label, (
    *EXIT_CHOICE_KEYWORDS, "还是下次再说吧", "我先走了", "下次再说吧", "下次吧", "先不玩了", "再见啦",
)))
# Match only menu entries, never the following purchase or submission prompts.
ABILITY_KEYWORDS = {
    "多杰朗": ("买帽子",),
    "绵朵莉": ("兑换玩偶", "换个玩偶", "换玩偶"),
    "热贝尔": ("猜猜石", "猜个石"),
    "哈佩诺": ("星海交通问答",),
}
GIFT_KEYWORDS = ("送礼", "赠礼", "送你礼物", "送份礼物", "礼物送你", "礼物请收下", "送你一份礼物", "送你个礼物")
_ENTRY_BLOCKERS = ("不", "别", "没", "算了", "下次", "改天", "以后", "暂缓", "放弃", "取消",
                   "拒绝", "已经", "确认", "确定", "扣除", "支付", "花费", "消耗", "为什么", "怎么", "如何")


def _entry_matches(text, keywords):
    key = visit_dialogue.label(text)
    return (any(word in key for word in keywords) and not _is_exit_text(text)
            and not any(word in key for word in _ENTRY_BLOCKERS))


def _unique_entry(choices, keywords):
    matches = [item for item in choices if _entry_matches(item.text, keywords)]
    if len(matches) > 1:
        raise visit_dialogue.NeedsUser(f"多个选项匹配「{keywords[0]}」，请手动选择")
    return matches[0] if matches else None


_VISIT_MENU = _VISIT_EXITS | frozenset(map(visit_dialogue.label, (
    REQUEST_OFFER, "聚餐", "推荐穿搭", "推荐新衣服", "推荐你一套新衣服",
    "原地等我", "跟紧我", "自由活动", "先玩到这", "下次再一起玩", "退出邀约",
    "一起去玩", "走！一起去玩吧。", "一起散步", "邀你同行", "合影", "友邻衣橱", "友邻服饰",
    "占卜一下", "过两招", "探险整备", "探险计划", "换个玩偶",
    "一起聚餐吧",
)))


def _activity_entry(text):
    return _entry_matches(text, GIFT_KEYWORDS) or any(
        _entry_matches(text, words) for words in ABILITY_KEYWORDS.values()
    )


def _affinity_menu(state):
    """Recognize an already open friendship menu between consecutive activities."""
    return any(
        visit_dialogue.label(c.text) in {"一起聚餐吧", "推荐穿搭", "推荐新衣服"}
        or _activity_entry(c.text)
        for c in state.choices
    )


def _friendship_entries(state):
    """A parent entry or an identifiable friendship submenu, never a lone story reply."""
    return _affinity_menu(state) or any(visit_dialogue.label(c.text) in _VISIT_SUBMENU for c in state.choices)


def _visit_exit_choice(state: _FrameState) -> ChoiceItem | None:
    """A verified exit can coexist with unknown options, offers and minigames."""
    if state.waiting_dots:
        return None
    for item in reversed(state.choices):
        if visit_dialogue.label(item.text) in _VISIT_EXITS and (item.is_pill or not state.pills):
            return item
    return None


def _manual_reply(state, *, affinity=False, commands=()):
    """Task entries stay automatic. A blank OCR result with visible buttons is not a plain line."""
    if not state.choices:
        return bool(state.pills)
    labels = {visit_dialogue.label(c.text) for c in state.choices}
    if (labels & _VISIT_SUBMENU or REQUEST_OFFER in labels or labels.intersection(commands)
            or any(_is_submenu_text(c.text) for c in state.choices)):
        return False
    if _affinity_menu(state) or (affinity and labels & _VISIT_CHAT):
        return False
    return len(state.choices) < len(state.pills) or not labels.issubset(_VISIT_MENU)


def _stale_frame(runtime) -> bool:
    """F5 can interrupt OCR after the player has already chosen a reply."""
    return getattr(runtime, "refresh_after_pause", False) is True


def observe_dialogue(
    runtime, detector, frame, config, clock, *, inspect_frame, check_speaker, affinity=False, commands=(), reply_names=None,
    events_only=False, entry_icon=None, **inspection,
) -> tuple[Any, _FrameState, float]:
    """Keep the current step alive during manual replies, including unknown-only pauses."""
    all_manual = getattr(config, "visit_pause_replies", False) is True

    def classify(image, observation):
        if (config is None or runtime.stopped or _stale_frame(runtime)
                or getattr(config, "visit_unknown_last", False) is True
                or not _manual_reply(observation, affinity=affinity, commands=commands)):
            return observation, False
        if events_only and _visit_exit_choice(observation) is not None:
            return observation, False
        if entry_icon is not None and entry_icon(image, observation):
            return observation, False
        if all_manual:
            return observation, True
        choices = observation.choices
        visit_dialogue.check_minigame(choices)
        if not choices or any(not any(c.is_pill and c.box == box for c in choices) for box in observation.pills):
            return observation, True
        if events_only:
            return observation, visit_dialogue.event_reply(runtime, image, choices) is None
        if reply_names is None:
            # Task-specific screens handle only their own commands and exits.
            return observation, True
        expected, call_name = reply_names
        try:
            reply = visit_dialogue.choose_reply(runtime, image, config, choices, expected, call_name=call_name)
        except visit_dialogue.UnknownChoices:
            return observation, True
        # Other NeedsUser errors (identity, nickname checks, minigames) still stop safely.
        return replace(observation, reply=reply), False

    def observe(image, **options):
        while True:
            state = inspect_frame(runtime, detector, image, **options)
            if (config is not None and (state.choices or state.pills)
                    and getattr(runtime, "verify_after_pause", False) is True):
                if not _stale_frame(runtime):
                    if check_speaker(runtime, image, config.target_candidates)[0] == "other":
                        raise visit_dialogue.NeedsUser("暂停后对话对象改变")
                    runtime.verify_after_pause = False
            state, waiting = classify(image, state)
            if not _stale_frame(runtime) or runtime.stopped:
                return image, state, waiting
            image = runtime.capture()

    frame, state, waiting = observe(frame, **inspection)
    if not waiting:
        return frame, state, 0.0

    start = clock()
    overlay = getattr(runtime, "overlay", None)
    panel = None
    if isinstance(overlay, VisitOverlay):
        panel = overlay.panel
        overlay.show(panel.title, "请在游戏中选择回复\n选项消失后自动继续", panel.actions)
    runtime.log("【友邻任务】请在游戏中选择回复，选项消失后自动继续")
    try:
        if not all_manual:
            title = panel.title if panel else f"{config.target_candidates[0]} · 友邻互动"
            visit_dialogue.save_dialogue(runtime, frame, title, "未识别的对话选项", lambda: state.choices)
        clear = 0
        while not runtime.stopped:
            runtime.sleep(0.25)
            if runtime.stopped:
                break
            frame = runtime.capture()
            frame, state, waiting = observe(frame)
            if waiting:
                clear = 0
                continue
            # A task menu may follow a reply immediately. For empty frames debounce
            # the gap between two consecutive prompts before sending any input.
            clear += 1
            if state.choices or clear >= 2:
                if state.choices or state.pills:
                    if check_speaker(runtime, frame, config.target_candidates)[0] == "other":
                        raise visit_dialogue.NeedsUser("手动回复后对话对象改变")
                elif state.in_dialogue:
                    # A different speaker may interject. Recheck at the next choice.
                    runtime.verify_after_pause = True
                runtime.log("【友邻任务】手动回复结束，继续当前互动")
                break
    finally:
        if panel and isinstance(overlay, VisitOverlay) and not runtime.stopped:
            overlay.show(panel.title, panel.detail, panel.actions)
    return frame, state, max(0.001, clock() - start)


def _visit_menu(state: _FrameState, *, include_exit: bool = False, allow_chat=True) -> tuple[ChoiceItem, ...]:
    """Prefer chat over the parent menu. Never send unrelated buttons to the reply picker."""
    entries = (_VISIT_CHAT, _VISIT_SUBMENU) if allow_chat else (_VISIT_SUBMENU,)
    for labels in entries:
        entry = next((c for c in state.choices if visit_dialogue.label(c.text) in labels), None)
        if entry is not None:
            if include_exit:
                leave = _visit_exit_choice(state)
                if leave is not None:
                    return entry, leave
            return (entry,)

    visit_dialogue.check_minigame(state.choices)
    # Inside a conversation, choices still have to match a complete, known group.
    if state.pills and not all(any(c.is_pill and c.box == box for c in state.choices) for box in state.pills):
        raise visit_dialogue.UnknownChoices("有选项未能完整识别")
    return state.choices if all(
        visit_dialogue.label(c.text) in _VISIT_MENU
        or _activity_entry(c.text)
        for c in state.choices
    ) else ()
