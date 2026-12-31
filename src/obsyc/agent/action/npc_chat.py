"""Automatic cyclic chat with a specified resident in 《星布谷地》(Petit Planet).

Pure vision / OCR state machine reusing existing repository primitives:
- `daily.catalog.resident_name_candidates` for bidirectional OCR variant lookup.
- `navigation.beacon_nav.start_map_tracking` & `BeaconNavigator` for overworld beacon nav
  (skipped whenever dialogue is already open or `[F] <target>` is visible nearby).
- `shared.dialogue.DialogueDetector` for cream dialogue bubble, choice pills,
  3-dot waiting wave (`○ ○ ○`), teardrop, and typing detection.
- `daily.runtime.Runtime` for key bindings (`interact` / `skip`, including `MouseLeft`),
  OCR, box clicking, and cooperative stop handling.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Callable, Literal, Sequence

from obsyc.custom_action import CustomAction

from obsyc.agent import video_annotations
from obsyc.agent.action import visit_dialogue
from obsyc.agent.action.dialogue_choices import (
    ChoiceItem, _FrameState, CHAT_CHOICE_KEYWORDS, REQUEST_OFFER,
    _SUBMENU_CHAT_FALLBACK_BLOCKLIST, _SUBMENU_CHAT_FALLBACK_KEYWORDS,
    _compact_text, _matches_any, _is_exit_text, _is_skip_text, _is_submenu_text,
)
from obsyc.agent.action.visit_menu import (
    _VISIT_CHAT, _activity_entry, _affinity_menu, _stale_frame, _visit_exit_choice,
    _visit_menu, observe_dialogue,
)
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.catalog import (
    DIALOGUE_SPEAKER_ROI,
    KNOWN_RESIDENT_NAMES,
    check_dialogue_speaker,
    resident_name_candidates,
    resident_name_matches_text,
)
from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
from obsyc.agent.registration import agent_action
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.task_control import TaskStopped, task_time


# 覆盖 `shared/dialogue.py` 的 `CHOICE_ROI` 与 `beacon_nav.py:50` 下边界（y=60..520）的 1280×720 右侧选项列 ROI。
CHOICE_ROI = (800, 60, 440, 460)
# 大世界 `[F] 友邻` 交互胶囊在 1280×720 下的经验位置（仅作 `interact_f.png` 模板漏检时的兜底）。
INTERACT_PILL_X_MIN, INTERACT_PILL_X_MAX = 840, 930
INTERACT_PILL_Y_MIN, INTERACT_PILL_Y_MAX = 330, 530
# 友邻自由文本输入弹窗（「请输入」居中暖米白椭圆 + 底部「取消」/「确认」深色胶囊，1280×720 实机标定）。
TEXT_INPUT_MODAL_ROI = (410, 220, 460, 210)
TEXT_INPUT_HEADER_ROI = (530, 145, 220, 95)
TEXT_INPUT_BUTTONS_ROI = (380, 450, 520, 85)
TEXT_INPUT_MODAL_CREAM_RATIO = 0.55
MAX_MODAL_CANCEL_RETRIES = 3
MAX_EXIT_CLICK_ATTEMPTS = 4
MAX_CONSECUTIVE_SAME_EXIT_CLICKS = 3
EXIT_WAIT_HARD_TIMEOUT_S = 10.0
MAX_EMPTY_PILL_OCR_RETRIES = 3

_KNOWN_RESIDENT_NAMES = KNOWN_RESIDENT_NAMES

# 触发「请输入」自由文本弹窗的回复选项关键词（PaddleOCR 常丢弃末尾「……」，需同时匹配无省略号前缀）。
INPUT_TRIGGER_REPLY_KEYWORDS: tuple[str, ...] = (
    # 家族 A：首次询问个人偏好（通常为第 1 项，实机已确认书籍/动画/电影均为「最近看过……」）。
    "最近看过", "最近听过", "最近玩过", "最近吃过", "最近喝过", "最近读过",
    "最近追过", "最近去过", "最近逛过", "最近买过", "最近做过", "最近学过",
    "最近爱上", "最近迷上", "最近在看", "最近在听", "最近在玩", "最近在读",
    "最近在追", "最近在学", "我想输入", "自己写",
    # 家族 B：复核已有记忆时的改写入口（通常为第 2 项，实机已确认「最近有听其他歌曲。」「我喜欢喝其他饮料。」）。
    "其他歌曲", "其他音乐", "其他饮料", "其他饮品", "其他食物", "其他美食",
    "其他甜品", "其他水果", "其他电影", "其他书籍", "其他书", "其他动画",
    "其他动漫", "其他番", "其他剧", "其他游戏", "其他运动", "其他爱好",
    "其他颜色", "其他动物", "其他宠物", "其他地方",
    "有听其他", "有看其他", "有玩其他", "有吃其他", "有喝其他",
    "喜欢喝其他", "喜欢吃其他", "喜欢看其他", "喜欢听其他", "喜欢玩其他",
    "最近换了", "换一个", "改一下",
)
# 家族 A 安全跳过「请输入」的否定/暂缓回复关键词（实机已确认「最近没看书/动画/电影。」）。
SAFE_NO_INPUT_REPLY_KEYWORDS: tuple[str, ...] = (
    "没看", "没听", "没玩", "没吃", "没喝", "没读", "没追", "没去", "没逛", "没买", "没做", "没学",
    "暂时没有", "没有什么", "没有特别", "没有喜欢", "没什么", "还没",
    "想不起", "记不清", "记不得", "说不上", "不太清楚", "不知道",
    "不怎么", "不太看", "不太听", "不太玩", "不太吃", "不太喝", "不太喜欢",
    "平时不", "不爱看", "不爱听", "不爱吃", "不爱喝", "都不", "保密", "是秘密",
)
SAFE_NO_INPUT_REPLY_EXACT = frozenset({
    "没有", "没", "无", "还没有", "都没有", "都没看", "都没听", "都没玩", "不确定", "随便", "都行",
})
# 家族 B 复核已有记忆时的安全确认回复（实机已确认「对，我听了。」「对，我喜欢。」）。
MEMORY_CONFIRM_REPLY_KEYWORDS: tuple[str, ...] = (
    "对，我", "对,我", "对啊", "是的", "没错", "还是喜欢", "一直喜欢",
)
AVOID_REPLY_WINDOW_S = 12.0

VALID_NAV_MODES = frozenset({"auto", "nearby_only"})

DEFAULT_MAX_ROUNDS = 5
DEFAULT_NAV_TIMEOUT_S = 65.0
DEFAULT_ROUND_TIMEOUT_S = 90.0
DEFAULT_REACQUIRE_WAIT_S = 2.5

POLL_INTERVAL_S = 0.22
WAITING_DOTS_SLEEP_S = 0.25
CHOICE_CLICK_DELAY_S = 0.55
CHOICE_RECLICK_COOLDOWN_S = 1.6
SKIP_POST_DELAY_S = 0.42
INTERACT_POST_DELAY_S = 0.85
POST_INTERACT_WAIT_S = 3.2
POST_INTERACT_TRANSITION_WAIT_S = 6.5
INTERACT_RETRY_COOLDOWN_S = 1.2
EXIT_WAIT_TIMEOUT_S = 3.5

MAX_INTERACT_RETRIES = 3
MAX_CONSECUTIVE_NAV_FAILURES = 2
MAX_CONSECUTIVE_UNAVAILABLE = 2
DIALOGUE_EXIT_CONFIRM_FRAMES = 4

PILL_OCR_PAD_X = 6
PILL_OCR_PAD_Y = 4
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


@dataclass(frozen=True)
class NpcChatConfig:
    target_name: str
    target_candidates: tuple[str, ...]
    max_rounds: int = DEFAULT_MAX_ROUNDS
    nav_mode: str = "auto"
    nav_timeout_s: float = DEFAULT_NAV_TIMEOUT_S
    round_timeout_s: float = DEFAULT_ROUND_TIMEOUT_S
    reacquire_wait_s: float = DEFAULT_REACQUIRE_WAIT_S
    visit_unknown_last: bool = False
    visit_pause_replies: bool = False


ChoiceAction = Literal[
    "enter_submenu", "complete_and_enter_submenu",
    "click_chat", "complete_and_click_chat", "complete_and_exit",
    "click_reply", "exit_unavailable", "wait", "none",
]


@dataclass(frozen=True)
class ChoiceDecision:
    action: ChoiceAction
    choice: ChoiceItem | None = None
    reason: str = ""


@dataclass(frozen=True)
class NpcChatResult:
    succeeded: bool
    target_name: str
    completed_rounds: int
    exit_reason: str
    nav_attempts: int = 0


def _is_chat_text(text: str) -> bool:
    return _matches_any(text, CHAT_CHOICE_KEYWORDS) and not _is_exit_text(text) and not _is_skip_text(text)


def _reply_key(text: str) -> str:
    """归一化回复文案用于去重/避坑记忆（兼容 PaddleOCR 偶发丢失末尾省略号或标点）。"""
    return _compact_text(text).rstrip("….,，。！？!?")


def _is_memory_confirm_reply(text: str) -> bool:
    return _matches_any(text, MEMORY_CONFIRM_REPLY_KEYWORDS)


def _is_input_trigger_reply(text: str) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    if compact.endswith(("……", "…", "...")):
        return True
    return any(kw in compact for kw in INPUT_TRIGGER_REPLY_KEYWORDS)


def _is_decline_no_input_reply(text: str) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    if _reply_key(compact) in SAFE_NO_INPUT_REPLY_EXACT:
        return True
    return any(kw in compact for kw in SAFE_NO_INPUT_REPLY_KEYWORDS)


def _choose_best_reply(
    reply_items: Sequence[ChoiceItem],
    *,
    avoided_replies: Sequence[str] = (),
) -> ChoiceItem | None:
    """在多个普通回复选项中优先避开会弹出「请输入」的选项（首次询问选第 2 项，复核记忆保第 1 项）。"""
    if not reply_items:
        return None
    if len(reply_items) == 1:
        return reply_items[0]

    avoided_keys = {_reply_key(t) for t in avoided_replies if _reply_key(t)}
    pool = [it for it in reply_items if _reply_key(it.text) not in avoided_keys] or list(reply_items)
    if len(pool) == 1:
        return pool[0]

    # 1. 排除已知会触发文本输入弹窗的选项（含「最近看过(……)」、末尾省略号及「其他歌曲/饮料…」改写项）。
    non_triggers = [it for it in pool if not _is_input_trigger_reply(it.text)]
    if len(non_triggers) == 1:
        return non_triggers[0]
    candidates = non_triggers or pool

    # 2. 复核已有记忆题（如「对，我听了。」vs「最近换了别的歌」）：保留首位安全确认项，不改选「其他/别的」。
    if _is_memory_confirm_reply(candidates[0].text):
        return candidates[0]

    # 3. 首次询问题即便 PaddleOCR 丢了第 1 项末尾「……」，若存在明确的否定/暂缓回复（如「最近没看电影。」「暂时没有。」）也优先选它。
    for it in candidates:
        if _is_decline_no_input_reply(it.text):
            return it

    return candidates[0]


def _parse_non_negative_int(value, *, default: int, label: str) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError as err:
            raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。") from err
    else:
        raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
    if parsed < 0:
        raise ValueError(f"{label}不能为负数（0 表示持续循环）。")
    return parsed


def _parse_timeout(value, *, default: float, label: str, allow_zero: bool = False) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是有效数字。")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{label}必须是有效数字。") from err
    if not math.isfinite(parsed) or (parsed < 0.0 if allow_zero else parsed <= 0.0):
        bound = "非负数" if allow_zero else "正数"
        raise ValueError(f"{label}必须是{bound}。")
    return parsed


def parse_npc_chat_params(raw) -> NpcChatConfig:
    """解析并校验 `obsyc.npc_chat` 的 `custom_action_param`。"""
    params = parse_custom_param(raw, "自动找友邻聊天参数")
    target_mode = str(params.get("target_mode") or "").strip()
    custom_name = str(params.get("custom_name") or "").strip()
    legacy_npc_name = str(params.get("npc_name") or "").strip()

    if target_mode.lower() == "custom":
        target_name = custom_name or legacy_npc_name
        if not target_name:
            raise ValueError("已选择自定义友邻模式，请在「自定义友邻名称」中填写友邻名字。")
    elif target_mode:
        target_name = target_mode
    else:
        target_name = legacy_npc_name or custom_name
        if not target_name:
            raise ValueError("未指定目标友邻名称，请选择预设友邻或填写自定义友邻名称。")

    nav_mode = str(params.get("nav_mode") or "auto").strip().lower()
    if nav_mode not in VALID_NAV_MODES:
        raise ValueError(f"不支持的定位模式「{nav_mode}」，仅支持 auto 或 nearby_only。")

    max_rounds = _parse_non_negative_int(params.get("max_rounds"), default=DEFAULT_MAX_ROUNDS, label="聊天轮数")
    nav_timeout_s = _parse_timeout(params.get("nav_timeout_s"), default=DEFAULT_NAV_TIMEOUT_S, label="寻路超时")
    round_timeout_s = _parse_timeout(params.get("round_timeout_s"), default=DEFAULT_ROUND_TIMEOUT_S, label="单轮对话超时")
    reacquire_wait_s = _parse_timeout(
        params.get("reacquire_wait_s"), default=DEFAULT_REACQUIRE_WAIT_S, label="交互提示等待时长", allow_zero=True,
    )
    return NpcChatConfig(
        target_name=target_name, target_candidates=resident_name_candidates(target_name),
        max_rounds=max_rounds, nav_mode=nav_mode,
        # The resident assist forwards this same option. Keep both existing boolean values compatible.
        visit_unknown_last=params.get("visit_unknown_last") is True,
        visit_pause_replies=params.get("visit_unknown_last") == "manual",
        nav_timeout_s=nav_timeout_s, round_timeout_s=round_timeout_s, reacquire_wait_s=reacquire_wait_s,
    )


def select_dialogue_choice(
    choices: Sequence[ChoiceItem],
    *,
    chat_option_clicked: bool,
    progressed_after_choice: bool,
    need_more_rounds: bool,
    submenu_clicked: bool = False,
    submenu_entered: bool = False,
    ignored_names: Sequence[str] = (),
    avoided_replies: Sequence[str] = (),
) -> ChoiceDecision:
    """按 OCR 文本严格决策右侧对话选项（支持一级「找你有点事」→ 二级「找你聊天」），绝不盲点金色或首位胶囊。"""
    chat_item: ChoiceItem | None = None
    submenu_item: ChoiceItem | None = None
    exit_item: ChoiceItem | None = None
    reply_items: list[ChoiceItem] = []
    unknown_japanese_replies: list[ChoiceItem] = []
    has_skip = False
    ignored_compact = tuple(_compact_text(n) for n in ignored_names if _compact_text(n))

    for item in choices:
        compact = _compact_text(item.text)
        if not compact:
            continue
        # 过滤气泡淡出与大世界 `[F] <友邻名>` 淡入重叠帧中混入的友邻名胶囊，防止误点。
        if ignored_compact and compact in ignored_compact:
            continue
        if _is_chat_text(compact):
            chat_item = chat_item or item
        elif _is_submenu_text(compact):
            submenu_item = submenu_item or item
        elif _is_exit_text(compact):
            exit_item = exit_item or item
        elif _is_skip_text(compact) or _activity_entry(item.text):
            has_skip = True
        elif item.is_pill:
            reply_items.append(item)
            if any("\u3040" <= ch <= "\u30ff" or "\uff66" <= ch <= "\uff9f" for ch in compact):
                unknown_japanese_replies.append(item)

    # Unknown Japanese pills are safe only inside a chat, not on a menu.
    # Classify the whole frame first so the OCR order cannot change the decision.
    if not chat_option_clicked or chat_item is not None or submenu_item is not None or exit_item is not None or has_skip:
        reply_items = [item for item in reply_items if item not in unknown_japanese_replies]

    # 兜底：若已点过一级入口进入二级菜单（即使中间按 skip 过了过场句）且出现未知随机聊天变体
    # （匹配闲聊语义词组且排除交易/价格字样、与退出项并列），视为聊天入口。
    if (
        chat_item is None
        and (submenu_clicked or submenu_entered)
        and not chat_option_clicked
        and submenu_item is None
        and exit_item is not None
        and reply_items
    ):
        chat_fallback = next(
            (
                it
                for it in reply_items
                if any(kw in _compact_text(it.text) for kw in _SUBMENU_CHAT_FALLBACK_KEYWORDS)
                and not any(blk in _compact_text(it.text) for blk in _SUBMENU_CHAT_FALLBACK_BLOCKLIST)
            ),
            None,
        )
        if chat_fallback is not None:
            chat_item = chat_fallback
            reply_items.remove(chat_fallback)

    reply_item = _choose_best_reply(reply_items, avoided_replies=avoided_replies)

    if chat_option_clicked:
        if not progressed_after_choice:
            # 刚点完聊天入口后菜单尚未收起时，不得误判为新一轮完成，防止计数虚增。
            if chat_item is not None:
                return ChoiceDecision("wait", chat_item, "聊天入口菜单尚未收起，等待进入对白")
            if reply_item is not None:
                return ChoiceDecision("click_reply", reply_item, "点击聊天回复选项")
            if submenu_item is not None or exit_item is not None or has_skip:
                return ChoiceDecision("wait", None, "等待聊天入口生效")
            return ChoiceDecision("none", None, "未发现安全可点击选项")

        # 已推进过至少一次对白/回复：若二级「找你聊天」重现，说明上一轮结束并停留在二级菜单。
        if chat_item is not None:
            if need_more_rounds:
                return ChoiceDecision("complete_and_click_chat", chat_item, "本轮完成并回到二级菜单，继续下一轮聊天")
            return ChoiceDecision("complete_and_exit", exit_item, "已达到目标轮数，退出二级菜单")

        # 若一级「找你有点事」重现，说明上一轮结束并退回一级菜单。
        if submenu_item is not None:
            if need_more_rounds:
                return ChoiceDecision("complete_and_enter_submenu", submenu_item, "本轮完成并回到一级菜单，重新进入子菜单")
            return ChoiceDecision("complete_and_exit", exit_item, "已达到目标轮数，退出一级菜单")

        if exit_item is not None and has_skip:
            return ChoiceDecision("complete_and_exit", exit_item, "本轮完成，菜单已无聊天入口")
        if reply_item is not None:
            return ChoiceDecision("click_reply", reply_item, "点击聊天回复选项")
        if exit_item is not None:
            return ChoiceDecision("complete_and_exit", exit_item, "本轮完成，点击退出选项")
        return ChoiceDecision("none", None, "仅有跳过类功能选项，避免误点")

    if chat_item is not None:
        return ChoiceDecision("click_chat", chat_item, "点击聊天入口选项")
    if submenu_item is not None:
        if submenu_clicked:
            return ChoiceDecision("wait", submenu_item, "一级菜单尚未切换至子菜单，等待展开")
        return ChoiceDecision("enter_submenu", submenu_item, "点击一级入口进入子菜单")
    if exit_item is not None:
        return ChoiceDecision("exit_unavailable", exit_item, "对话菜单无聊天入口，点击退出")
    if has_skip:
        return ChoiceDecision("exit_unavailable", None, "对话菜单仅有功能选项，无聊天入口")
    if reply_item is not None:
        return ChoiceDecision("click_reply", reply_item, "点击开场普通回复推进对话")
    return ChoiceDecision("none", None, "未识别到可用聊天选项")


def _box_center(box: Sequence[int]) -> tuple[int, int]:
    return (int(box[0]) + int(box[2]) // 2, int(box[1]) + int(box[3]) // 2)


def _point_in_box(px: int, py: int, box: tuple[int, int, int, int], pad: int = 4) -> bool:
    x, y, w, h = box
    return (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad)


def _normalize_box(box: Sequence[int]) -> tuple[int, int, int, int]:
    return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))


def _padded_roi(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    px, py, pw, ph = box
    rx = max(0, px - PILL_OCR_PAD_X)
    ry = max(0, py - PILL_OCR_PAD_Y)
    rw = max(1, min(FRAME_WIDTH - rx, pw + 2 * PILL_OCR_PAD_X))
    rh = max(1, min(FRAME_HEIGHT - ry, ph + 2 * PILL_OCR_PAD_Y))
    return (rx, ry, rw, rh)


def _runtime_scales(runtime) -> tuple[float, float]:
    """读取运行时的垂直/水平缩放因子（16:9 基准及离线桩对象回退为 1.0）。"""
    try:
        v_scale = max(0.5, min(1.5, float(getattr(runtime, "capture_vertical_scale", 1.0))))
    except (TypeError, ValueError):
        v_scale = 1.0
    try:
        h_scale = min(1.0, max(0.4, float(getattr(runtime, "capture_horizontal_scale", 1.0))))
    except (TypeError, ValueError):
        h_scale = 1.0
    return (v_scale, h_scale)


def _scale_panel_x(x: int, horizontal_scale: float) -> int:
    if horizontal_scale >= 0.999:
        return int(x)
    centre = FRAME_WIDTH / 2.0
    return round(centre + (x - centre) * horizontal_scale)


def _scale_centered_roi(
    roi: tuple[int, int, int, int],
    *,
    vertical_scale: float = 1.0,
    horizontal_scale: float = 1.0,
    pad_y: int = 0,
) -> tuple[int, int, int, int]:
    """按居中面板模型映射 1280×720 ROI（16:9 下精确返回原值）。"""
    x, y, w, h = roi
    if abs(vertical_scale - 1.0) >= 1e-4:
        anchor_y = FRAME_HEIGHT / 2.0
        pad = max(0, int(pad_y))
        y0 = max(0, min(FRAME_HEIGHT - 1, round(anchor_y + (y - anchor_y) * vertical_scale) - pad))
        y1 = max(y0 + 1, min(FRAME_HEIGHT, round(anchor_y + (y + h - anchor_y) * vertical_scale) + pad))
        y, h = y0, y1 - y0
    if horizontal_scale < 0.999:
        left = max(0, min(FRAME_WIDTH - 1, _scale_panel_x(x, horizontal_scale)))
        right = max(left + 1, min(FRAME_WIDTH, _scale_panel_x(x + w, horizontal_scale)))
        x, w = left, right - left
    return (x, y, w, h)


def _scale_choice_search_roi(runtime) -> tuple[int, int, int, int]:
    _, h_scale = _runtime_scales(runtime)
    if h_scale >= 0.999:
        return CHOICE_ROI
    x, y, w, h = CHOICE_ROI
    left = max(0, min(x, _scale_panel_x(x, h_scale)))
    right = min(FRAME_WIDTH, max(x + w, _scale_panel_x(x + w, h_scale)))
    return (left, y, max(1, right - left), h)


def _detector_choice_pills(detector, frame) -> tuple[tuple[int, int, int, int], ...]:
    find_pills = getattr(detector, "find_choice_pills", None)
    if callable(find_pills):
        raw = find_pills(frame)
        if isinstance(raw, Sequence):
            return tuple(_normalize_box(b) for b in raw)
    return ()


@video_annotations.show_dialogue
def collect_dialogue_choices(
    runtime,
    detector,
    frame,
    *,
    pills: Sequence[tuple[int, int, int, int]] | None = None,
    allow_roi_fallback: bool = True,
    stop_on_chat: bool = False,
) -> list[ChoiceItem]:
    """收集右侧对话选项文本与点击框（逐胶囊 OCR + `CHOICE_ROI` 兜底合并去重）。"""
    raw_pills = _detector_choice_pills(detector, frame) if pills is None else pills
    pills_by_y = sorted((_normalize_box(b) for b in raw_pills), key=lambda b: (b[1], b[0]))

    items: list[ChoiceItem] = []
    matched_pills: set[int] = set()
    seen_keys: set[tuple[str, int]] = set()

    def _append_unique(text: str, box: tuple[int, int, int, int], *, is_pill: bool, parts: Sequence[Any]) -> None:
        cleaned = str(text or "").strip()
        compact = _compact_text(cleaned)
        if not compact:
            return
        cx, cy = _box_center(box)
        dedupe_key = (compact, cy // 18)
        if dedupe_key in seen_keys:
            return
        for existing in items:
            if _compact_text(existing.text) == compact and _point_in_box(cx, cy, existing.box, pad=12):
                return
        seen_keys.add(dedupe_key)
        # A choice may span multiple OCR fragments. Show the weakest measured score.
        scores = (getattr(part, "video_score", None) for part in parts)
        score = min((s for s in scores if isinstance(s, (float, int))), default=None)
        items.append(ChoiceItem(text=cleaned, box=box, is_pill=is_pill, video_score=score))

    for idx, pill in enumerate(pills_by_y):
        hits = runtime.ocr(roi=_padded_roi(pill), frame=frame)
        ordered_hits = sorted(hits, key=lambda h: (int(h.box[1]), int(h.box[0])))
        combined = "".join(str(h.text).strip() for h in ordered_hits if str(h.text).strip())
        if combined:
            matched_pills.add(idx)
            _append_unique(combined, pill, is_pill=True, parts=ordered_hits)
            if stop_on_chat and items and visit_dialogue.label(items[-1].text) in _VISIT_CHAT:
                return [items[-1]]

    need_fallback = allow_roi_fallback and (
        not items
        or len(matched_pills) < len(pills_by_y)
        or not any(_is_chat_text(item.text) or _is_submenu_text(item.text) for item in items)
    )
    if need_fallback:
        roi_hits = runtime.ocr(roi=_scale_choice_search_roi(runtime), frame=frame)
        # 归并落在未识别胶囊框内的多行 OCR 文本。
        unmatched_buckets: dict[int, list[Any]] = {}
        loose_hits = []
        for hit in roi_hits:
            text = str(hit.text or "").strip()
            if not text:
                continue
            hbox = _normalize_box(hit.box)
            cx, cy = _box_center(hbox)
            owner = next(
                (i for i, pill in enumerate(pills_by_y) if _point_in_box(cx, cy, pill, pad=6)),
                None,
            )
            if owner is not None:
                if owner not in matched_pills:
                    unmatched_buckets.setdefault(owner, []).append(hit)
            else:
                loose_hits.append((text, hbox, hit))

        for idx, bucket in unmatched_buckets.items():
            ordered = sorted(bucket, key=lambda h: (int(h.box[1]), int(h.box[0])))
            combined = "".join(str(h.text).strip() for h in ordered if str(h.text).strip())
            if combined:
                matched_pills.add(idx)
                _append_unique(combined, pills_by_y[idx], is_pill=True, parts=ordered)

        # 未命中胶囊形状时仅采信已知菜单入口与退出项，避免把背景 HUD 文字当成回复选项。
        for text, hbox, hit in loose_hits:
            if (_is_chat_text(text) or _is_submenu_text(text) or _is_exit_text(text)
                    or _reply_key(text) == REQUEST_OFFER):
                _append_unique(text, hbox, is_pill=False, parts=(hit,))

    items.sort(key=lambda item: (item.box[1], item.box[0]))
    return items


def _inspect_frame(
    runtime, detector, frame, *, allow_choice_ocr: bool = True, stop_on_chat: bool = False,
) -> _FrameState:
    # 统一走 DialogueDetector.detect(include_waiting=True) 公开接口，保留气泡上下界、
    # 文字墨迹、bubble_quote 水印、[F] 淡出防误触及非 16:9 比例缩放。
    hit = detector.detect(frame, include_waiting=True)
    if hit is None:
        return _FrameState(has_bubble=False, pills=(), waiting_dots=False, hit=None, choices=())

    waiting_dots = getattr(hit, "kind", None) == "waiting"
    raw_pills = getattr(hit, "choice_boxes", None) or ()
    pills = tuple(_normalize_box(b) for b in raw_pills)

    if waiting_dots and not pills:
        choices: tuple[ChoiceItem, ...] = ()
    elif pills or allow_choice_ocr:
        choices = tuple(collect_dialogue_choices(
            runtime, detector, frame, pills=pills, allow_roi_fallback=allow_choice_ocr, stop_on_chat=stop_on_chat,
        ))
    else:
        choices = ()
    return _FrameState(has_bubble=True, pills=pills, waiting_dots=waiting_dots, hit=hit, choices=choices)


def _visit_frame(runtime, detector, frame, config, clock, **options) -> tuple[Any, _FrameState, float]:
    return observe_dialogue(
        runtime, detector, frame, config, clock,
        inspect_frame=_inspect_frame, check_speaker=_check_dialogue_speaker, **options,
    )


def _is_main_hud_safe(runtime, frame) -> bool:
    ui = getattr(runtime, "ui", None)
    if ui is None or not hasattr(ui, "is_main_hud"):
        return False
    return bool(ui.is_main_hud(frame=frame))


def _has_text_input_modal_body(
    frame,
    *,
    vertical_scale: float = 1.0,
    horizontal_scale: float = 1.0,
) -> bool:
    """快速检测画面中央「请输入」暖米白椭圆主体（普通对话气泡位于底部 y=535..680，零 OCR 开销）。"""
    shape = getattr(frame, "shape", None)
    if shape is not None and getattr(frame, "ndim", 0) == 3 and len(shape) >= 2:
        rx, ry, rw, rh = _scale_centered_roi(
            TEXT_INPUT_MODAL_ROI,
            vertical_scale=vertical_scale,
            horizontal_scale=horizontal_scale,
        )
        if shape[0] < ry + rh or shape[1] < rx + rw:
            return False
        roi = frame[ry : ry + rh, rx : rx + rw]
        b = roi[:, :, 0].astype("int16")
        g = roi[:, :, 1].astype("int16")
        r = roi[:, :, 2].astype("int16")
        cream = (
            (b >= 175) & (b <= 238)
            & (g >= 210) & (g <= 252)
            & (r >= 220) & (r <= 254)
            & (r >= b + 8)
        )
        return float(cream.mean()) >= TEXT_INPUT_MODAL_CREAM_RATIO
    return bool(getattr(frame, "text_input_modal", False))


def _find_text_input_cancel_box(runtime, frame) -> tuple[int, int, int, int] | None:
    """识别自由文本输入弹窗（「请输入」+「取消」/「确认」），命中则返回「取消」按钮框。"""
    v_scale, h_scale = _runtime_scales(runtime)
    if not _has_text_input_modal_body(frame, vertical_scale=v_scale, horizontal_scale=h_scale):
        return None
    buttons_roi = _scale_centered_roi(
        TEXT_INPUT_BUTTONS_ROI, vertical_scale=v_scale, horizontal_scale=h_scale, pad_y=4,
    )
    btn_hits = runtime.ocr(roi=buttons_roi, frame=frame)
    cancel_box: tuple[int, int, int, int] | None = None
    has_confirm = False
    for hit in btn_hits:
        text = _compact_text(getattr(hit, "text", ""))
        if not text:
            continue
        if "取消" in text and "取消寻找" not in text and "取消追踪" not in text:
            cancel_box = _normalize_box(hit.box)
        if "确认" in text or "确定" in text:
            has_confirm = True
    if cancel_box is None:
        return None
    if not has_confirm:
        header_roi = _scale_centered_roi(
            TEXT_INPUT_HEADER_ROI, vertical_scale=v_scale, horizontal_scale=h_scale, pad_y=4,
        )
        hdr_hits = runtime.ocr(roi=header_roi, frame=frame)
        has_header = any(
            ("输入" in _compact_text(getattr(h, "text", "")) or "请入" in _compact_text(getattr(h, "text", "")))
            for h in hdr_hits
        )
        if not has_header:
            return None
    return cancel_box


def _name_matches_interact_text(text: str, candidate: str) -> bool:
    return resident_name_matches_text(text, candidate)


def _check_dialogue_speaker(
    runtime,
    frame,
    candidates: Sequence[str],
) -> tuple[Literal["match", "other", "unknown"], str]:
    """校验当前已开对话气泡名牌（委托 daily.catalog 公共实现）。"""
    return check_dialogue_speaker(runtime, frame, candidates)


def _match_nearby_interact(navigator, frame, candidates: Sequence[str], *, runtime=None, detector=None, exact=False) -> str | None:
    for name in candidates:
        if exact:
            if navigator.detect_target_interact(frame, name, exact=True):
                return name
        elif navigator.detect_target_interact(frame, name):
            return name
    # 兜底：若阴影背景或自定义交互键导致 `interact_f.png` 模板未命中，
    # 检查大世界交互列（已知无暖米白对话气泡）中的深色胶囊文本是否命中目标友邻名。
    if runtime is None or detector is None:
        return None
    pills = _detector_choice_pills(detector, frame)
    if not pills:
        return None
    v_scale, h_scale = _runtime_scales(runtime)
    x_min = _scale_panel_x(INTERACT_PILL_X_MIN, h_scale)
    x_max = _scale_panel_x(INTERACT_PILL_X_MAX, h_scale)
    if abs(v_scale - 1.0) < 1e-4:
        y_min, y_max = INTERACT_PILL_Y_MIN, INTERACT_PILL_Y_MAX
    else:
        y_min = min(INTERACT_PILL_Y_MIN, max(0, round(FRAME_HEIGHT + (INTERACT_PILL_Y_MIN - FRAME_HEIGHT) * v_scale) - 8))
        y_max = max(INTERACT_PILL_Y_MAX, min(FRAME_HEIGHT, round(FRAME_HEIGHT + (INTERACT_PILL_Y_MAX - FRAME_HEIGHT) * v_scale) + 8))
    min_w = max(45, int(round(85 * h_scale)))
    min_h = max(18, int(round(28 * v_scale)))
    max_h = max(min_h + 10, int(round(72 * v_scale)))
    for raw_box in pills:
        px, py, pw, ph = _normalize_box(raw_box)
        if not (x_min <= px <= x_max and y_min <= py <= y_max):
            continue
        if pw < min_w or not (min_h <= ph <= max_h):
            continue
        hits = runtime.ocr(roi=_padded_roi((px, py, pw, ph)), frame=frame)
        combined = "".join(str(h.text).strip() for h in hits if str(h.text).strip())
        if not combined or _is_chat_text(combined) or _is_submenu_text(combined) or _is_exit_text(combined):
            continue
        for name in candidates:
            if (combined == _compact_text(name) if exact else _name_matches_interact_text(combined, name)):
                return name
    return None


def _try_open_nearby_dialogue(
    runtime,
    navigator,
    detector,
    candidates: Sequence[str],
    *,
    wait_s: float,
    clock: Callable[[], float],
    visit_config: NpcChatConfig | None = None,
    seeking_chat: bool = False,
    on_interact=None,
    expected_nickname: str = "",
    call_name: str = "",
) -> Literal["in_dialogue", "not_found", "wrong_dialogue", "stopped"]:
    strict = visit_config is not None and visit_config.nav_mode == "nearby_only"
    full_names = {_compact_text(name) for name in candidates} if strict else set()
    deadline = clock() + max(0.0, wait_s)
    interact_attempts = 0
    last_interact_at = -1e9
    hud_before_interact = False
    modal_cancel_attempts = 0
    wrong_speaker_exits = 0
    last_opening: tuple[str, ...] = ()
    while True:
        if runtime.stopped:
            return "stopped"
        frame = runtime.capture()
        if visit_config is not None and not seeking_chat:
            frame, state, waited = _visit_frame(
                runtime, detector, frame, visit_config, clock, reply_names=(expected_nickname, call_name),
            )
            deadline += waited
        else:
            state = _inspect_frame(runtime, detector, frame, stop_on_chat=visit_config is not None)
        if runtime.stopped:
            return "stopped"
        if _stale_frame(runtime):
            continue
        if state.in_dialogue:
            if visit_config is not None and _plain_dialogue(state):
                _advance_bubble(runtime, state)
                # Allow the next option or interaction hint to fade in after a long greeting.
                deadline = max(deadline, clock() + max(0.0, wait_s))
                continue
            if visit_config is not None and getattr(state, "waiting_dots", False) and not state.choices:
                if clock() >= deadline:
                    raise visit_dialogue.NeedsUser("等待开场对话动画超时")
                runtime.sleep(WAITING_DOTS_SLEEP_S)
                continue
            speaker_status, speaker = _check_dialogue_speaker(runtime, frame, candidates)
            if runtime.stopped:
                return "stopped"
            if speaker_status == "other":
                runtime.log(
                    f"【自动找友邻聊天】检测到当前对话为非目标友邻「{speaker}」（目标「{candidates[0]}」），拒绝接管。"
                )
                if visit_config is not None:
                    raise visit_dialogue.NeedsUser("当前对话对象与访问目标不符")
                if wrong_speaker_exits < 1 and _wait_dialogue_exit(runtime, detector, clock=clock):
                    if runtime.stopped:
                        return "stopped"
                    wrong_speaker_exits += 1
                    deadline = max(deadline, clock() + max(0.0, wait_s))
                    continue
                return "stopped" if runtime.stopped else "wrong_dialogue"
            if strict and (speaker_status != "match" or _compact_text(speaker) not in full_names):
                # Allow the nameplate to fade in without advancing any dialogue.
                if clock() >= deadline:
                    raise visit_dialogue.NeedsUser(f"无法确认对话对象为「{candidates[0]}」")
                runtime.sleep(POLL_INTERVAL_S)
                continue
            # The chat session handles opening events and waits for late menu buttons.
            if seeking_chat:
                return "in_dialogue"
            # An event may be shown before the main menu, including on a gift-only visit.
            if (visit_config is not None and state.choices
                    and not any(_reply_key(c.text) == REQUEST_OFFER for c in state.choices)
                    and not _visit_menu(state)):
                keys = tuple(_reply_key(c.text) for c in state.choices)
                if last_opening == keys:
                    if clock() >= deadline:
                        raise visit_dialogue.NeedsUser("开场选项一直未消失")
                    runtime.sleep(POLL_INTERVAL_S)
                    continue
                last_opening = keys
                choice, reason = state.reply or visit_dialogue.choose_reply(
                    runtime, frame, visit_config, state.choices, expected_nickname, call_name=call_name,
                )
                if runtime.stopped:
                    return "stopped"
                if runtime.click_box(choice.box, post_delay=CHOICE_CLICK_DELAY_S) is False:
                    raise visit_dialogue.NeedsUser("未能确认开场对话操作")
                runtime.log(f"【友邻任务】{reason}")
                continue
            return "in_dialogue"
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return "stopped"
        if cancel_box is not None and visit_config is not None:
            raise visit_dialogue.NeedsUser("出现文本输入框")
        if cancel_box is not None and modal_cancel_attempts < MAX_MODAL_CANCEL_RETRIES:
            modal_cancel_attempts += 1
            runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
            runtime.log("【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过。")
            deadline = max(deadline, clock() + 1.8)
            continue
        matched = _match_nearby_interact(navigator, frame, candidates, runtime=runtime, detector=detector, exact=strict)
        if runtime.stopped:
            return "stopped"
        if matched is not None:
            if interact_attempts > 0 and (clock() - last_interact_at) < INTERACT_RETRY_COOLDOWN_S:
                runtime.sleep(POLL_INTERVAL_S)
                continue
            if interact_attempts >= MAX_INTERACT_RETRIES:
                return "not_found"
            interact_attempts += 1
            if on_interact:
                on_interact()
            # 立刻按交互键，再基于已截取的按前帧判定 HUD 状态并打同步日志（消除 ~425ms+100ms IPC 延迟）。
            runtime.press_key("interact", post_delay=INTERACT_POST_DELAY_S)
            hud_before_interact = _is_main_hud_safe(runtime, frame)
            runtime.log(f"【自动找友邻聊天】检测到面前友邻「{matched}」，按交互键发起对话（第 {interact_attempts} 次）。")
            last_interact_at = clock()
            deadline = max(deadline, last_interact_at + POST_INTERACT_WAIT_S)
            continue
        if interact_attempts > 0:
            # 主界面 HUD 消失代表进入对话镜头转场，拉长等待上限但保持高频轮询以便气泡一出即返回。
            if hud_before_interact and not _is_main_hud_safe(runtime, frame):
                deadline = max(deadline, last_interact_at + POST_INTERACT_TRANSITION_WAIT_S)
            if clock() < deadline:
                runtime.sleep(POLL_INTERVAL_S)
                continue
        if clock() >= deadline:
            return "not_found"
        runtime.sleep(POLL_INTERVAL_S)


def _plain_dialogue(state):
    """A visible bubble with no choices, even when the nameplate is unreadable."""
    return getattr(state, "has_bubble", False) and not (state.choices or state.pills or state.waiting_dots)


def _advance_bubble(runtime, state, delay=SKIP_POST_DELAY_S):
    """Click inside plain dialogue, away from the right-hand menu."""
    if runtime.stopped or _stale_frame(runtime) or not _plain_dialogue(state):
        return
    if runtime.click(640, 610, post_delay=delay) is False and not runtime.stopped:
        runtime.press_key("skip", post_delay=delay)


def _wait_dialogue_exit(
    runtime,
    detector,
    *,
    clock: Callable[[], float],
    timeout_s: float = EXIT_WAIT_TIMEOUT_S,
    guarded: bool = False,
    observe=None,
    visit_config=None,
    on_menu=None,
) -> bool:
    """等待对话完全退回大世界；若从二级菜单退回一级菜单（如出现「晚点再聊。」），自动补点退出。"""
    start_at = clock()
    base_timeout = max(0.0, timeout_s)
    deadline = start_at + base_timeout
    hard_deadline = start_at + max(base_timeout, min(EXIT_WAIT_HARD_TIMEOUT_S, base_timeout * 3.0))
    absent_frames = 0
    last_exit_click_at = -1e9
    exit_clicks = 0
    last_click_key: tuple[str, tuple[int, int, int, int]] | None = None
    same_click_streak = 0
    empty_pill_ocr_retries = 0
    handled_events = set()
    while clock() < deadline and clock() < hard_deadline:
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if observe is not None:
            observe(frame)
        frame, state, waited = _visit_frame(
            runtime, detector, frame, visit_config, clock, allow_choice_ocr=True, affinity=True, events_only=guarded,
        )
        deadline += waited
        hard_deadline += waited
        if runtime.stopped:
            return False
        if _stale_frame(runtime):
            continue
        if state.in_dialogue:
            absent_frames = 0
            if state.pills and not state.choices:
                # 看到选项胶囊却 OCR 全空时禁止发 skip（MouseLeft 可能盲点未知选项），短暂重试后退出。
                empty_pill_ocr_retries += 1
                if empty_pill_ocr_retries > MAX_EMPTY_PILL_OCR_RETRIES:
                    return False
                runtime.sleep(POLL_INTERVAL_S)
                continue
            empty_pill_ocr_retries = 0
            if on_menu and on_menu(frame, state):
                return True
            exit_choice = (_visit_exit_choice(state) if guarded else
                           next((c for c in state.choices if _is_exit_text(c.text)), None))
            if guarded and state.choices and exit_choice is None and not _visit_menu(state):
                # An incidental speaker can interrupt a visit. Only handle verified
                # harmless replies here, never hand that speaker the target's tasks.
                reply = visit_dialogue.event_reply(runtime, frame, state.choices)
                if reply is None:
                    raise visit_dialogue.NeedsUser("退出前出现未知对话")
                signature = visit_dialogue.group_key(c.text for c in state.choices)
                if signature in handled_events:
                    runtime.sleep(POLL_INTERVAL_S)
                    continue
                if runtime.stopped or runtime.click_box(reply.box, post_delay=CHOICE_CLICK_DELAY_S) is False:
                    return False
                handled_events.add(signature)
                runtime.log(f"【友邻任务】退出前处理日常对话 · {reply.text}")
                continue
            now = clock()
            if exit_choice is not None and (now - last_exit_click_at) >= CHOICE_CLICK_DELAY_S:
                click_key = ("exit", exit_choice.box)
                next_streak = same_click_streak + 1 if click_key == last_click_key else 1
                if exit_clicks >= MAX_EXIT_CLICK_ATTEMPTS or next_streak > MAX_CONSECUTIVE_SAME_EXIT_CLICKS:
                    return False
                exit_clicks += 1
                last_click_key = click_key
                same_click_streak = next_streak
                last_exit_click_at = now
                runtime.click_box(exit_choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                deadline = min(hard_deadline, max(deadline, clock() + 1.5))
                continue
            if _plain_dialogue(state):
                if guarded or visit_config is not None:
                    _advance_bubble(runtime, state)
                else:
                    runtime.press_key("skip", post_delay=SKIP_POST_DELAY_S)
                continue
            runtime.sleep(WAITING_DOTS_SLEEP_S if state.waiting_dots else POLL_INTERVAL_S)
            continue
        empty_pill_ocr_retries = 0
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return False
        if cancel_box is not None:
            if guarded:
                raise visit_dialogue.NeedsUser("退出前出现文本输入框")
            absent_frames = 0
            now = clock()
            if (now - last_exit_click_at) >= CHOICE_CLICK_DELAY_S:
                click_key = ("cancel", cancel_box)
                next_streak = same_click_streak + 1 if click_key == last_click_key else 1
                if exit_clicks >= MAX_EXIT_CLICK_ATTEMPTS or next_streak > MAX_CONSECUTIVE_SAME_EXIT_CLICKS:
                    return False
                exit_clicks += 1
                last_click_key = click_key
                same_click_streak = next_streak
                last_exit_click_at = now
                runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
                deadline = min(hard_deadline, max(deadline, clock() + 1.5))
            else:
                runtime.sleep(POLL_INTERVAL_S)
            continue
        if _is_main_hud_safe(runtime, frame):
            return True
        absent_frames += 1
        # An ability cutscene can briefly hide both the bubble and the menu.
        if absent_frames >= DIALOGUE_EXIT_CONFIRM_FRAMES and on_menu is None and observe is None:
            return True
        runtime.sleep(POLL_INTERVAL_S)
    return False


MAP_OPEN_FAILED_REASONS: frozenset[str] = frozenset({"map_open_failed", "map_unavailable"})


@dataclass(frozen=True)
class _NavAttemptResult:
    arrived: bool
    failure_reason: str | None = None


def _clear_tracker_failure_reason(tracker: Any) -> None:
    del tracker
    beacon_nav_mod = sys.modules.get("obsyc.agent.navigation.beacon_nav")
    clear_fn = (
        getattr(beacon_nav_mod, "clear_last_map_tracking_failure", None)
        if beacon_nav_mod is not None
        else None
    )
    if callable(clear_fn):
        clear_fn()


def _read_tracker_failure_reason(tracker: Any) -> str | None:
    direct = getattr(tracker, "last_failure_reason", None)
    if isinstance(direct, str) and direct:
        return direct
    beacon_nav_mod = sys.modules.get("obsyc.agent.navigation.beacon_nav")
    getter = (
        getattr(beacon_nav_mod, "get_last_map_tracking_failure", None)
        if beacon_nav_mod is not None
        else None
    )
    if callable(getter):
        reason = getter()
        if isinstance(reason, str) and reason:
            return reason
    return None


def _track_and_navigate_detail(
    runtime,
    navigator,
    tracker,
    config: NpcChatConfig,
    *,
    canceler: Callable[..., Any] | None = None,
) -> _NavAttemptResult:
    matched_name: str | None = None
    tracker_failure_reason: str | None = None
    primary = config.target_candidates[0]
    aliases = config.target_candidates[1:]
    _clear_tracker_failure_reason(tracker)
    try:
        if aliases:
            try:
                ok = bool(tracker(runtime, primary, category="友邻", aliases=aliases))
            except TypeError:
                ok = False
                for candidate in config.target_candidates:
                    if runtime.stopped:
                        return _NavAttemptResult(False, "stopped")
                    _clear_tracker_failure_reason(tracker)
                    if tracker(runtime, candidate, category="友邻"):
                        matched_name = candidate
                        ok = True
                        break
                    tracker_failure_reason = _read_tracker_failure_reason(tracker)
                    if tracker_failure_reason in MAP_OPEN_FAILED_REASONS:
                        break
            else:
                if not ok:
                    tracker_failure_reason = _read_tracker_failure_reason(tracker)
            if ok and matched_name is None:
                matched_name = primary
        elif tracker(runtime, primary, category="友邻"):
            matched_name = primary
        else:
            tracker_failure_reason = _read_tracker_failure_reason(tracker)
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【自动找友邻聊天】地图追踪「{primary}」异常：{err}")
        tracker_failure_reason = "navigation_error"
    if matched_name is None:
        return _NavAttemptResult(False, tracker_failure_reason)

    effective_canceler = canceler
    if (
        effective_canceler is None
        and getattr(tracker, "__name__", "") == "start_map_tracking"
        and "beacon_nav" in getattr(tracker, "__module__", "")
    ):
        from obsyc.agent.navigation.beacon_nav import cancel_map_tracking

        effective_canceler = cancel_map_tracking

    other_candidates = tuple(c for c in config.target_candidates if c != matched_name)
    arrived = False
    nav_failure_reason: str | None = None
    skip_cleanup = False
    try:
        if other_candidates:
            try:
                arrived = bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s, aliases=other_candidates))
            except TypeError:
                arrived = bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s))
        else:
            arrived = bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s))
        if not arrived:
            raw_nav_reason = getattr(navigator, "last_failure_reason", None)
            if isinstance(raw_nav_reason, str) and raw_nav_reason:
                nav_failure_reason = raw_nav_reason
        return _NavAttemptResult(arrived, None if arrived else nav_failure_reason)
    except (TaskStopped, GameWindowClosed):
        skip_cleanup = True
        raise
    except NavigationError as err:
        runtime.log(f"【自动找友邻聊天】寻路前往「{matched_name}」异常：{err}")
        return _NavAttemptResult(False, "navigation_error")
    finally:
        # 寻路失败、超时或抛出异常（且窗口未关闭、未收到停止信号）时清理青色信标，避免残留 HUD。
        if not arrived and not skip_cleanup and not runtime.stopped and effective_canceler is not None:
            try:
                if other_candidates:
                    try:
                        effective_canceler(
                            runtime, target_name=matched_name, category="友邻", aliases=other_candidates,
                        )
                    except TypeError:
                        effective_canceler(runtime, target_name=matched_name, category="友邻")
                else:
                    effective_canceler(runtime, target_name=matched_name, category="友邻")
            except (TaskStopped, GameWindowClosed):
                raise
            except Exception as err:
                runtime.log(f"【自动找友邻聊天】清理残留地图信标失败（已忽略）：{err}")


def _track_and_navigate(
    runtime,
    navigator,
    tracker,
    config: NpcChatConfig,
    *,
    canceler: Callable[..., Any] | None = None,
) -> bool:
    return _track_and_navigate_detail(
        runtime, navigator, tracker, config, canceler=canceler,
    ).arrived


def _format_summary(config: NpcChatConfig, completed_rounds: int, reason: str) -> str:
    goal = "持续循环" if config.max_rounds == 0 else f"{config.max_rounds} 轮"
    return (
        f"【自动找友邻聊天】结束：目标「{config.target_name}」，"
        f"已完成 {completed_rounds} 轮（目标：{goal}），原因：{reason.rstrip('。')}。"
    )


def _indoor_nav_hint(target_name: str) -> str:
    return (
        f"连续 {MAX_CONSECUTIVE_NAV_FAILURES} 次未能定位/寻路到「{target_name}」。"
        "若当前在室内、友邻不在本星球或超出地图首屏 9 个头像槽，请先走到友邻面前并切换为「仅原地聊天」模式"
    )


def _map_unavailable_hint(target_name: str) -> str:
    return (
        f"未能打开地图界面，无法自动寻路前往「{target_name}」（当前可能处于室内或地图不可用场景），"
        "已停止重试。请先走到室外，或走到友邻面前并切换为「仅原地聊天」模式"
    )


@dataclass
class _SessionProgress:
    completed_rounds: int
    consecutive_unavailable: int
    stop: bool = False
    succeeded: bool = False
    exit_reason: str = ""
    ended_before_chat: bool = False


def _run_dialogue_session(
    runtime,
    detector,
    config: NpcChatConfig,
    *,
    completed_rounds: int,
    consecutive_unavailable: int,
    clock: Callable[[], float],
    avoided_replies: set[str] | None = None,
    hold_menu: bool = False,
    start_in_affinity: bool = False,
    expected_nickname: str | None = None,
    call_name: str = "",
) -> _SessionProgress:
    """推进单次对话会话（兼容情形 β 菜单直连多轮与情形 α 每轮退回主界面）。"""
    prog = _SessionProgress(completed_rounds, consecutive_unavailable)
    # None retains the legacy standalone chat action. A visit always passes a string,
    # including "" for a resident without a configured nickname.
    guarded = expected_nickname is not None
    session_avoided = avoided_replies if avoided_replies is not None else set()
    chat_option_clicked = False
    submenu_clicked = start_in_affinity
    submenu_entered = start_in_affinity
    check_after_line = False
    progressed_after_choice = False
    last_choice_click_at = -1e9
    last_reply_key = ""
    last_reply_at = -1e9
    last_none_log_at = -1e9
    last_group: tuple[str, ...] = ()
    no_dialogue_frames = 0
    consecutive_modal_cancels = 0
    empty_pill_ocr_retries = 0
    start_now = clock()
    round_deadline = start_now + config.round_timeout_s
    round_hard_deadline = start_now + config.round_timeout_s * 2.0

    def _stopped_progress() -> _SessionProgress:
        prog.stop = True
        prog.exit_reason = "收到手动停止信号"
        prog.succeeded = config.max_rounds == 0 and prog.completed_rounds > 0
        return prog

    while True:
        if runtime.stopped:
            return _stopped_progress()
        now_tick = clock()
        if now_tick >= round_deadline or now_tick >= round_hard_deadline:
            prog.stop = True
            prog.exit_reason = f"单轮对话超过 {config.round_timeout_s:.0f} 秒未完成，已安全停止"
            return prog

        frame = runtime.capture()
        frame, state, waited = _visit_frame(
            runtime, detector, frame, config if guarded else None, clock,
            affinity=submenu_entered or chat_option_clicked, reply_names=(expected_nickname, call_name),
            stop_on_chat=guarded and submenu_entered and not chat_option_clicked,
        )
        if waited:
            round_deadline += waited
            round_hard_deadline += waited
            now_tick += waited
            if chat_option_clicked:
                progressed_after_choice = True
        # OCR 耗时期间可能触发手动停止，动作派发前先复查避免补发点击或误增轮次。
        if runtime.stopped:
            return _stopped_progress()
        if _stale_frame(runtime):
            continue

        # 三圆点等待动画期间视为仍在对话中，不按 skip、不计消失帧。
        if state.waiting_dots and not state.choices:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            runtime.sleep(WAITING_DOTS_SLEEP_S)
            continue

        if state.choices:
            if check_after_line:
                if _check_dialogue_speaker(runtime, frame, config.target_candidates)[0] == "other":
                    raise visit_dialogue.NeedsUser("对白后对话对象改变")
                if runtime.stopped:
                    return _stopped_progress()
                if _stale_frame(runtime):
                    continue
                check_after_line = False
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            # 若当前轮已完成，总轮数将变为 completed_rounds + 1。
            next_needed = (
                config.max_rounds == 0
                or (prog.completed_rounds + (1 if chat_option_clicked else 0)) < config.max_rounds
            )
            try:
                # A story can itself offer “聊聊吗”. Only an affinity submenu
                # or a verified handoff from that submenu can start a daily chat.
                menu = _visit_menu(
                    state, include_exit=chat_option_clicked,
                    allow_chat=submenu_entered or chat_option_clicked or _affinity_menu(state),
                ) if guarded else state.choices
                if expected_nickname is not None and not menu:
                    keys = tuple(_reply_key(c.text) for c in state.choices)
                    if last_group == keys:
                        if clock() - last_reply_at > CHOICE_RECLICK_COOLDOWN_S:
                            raise visit_dialogue.NeedsUser("回复后选项一直未消失")
                        runtime.sleep(POLL_INTERVAL_S)
                        continue
                    last_group = keys
                    choice, reason = state.reply or visit_dialogue.choose_reply(
                        runtime, frame, config, state.choices, expected_nickname, call_name=call_name,
                    )
                    if runtime.stopped:
                        return _stopped_progress()
                    if _stale_frame(runtime):
                        last_group = ()
                        continue
                    decision = ChoiceDecision("click_reply", choice, reason)
                elif (guarded and hold_menu and chat_option_clicked and progressed_after_choice
                      and _affinity_menu(state)):
                    # A daily chat may disappear after use. A returning gift entry
                    # belongs to the next activity, never to the chat reply picker.
                    decision = ChoiceDecision("complete_and_exit", None, "已回到好感菜单")
                else:
                    last_group = ()
                    decision = select_dialogue_choice(
                        menu,
                        chat_option_clicked=chat_option_clicked,
                        progressed_after_choice=progressed_after_choice,
                        need_more_rounds=next_needed,
                        submenu_clicked=submenu_clicked,
                        submenu_entered=submenu_entered,
                        ignored_names=config.target_candidates,
                        avoided_replies=tuple(session_avoided),
                    )
                    if guarded and decision.action in ("click_reply", "none"):
                        raise visit_dialogue.NeedsUser("当前选项不属于可执行的友邻菜单")
            except visit_dialogue.UnknownChoices:
                if chat_option_clicked or now_tick >= round_deadline - 1:
                    raise
                # Never guess a pre-chat reply or extend the normal round timeout.
                last_group = ()
                runtime.sleep(POLL_INTERVAL_S)
                continue

            if decision.action in ("enter_submenu", "complete_and_enter_submenu") and decision.choice is not None:
                last_reply_key = ""
                if decision.action == "complete_and_enter_submenu":
                    prog.completed_rounds += 1
                    runtime.log(
                        f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮"
                        f"（回到一级菜单，点击「{decision.choice.text}」继续下一轮）。"
                    )
                else:
                    runtime.log(f"【自动找友邻聊天】点击一级入口「{decision.choice.text}」进入子菜单。")
                prog.consecutive_unavailable = 0
                chat_option_clicked = False
                progressed_after_choice = False
                submenu_clicked = True
                submenu_entered = True
                last_choice_click_at = clock()
                if decision.action == "complete_and_enter_submenu":
                    round_hard_deadline = last_choice_click_at + config.round_timeout_s * 2.0
                round_deadline = min(round_hard_deadline, last_choice_click_at + config.round_timeout_s)
                clicked = runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                if guarded and clicked is False:
                    raise visit_dialogue.NeedsUser("未能点击好感入口")
                continue

            if decision.action in ("click_chat", "complete_and_click_chat") and decision.choice is not None:
                last_reply_key = ""
                if decision.action == "complete_and_click_chat":
                    prog.completed_rounds += 1
                    runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮（菜单直连继续下一轮）。")
                else:
                    runtime.log(f"【自动找友邻聊天】点击聊天入口「{decision.choice.text}」。")
                prog.consecutive_unavailable = 0
                clicked = runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                if guarded and clicked is False:
                    raise visit_dialogue.NeedsUser("未能点击闲聊入口")
                chat_option_clicked = True
                submenu_clicked = False
                submenu_entered = False
                progressed_after_choice = False
                last_choice_click_at = clock()
                if decision.action == "complete_and_click_chat":
                    round_hard_deadline = last_choice_click_at + config.round_timeout_s * 2.0
                round_deadline = min(round_hard_deadline, last_choice_click_at + config.round_timeout_s)
                continue

            if decision.action == "wait":
                now = clock()
                if decision.choice is not None and (now - last_choice_click_at) >= CHOICE_RECLICK_COOLDOWN_S:
                    last_choice_click_at = now
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                else:
                    runtime.sleep(POLL_INTERVAL_S)
                continue

            if decision.action == "click_reply" and decision.choice is not None:
                if chat_option_clicked:
                    progressed_after_choice = True
                submenu_clicked = False
                last_reply_key = _reply_key(decision.choice.text)
                last_reply_at = clock()
                runtime.log(f"【自动找友邻聊天】{decision.reason}「{decision.choice.text}」。")
                clicked = runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                if guarded and clicked is False:
                    raise visit_dialogue.NeedsUser("回复未能确认，避免重复选择")
                continue

            # 缺少闲聊入口时，只有实际点过好感入口才沿用送礼菜单，不计闲聊次数。
            if hold_menu and decision.action in ("complete_and_exit", "exit_unavailable"):
                if decision.action == "complete_and_exit":
                    prog.succeeded = True
                    prog.completed_rounds += 1
                else:
                    prog.exit_reason = "当前对话无闲聊入口"
                prog.stop = True
                return prog

            if decision.action == "complete_and_exit":
                prog.completed_rounds += 1
                runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮，准备退出对话。")
                if decision.choice is not None:
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                    _wait_dialogue_exit(runtime, detector, clock=clock, guarded=guarded,
                                        visit_config=config if guarded else None)
                if config.max_rounds > 0 and prog.completed_rounds >= config.max_rounds:
                    prog.stop = True
                    prog.succeeded = True
                    prog.exit_reason = f"已完成目标 {prog.completed_rounds}/{config.max_rounds} 轮聊天"
                else:
                    # 尚未达标却在主菜单失去聊天入口，计一次不可用后退出本会话复查。
                    prog.consecutive_unavailable += 1
                    if prog.consecutive_unavailable >= MAX_CONSECUTIVE_UNAVAILABLE:
                        prog.stop = True
                        prog.exit_reason = f"连续 {MAX_CONSECUTIVE_UNAVAILABLE} 轮对话菜单中未发现聊天入口"
                return prog

            if decision.action == "exit_unavailable":
                prog.consecutive_unavailable += 1
                runtime.log(
                    f"【自动找友邻聊天】未发现「找你聊天」类选项（连续第 {prog.consecutive_unavailable} 次）："
                    f"{decision.reason}"
                )
                if decision.choice is not None:
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                    _wait_dialogue_exit(runtime, detector, clock=clock, guarded=guarded,
                                        visit_config=config if guarded else None)
                if prog.consecutive_unavailable >= MAX_CONSECUTIVE_UNAVAILABLE:
                    prog.stop = True
                    prog.exit_reason = f"连续 {MAX_CONSECUTIVE_UNAVAILABLE} 轮对话菜单中未发现聊天入口"
                return prog

            now = clock()
            if (now - last_none_log_at) >= 3.0:
                last_none_log_at = now
                labels = [c.text for c in state.choices]
                runtime.log(f"【自动找友邻聊天】当前选项未匹配安全动作（{decision.reason}）：{labels}")
            runtime.sleep(POLL_INTERVAL_S)
            continue

        # 自由文本输入弹窗（「请输入」+「取消」/「确认」）：直接点「取消」跳过，并记住刚触发弹窗的回复文案。
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return _stopped_progress()
        if cancel_box is not None:
            if guarded:
                raise visit_dialogue.NeedsUser("出现文本输入框")
            no_dialogue_frames = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            submenu_clicked = False
            now = clock()
            learned = ""
            if last_reply_key and (now - last_reply_at) <= AVOID_REPLY_WINDOW_S and last_reply_key not in session_avoided:
                session_avoided.add(last_reply_key)
                learned = last_reply_key
            if (now - last_choice_click_at) >= CHOICE_CLICK_DELAY_S:
                if consecutive_modal_cancels >= MAX_MODAL_CANCEL_RETRIES:
                    prog.stop = True
                    prog.succeeded = False
                    prog.exit_reason = f"连续 {MAX_MODAL_CANCEL_RETRIES} 次点击文本输入弹窗「取消」未关闭，已安全停止"
                    runtime.log(f"【自动找友邻聊天】{prog.exit_reason}。")
                    return prog
                consecutive_modal_cancels += 1
                last_choice_click_at = now
                # 不重置 round_deadline，防止无响应弹窗无限续命。
                runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
                if learned:
                    runtime.log(f"【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过（后续将避开选项「{learned}」）。")
                else:
                    runtime.log("【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过。")
            else:
                runtime.sleep(POLL_INTERVAL_S)
            continue

        # 检测到选项胶囊但 OCR 全空：严禁发 skip（MouseLeft 绑定会盲点未知选项），重试 OCR 仍全空则安全退出。
        if state.pills:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries += 1
            if empty_pill_ocr_retries > MAX_EMPTY_PILL_OCR_RETRIES:
                if guarded and not chat_option_clicked:
                    runtime.sleep(POLL_INTERVAL_S)
                    continue
                if guarded:
                    raise visit_dialogue.NeedsUser("对话选项无法识别")
                prog.stop = True
                prog.succeeded = False
                prog.exit_reason = f"检测到对话选项胶囊但连续 {MAX_EMPTY_PILL_OCR_RETRIES} 次 OCR 为空，为防误点已安全停止"
                runtime.log(f"【自动找友邻聊天】{prog.exit_reason}。")
                return prog
            runtime.sleep(POLL_INTERVAL_S)
            continue

        last_group = ()
        # 无选项胶囊：仍在米白气泡中则按 skip 推进（兼容 F / Space / MouseLeft）。
        if state.has_bubble or state.hit is not None:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            submenu_clicked = False
            if guarded:
                check_after_line = True
                _advance_bubble(runtime, state)
            else:
                runtime.press_key("skip", post_delay=SKIP_POST_DELAY_S)
            continue

        # 仅在确认无气泡/选项/三圆点后才检查主界面 HUD，避免对话正文提到「地图/手机」误判退出。
        hud = _is_main_hud_safe(runtime, frame)
        no_dialogue_frames = DIALOGUE_EXIT_CONFIRM_FRAMES if hud else no_dialogue_frames + 1
        if guarded and not hud:
            # Brief camera transitions are normal. A missing bubble alone never confirms a chat.
            if no_dialogue_frames >= 12:
                raise visit_dialogue.NeedsUser("未返回主画面，可能进入小游戏或其他互动")
            runtime.sleep(0.3)
            continue
        if runtime.stopped:
            return _stopped_progress()
        if no_dialogue_frames >= DIALOGUE_EXIT_CONFIRM_FRAMES:
            if guarded and not chat_option_clicked:
                prog.ended_before_chat = True
                prog.exit_reason = "普通对话已结束，尚未进入闲聊"
            elif chat_option_clicked and (not guarded or progressed_after_choice):
                prog.completed_rounds += 1
                prog.consecutive_unavailable = 0
                runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮（已回到主界面）。")
            return prog

        runtime.sleep(POLL_INTERVAL_S)


def run_npc_chat(
    runtime,
    config: NpcChatConfig,
    *,
    navigator,
    detector,
    tracker,
    canceler: Callable[..., Any] | None = None,
    clock: Callable[[], float] | None = None,
) -> NpcChatResult:
    """执行自动循环找指定友邻聊天状态机（支持室外寻路、室内原地、菜单直连与退回主界面复用）。"""
    clock_fn = task_time.monotonic if clock is None else clock
    completed_rounds = 0
    nav_attempts = 0
    consecutive_nav_failures = 0
    consecutive_unavailable = 0
    skip_next_reacquire_wait = False
    avoided_replies: set[str] = set()
    exit_reason = ""
    succeeded = False

    goal_text = "持续循环（手动停止）" if config.max_rounds == 0 else f"{config.max_rounds} 轮"
    runtime.log(f"【自动找友邻聊天】启动：目标「{config.target_name}」，计划 {goal_text}，定位模式={config.nav_mode}。")

    try:
        while True:
            if runtime.stopped:
                exit_reason = "收到手动停止信号"
                succeeded = config.max_rounds == 0 and completed_rounds > 0
                break
            if config.max_rounds > 0 and completed_rounds >= config.max_rounds:
                exit_reason = f"已完成目标 {completed_rounds}/{config.max_rounds} 轮聊天"
                succeeded = True
                break

            # 优先复用已在对话中或面前的 [F] <target_name>，避免每轮重复开地图。
            probe_wait_s = 0.0 if skip_next_reacquire_wait else config.reacquire_wait_s
            skip_next_reacquire_wait = False
            probe = _try_open_nearby_dialogue(
                runtime, navigator, detector, config.target_candidates,
                wait_s=probe_wait_s, clock=clock_fn,
            )
            if probe == "stopped":
                exit_reason = "收到手动停止信号"
                succeeded = config.max_rounds == 0 and completed_rounds > 0
                break
            if probe == "wrong_dialogue":
                exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                succeeded = False
                break

            if probe == "not_found":
                if config.nav_mode == "nearby_only":
                    succeeded = completed_rounds > 0
                    exit_reason = (
                        f"附近未再检测到 [F] {config.target_name}（仅原地模式，已安全结束）"
                        if completed_rounds > 0
                        else f"附近未检测到 [F] {config.target_name}，请靠近友邻后重试（当前为仅原地模式）"
                    )
                    break

                def _recheck_dialogue_compatible() -> Literal["none", "ok", "wrong", "stopped"]:
                    recheck_frame = runtime.capture()
                    if not _inspect_frame(runtime, detector, recheck_frame, allow_choice_ocr=False).in_dialogue:
                        return "stopped" if runtime.stopped else "none"
                    status, speaker = _check_dialogue_speaker(runtime, recheck_frame, config.target_candidates)
                    if runtime.stopped:
                        return "stopped"
                    if status == "other":
                        runtime.log(
                            f"【自动找友邻聊天】检测到当前对话为非目标友邻「{speaker}」（目标「{config.target_name}」），拒绝接管。"
                        )
                        if _wait_dialogue_exit(runtime, detector, clock=clock_fn):
                            return "stopped" if runtime.stopped else "none"
                        return "stopped" if runtime.stopped else "wrong"
                    return "ok"

                # 开地图寻路前再补检一帧，防止慢淡入/转场完成的对话被误切去开地图；非目标友邻拒绝接管。
                pre_nav = _recheck_dialogue_compatible()
                if pre_nav == "stopped":
                    exit_reason = "收到手动停止信号"
                    succeeded = config.max_rounds == 0 and completed_rounds > 0
                    break
                if pre_nav == "wrong":
                    exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                    succeeded = False
                    break
                if pre_nav == "none":
                    nav_attempts += 1
                    runtime.log(f"【自动找友邻聊天】附近未见「{config.target_name}」，启动地图信标寻路（第 {nav_attempts} 次）……")
                    nav_res = _track_and_navigate_detail(runtime, navigator, tracker, config, canceler=canceler)
                    if runtime.stopped:
                        exit_reason = "收到手动停止信号"
                        succeeded = config.max_rounds == 0 and completed_rounds > 0
                        break
                    if not nav_res.arrived:
                        # 寻路返回 False（如 open_map 对话保护）时补检是否已进目标对话，命中则不计失败。
                        post_fail = _recheck_dialogue_compatible()
                        if post_fail == "stopped":
                            exit_reason = "收到手动停止信号"
                            succeeded = config.max_rounds == 0 and completed_rounds > 0
                            break
                        if post_fail == "wrong":
                            exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                            succeeded = False
                            break
                        if post_fail == "none":
                            if nav_res.failure_reason in MAP_OPEN_FAILED_REASONS:
                                exit_reason = _map_unavailable_hint(config.target_name)
                                break
                            consecutive_nav_failures += 1
                            if consecutive_nav_failures >= MAX_CONSECUTIVE_NAV_FAILURES:
                                exit_reason = _indoor_nav_hint(config.target_name)
                                break
                            runtime.sleep(POLL_INTERVAL_S)
                            continue
                    else:
                        opened = _try_open_nearby_dialogue(
                            runtime, navigator, detector, config.target_candidates,
                            wait_s=config.reacquire_wait_s, clock=clock_fn,
                        )
                        if opened == "stopped":
                            exit_reason = "收到手动停止信号"
                            succeeded = config.max_rounds == 0 and completed_rounds > 0
                            break
                        if opened == "wrong_dialogue":
                            exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                            succeeded = False
                            break
                        if opened == "not_found":
                            consecutive_nav_failures += 1
                            if consecutive_nav_failures >= MAX_CONSECUTIVE_NAV_FAILURES:
                                exit_reason = _indoor_nav_hint(config.target_name)
                                break
                            # 刚等完一轮 reacquire_wait_s，下轮首检跳过空等避免 5s 发呆。
                            skip_next_reacquire_wait = True
                            continue

            consecutive_nav_failures = 0
            prog = _run_dialogue_session(
                runtime, detector, config,
                completed_rounds=completed_rounds,
                consecutive_unavailable=consecutive_unavailable,
                clock=clock_fn,
                avoided_replies=avoided_replies,
            )
            completed_rounds = prog.completed_rounds
            consecutive_unavailable = prog.consecutive_unavailable
            if prog.stop:
                exit_reason = prog.exit_reason
                succeeded = prog.succeeded
                break
    except TaskStopped:
        runtime.log(_format_summary(config, completed_rounds, "收到手动停止信号"))
        raise

    runtime.log(_format_summary(config, completed_rounds, exit_reason))
    return NpcChatResult(succeeded, config.target_name, completed_rounds, exit_reason, nav_attempts)


@agent_action("obsyc.npc_chat")
class NpcChatAction(CustomAction):
    """Automatic cyclic chat with a chosen villager (overworld nav or nearby-only)."""

    def run(self, context, argv):
        from obsyc.agent.daily.runtime import Runtime
        from obsyc.agent.navigation.beacon_nav import BeaconNavigator, cancel_map_tracking, start_map_tracking

        runtime = Runtime(context, allow_background=False)
        try:
            config = parse_npc_chat_params(argv.custom_action_param)
        except ValueError as err:
            runtime.log(f"【自动找友邻聊天】参数无效：{err}")
            return False

        result = run_npc_chat(
            runtime,
            config,
            navigator=BeaconNavigator(runtime),
            detector=DialogueDetector(
                vertical_scale_fn=lambda: runtime.capture_vertical_scale,
                horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
            ),
            tracker=start_map_tracking,
            canceler=cancel_map_tracking,
        )
        return result.succeeded
