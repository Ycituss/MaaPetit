"""Shared choice vocabulary for cyclic chat and per-neighbor visits."""

from dataclasses import dataclass, field
from typing import Sequence

from obsyc.agent.daily.catalog import DEFAULT_DIALOGUE_CHOICE_BLACKLIST
from obsyc.agent.zh_text import normalize_zh_ocr


@dataclass(frozen=True)
class ChoiceItem:
    text: str
    box: tuple[int, int, int, int]
    is_pill: bool = True
    video_score: float | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _FrameState:
    has_bubble: bool
    pills: tuple[tuple[int, int, int, int], ...]
    waiting_dots: bool
    hit: object | None
    choices: tuple[ChoiceItem, ...]
    # A verified automatic reply belongs only to this exact frame.
    reply: tuple[ChoiceItem, str] | None = None

    @property
    def in_dialogue(self) -> bool:
        return bool(self.has_bubble or self.pills or self.waiting_dots or self.hit is not None or self.choices)


# 一级对话菜单中继入口（公测文案会随机轮换，如「找你有点事。」「有点事找你。」，不计作完成轮次）。
SUBMENU_CHOICE_KEYWORDS: tuple[str, ...] = (
    "找你有点事", "有点事找你", "有事找你", "找你有事", "有事想找你", "有点事",
    "他にも用があるんだけど",
)
# 二级聊天入口（公测文案会随机轮换，如「找你聊天。」「聊点什么吗？」「闲聊一下。」「和你聊聊。」「我们聊天吧？」）。
CHAT_CHOICE_KEYWORDS: tuple[str, ...] = (
    "找你聊天", "我们聊天吧", "聊天吧", "和你聊聊", "陪我聊聊", "找你聊聊",
    "聊一聊", "闲聊", "聊点什么", "聊聊吗", "聊聊天",
    "随便聊聊", "再聊聊", "陪你聊聊", "一起聊聊", "聊会儿", "聊两句", "说说话", "唠唠",
    "おしゃべりでもしない",
)
# 二级菜单未知随机聊天变体兜底词组（避免裸单字「谈/说」误中「谈钱吧」等议价或功能项）。
_SUBMENU_CHAT_FALLBACK_KEYWORDS: tuple[str, ...] = (
    "聊", "谈天", "谈心", "谈谈", "谈点", "说说话", "说说近况", "说说趣事",
)
_SUBMENU_CHAT_FALLBACK_BLOCKLIST: tuple[str, ...] = (
    "谈钱", "谈价", "价格", "买", "卖",
)
EXIT_CHOICE_KEYWORDS: tuple[str, ...] = (
    "现在没事了", "没事了", "没什么事", "暂时没事",
    "晚点再聊", "待会再聊", "一会儿再聊",
    "下次再聊", "下次聊", "下次再说", "下次再来", "改天再聊", "回头再聊", "有空再聊",
    "我想好再找你", "想好再找你", "想好了再",
    "先不聊了", "先不了", "先不玩", "我随便逛逛", "我再想想", "让我再想想", "晚点再出发",
    "不打扰了", "再见", "先走了", "回见", "离开", "取消",
    "もう大丈夫、またね", "もう大丈夫,またね", "もう大丈夫またね",
)
# 自动同步 daily/catalog.py 中的全量友邻/功能 NPC 黑名单，排除聊天入口、一级入口与退出项后全部拦截。
_CHAT_AND_SUBMENU_EXCLUSIONS: frozenset[str] = frozenset((
    *SUBMENU_CHOICE_KEYWORDS,
    *CHAT_CHOICE_KEYWORDS,
    "聊天",
))
# Only the opt-in request flow may select this, never an ordinary chat reply.
REQUEST_OFFER = "我能帮你做什么"
_EXTRA_SKIP_CHOICE_KEYWORDS: tuple[str, ...] = (
    REQUEST_OFFER,
    "送礼", "赠礼", "赠送", "去星空街市", "传送", "购买", "商店", "充值", "兑换",
    "委托", "帮忙", "拍照", "合影", "邀约", "装扮", "搬家", "管理", "浇水",
    "星の海の旅", "スターマーケット", "おすすめコーデ",
)
SKIP_CHOICE_KEYWORDS: tuple[str, ...] = tuple(dict.fromkeys((
    *_EXTRA_SKIP_CHOICE_KEYWORDS,
    *(
        kw
        for kw in DEFAULT_DIALOGUE_CHOICE_BLACKLIST
        if kw not in _CHAT_AND_SUBMENU_EXCLUSIONS
        and not any(exit_kw in kw for exit_kw in EXIT_CHOICE_KEYWORDS)
    ),
)))

def _compact_text(text: str) -> str:
    return "".join(normalize_zh_ocr(str(text or "")).split())


def _matches_any(text: str, keywords: Sequence[str]) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    return any(kw in compact for kw in keywords)


def _is_exit_text(text: str) -> bool:
    return _matches_any(text, EXIT_CHOICE_KEYWORDS)


def _is_skip_text(text: str) -> bool:
    return _matches_any(text, SKIP_CHOICE_KEYWORDS)


def _is_submenu_text(text: str) -> bool:
    return _matches_any(text, SUBMENU_CHOICE_KEYWORDS) and not _is_exit_text(text) and not _is_skip_text(text)
