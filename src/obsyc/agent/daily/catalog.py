"""Verified 《星布谷地》(Petit Planet) daily task constants from ed.obb."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any, Literal

from obsyc.agent.zh_text import normalize_zh_ocr


@dataclass(frozen=True)
class ModuleResult:
    label: str
    status: str  # "done" | "skipped" | "not_found" | "failed" | "stopped"
    summary: str


def stopped_module_result(label: str) -> ModuleResult:
    """Build a consistent non-completed result when a module exits early on stop."""
    return ModuleResult(label, "stopped", "检测到停止请求，已提前结束")


# Daily limits & price reset clocks (BStoreGoodsPriceCfg, BCropTradingLimitCfg, etc.)
STAR_ANCHOR_DAILY_LIMIT = 3
CROP_MARKET_DAILY_LIMIT = 200       # BCropTradingLimitCfg (slot 154)
CROP_MARKET_PRICE_RESET_HOURS = (12, 20)  # CROP_MARKET_CONST_TYPE_DAILY_PRICE_RESET_TIME (slot 155)
REBEL_OPEN_STONE_DAILY_LIMIT = 3    # 热贝尔开石每日 3 块

# All 14 Crop Market crops (slot 153): name -> (item_id, normal_pct, max_pct)
CROP_MARKET_CROPS: dict[str, tuple[int, int, int]] = {
    "小麦": (30215, 100, 300),
    "番茄": (30220, 100, 300),
    "甜瓜": (120008, 100, 300),
    "水稻": (120027, 100, 300),
    "百香果": (30261, 100, 300),
    "土豆": (120040, 100, 300),
    "菠萝": (120054, 100, 300),
    "卷心菜": (120068, 100, 300),
    "辣椒": (120082, 100, 300),
    "玉米": (0, 100, 300),
    "草莓": (120110, 100, 300),
    "黄瓜": (120124, 100, 300),
    "胡萝卜": (120138, 100, 300),
    "茄子": (120152, 100, 300),
}

# StarExpress resident recipients (slot 640) & Rider daily limits (slot 598)
STAR_EXPRESS_NPCS: tuple[str, ...] = (
    "蛮蛮",
    "绵朵莉",
    "热贝尔",
    "伊佐奇",
    "云果",
    "多杰朗",
    "萨飞里",
    "纳蕾娜",
    "哈佩诺",
    "缇卡",
    "鹤玉",
)
STAR_EXPRESS_DAILY_LOCAL_LIMIT = 3

# Verified resident gift preferences (slots 502 & 505) for low-cost NPC gifting
NPC_GIFT_PREFERENCES: dict[str, dict[str, tuple[str, ...]]] = {
    "绵朵莉": {"like": ("玩偶", "蓝色", "白色", "连衣裙"), "dislike": ("金属",)},
    "幻雪": {"like": ("书架", "书桌", "紫色", "连衣裙"), "dislike": ()},
    "伊佐奇": {"like": ("黄色", "木制", "野营装饰", "运动"), "dislike": ()},
    "云果": {"like": ("竹制", "农牧装饰", "红色", "绿色"), "dislike": ("塑料", "黑色")},
    "多杰朗": {"like": ("红色", "橙色", "藤草", "帽子"), "dislike": ("金属",)},
    "巴彦": {"like": ("石头", "青绿色", "户外爱好者"), "dislike": ("塑料",)},
    "萨飞里": {"like": ("藤草", "棕色", "手套"), "dislike": ("浴缸",)},
}

# Verified resident OCR variant aliases (bidirectional lookup).
# Factual character-name / common OCR typo cross-check only; no external code copied.
# Canonical names match STAR_EXPRESS_NPCS & NPC_GIFT_PREFERENCES above; typo variants
# were cross-checked against public community name lists (dsk1D2A/planet-plugin, Xeraikexier/XerPLANETBot).
RESIDENT_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "艾莎莎尼": ("エササーニ",),
    "萨飞里": ("萨菲里",),
    "绵朵莉": ("棉朵莉",),
    "缇卡": ("媞卡",),
    "热贝尔": ("热贝儿",),
}


def resident_name_candidates(name: str) -> tuple[str, ...]:
    """Return deduplicated resident name candidates (input first) with bidirectional OCR aliases."""
    stripped = str(name or "").strip()
    if not stripped:
        return ()
    ordered: list[str] = [stripped]

    def _add(candidate: str) -> None:
        if candidate and candidate not in ordered:
            ordered.append(candidate)

    for canonical, aliases in RESIDENT_NAME_ALIASES.items():
        if stripped == canonical or stripped in aliases:
            _add(canonical)
            for alias in aliases:
                _add(alias)
    return tuple(ordered)


# 对话气泡左上肩部说话人名牌胶囊 ROI（1280x720 基准，y=488..540 位于气泡正文 y=535 上沿之上）。
DIALOGUE_SPEAKER_ROI: tuple[int, int, int, int] = (330, 488, 250, 52)
_CJK_SPEAKER_RE = re.compile(r"^[\u4e00-\u9fff]{2,5}$")
_SPEAKER_SENTENCE_PUNCT = frozenset("。！？!?，,、；;…")
_NON_SPEAKER_LABELS = frozenset({
    "请输入", "取消", "确认", "确定", "跳过", "继续", "对话", "提示", "自动", "历史", "关闭", "返回",
})
KNOWN_RESIDENT_NAMES: tuple[str, ...] = tuple(dict.fromkeys((
    *STAR_EXPRESS_NPCS,
    "幻雪", "巴彦", "艾莎莎尼", "莫白", "格连", "墨尔斯", "西薇", "阿莱", "谷多曼",
    *RESIDENT_NAME_ALIASES.keys(),
    *(alias for aliases in RESIDENT_NAME_ALIASES.values() for alias in aliases),
)))

# 友邻与功能 NPC 对话选项黑名单（常驻自动对话与「自动找友邻聊天」共享同一真源）。
DEFAULT_DIALOGUE_CHOICE_BLACKLIST: tuple[str, ...] = (
    # 友邻（邻居）一级入口与日常互动菜单（覆盖解包全部随机句式变体）
    "有事找你",
    "有点事找你",
    "找你有点事",
    "聊一聊",
    "闲聊",
    "聊天",
    "和你聊聊",
    "陪我聊聊",
    "找你聊聊",
    "聊点什么",
    "送礼",
    "赠礼",
    "送礼物",
    "送份礼物",
    "赠送礼物",
    "送你礼物",
    "礼物送你",
    "礼物请收下",
    "聚餐",
    "一起去玩",
    "陪我逛一逛",
    "玩游戏吧",
    "玩小游戏",
    "查看指南",
    "开始游戏",
    "友邻服饰",
    "友邻衣橱",
    "推荐穿搭",
    "推荐新衣服",
    "推荐你一套新衣服",
    "换装",
    "搬家",
    "搬迁计划",
    "确认搬迁",
    "定居",
    "邀请入住",
    "一起散步",
    "邀你同行",
    "合影",
    # 友邻邀约控制与专属交互
    "原地等我",
    "跟紧我",
    "自由活动",
    "先玩到这",
    "下次再一起玩",
    "下次一起玩",
    "退出邀约",
    "进入邀约",
    "占卜一下",
    "兑换玩偶",
    "换个玩偶",
    "探险整备",
    "探险计划",
    "出去探险",
    "这次的探险",
    "斗虫",
    "听你唱歌",
    "海边唱歌",
    "交通问答",
    "猜个石",
    "猜猜石",
    "过两招",
    "切磋",
    "咏春",
    "买帽子",
    "继续除草",
    "先不除草",
    "暂停种植",
    "继续种植",
    "今天我生日",
    "今天你生日",
    "星订单",
    "牵星日的拥抱",
    "去看流星雨",
    # 友邻议价与买卖确认
    "再便宜",
    "便宜点",
    "便宜一点",
    "便宜一些",
    "谈钱吧",
    "不想参加竞价",
    # 功能 NPC / 商店 / 万象馆 / 航行传送菜单
    "星海旅行",
    "星海航行",
    "去星海",
    "去星空街市",
    "星空街市",
    "返回星球",
    "拜访好友",
    "送我回家",
    "晚点再出发",
    "逛街",
    "商店",
    "购买",
    "买点什么",
    "我想买点",
    "买东西",
    "出售",
    "卖东西",
    "卖闲置",
    "高价收购",
    "菜价",
    "今日菜市",
    "碎钱铺",
    "捐赠",
    "时光手簿",
    "生态建议",
    "万象礼券",
    "缔结挚友",
    "开石",
    "扩建",
    "改造",
    "兑换",
    # 友邻与功能菜单常见退回/收尾/二次确认项
    "没什么事",
    "没事了",
    "现在没事了",
    "暂时没事",
    "有其他的事",
    "还有其他事",
    "下次再说",
    "下次再来",
    "下次聊",
    "晚点再聊",
    "我想好再找你",
    "先不了",
    "先不玩",
    "再见",
    "回见",
    "我随便逛逛",
    "我再想想",
    "让我再想想",
    # 进食确认对话，避免自动对话误点继续食用浪费食物
    "继续食用",
    "确定食用",
    "确认食用",
)


def _compact_resident_text(text: str) -> str:
    return "".join(normalize_zh_ocr(str(text or "")).split())


def resident_name_matches_text(text: str, candidate: str) -> bool:
    """Match an OCR label against a resident name candidate (exact substring or >=3-char edge slice)."""
    compact = _compact_resident_text(text)
    target = _compact_resident_text(candidate)
    if not compact or not target:
        return False
    if target.casefold() in compact.casefold():
        return True
    if len(target) >= 3:
        return target[:2] in compact or target[-2:] in compact
    return False


def dialogue_speaker_roi(
    runtime: Any = None,
    *,
    vertical_scale: float | None = None,
    horizontal_scale: float | None = None,
) -> tuple[int, int, int, int]:
    """Return the speaker nameplate ROI adapted to non-16:9 vertical/horizontal capture scales."""
    raw_v = getattr(runtime, "capture_vertical_scale", 1.0) if vertical_scale is None else vertical_scale
    raw_h = getattr(runtime, "capture_horizontal_scale", 1.0) if horizontal_scale is None else horizontal_scale
    try:
        v_scale = max(0.5, min(1.5, float(raw_v)))
    except (TypeError, ValueError):
        v_scale = 1.0
    try:
        h_scale = min(1.0, max(0.4, float(raw_h)))
    except (TypeError, ValueError):
        h_scale = 1.0

    x, y, w, h = DIALOGUE_SPEAKER_ROI
    # 16:9 基准下保持精确常量，避免不必要的坐标抖动。
    if abs(v_scale - 1.0) >= 1e-4:
        pad = 4
        y0 = max(0, min(719, round(720 + (y - 720) * v_scale) - pad))
        y1 = max(y0 + 1, min(720, round(720 + (y + h - 720) * v_scale) + pad))
        y, h = y0, y1 - y0
    if h_scale < 0.999:
        centre = 640.0
        left = max(0, min(1279, round(centre + (x - centre) * h_scale)))
        right = max(left + 1, min(1280, round(centre + (x + w - centre) * h_scale)))
        x, w = left, right - left
    return (x, y, w, h)


def check_dialogue_speaker(
    runtime: Any,
    frame: Any,
    candidates: Sequence[str],
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[Literal["match", "other", "unknown"], str]:
    """校验已开对话气泡左上肩部名牌：明确识别为非目标友邻返回 `other`，OCR 为空/无名牌返回 `unknown`。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or not candidates:
        return ("unknown", "")
    speaker_roi = DIALOGUE_SPEAKER_ROI if roi is None and runtime is None else (roi or dialogue_speaker_roi(runtime))
    hits = ocr_fn(roi=speaker_roi, frame=frame)
    texts = [str(getattr(h, "text", "")).strip() for h in (hits or ()) if str(getattr(h, "text", "")).strip()]
    if not texts:
        return ("unknown", "")
    for text in texts:
        for cand in candidates:
            if resident_name_matches_text(text, cand):
                return ("match", text)
    target_set = {_compact_resident_text(c) for c in candidates if _compact_resident_text(c)}
    for text in texts:
        compact = _compact_resident_text(text)
        for known in KNOWN_RESIDENT_NAMES:
            if known not in target_set and known in compact:
                return ("other", known)
    for text in texts:
        compact = _compact_resident_text(text)
        if any(ch in _SPEAKER_SENTENCE_PUNCT for ch in compact):
            continue
        cleaned = compact.strip("[]【】()（）·:：-—「」『』")
        if cleaned not in _NON_SPEAKER_LABELS and _CJK_SPEAKER_RE.match(cleaned):
            return ("other", cleaned)
    return ("unknown", "")

# Official phone app labels (BMobilePhoneCfg slot 397 + BOpenStateCfg slot 525)
PHONE_APPS: dict[str, tuple[str, ...]] = {
    "lemi_footprints": ("络米足迹", "每日足迹"),
    "activity_center": ("活动中心", "活动"),
    "little_corner": ("小街角",),
    "star_express": ("星订单",),
    "curio_shop": ("奇物商城", "商城"),
    "curio_gacha": ("奇物礼盒",),
    "map": ("地图",),
    "stellar_bay": ("星湾",),
    "friend_social": ("友呼",),
    "memo": ("备忘录",),
    "camera": ("相机",),
    "photo_album": ("相册",),
    "planet_build": ("星球建设",),
    "appearance": ("穿搭盒子",),
    "diy_handbook": ("创想卡集",),
    "codex": ("拾光收藏",),
    "homi_decor": ("米友家装",),
    "life_guide": ("生活指南",),
    "unstuck": ("脱离",),
}

# Known daily/sign-in activity tabs (BActivityUICfg, slot 16)
ACTIVITY_DAILY_TABS: tuple[str, ...] = (
    "暖冬集雪签",
    "树下七日七盏茶",
    "种星成长礼",
    "冬天送温暖",
    "新春年货铺",
    "野咖啡代理店长",
    "新春节·暖洋欢聚",
    "叮铃！星礼节来临",
    "烟火迎新年",
    "牵星日，相遇星光",
    "致种星人的一封信",
)

# 78 rotating daily footprint missions (BDailyMissionGroupCfg, slot 161)
# grouped by Obsyc automation tier:
#   A: pure UI / single shop / wheel / photo
#   B: home fixed station (StarExpress / cooking / crafting / flower garden)
#   C: NPC & Galactic Bazaar social
#   D: open-world random collection / StarSea travel
DAILY_MISSION_TIERS: dict[str, tuple[str, ...]] = {
    "A": (
        "好运转盘",
        "种子购物",
        "家具购置",
        "积极靠岸",
        "摄影达人",
        "发型染色",
        "生物出售",
    ),
    "B": (
        "送货达人",
        "送货生涯",
        "烹饪佳肴",
        "鱼的菜肴",
        "海的佳肴",
        "创想制造",
        "盆景园艺",
        "装饰家园",
        "种植鲜花",
        "鲜花收获",
        "收获鲜花",
        "建桥专家",
        "通达之路",
        "海景微观",
        "虫景微观",
        "鱼景微观",
    ),
    "C": (
        "友邻赠礼",
        "友邻闲聊",
        "友邻合拍",
        "友邻农展",
        "友邻鱼展",
        "友邻虫展",
        "街市巡展",
        "街市鱼秀",
        "街市海秀",
        "赠花余香",
        "街乐果冻",
    ),
    "D": (
        "钓鱼生涯",
        "捕虫生涯",
        "稀有的虫",
        "赶海生涯",
        "伐木生涯",
        "挖矿生涯",
        "工匠收集",
        "贝壳收获",
        "惊喜土包",
        "飞的流星",
        "漂流的星",
        "星海登陆",
        "星海钓鱼",
        "拜访星球",
        "拜访惊喜",
    ),
}

# Route map from rotating daily mission title -> automated handler hint
DAILY_MISSION_ROUTES: dict[str, str] = {
    "好运转盘": "galactic_bazaar",
    "积极靠岸": "daily_shop",
    "摄影达人": "quick_photo",
    "送货达人": "star_express",
    "送货生涯": "star_express",
    "种子购物": "crop_market",
    "街乐果冻": "galactic_bazaar",
}


def classify_daily_mission(title: str) -> str | None:
    """Return automation tier ('A'/'B'/'C'/'D') if title matches a known daily mission."""
    normalized = normalize_zh_ocr(title)
    for tier, names in DAILY_MISSION_TIERS.items():
        for name in names:
            if name in normalized:
                return tier
    return None


def route_for_daily_mission(title: str) -> str | None:
    """Return target Obsyc handler key for an automatable rotating daily mission."""
    normalized = normalize_zh_ocr(title)
    for name, route in DAILY_MISSION_ROUTES.items():
        if name in normalized:
            return route
    return None
