"""Unified creature catalog (fish / shore / insect) for 《星布谷地》(Petit Planet).

Registration-free module safe to import from vision helpers, harvest stats, and
resident assist (`action/assist/harvest_vision.py`).

Primary Simplified Chinese species names and rarity tiers are loaded from
`resource/data/material_prices.json` (the shared single source of truth for
aquatic / coastal / terrestrial creatures) and combined with `fish_rarity.py`
plus Traditional Chinese and English aliases derived from the creature handbook.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import functools
from pathlib import Path
import re
from typing import Literal

from obsyc.agent.file_io import read_json
from obsyc.agent.fish_rarity import (
    ALL_KNOWN_FISH_NAMES,
    CHINESE_FISH_ALIASES,
    ENGLISH_FISH_ALIASES,
    RARE_TIERS,
    normalize_english_ocr_text,
    normalize_fish_lookup_name,
    resolve_fish_rarity,
    resolve_truncated_fish_name,
)
from obsyc.agent.zh_text import (
    ZH_RECIPE_AND_CROP_ALIASES,
    normalize_zh_recipe_name,
    to_simplified,
)
from obsyc.paths import app_root

CreatureKind = Literal["fish", "shore", "insect"]
HarvestKind = Literal["shore", "insect"]

ALL_CREATURE_KINDS: tuple[CreatureKind, ...] = ("fish", "shore", "insect")
HARVEST_KINDS: tuple[HarvestKind, ...] = ("shore", "insect")

_MATERIAL_CATEGORY_TO_KIND: dict[str, CreatureKind] = {
    "aquatic": "fish",
    "coastal": "shore",
    "terrestrial": "insect",
}

_QUALITY_TO_RARITY: dict[int, str] = {
    3: "gold",
    2: "purple",
    1: "normal",
    0: "normal",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Traditional Chinese in-game names for shore (coastal) and insect (terrestrial)
# creatures mapped to canonical Simplified Chinese ledger keys.
TRAD_SHORE_INSECT_ALIASES: dict[str, str] = {
    "九孔": "盘鲍",
    "兩點赤鋸鍬": "两点赤锯锹",
    "六腕輻射海星": "六腕辐射海星",
    "十三齒琴蝦蛄": "十三齿琴虾蛄",
    "升天鳳蝶": "升天剑凤蝶",
    "嘉翠蛺蝶": "嘉翠蛱蝶",
    "大王具足蟲": "大王具足虫",
    "大王花金龜": "大王花金龟",
    "大黑鰓金龜": "大黑鳃金龟",
    "天使紅蝦": "天使红虾",
    "天藍細蟌": "天蓝豆娘",
    "太陽海星": "太阳海星",
    "夾竹桃天蛾": "夹竹桃天蛾",
    "女神鳥尾蛤": "女神鸟尾蛤",
    "奶嘴海葵": "掌头海葵",
    "姬藍星天牛": "姬蓝星天牛",
    "密毛龍蝦": "密毛龙虾",
    "寬緣窗螢": "宽缘窗萤",
    "寶綠灰蝶": "宝绿灰蝶",
    "小丑鼠婦": "小丑鼠妇",
    "小豆長喙天蛾": "蜂鸟鹰蛾",
    "幽靈蛾": "幽灵蛾",
    "弧麗金龜": "弧丽金龟",
    "彩艷吉丁蟲": "彩艳吉丁虫",
    "彩虹吉丁蟲": "帝王彩吉丁",
    "彩虹螳螂蝦": "彩虹螳螂虾",
    "扁長細螯寄居蟹": "扁趾寄居蟹",
    "擁劍梭子蟹": "拥剑梭子蟹",
    "擬海螯蝦": "拟海螯虾",
    "收穫蟻": "收获蚁",
    "放屁蟲": "气步甲",
    "斑蘑海膽": "斑蘑海胆",
    "斑馬蝦蛄": "斑马螳螂虾",
    "斷溝龍蝦": "断沟龙虾",
    "日落蛾": "太阳蛾",
    "普通黃道蟹": "普通黄道蟹",
    "暴風雪豹紋守宮": "暴风雪豹纹守宫",
    "曙鳳蝶": "曙凤蝶",
    "木星鼠婦": "木星鼠妇",
    "椰子渦螺": "椰子螺",
    "橙端粉蝶": "鹤顶粉蝶",
    "機械蝦": "机械虾",
    "正直愛潔蟹": "正直爱洁蟹",
    "步行蟲": "步甲虫",
    "油畫海扇蛤": "油画海扇蛤",
    "波紋扁角葉甲": "波纹扁角叶甲",
    "波紋龍蝦": "波纹龙虾",
    "流星蛺蝶": "电蛱蝶",
    "海倫娜閃蝶": "光明女神闪蝶",
    "海神後海螯蝦": "海神后海螯虾",
    "海膽": "海胆",
    "海葵岩蝦": "海葵岩虾",
    "海螯蝦": "海螯虾",
    "海鳳梨": "海菠萝",
    "深海梯形蟹": "深海珊瑚蟹",
    "清潔蝦": "医生虾",
    "溝紋纖毛寄居蟹": "红纹寄居蟹",
    "漢堡貝": "汉堡贝",
    "火焰海膽": "火焰海胆",
    "猩紅蜻蜓": "猩红蜻蜓",
    "獨角仙": "独角仙",
    "玫瑰龍蝦": "玫瑰龙虾",
    "珠貝": "珠贝",
    "甘藷龜金花蟲": "甘薯龟花金虫",
    "白對蝦": "白对虾",
    "白玉蝸牛": "白玉蜗牛",
    "白金龜": "白金龟",
    "皇金鮑": "皇金鲍",
    "盲眼多螯蝦": "密刺盲龙虾",
    "直升機豆娘": "直升机豆娘",
    "眼斑龍蝦": "眼斑龙虾",
    "矮酸臭蟻": "矮酸臭蚁",
    "磯沙蠶": "博比特虫",
    "秀麗硬殼寄居蟹": "秀丽硬壳寄居蟹",
    "竹蟶": "竹蛏",
    "糖果條紋蝦": "糖果条纹虾",
    "紅天蛾": "红天蛾",
    "紅斑新岩瓷蟹": "红斑新岩瓷蟹",
    "紅星梭子蟹": "红星梭子蟹",
    "紅星藍弄蝶": "红星蓝弄蝶",
    "紅石蟹": "红石蟹",
    "紅翡翠球馬陸": "红翡翠球马陆",
    "紅裙偽珍蛺蝶": "红裙伪珍蛱蝶",
    "紅頸長角天牛": "桃红颈天牛",
    "紗鉤蛾": "纱钩蛾",
    "紫礁螯蝦": "紫礁螯虾",
    "紫紅蜻蜓": "晓褐蜻",
    "紫色海扇蛤": "紫海扇蛤",
    "細黃胡蜂": "细黄胡蜂",
    "綠岩龍蝦": "绿岩龙虾",
    "綠帶燕鳳蛾": "月亮蛾",
    "綠海膽": "绿海胆",
    "綠羅花金龜": "绿罗花金龟",
    "綠邊大猿金花蟲": "绿缘扁角叶甲",
    "綠鳳蝶": "虎纹剑尾凤蝶",
    "網絲蛺蝶": "网丝蛱蝶",
    "美人蝦": "美人虾",
    "肥胖禿頭蟹": "肥胖秃头蟹",
    "肥角鍬形蟲": "肥角锹甲",
    "脊尾齒指蝦蛄": "脊尾齿指虾蛄",
    "臭巨山蟻": "臭巨山蚁",
    "花園蔥蝸牛": "花园葱蜗牛",
    "蕁麻蛺蝶": "荨麻蛱蝶",
    "薄翅蜻蜓": "黄蜻",
    "薩維奇鋸鍬形蟲": "萨维奇锯锹",
    "藍大角花金龜": "蓝大角花金龟",
    "藍巨海菊蛤": "蓝巨海菊蛤",
    "藍灰蝶": "酢漿灰蝶",
    "藍蟹": "美味优游蟹",
    "藍額疏脈蜻": "蓝额疏脉蜻",
    "藍龍蝦": "蓝龙虾",
    "藤豹大蠶蛾": "藤豹大蚕蛾",
    "蘭花螳螂": "兰花螳螂",
    "虎紋對蝦": "虎纹对虾",
    "虎頭蜂": "虎头蜂",
    "蜜蜂蝦": "蜜蜂虾",
    "蜜蟻": "蜜罐蚁",
    "蝦蛄": "皮皮虾",
    "螢火蟲": "萤火虫",
    "螯龍蝦": "螯龙虾",
    "蠶蛾": "蚕蛾",
    "血紅環瓢蟲": "血红环瓢虫",
    "行軍蟻": "行军蚁",
    "豔粉蝶": "报喜斑粉蝶",
    "豹紋守宮": "豹纹守宫",
    "貓頭鷹環蝶": "猫头鹰环蝶",
    "醜招潮蟹": "丑招潮蟹",
    "金斑黑花金龜": "金斑黑花金龟",
    "銀目天蠶蛾": "银目天蚕蛾",
    "鋸緣青蟹": "青蟹",
    "鋸角雪螢": "锯角雪萤",
    "錦繡龍蝦": "锦绣龙虾",
    "長喙天蛾": "长喙天蛾",
    "長尾大蠶蛾": "长尾大蚕蛾",
    "長矛龍蝦": "长矛龙虾",
    "雀尾螳螂蝦": "雀尾螳螂虾",
    "雜色龍蝦": "杂色龙虾",
    "雞心蛤": "心鸟蛤",
    "雪人鼠婦": "雪人鼠妇",
    "雪蟲": "雪虫",
    "霸王葉春蜓": "霸王叶春蜓",
    "青山蝸牛": "青山蜗牛",
    "青帶鳳蝶": "青带凤蝶",
    "頑強黎明蟹": "胜利黎明蟹",
    "骷髏熊貓海鞘": "骷髅熊猫海鞘",
    "高腰海膽": "蓝礼服海胆",
    "麋鹿鬼豔鍬形蟲": "麋鹿鬼艳锹",
    "黃紉蜻蜓": "玉带蜻",
    "黃鳳蝶": "茴香凤蝶",
    "黑紫蛺蝶": "黑紫蛱蝶",
    "黑翅蜻蜓": "黑丽翅蜻",
}

# Normalized English in-game names for shore and insect creatures mapped to
# canonical Simplified Chinese ledger keys.
ENGLISH_SHORE_INSECT_ALIASES: dict[str, str] = {
    "angel red shrimp": "天使红虾",
    "argus spiny lobster": "眼斑龙虾",
    "army ant": "行军蚁",
    "aurora swallowtail": "曙凤蝶",
    "azure metallic hedge blue": "琉璃小灰蝶",
    "banded coral shrimp": "美人虾",
    "banded skimmer": "玉带蜻",
    "black chafer beetle": "大黑鳃金龟",
    "black crab": "青蟹",
    "blizzard leopard gecko": "暴风雪豹纹守宫",
    "blue crab": "美味优游蟹",
    "blue dasher": "蓝额疏脉蜻",
    "blue lobster": "蓝龙虾",
    "blue riverdamselfly": "天蓝豆娘",
    "blushing snail": "青山蜗牛",
    "bombardier beetle": "气步甲",
    "brown crab": "普通黄道蟹",
    "bubble tip anemone": "掌头海葵",
    "bumblebee": "熊蜂",
    "butterfly dragonfly": "黑丽翅蜻",
    "calico box crab": "花斑箱蟹",
    "calling fiddler crab": "丑招潮蟹",
    "candy red pill millipede": "红翡翠球马陆",
    "candy striped shrimp": "糖果条纹虾",
    "cape honey bee": "海角蜜蜂",
    "clown isopod": "小丑鼠妇",
    "coffee clearwing moth": "咖啡透翅天蛾",
    "common bluebottle": "青带凤蝶",
    "common flangetail": "霸王叶春蜓",
    "common mapwing": "网丝蛱蝶",
    "common red stag beetle": "两点赤锯锹",
    "common tiger": "虎斑蝶",
    "common yellow swallowtail": "茴香凤蝶",
    "constable butterfly": "电蛱蝶",
    "corrugated leaf beetle": "波纹扁角叶甲",
    "crimson marsh glider": "晓褐蜻",
    "crimson tip": "鹤顶粉蝶",
    "crystal crab": "水晶蟹",
    "cushion star": "海燕海星",
    "dark bee": "黑蜂",
    "dark stag beetle": "肥角锹甲",
    "deep sea clawed lobster": "拟海螯虾",
    "deep sea coral crab": "深海珊瑚蟹",
    "disk abalone": "盘鲍",
    "dung beetle": "蜣螂",
    "electric blue hermit crab": "秀丽硬壳寄居蟹",
    "elephant hawk moth": "红天蛾",
    "empress butterfly": "黑紫蛱蝶",
    "fiddler crab": "招潮蟹",
    "fire urchin": "火焰海胆",
    "firefly": "萤火虫",
    "five bar swordtail": "虎纹剑尾凤蝶",
    "flat clawed hermit crab": "扁趾寄居蟹",
    "flat rock crab": "裸掌盾牌蟹",
    "flower crab": "梭子蟹",
    "forest caterpillar hunter": "疆星步甲",
    "ghostly silkmoth": "幽灵蛾",
    "giant flower beetle": "蓝大角花金龟",
    "giant helicopter damselfly": "直升机豆娘",
    "giant hornet": "虎头蜂",
    "giant isopod": "大王具足虫",
    "giant land snail": "白玉蜗牛",
    "gold spotted flower chafer": "金斑黑花金龟",
    "golden emperor moth": "藤豹大蚕蛾",
    "golden mantis shrimp": "十三齿琴虾蛄",
    "goliath beetle": "大王花金龟",
    "great purple hairstreak": "宝绿灰蝶",
    "green abalone": "皇金鲍",
    "green banded urania": "月亮蛾",
    "green flat horned leaf beetle": "绿缘扁角叶甲",
    "green rock lobster": "绿岩龙虾",
    "green sea urchin": "绿海胆",
    "green tortoise beetle": "甘薯龟花金虫",
    "ground beetle": "步甲虫",
    "guava skipper": "红星蓝弄蝶",
    "harvester ant": "收获蚁",
    "heart cockle": "心鸟蛤",
    "helena morpho": "光明女神闪蝶",
    "hermit crab": "寄居蟹",
    "hingebeak shrimp": "机械虾",
    "honey bee": "蜜蜂",
    "honeypot ant": "蜜罐蚁",
    "hummingbird hawkmoth": "蜂鸟鹰蛾",
    "indigo beetle": "弧丽金龟",
    "jade baron": "嘉翠蛱蝶",
    "jewel beetle": "彩艳吉丁虫",
    "jupiter isopod": "木星鼠妇",
    "kabuto beetle": "独角仙",
    "keeltail mantis shrimp": "脊尾齿指虾蛄",
    "langoustine": "海螯虾",
    "leopard gecko": "豹纹守宫",
    "magnificent anemone shrimp": "海葵岩虾",
    "mantis": "螳螂",
    "mantis shrimp": "皮皮虾",
    "melo melo": "椰子螺",
    "metallic comb clawed beetle": "亮朽木甲",
    "metallic wood boring beetle": "帝王彩吉丁",
    "milky fiddler crab": "清白招潮蟹",
    "milu stag beetle": "麋鹿鬼艳锹",
    "moon crab": "胜利黎明蟹",
    "moon moth": "长尾大蚕蛾",
    "morgans sphinx moth": "长喙天蛾",
    "morning sun star": "太阳海星",
    "multicolored spiny oyster": "蓝巨海菊蛤",
    "neptune lobster": "海神后海螯虾",
    "odorous house ant": "矮酸臭蚁",
    "oleander hawk moth": "夹竹桃天蛾",
    "orchid mantis": "兰花螳螂",
    "ornate rock lobster": "锦绣龙虾",
    "owl butterfly": "猫头鹰环蝶",
    "painted lobster": "杂色龙虾",
    "pale grass blue": "酢漿灰蝶",
    "pea pebble crab": "豆形拳蟹",
    "peacock mantis shrimp": "雀尾螳螂虾",
    "pearl oyster": "珠贝",
    "pink spiny lobster": "玫瑰龙虾",
    "pronghorn spiny lobster": "密毛龙虾",
    "purple reef lobster": "紫礁螯虾",
    "purple scallop": "紫海扇蛤",
    "rainbow mantis shrimp": "彩虹螳螂虾",
    "razor clam": "竹蛏",
    "red egg crab": "正直爱洁蟹",
    "red false acraea": "红裙伪珍蛱蝶",
    "red necked longhorn beetle": "桃红颈天牛",
    "red spiny lobster": "断沟龙虾",
    "red spotted porcelain crab": "红斑新岩瓷蟹",
    "red swimming crab": "拥剑梭子蟹",
    "redbase jezebel": "报喜斑粉蝶",
    "regal thorny oyster": "猩猩海菊蛤",
    "ribbed cockle": "女神鸟尾蛤",
    "rimmed window firefly": "宽缘窗萤",
    "rosalia longhorn beetle": "姬蓝星天牛",
    "round bald crab": "肥胖秃头蟹",
    "royal cloak scallop": "油画海扇蛤",
    "sally lightfoot crab": "红石蟹",
    "sand striker": "博比特虫",
    "satin moth": "染雪毒蛾",
    "savagei stag beetle": "萨维奇锯锹",
    "scalloped spiny lobster": "波纹龙虾",
    "scarlet skimmer": "猩红蜻蜓",
    "sea cactus": "海仙人掌",
    "sea pineapple": "海菠萝",
    "sea urchin": "海胆",
    "silk moth": "蚕蛾",
    "six rayed star": "六腕辐射海星",
    "six spot ground beetle": "六星步甲",
    "sixbar swordtail": "升天剑凤蝶",
    "skeleton panda sea squirt": "骷髅熊猫海鞘",
    "skunk cleaner shrimp": "医生虾",
    "small tortoiseshell": "荨麻蛱蝶",
    "snowy window firefly": "锯角雪萤",
    "spear lobster": "长矛龙虾",
    "spider wasp": "蛛蜂",
    "spiny blind lobster": "密刺盲龙虾",
    "spotless ladybug": "血红环瓢虫",
    "squeaking silkmoth": "银目天蚕蛾",
    "stained collector urchin": "斑蘑海胆",
    "stinky giant mountain ant": "臭巨山蚁",
    "strawberry crab": "草莓蟹",
    "striped bumblebee shrimp": "蜜蜂虾",
    "striped hermit crab": "红纹寄居蟹",
    "sunset moth": "太阳蛾",
    "thorny oyster": "汉堡贝",
    "three spot swimming crab": "红星梭子蟹",
    "tiger prawn": "虎纹对虾",
    "true lobster": "螯龙虾",
    "tuberculate pebble crab": "疙瘩拳蟹",
    "tuxedo sea urchin": "蓝礼服海胆",
    "unicolored scarab beetle": "绿罗花金龟",
    "veil hook moth": "纱钩蛾",
    "wandering glider": "黄蜻",
    "white lipped snail": "花园葱蜗牛",
    "white scarab beetle": "白金龟",
    "whiteleg shrimp": "白对虾",
    "woolly aphid": "雪虫",
    "yellow headed yellowjacket": "细黄胡蜂",
    "yeti isopod": "雪人鼠妇",
    "zebra mantis shrimp": "斑马螳螂虾",
}

# Common simplified/OCR variants for shore/insect names (e.g. 酢浆灰蝶 vs 酢漿灰蝶),
# plus simplified forms of every Traditional regional alias so pre-simplified dialogue
# OCR lines (e.g. `海倫娜閃蝶` -> `海伦娜闪蝶`) still resolve cleanly.
CHINESE_SHORE_INSECT_ALIASES: dict[str, str] = {
    **{to_simplified(k): v for k, v in TRAD_SHORE_INSECT_ALIASES.items()},
    **TRAD_SHORE_INSECT_ALIASES,
    "酢浆灰蝶": "酢漿灰蝶",
}

ALL_ENGLISH_CREATURE_ALIASES: dict[str, str] = {
    **ENGLISH_FISH_ALIASES,
    **ENGLISH_SHORE_INSECT_ALIASES,
}


@dataclass(frozen=True)
class CreatureEntry:
    name: str
    kind: CreatureKind
    rarity: str


def _load_catalog(root: Path | None = None) -> dict[str, CreatureEntry]:
    entries: dict[str, CreatureEntry] = {}

    # 1. Seed all known fish from `fish_rarity.py` (includes seasonal/extra fish).
    for fish_name in ALL_KNOWN_FISH_NAMES:
        rarity = resolve_fish_rarity(fish_name) or "normal"
        entries[fish_name] = CreatureEntry(name=fish_name, kind="fish", rarity=rarity)

    # 2. Load authoritative aquatic / coastal / terrestrial entries from material_prices.json.
    base = Path(root) if root is not None else app_root()
    price_path = base / "resource" / "data" / "material_prices.json"
    raw = read_json(price_path, default=None)
    items = raw.get("items") if isinstance(raw, dict) else raw
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = _MATERIAL_CATEGORY_TO_KIND.get(str(item.get("category") or ""))
            if kind is None:
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            raw_q = item.get("quality")
            try:
                q_int = int(raw_q) if raw_q is not None else 0
            except (TypeError, ValueError):
                q_int = 0
            rarity = _QUALITY_TO_RARITY.get(q_int, "normal")
            if kind == "fish":
                rarity = resolve_fish_rarity(name, rarity) or rarity
            entries[name] = CreatureEntry(name=name, kind=kind, rarity=rarity)

    return entries


_CATALOG: dict[str, CreatureEntry] = _load_catalog()

SHORE_CREATURE_NAMES: frozenset[str] = frozenset(
    name for name, entry in _CATALOG.items() if entry.kind == "shore"
)
INSECT_CREATURE_NAMES: frozenset[str] = frozenset(
    name for name, entry in _CATALOG.items() if entry.kind == "insect"
)
FISH_CREATURE_NAMES: frozenset[str] = frozenset(
    name for name, entry in _CATALOG.items() if entry.kind == "fish"
)
ALL_KNOWN_CREATURE_NAMES: frozenset[str] = frozenset(_CATALOG.keys())

_CREATURE_NAME_EXCLUSIONS: frozenset[str] = frozenset(
    {
        *ALL_KNOWN_CREATURE_NAMES,
        *(to_simplified(name) for name in ALL_KNOWN_CREATURE_NAMES),
        *CHINESE_FISH_ALIASES.keys(),
        *(to_simplified(alias) for alias in CHINESE_FISH_ALIASES),
        *CHINESE_SHORE_INSECT_ALIASES.keys(),
        *(to_simplified(alias) for alias in CHINESE_SHORE_INSECT_ALIASES),
    }
)


@functools.lru_cache(maxsize=4)
def _load_non_creature_names(root: Path | None = None) -> frozenset[str]:
    """Lazily load and cache known non-creature item & recipe names from runtime data."""
    names: set[str] = set()
    base = Path(root) if root is not None else app_root()

    price_path = base / "resource" / "data" / "material_prices.json"
    raw_prices = read_json(price_path, default=None)
    items = raw_prices.get("items") if isinstance(raw_prices, dict) else raw_prices
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            if str(item.get("category") or "") in _MATERIAL_CATEGORY_TO_KIND:
                continue
            name = str(item.get("name") or "").strip()
            if name:
                names.add(name)
                names.add(to_simplified(name))

    recipes_path = base / "resource" / "data" / "cuisine_recipes.json"
    raw_recipes = read_json(recipes_path, default=None)
    if isinstance(raw_recipes, list):
        for recipe in raw_recipes:
            if not isinstance(recipe, dict):
                continue
            name = str(recipe.get("name") or "").strip()
            if name:
                names.add(name)
                names.add(to_simplified(name))

    for alias, canonical in ZH_RECIPE_AND_CROP_ALIASES.items():
        for candidate in (alias, canonical):
            cleaned = str(candidate or "").strip()
            if cleaned:
                names.add(cleaned)
                names.add(to_simplified(cleaned))

    names.difference_update(_CREATURE_NAME_EXCLUSIONS)
    return frozenset(names)


def known_non_creature_names(root: Path | None = None) -> frozenset[str]:
    """Return the cached set of known non-creature item and recipe names."""
    return _load_non_creature_names(root)


def is_known_non_creature_name(
    name: str | None,
    *,
    root: Path | None = None,
) -> bool:
    """Return True if `name` matches a known non-creature crop, plant, flower, material, or dish."""
    raw = str(name or "").strip()
    if not raw:
        return False
    if lookup_creature(raw) is not None:
        return False
    known = _load_non_creature_names(root)
    if raw in known:
        return True
    simplified = to_simplified(raw)
    if simplified in known:
        return True
    return normalize_zh_recipe_name(simplified) in known

_SAFE_LONG_CHINESE_CREATURE_ALIASES: dict[str, str] = {
    alias: target
    for alias, target in {**CHINESE_FISH_ALIASES, **CHINESE_SHORE_INSECT_ALIASES}.items()
    if len(alias) >= 3 and target in _CATALOG
}

_ENGLISH_CREATURE_PATTERN = "|".join(
    re.escape(alias) for alias in sorted(ALL_ENGLISH_CREATURE_ALIASES, key=len, reverse=True)
)
_ENGLISH_CREATURE_EXACT_RE = (
    re.compile(rf"\b(?P<name>{_ENGLISH_CREATURE_PATTERN})\b")
    if _ENGLISH_CREATURE_PATTERN
    else None
)


def normalize_creature_lookup_name(name: str | None) -> str:
    """Normalize a Chinese, zh-TW, or English creature label to its canonical key."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    if raw in _CATALOG:
        return raw
    alias_hit = CHINESE_SHORE_INSECT_ALIASES.get(raw)
    if alias_hit and alias_hit in _CATALOG:
        return alias_hit
    simplified = to_simplified(raw)
    if simplified != raw:
        if simplified in _CATALOG:
            return simplified
        simp_alias = CHINESE_SHORE_INSECT_ALIASES.get(simplified)
        if simp_alias and simp_alias in _CATALOG:
            return simp_alias
    english_key = normalize_english_ocr_text(raw)
    if english_key:
        en_hit = ALL_ENGLISH_CREATURE_ALIASES.get(english_key)
        if en_hit and en_hit in _CATALOG:
            return en_hit
    fish_norm = normalize_fish_lookup_name(raw)
    if fish_norm in _CATALOG:
        return fish_norm
    return simplified if simplified in _CATALOG else raw


def lookup_creature(
    name: str | None,
    *,
    allowed_kinds: Collection[CreatureKind] | None = None,
) -> CreatureEntry | None:
    """Look up a creature in the 317-species catalog (fish / shore / insect)."""
    norm = normalize_creature_lookup_name(name)
    if not norm:
        return None
    entry = _CATALOG.get(norm)
    if entry is None:
        return None
    if allowed_kinds is not None and entry.kind not in allowed_kinds:
        return None
    return entry


def resolve_creature_rarity(
    name: str | None,
    observed_rarity: str | None = None,
) -> str | None:
    """Resolve rarity (`gold` | `purple` | `normal`) from catalog or runtime toast color."""
    entry = lookup_creature(name)
    if entry is not None:
        return entry.rarity
    obs = str(observed_rarity or "").strip().lower()
    if obs in ("gold", "purple", "normal"):
        return obs
    if obs in RARE_TIERS:
        return obs
    return None


def resolve_truncated_creature_name(
    raw_name: str,
    *,
    observed_rarity: str | None = None,
    allowed_kinds: Collection[CreatureKind] | None = None,
) -> CreatureEntry | None:
    """Resolve an edge-clipped toast OCR fragment when it maps uniquely to one species."""
    cleaned = normalize_creature_lookup_name(raw_name)
    if cleaned in _CATALOG:
        entry = _CATALOG[cleaned]
        if allowed_kinds is None or entry.kind in allowed_kinds:
            return entry
        return None

    # Never reinterpret a known crop, plant, flower, material, or dish as a clipped creature.
    if is_known_non_creature_name(raw_name) or is_known_non_creature_name(cleaned):
        return None

    simplified = to_simplified(cleaned)
    if len(simplified) < 2 or simplified.endswith(("的", "是")):
        return None
    if not all("\u4e00" <= ch <= "\u9fff" for ch in simplified):
        return None

    obs = str(observed_rarity or "").strip().lower()
    obs_valid = obs if obs in ("gold", "purple", "normal") else None

    # Reuse the fish-specific heuristic when fish are allowed.
    if allowed_kinds is None or "fish" in allowed_kinds:
        fish_hit = resolve_truncated_fish_name(raw_name, observed_rarity=obs_valid)
        if fish_hit is not None and fish_hit in _CATALOG:
            entry = _CATALOG[fish_hit]
            rarity_ok = obs_valid is None or entry.rarity == obs_valid
            # Do not resolve 2-char fragments into purple/gold fish without a confirmed badge rarity.
            short_rare_ok = len(simplified) >= 3 or obs_valid is not None or entry.rarity == "normal"
            if rarity_ok and short_rare_ok:
                # Verify it does not also collide with a shore/insect suffix/prefix.
                other_hits = [
                    c
                    for c in _CATALOG.values()
                    if c.kind != "fish"
                    and (allowed_kinds is None or c.kind in allowed_kinds)
                    and (
                        to_simplified(c.name).endswith(simplified)
                        or to_simplified(c.name).startswith(simplified)
                    )
                    and (obs_valid is None or c.rarity == obs_valid)
                ]
                if not other_hits:
                    return entry

    # Non-fish (shore / insect) edge-clip resolution requires >=3 CJK chars and tight clip bounds;
    # fish were already evaluated by the stricter fish heuristic above.
    if len(simplified) < 3:
        return None

    pool = [
        entry
        for entry in _CATALOG.values()
        if entry.kind != "fish" and (allowed_kinds is None or entry.kind in allowed_kinds)
    ]
    if obs_valid is not None:
        pool = [entry for entry in pool if entry.rarity == obs_valid]
    if not pool:
        return None

    suffix_matches = [
        entry
        for entry in pool
        if (target := to_simplified(entry.name)).endswith(simplified)
        and 1 <= len(target) - len(simplified) <= 3
        and len(simplified) * 2 >= len(target)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if suffix_matches:
        return None

    prefix_matches = [
        entry
        for entry in pool
        if (target := to_simplified(entry.name)).startswith(simplified)
        and len(target) - len(simplified) == 1
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    return None


def match_known_creature_at_tail(
    text: str,
    *,
    allowed_kinds: Collection[CreatureKind] | None = None,
) -> CreatureEntry | None:
    """Match an official creature name (or alias) anchored at the tail of `text`."""
    body = text.rstrip("。！？!…，,、 \t\r\n\"'”’」』】》）)")
    if len(body) < 2:
        return None
    max_len = min(10, len(body))
    for length in range(max_len, 1, -1):
        entry = lookup_creature(body[-length:], allowed_kinds=allowed_kinds)
        if entry is not None:
            return entry
    return None


def match_known_creature_in_text(
    text: str,
    *,
    prefer_rightmost: bool = True,
    allowed_kinds: Collection[CreatureKind] | None = None,
) -> CreatureEntry | None:
    """Match an official creature name inside `text` (rightmost & longest wins)."""
    if not text:
        return None
    if prefer_rightmost:
        tail_hit = match_known_creature_at_tail(text, allowed_kinds=allowed_kinds)
        if tail_hit is not None:
            return tail_hit
    direct = lookup_creature(text, allowed_kinds=allowed_kinds)
    if direct is not None:
        return direct

    best: tuple[int, int, CreatureEntry] | None = None
    search_texts = (text,) if text.isascii() else (text, to_simplified(text))
    for haystack in search_texts:
        for name, entry in _CATALOG.items():
            if allowed_kinds is not None and entry.kind not in allowed_kinds:
                continue
            pos = haystack.rfind(name) if prefer_rightmost else haystack.find(name)
            if pos < 0:
                continue
            end_pos = pos + len(name)
            score = (end_pos, len(name)) if prefer_rightmost else (len(name), -pos)
            if best is None or score > (best[0], best[1]):
                best = (score[0], score[1], entry)

        for alias, target in _SAFE_LONG_CHINESE_CREATURE_ALIASES.items():
            entry = _CATALOG.get(target)
            if entry is None:
                continue
            if allowed_kinds is not None and entry.kind not in allowed_kinds:
                continue
            pos = haystack.rfind(alias) if prefer_rightmost else haystack.find(alias)
            if pos < 0:
                continue
            end_pos = pos + len(alias)
            score = (end_pos, len(alias)) if prefer_rightmost else (len(alias), -pos)
            if best is None or score > (best[0], best[1]):
                best = (score[0], score[1], entry)

    return best[2] if best is not None else None


def match_english_creature_in_text(
    text: str,
    *,
    allowed_kinds: Collection[CreatureKind] | None = None,
) -> CreatureEntry | None:
    """Match an English creature name in OCR text (longest/rightmost match)."""
    if not text or _ENGLISH_CREATURE_EXACT_RE is None:
        return None
    normalized = normalize_english_ocr_text(text)
    if not normalized:
        return None
    direct = ALL_ENGLISH_CREATURE_ALIASES.get(normalized)
    if direct:
        entry = _CATALOG.get(direct)
        if entry is not None and (allowed_kinds is None or entry.kind in allowed_kinds):
            return entry
    best: CreatureEntry | None = None
    for match in _ENGLISH_CREATURE_EXACT_RE.finditer(normalized):
        target = ALL_ENGLISH_CREATURE_ALIASES.get(match.group("name"))
        if not target:
            continue
        entry = _CATALOG.get(target)
        if entry is not None and (allowed_kinds is None or entry.kind in allowed_kinds):
            best = entry
    return best
