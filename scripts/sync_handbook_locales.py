"""Sync multi-language handbook names and descriptions from the gameta.gg Petit Planet wiki.

Builds per-locale handbook packs under ``client/src/data/handbook/locales/``:
- ``en.json`` (missing English names not already in base handbook JSONs: Radiant Kings,
  crop variants, trees/bushes, materials, neighbor texts)
- ``zh-TW.json`` (Traditional Chinese names for crop variants, Radiant Kings, trees/bushes,
  materials, flower families/variants, neighbor texts)
- ``ja.json`` & ``jaDescriptions.json`` (official Japanese names + creature/recipe lore)
- ``ko.json`` & ``koDescriptions.json`` (official Korean names + creature/recipe lore)

Also refreshes tree/material/crop variant coverage in ``client/src/data/handbook/viNames.json``
while preserving its existing structure.

Entries are paired across locales by gameta's per-item URL slug / Nuxt data chunks and
matched to Obsyc's offline handbook data by Simplified Chinese name (falling back to
English).

Usage: uv run --no-project python scripts/sync_handbook_locales.py [--skip-descriptions]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HANDBOOK = ROOT / "client" / "src" / "data" / "handbook"
LOCALES_OUT = HANDBOOK / "locales"
CACHE = ROOT / ".build" / "gameta"
BASE = "https://gameta.gg/petit-planet"

CATEGORIES = ("neighbors", "fish", "bugs", "shore-creatures", "crops", "flowers", "recipes", "trees")
STARSEA_REGIONS = ("hexia-zone-h83", "season-of-snowfall-hexia-zone-h84", "taffeh-zone-t31")
FLOWER_GUIDES = {"breeding", "hair-dye"}
ZH_VARIANT_ALIASES = {"大花马齿苋": "马齿苋"}

# gameta flower slug -> client FlowerFamilyId (client/src/catalog/flowerHybrid.ts)
FLOWER_FAMILY_IDS = {
    "lily": "lily",
    "king-protea": "king_protea",
    "bellflower": "bellflower",
    "amaryllis": "amaryllis",
    "sunflower": "sunflower",
    "daisy": "daisy",
    "mooncycle-rose": "moon_rose",
    "dwarf-dahlia": "dahlia",
    "purple-stock": "violet",
    "canna": "canna",
    "moss-rose": "portulaca",
    "agapanthus": "agapanthus",
    "winter-adonis": "winter_adonis",
    "petunia": "petunia",
}

LOCALE_CONFIG: dict[str, dict[str, str]] = {
    "zh": {
        "prefix": "zh-hans/",
        "chunk_folder": "zh-hans/",
        "alt_prefix": "星布谷地 ",
        "map_suffix": " 星海地图",
    },
    "zh-TW": {
        "prefix": "zh-hant/",
        "chunk_folder": "zh-hant/",
        "alt_prefix": "星布谷地 ",
        "map_suffix": " 星海地圖",
        "source": "https://gameta.gg/petit-planet/zh-hant/",
    },
    "en": {
        "prefix": "",
        "chunk_folder": "",
        "alt_prefix": "Petit Planet ",
        "map_suffix": " Starsea Map",
        "source": "https://gameta.gg/petit-planet/",
    },
    "ja": {
        "prefix": "ja/",
        "chunk_folder": "ja/",
        "alt_prefix": "プチプラネット ",
        "map_suffix": " 星の海マップ",
        "source": "https://gameta.gg/petit-planet/ja/",
    },
    "ko": {
        "prefix": "ko/",
        "chunk_folder": "ko/",
        "alt_prefix": "쁘띠플래닛 ",
        "map_suffix": " 별바다 지도",
        "source": "https://gameta.gg/petit-planet/ko/",
    },
    "vi": {
        "prefix": "vi/",
        "chunk_folder": "vi/",
        "alt_prefix": "Petit Planet ",
        "map_suffix": " Bản Đồ Biển Sao",
        "source": "https://gameta.gg/petit-planet/vi/",
    },
}

TARGET_LOCALES = ("en", "zh-TW", "ja", "ko", "vi")

REWARD_PREFIXES: dict[str, dict[str, str]] = {
    "en": {"创想卡：": "Inspo Card", "动作：": "Action"},
    "zh-TW": {"创想卡：": "創想卡", "动作：": "動作"},
    "ja": {"创想卡：": "ひらめきカード", "动作：": "アクション"},
    "ko": {"创想卡：": "영감 카드", "动作：": "액션"},
    "vi": {"创想卡：": "Thẻ Tạo", "动作：": "Động Tác"},
}

NEIGHBOR_TEXT_OVERRIDES: dict[str, dict[str, str]] = {
    "en": {
        "交换联络方式": "Exchange Contacts",
        "可在星湾查看友邻相关信息": "View neighbor details in Starbay",
        "随心会面": "Meet Anytime",
        "可在星湾邀请友邻来访": "Invite this neighbor to visit via Starbay",
        "邀请入住": "Invite to Move In",
        "可邀请友邻入住": "Can invite this neighbor to move in",
        "日常合影": "Daily Photo",
        "可与友邻一起合影": "Can take photos together with this neighbor",
        "推荐穿搭": "Outfit Styling",
        "可为友邻推荐服饰穿搭": "Can recommend outfits for this neighbor",
        "米友家装": "Home Makeover",
        "可通过米友家装帮助友邻装修": "Can help decorate this neighbor's home",
        "邀约同行": "Hang Out Together",
        "可邀约友邻同行陪伴": "Can invite this neighbor to tag along",
        "专属称号": "Exclusive Title",
        "可获得友邻专属称号": "Earn this neighbor's exclusive title",
        "传奇斗虫对战": "Legendary Bug Battle",
        "可与伊佐奇进行斗虫对战": "Can challenge Isaki to a bug battle",
        "可在星球上布置蔬果作物园，让云果种植": "Place a Veggie Patch on your planet for Yunguo to tend",
        "含水果": "Contains Fruit",
        "含番茄": "Contains Tomato",
        "含海鲜": "Contains Seafood",
        "树生水果": "Tree Fruit",
        "水生生物": "Aquatic Creature",
        "鲜花": "Flower",
        "拖鞋": "Slippers",
        "头部饰品": "Headwear",
        "肥料袋": "Fertilizer Bag",
        "神秘菜肴": "Mystery Dish",
        "海岸生物": "Shore Creature",
    },
    "zh-TW": {
        "交换联络方式": "交換聯絡方式",
        "可在星湾查看友邻相关信息": "可在星灣查看友鄰相關資訊",
        "随心会面": "隨心會面",
        "可在星湾邀请友邻来访": "可在星灣邀請友鄰來訪",
        "邀请入住": "邀請入住",
        "可邀请友邻入住": "可邀請友鄰入住",
        "日常合影": "日常合影",
        "可与友邻一起合影": "可與友鄰一起合影",
        "推荐穿搭": "推薦穿搭",
        "可为友邻推荐服饰穿搭": "可為友鄰推薦服飾穿搭",
        "米友家装": "米友家裝",
        "可通过米友家装帮助友邻装修": "可透過米友家裝幫助友鄰裝修",
        "邀约同行": "邀約同行",
        "可邀约友邻同行陪伴": "可邀約友鄰同行陪伴",
        "专属称号": "專屬稱號",
        "可获得友邻专属称号": "可獲得友鄰專屬稱號",
        "传奇斗虫对战": "傳奇鬥蟲對戰",
        "可与伊佐奇进行斗虫对战": "可與伊佐奇進行鬥蟲對戰",
        "可在星球上布置蔬果作物园，让云果种植": "可在星球上佈置蔬果作物園，讓雲果種植",
        "含水果": "含水果",
        "含番茄": "含番茄",
        "含海鲜": "含海鮮",
        "树生水果": "樹生水果",
        "水生生物": "水生生物",
        "鲜花": "鮮花",
        "拖鞋": "拖鞋",
        "头部饰品": "頭飾",
        "肥料袋": "肥料袋",
        "神秘菜肴": "神祕菜餚",
        "海岸生物": "海岸生物",
    },
    "ja": {
        "交换联络方式": "連絡先を交換",
        "可在星湾查看友邻相关信息": "スターベイでご近所さんの詳細を確認可能",
        "随心会面": "いつでも会う",
        "可在星湾邀请友邻来访": "スターベイからご近所さんを招待可能",
        "邀请入住": "移住に誘う",
        "可邀请友邻入住": "ご近所さんを移住に招待可能",
        "日常合影": "一緒に写真撮影",
        "可与友邻一起合影": "ご近所さんと一緒に記念撮影が可能",
        "推荐穿搭": "コーデ提案",
        "可为友邻推荐服饰穿搭": "ご近所さんに服のコーデを提案可能",
        "米友家装": "お部屋コーディネート",
        "可通过米友家装帮助友邻装修": "ご近所さんのお部屋の模様替えをお手伝い可能",
        "邀约同行": "一緒に遊ぶ",
        "可邀约友邻同行陪伴": "ご近所さんを誘って一緒に行動可能",
        "专属称号": "専用称号",
        "可获得友邻专属称号": "ご近所さんの専用称号を獲得可能",
        "传奇斗虫对战": "伝説の虫相撲バトル",
        "可与伊佐奇进行斗虫对战": "イサキと虫相撲バトルが可能",
        "可在星球上布置蔬果作物园，让云果种植": "惑星に菜園を配置してユンカに栽培を任せられる",
        "含水果": "フルーツ入り",
        "含番茄": "トマト入り",
        "含海鲜": "シーフード入り",
        "树生水果": "樹になる果物",
        "水生生物": "水生生物",
        "鲜花": "花",
        "拖鞋": "スリッパ",
        "头部饰品": "ヘッドアクセ",
        "肥料袋": "肥料袋",
        "神秘菜肴": "謎の料理",
        "海岸生物": "海岸生物",
    },
    "ko": {
        "交换联络方式": "연락처 교환",
        "可在星湾查看友邻相关信息": "스타베이에서 이웃 상세 정보를 확인 가능",
        "随心会面": "언제든 만남",
        "可在星湾邀请友邻来访": "스타베이에서 이웃을 초대 가능",
        "邀请入住": "입주 초대",
        "可邀请友邻入住": "이웃을 플래닛 입주에 초대 가능",
        "日常合影": "함께 사진 찍기",
        "可与友邻一起合影": "이웃과 함께 기념사진 촬영 가능",
        "推荐穿搭": "코디 추천",
        "可为友邻推荐服饰穿搭": "이웃에게 의상 코디 추천 가능",
        "米友家装": "이웃 집 꾸미기",
        "可通过米友家装帮助友邻装修": "이웃의 집 인테리어를 도와줄 수 있음",
        "邀约同行": "함께 동행",
        "可邀约友邻同行陪伴": "이웃을 초대해 함께 동행 가능",
        "专属称号": "전용 칭호",
        "可获得友邻专属称号": "이웃 전용 칭호 획득 가능",
        "传奇斗虫对战": "전설의 곤충 배틀",
        "可与伊佐奇进行斗虫对战": "이사키와 곤충 배틀 가능",
        "可在星球上布置蔬果作物园，让云果种植": "플래닛에 채소밭을 배치해 윈키가 재배하도록 설정 가능",
        "含水果": "과일 포함",
        "含番茄": "토마토 포함",
        "含海鲜": "해산물 포함",
        "树生水果": "나무 과일",
        "水生生物": "수생 생물",
        "鲜花": "꽃",
        "拖鞋": "슬리퍼",
        "头部饰品": "머리 장식",
        "肥料袋": "비료 주머니",
        "神秘菜肴": "수수께끼 요리",
        "海岸生物": "해안 생물",
    },
    "vi": {
        "交换联络方式": "Trao Đổi Liên Lạc",
        "可在星湾查看友邻相关信息": "Có thể xem thông tin hàng xóm tại Vịnh Sao",
        "随心会面": "Gặp Gỡ Tùy Ý",
        "可在星湾邀请友邻来访": "Có thể mời hàng xóm ghé thăm tại Vịnh Sao",
        "邀请入住": "Mời Đến Ở",
        "可邀请友邻入住": "Có thể mời hàng xóm đến ở",
        "日常合影": "Chụp Ảnh Chung",
        "可与友邻一起合影": "Có thể chụp ảnh chung với hàng xóm",
        "推荐穿搭": "Gợi Ý Phối Đồ",
        "可为友邻推荐服饰穿搭": "Có thể gợi ý trang phục cho hàng xóm",
        "米友家装": "Trang Trí Nhà Cùng Bạn",
        "可通过米友家装帮助友邻装修": "Có thể giúp hàng xóm trang trí nhà",
        "邀约同行": "Rủ Đi Cùng",
        "可邀约友邻同行陪伴": "Có thể rủ hàng xóm đi cùng",
        "专属称号": "Danh Hiệu Riêng",
        "可获得友邻专属称号": "Có thể nhận danh hiệu riêng của hàng xóm",
        "传奇斗虫对战": "Trận Đấu Bọ Huyền Thoại",
        "可与伊佐奇进行斗虫对战": "Có thể đấu bọ với Isaki",
        "可在星球上布置蔬果作物园，让云果种植": "Có thể đặt Vườn Rau Quả trên hành tinh để Yunguo trồng trọt",
        "含水果": "Có trái cây",
        "含番茄": "Có cà chua",
        "含海鲜": "Có hải sản",
        "树生水果": "Trái cây thân gỗ",
        "水生生物": "Sinh vật dưới nước",
        "鲜花": "Hoa",
        "拖鞋": "Dép",
        "头部饰品": "Phụ Kiện Đầu",
        "肥料袋": "Túi phân bón",
        "神秘菜肴": "Món ăn bí ẩn",
        "海岸生物": "Sinh vật ven biển",
    },
}


def fetch(path: str, cache_name: str, delay: float = 0.05) -> str:
    cached = CACHE / cache_name
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    cached.write_bytes(response.read())
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if delay > 0:
            time.sleep(delay)
    return cached.read_text(encoding="utf-8", errors="replace")


def chunk_index() -> dict[str, str]:
    page = fetch("furniture/", "en-furniture.html")
    mapping: dict[str, str] = {}
    for entry in dict.fromkeys(re.findall(r"/petit-planet/_nuxt/([A-Za-z0-9_.-]+\.js)", page)):
        source = fetch(f"_nuxt/{entry}", f"js/{entry}")
        mapping.update(
            re.findall(
                r'"\.\./data/([a-z0-9_-]+(?:/[a-z0-9_-]+)?)\.json":\(\)=>\w+\(\(\)=>import\(`\./([A-Za-z0-9_.-]+\.js)`',
                source,
            )
        )
    return mapping


def chunk_names(source: str) -> dict[str, str]:
    names: dict[str, str] = {}
    innermost = re.findall(r"\{[^{}]*\}", source)
    one_level = [re.sub(r"\{[^{}]*\}", "", o[1:-1]) for o in re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", source)]
    for obj in innermost + one_level:
        name = re.search(r"\bname:`([^`]+)`", obj)
        if not name:
            continue
        for key in re.findall(r"\b(?:slug:`([^`]+)`|id:(\d+))", obj):
            names.setdefault(key[0] or f"id:{key[1]}", name.group(1))
    return names


def listing(category: str, locale: str) -> dict[str, str]:
    cfg = LOCALE_CONFIG[locale]
    prefix = cfg["prefix"]
    page = fetch(f"{prefix}{category}/", f"{locale}-{category}.html")
    pattern = re.compile(rf'<a href="/petit-planet/{re.escape(prefix + category)}/([^/"]+)/"[^>]*>(.*?)</a>', re.S)
    names: dict[str, str] = {}
    headings: dict[str, str] = {}
    alt_re = re.compile(rf'alt="{re.escape(cfg["alt_prefix"])}([^"]+)"')
    for slug, inner in pattern.findall(page):
        alt = alt_re.search(inner)
        if alt:
            names.setdefault(slug, html.unescape(alt.group(1)))
        elif "<" not in inner and inner.strip():
            headings.setdefault(slug, html.unescape(inner.strip()))
    if category == "flowers":
        names.update({slug: name for slug, name in headings.items() if slug in names})
    return names


def detail_variants(category: str, slug: str, locale: str, families: dict[str, dict[str, str]]) -> dict[str, str]:
    """Pair item variants on a detail page by image path (handles duplicate localized names)."""
    by_img: dict[str, dict[str, str]] = {}
    ordered: dict[str, list[str]] = {}
    img_tag_re = re.compile(r"<img\b[^>]*>", re.S)
    src_re = re.compile(r'src="([^"]+)"')
    for loc in (locale, "zh"):
        cfg = LOCALE_CONFIG[loc]
        page = fetch(f"{cfg['prefix']}{category}/{slug}/", f"{loc}-{category}-{slug}.html")
        alt_re = re.compile(rf'alt="{re.escape(cfg["alt_prefix"])}([^"]+)"')
        family_names = set(families[loc].values())
        imgs: dict[str, str] = {}
        seq: list[str] = []
        for tag in img_tag_re.findall(page):
            am = alt_re.search(tag)
            if not am:
                continue
            name = html.unescape(am.group(1))
            if name in family_names:
                continue
            sm = src_re.search(tag)
            if sm:
                imgs.setdefault(sm.group(1), name)
            if name not in seq:
                seq.append(name)
        by_img[loc] = imgs
        ordered[loc] = seq
    if len(ordered[locale]) == len(ordered["zh"]):
        return dict(zip(ordered["zh"], ordered[locale], strict=True))
    paired = {zh_name: by_img[locale][src] for src, zh_name in by_img["zh"].items() if src in by_img[locale]}
    if not paired:
        raise ValueError(f"Variant count differs for {locale} {category}/{slug}: {len(ordered[locale])} vs {len(ordered['zh'])}")
    return paired


def page_leaves(page: str) -> list[str]:
    page = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>|<!--.*?-->", "", page, flags=re.S)
    body = page[page.find("<h1") :]
    return [text for part in re.split(r"<[^>]+>", body) if (text := html.unescape(part).strip())]


def text_key(text: str) -> str:
    return re.sub(r"^[:：]\s*|[《》「」“”\"]", "", text).strip()


def neighbor_leaf_texts(slugs: list[str], locale: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    loc_prefix = LOCALE_CONFIG[locale]["prefix"]
    zh_prefix = LOCALE_CONFIG["zh"]["prefix"]
    for slug in slugs:
        loc_leaves = page_leaves(fetch(f"{loc_prefix}neighbors/{slug}/", f"{locale}-neighbors-{slug}.html"))
        zh_leaves = page_leaves(fetch(f"{zh_prefix}neighbors/{slug}/", f"zh-neighbors-{slug}.html"))
        if len(loc_leaves) != len(zh_leaves):
            raise ValueError(f"Neighbor page layout differs for {locale}/{slug}: {len(loc_leaves)} vs {len(zh_leaves)}")
        for zh_text, loc_text in zip(zh_leaves, loc_leaves, strict=True):
            pairs.setdefault(text_key(zh_text), text_key(loc_text))
            zh_item, loc_item = (re.fullmatch(r"(.+?)\s*×\s*\d+", t) for t in (zh_text, loc_text))
            if zh_item and loc_item:
                pairs.setdefault(zh_item.group(1), loc_item.group(1))
    return pairs


def starsea_names(locale: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for slug in STARSEA_REGIONS:
        pages: dict[str, str] = {}
        alts: dict[str, list[str]] = {}
        ems: dict[str, list[str]] = {}
        for loc in (locale, "zh"):
            cfg = LOCALE_CONFIG[loc]
            page = fetch(f"{cfg['prefix']}starsea-map/{slug}/", f"{loc}-starsea-{slug}.html")
            pages[loc] = page
            alts[loc] = [
                html.unescape(a).removesuffix(cfg["map_suffix"])
                for a in dict.fromkeys(re.findall(rf'alt="{re.escape(cfg["alt_prefix"])}([^"]+)"', page))
            ]
            ems[loc] = [html.unescape(e) for e in re.findall(r"<em>([^<]+)</em>", page)]
        for kind, lists in (("images", alts), ("captions", ems)):
            if len(lists[locale]) != len(lists["zh"]):
                raise ValueError(f"Starsea {kind} differ for {locale}/{slug}: {len(lists[locale])} vs {len(lists['zh'])}")
            for zh, loc_val in zip(lists["zh"], lists[locale], strict=True):
                pairs.setdefault(zh, loc_val)
    return pairs


def material_names(mapping: dict[str, str], locale: str) -> dict[str, str]:
    zh_chunk = fetch(f"_nuxt/{mapping['zh-hans/materials']}", f"js/{mapping['zh-hans/materials']}")
    loc_key = f"{LOCALE_CONFIG[locale]['chunk_folder']}materials"
    loc_chunk = fetch(f"_nuxt/{mapping[loc_key]}", f"js/{mapping[loc_key]}")
    zh_map = chunk_names(zh_chunk)
    out: dict[str, str] = {}
    for key, loc_val in chunk_names(loc_chunk).items():
        if (zh := zh_map.get(key)) and re.search(r"[\u4e00-\u9fff]", zh):
            out.setdefault(zh, loc_val)
    return out


def market_item_names(mapping: dict[str, str], locale: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("furniture", "clothes", "materials", "fsets"):
        zh_key = f"zh-hans/{name}"
        loc_key = f"{LOCALE_CONFIG[locale]['chunk_folder']}{name}"
        if zh_key not in mapping or loc_key not in mapping:
            continue
        zh_map = chunk_names(fetch(f"_nuxt/{mapping[zh_key]}", f"js/{mapping[zh_key]}"))
        loc_map = chunk_names(fetch(f"_nuxt/{mapping[loc_key]}", f"js/{mapping[loc_key]}"))
        for key, loc_val in loc_map.items():
            if (zh := zh_map.get(key)) and re.search(r"[\u4e00-\u9fff]", zh):
                out.setdefault(zh, loc_val)
    return out


def neighbor_texts(
    neighbors: list[dict[str, Any]],
    leaves: dict[str, str],
    names: dict[str, str],
    locale: str,
) -> tuple[dict[str, str], list[str]]:
    overrides = NEIGHBOR_TEXT_OVERRIDES[locale]
    prefixes = REWARD_PREFIXES[locale]

    def lookup(text: str) -> str | None:
        key = text_key(text).lstrip("#")
        if found := leaves.get(key) or names.get(key) or overrides.get(key):
            return found
        for prefix, label in prefixes.items():
            if key.startswith(prefix) and (rest := lookup(key[len(prefix) :])):
                sep = "：" if locale in ("zh-TW", "ja") else ": "
                return f"{label}{sep}{rest}"
        return None

    wanted: list[str] = []
    for neighbor in neighbors:
        wanted += [neighbor["nickname"], *neighbor["hobbies"], *neighbor["playerNicknames"]]
        wanted += [field for ability in neighbor["abilities"] for field in (ability["name"], ability["desc"])]
        wanted += [reward["name"] for reward in neighbor["rewards"]]
        for unlock in (bond["unlock"] for bond in neighbor["bond"]):
            match = re.fullmatch(r"完成《(.+)》后可升级|(.+)后可升级", unlock)
            wanted.append((match.group(1) or match.group(2)) if match else unlock)
        for gift in (gift for gifts in neighbor["gifts"].values() for gift in gifts):
            wanted += [gift["name"].lstrip("#"), *gift.get("preview", [])]
    texts: dict[str, str] = {}
    misses: list[str] = []
    for text in dict.fromkeys(wanted):
        if found := lookup(text):
            texts[text] = found
        else:
            misses.append(text)
    return texts, misses


def norm(value: str | None) -> str:
    return re.sub(r"[\s·・'’\"]", "", value or "").lower()


def extract_lore_from_html(page: str, kind: str) -> str | None:
    """Extract the in-game lore paragraph from a gameta creature or recipe detail page."""
    # Remove scripts/styles first
    cleaned = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    # Find <p> or <blockquote> inside main article
    h1_pos = cleaned.find("<h1")
    if h1_pos < 0:
        return None
    body = cleaned[h1_pos:]
    # Gameta wraps the official lore in <blockquote ...><p>...</p></blockquote> or a quoted/italic <p>
    bq = re.search(r"<blockquote[^>]*>(.*?)</blockquote>", body, re.S)
    if bq:
        txt = html.unescape(re.sub(r"<[^>]+>", "", bq.group(1))).strip()
        if txt:
            return txt
    # Fallback: paragraphs after the first summary paragraph that aren't boilerplate
    paras = [
        html.unescape(re.sub(r"<[^>]+>", "", m)).strip()
        for m in re.findall(r"<p[^>]*>(.*?)</p>", body, re.S)
    ]
    paras = [p for p in paras if len(p) >= 8 and "gameta" not in p.lower() and "petit planet" not in p.lower() and "プチプラネット" not in p and "쁘띠플래닛" not in p]
    if kind == "recipe":
        # Recipe lore is usually quoted or second paragraph before star/mastery note
        for p in paras:
            if p.startswith(("「", "“", "\"", "『")) or not any(w in p for w in ("星の評価", "별점이 매겨", "star rating")):
                return p
    return paras[0] if paras else None


def sync_descriptions(
    locale: str,
    creatures_data: dict[str, Any],
    cooking_data: dict[str, Any],
    pages: dict[str, dict[str, dict[str, str]]],
) -> dict[str, dict[str, str]]:
    prefix = LOCALE_CONFIG[locale]["prefix"]
    # Build (category, slug) -> creature_id and recipe_zh
    tasks: list[tuple[str, str, str, str]] = []  # (kind, out_key, url_path, cache_name)

    # Creatures: map zh-CN or en name -> (category, slug)
    zh_to_slug: dict[str, tuple[str, str]] = {}
    en_to_slug: dict[str, tuple[str, str]] = {}
    for cat in ("fish", "bugs", "shore-creatures"):
        for slug, zh_name in pages[cat]["zh"].items():
            zh_to_slug.setdefault(zh_name, (cat, slug))
        for slug, en_name in pages[cat]["en"].items():
            en_to_slug.setdefault(norm(en_name), (cat, slug))

    for item in creatures_data["creatures"]:
        cid = str(item["id"])
        found = zh_to_slug.get(item["names"]["zh-CN"]) or en_to_slug.get(norm(item["names"]["en"]))
        if found:
            cat, slug = found
            tasks.append(("creature", cid, f"{prefix}{cat}/{slug}/", f"{locale}-{cat}-{slug}.html"))

    # Recipes
    r_zh_to_slug = {zh: slug for slug, zh in pages["recipes"]["zh"].items()}
    r_en_to_slug = {norm(en): slug for slug, en in pages["recipes"]["en"].items()}
    for zh_name, recipe in cooking_data["recipes"].items():
        zh_key = str(zh_name)
        slug = r_zh_to_slug.get(zh_key) or r_en_to_slug.get(norm(recipe.get("enName")))
        if slug:
            tasks.append(("recipe", zh_key, f"{prefix}recipes/{slug}/", f"{locale}-recipes-{slug}.html"))

    creatures_out: dict[str, str] = {}
    recipes_out: dict[str, str] = {}

    def work(task: tuple[str, str, str, str]) -> tuple[str, str, str | None]:
        kind, out_key, url_path, cache_name = task
        page = fetch(url_path, cache_name, delay=0.0)
        return kind, out_key, extract_lore_from_html(page, kind)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(work, t) for t in tasks]
        for fut in as_completed(futures):
            kind, out_key, desc = fut.result()
            if desc:
                if kind == "creature":
                    creatures_out[out_key] = desc
                else:
                    recipes_out[out_key] = desc

    return {
        "creatures": dict(sorted(creatures_out.items(), key=lambda kv: int(kv[0]))),
        "recipes": dict(sorted(recipes_out.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-descriptions", action="store_true")
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    LOCALES_OUT.mkdir(parents=True, exist_ok=True)

    mapping = chunk_index()
    pages = {cat: {loc: listing(cat, loc) for loc in ("zh", *TARGET_LOCALES)} for cat in CATEGORIES}

    creatures = json.loads((HANDBOOK / "creatures.json").read_text(encoding="utf-8"))
    neighbors = json.loads((HANDBOOK / "neighbors.json").read_text(encoding="utf-8"))
    cooking = json.loads((HANDBOOK / "cookingDetails.json").read_text(encoding="utf-8"))
    crop_details = json.loads((HANDBOOK / "cropDetails.json").read_text(encoding="utf-8"))["crops"]
    starsea = json.loads((HANDBOOK / "starsea.json").read_text(encoding="utf-8"))
    catalog_txt = (ROOT / "client" / "src" / "catalog" / "cropPlantingData.ts").read_text(encoding="utf-8")

    # Collect all zh names referenced in starsea.json items + cropPlantingData trees/bushes
    starsea_item_zh = {item["zh-CN"] for item in starsea["items"].values()}

    for locale in TARGET_LOCALES:
        by_zh: dict[str, str] = {}
        by_en: dict[str, str] = {}

        for category, loc_map in pages.items():
            for slug, loc_name in loc_map[locale].items():
                if category == "flowers" and slug in FLOWER_GUIDES:
                    continue
                if zh := loc_map["zh"].get(slug):
                    by_zh.setdefault(zh, loc_name)
                if en := loc_map["en"].get(slug):
                    by_en.setdefault(norm(en), loc_name)

        # Flower families + all 93 flower variants
        flower_families: dict[str, str] = {}
        for slug, family_id in FLOWER_FAMILY_IDS.items():
            if slug in pages["flowers"][locale]:
                flower_families[family_id] = pages["flowers"][locale][slug]
            for zh, loc_val in detail_variants("flowers", slug, locale, pages["flowers"]).items():
                by_zh.setdefault(zh, loc_val)
                for full, short in ZH_VARIANT_ALIASES.items():
                    if full in zh:
                        by_zh.setdefault(zh.replace(full, short), loc_val)

        # All 17 crops + 85 base/mutant fruits + 68 Radiant Kings!
        for slug in pages["crops"][locale]:
            for zh, loc_val in detail_variants("crops", slug, locale, pages["crops"]).items():
                by_zh.setdefault(zh, loc_val)

        # Materials (stones, ores, shells, etc.)
        mats = material_names(mapping, locale)
        for zh, loc_val in mats.items():
            if zh in starsea_item_zh or zh in ("碎石", "石英", "铁矿石", "流金石", "贝壳", "竹子", "鸡蛋", "牛奶", "鲜奶"):
                by_zh.setdefault(zh, loc_val)

        # Alias Simplified Chinese names that differ between gameta and Obsyc's offline catalog
        for gameta_zh, catalog_zh in (("稻米", "水稻"), ("大花马齿苋", "马齿苋")):
            if gameta_zh in by_zh:
                by_zh.setdefault(catalog_zh, by_zh[gameta_zh])

        # Fallback match via English for handbook entries whose CN name differs slightly
        def add(zh: str, en: str | None) -> None:
            if zh not in by_zh and (loc_val := by_en.get(norm(en))):
                by_zh[zh] = loc_val

        for item in creatures["creatures"]:
            add(item["names"]["zh-CN"], item["names"]["en"])
        for neighbor in neighbors:
            add(neighbor["names"]["zh-CN"], neighbor["names"]["en"])
            add(neighbor["recipe"]["names"]["zh-CN"], neighbor["recipe"]["names"]["en"])
        for zh, recipe in cooking["recipes"].items():
            add(zh, recipe.get("enName"))
        for item in cooking["items"].values():
            add(item["name"], item.get("enName"))
        for seed_id, zh in re.findall(r'"seedId": (\d+),\s*"name": "([^"]+)"', catalog_txt):
            if crop := crop_details.get(seed_id):
                add(zh, crop.get("enName"))
                add(crop.get("seedName") or "", crop.get("seedEnName"))

        # Neighbor detail leaves + Starsea map names
        leaves = neighbor_leaf_texts(list(pages["neighbors"][locale]), locale)
        starsea_pairs = starsea_names(locale)
        for zh_text, loc_text in leaves.items():
            if ", " in zh_text and zh_text.count(", ") == loc_text.count(", ") == 1:
                starsea_pairs.setdefault(zh_text.split(", ")[1], loc_text.split(", ")[1])
        for group in ("galaxies", "regions", "islets"):
            for entry in starsea[group]:
                zh = entry["names"]["zh-CN"]
                if zh in starsea_pairs:
                    by_zh.setdefault(zh, starsea_pairs[zh])
        for neighbor in neighbors:
            outfit = (neighbor.get("bestieOutfit") or {}).get("names", {}).get("zh-CN")
            if outfit and outfit in leaves:
                by_zh.setdefault(outfit, leaves[outfit])

        all_market = market_item_names(mapping, locale)
        texts, misses = neighbor_texts(neighbors, leaves, {**all_market, **by_zh}, locale)
        print(f"[{locale}] names={len(by_zh)}, flowerFamilies={len(flower_families)}, neighborTexts={len(texts)}, misses={len(misses)}")
        if misses:
            print(f"  [{locale}] misses sample: {misses[:10]}")

        source_url = LOCALE_CONFIG[locale]["source"]
        sorted_names = dict(sorted(by_zh.items()))
        sorted_texts = dict(sorted(texts.items()))

        if locale == "vi":
            # Keep viNames.json as canonical Vietnamese file (merge so we don't lose any existing key)
            vi_path = HANDBOOK / "viNames.json"
            existing = json.loads(vi_path.read_text(encoding="utf-8"))
            existing_names = {str(k): str(v) for k, v in existing.get("names", {}).items()}
            existing_texts = {str(k): str(v) for k, v in existing.get("neighborTexts", {}).items()}
            existing_families = {str(k): str(v) for k, v in existing.get("flowerFamilies", {}).items()}
            merged_names = {**existing_names, **sorted_names}
            merged_texts = {**existing_texts, **sorted_texts}
            merged_families = {**existing_families, **flower_families}
            vi_path.write_text(
                json.dumps(
                    {
                        "source": source_url,
                        "names": dict(sorted(merged_names.items())),
                        "flowerFamilies": merged_families,
                        "neighborTexts": dict(sorted(merged_texts.items())),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"  Updated {vi_path.relative_to(ROOT)} ({len(merged_names)} names)")
        else:
            out_path = LOCALES_OUT / f"{locale}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "source": source_url,
                        "names": sorted_names,
                        "flowerFamilies": flower_families,
                        "neighborTexts": sorted_texts,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"  Wrote {out_path.relative_to(ROOT)}")

    if not args.skip_descriptions:
        for locale in ("ja", "ko"):
            desc = sync_descriptions(locale, creatures, cooking, pages)
            desc_path = LOCALES_OUT / f"{locale}Descriptions.json"
            desc_path.write_text(
                json.dumps(
                    {
                        "source": LOCALE_CONFIG[locale]["source"],
                        **desc,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"  Wrote {desc_path.relative_to(ROOT)} "
                f"(creatures={len(desc['creatures'])}, recipes={len(desc['recipes'])})"
            )


if __name__ == "__main__":
    main()
