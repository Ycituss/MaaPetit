"""Resolve visit gifts from the local handbook and locate selectable inventory cells."""

import json
from functools import lru_cache

import cv2

from obsyc.agent.daily.runtime import RESOURCE

# Gift panel tabs in normalized 1280 x 720 coordinates.
NON_FURNITURE_TABS = (215, 273, 331, 389, 505)
CATEGORY_TAB = {"家具": 447, "服饰": 389, "生物": 331, "花卉": 273, "料理": 215}
ALIASES = {"荒野木栅栏": "旷野木栅栏", "白朱顶红盆栽": "朱顶红盆栽",
           "栽荷长凳": "裁荷长凳", "凉草地板": "凉草编织地板"}


@lru_cache(maxsize=1)
def catalog():
    return json.loads((RESOURCE / "neighbor_gifts.json").read_text(encoding="utf8"))


def gift_candidates(config, params):
    strategy = params.get("gift_strategy", "budget")
    if strategy == "custom":
        name = str(params.get("gift_name", "")).strip()
        if not name or name == "{gift_name}":
            raise ValueError("请填写礼物的完整名称")
        return [ALIASES.get(name, name)]
    data = catalog()
    for name in (config.target_name, *config.target_candidates):
        if name in data["preferences"]:
            prefs = data["preferences"][name]
            def price(item):
                return prefs.get("prices", {}).get(item, float("inf"))

            if strategy in ("budget", "building"):
                buildings = [item for item in data["priority"] if item in prefs["like"]]
                if strategy == "building":
                    return [item for item in buildings if item == params.get("gift_name")]
                return sorted(buildings, key=price)
            if strategy == "favorite":
                return [item for item in prefs["love"] if item == params.get("gift_name")]
            if strategy in ("love", "like"):
                return sorted(prefs[strategy], key=price) if strategy == "love" else prefs[strategy]
            raise ValueError("未知礼物选择方式")
    return []


@lru_cache(maxsize=1)
def _material_tabs():
    materials = json.loads((RESOURCE / "data/material_prices.json").read_text("utf8"))["items"]
    tabs = {"crop": 215, "forage": 215, "env_plant": 273, "material": 505, "flower": 273,
            "aquatic": 331, "coastal": 331, "terrestrial": 331}
    result = {row["name"]: tabs[row["category"]] for row in materials if row["category"] in tabs}
    result.update({"杂草": 505, "竹子": 505})
    return result


def custom_category(item):
    data = catalog()
    category = data["categories"].get(item)
    if category:
        if category[0] == "家具":
            if item in data["unfiltered_furniture"]:
                return 447, "全部"
            return 447, data["filters"].get(category[1], "设施")
        return CATEGORY_TAB.get(category[0]), None
    if item.endswith("种子"):
        return 273, None
    return _material_tabs().get(item), None


def search_plan(items, strategy):
    """A furniture search never widens its filter after a miss."""
    if strategy in ("custom", "budget", "building", "love"):
        # Price-ordered candidates stay separate even when their filters match.
        for item in items:
            tab, label = custom_category(item)
            if tab is not None:
                yield tab, label, {item}
            elif strategy == "love":
                # Unknown materials can be on other tabs, never in all furniture.
                for fallback in NON_FURNITURE_TABS:
                    yield fallback, None, {item}
        return

    # Named favorites and legacy mixed lists can share a scan within a filter.
    furniture = {}
    other = set()
    preferred = {}
    for item in items:
        tab, label = custom_category(item)
        if tab == 447:
            furniture.setdefault(label, set()).add(item)
        else:
            other.add(item)
            if tab is not None:
                preferred[tab] = None
    for label, group in furniture.items():
        yield 447, label, group
    if other:
        for tab in dict.fromkeys([*preferred, *NON_FURNITURE_TABS]):
            yield tab, None, other


def visible_cells(frame, scale):
    # Inventory rows can stop between scroll steps. Detect their circular backgrounds.
    gray = cv2.cvtColor(frame[48:650, 878:1190, :3], cv2.COLOR_BGR2GRAY)
    normalized = cv2.resize(gray, None, fx=1, fy=1 / scale)
    circles = cv2.HoughCircles(cv2.medianBlur(normalized, 5), cv2.HOUGH_GRADIENT,
                               dp=1.2, minDist=49, param1=65, param2=24,
                               minRadius=25, maxRadius=34)
    if circles is None:
        return []
    centers = [(878 + round(x), 48 + round(y * scale)) for x, y, _ in circles[0]]
    return sorted(((x, y) for x, y in centers if 903 <= x <= 1160 and 71 <= y <= 625),
                  key=lambda point: (point[1] // 25, point[0]))
