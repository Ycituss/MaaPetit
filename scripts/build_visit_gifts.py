"""Build the offline visit catalog from the bundled handbook, from repository root."""
import json
from pathlib import Path

DATA = Path("client/src/data/handbook")
PRIORITY = ["旷野木栅栏", "朱顶红盆栽", "裁荷长凳", "凉草编织地板", "暖黄新草盆栽"]


# Listed as a plant in the handbook but absent from every gift subcategory.
UNFILTERED_FURNITURE = ["暖黄新草盆栽"]

# Handbook group -> gift panel filter. Items without a mapping use the full list.
FURNITURE_FILTERS = {
    "基础家具": "起居", "功能": "功能", "日用装饰": "装饰",
    "绿植": "装饰", "硬装": "房间", "户外": "户外",
}


def load(name):
    return json.loads((DATA / f"{name}.json").read_text("utf8"))


def estimate_missing(data):
    # Each slot already lists valid ingredient IDs for its required quality.
    cooking = load("cookingDetails")
    materials = cooking["items"]
    def cost(name):
        slots = cooking["recipes"].get(name, {}).get("slotItems", [])
        if not slots:
            return None
        total = 0
        for slot in slots:
            prices = [materials.get(str(key), {}).get("price") for key in slot]
            lowest = min((n for n in prices if n is not None and n > 0), default=None)
            if lowest is None:
                return None
            total += lowest
        return round(total * 1.2, 1)

    for pref in data["preferences"].values():
        prices = pref["prices"]
        estimates = {}
        for item in pref["love"]:
            if item not in prices and (value := cost(item)) is not None:
                estimates[item] = prices[item] = value
        if estimates:
            pref["estimated"] = estimates
        pref["love"].sort(key=lambda name: prices.get(name, float("inf")))
    return data


# Keep dish preferences aligned with client/src/catalog/handbookGiftTags.ts.
def dish_tags(recipes):
    ingredients = {
        "含水果": {"any_fruit", "red_fruit", "green_fruit", "yellow_fruit", "blue_fruit"},
        "含番茄": {"tomato"},
        "含海鲜": {"any_seafood"},
    }
    result = {}
    for dish in recipes:
        tags = set(dish["tags"]) & {"素菜", "荤菜", "甜点", "饮品", "烧烤", "炖菜"}
        if dish["category"] == "mysterious":
            tags.add("神秘菜肴")
        for tag, accepted in ingredients.items():
            if any(slot["accepts"] and set(slot["accepts"]) <= accepted for slot in dish["ingredients"]):
                tags.add(tag)
        for tag in tags:
            result.setdefault(tag, set()).add(dish["name"])
    return result


def build():
    neighbors = load("neighbors")
    materials = json.loads(Path("resource/data/material_prices.json").read_text("utf8"))
    prices = {item["id"]: min(item["sellPrices"]) for item in materials["items"] if item.get("sellPrices")}
    tags = load("neighborGiftTags")
    recipes = json.loads(Path("resource/data/cuisine_recipes.json").read_text("utf8"))
    dishes = dish_tags(recipes)
    building_prices = {}
    categories = {}
    attributes = {}
    sources = [tags["source"]]
    for section, name in [("家具", "furniture"), ("服饰", "clothing")]:
        data = load(name)
        sources.append(data["source"])
        for item in data["items"]:
            if item.get("sell") is not None:
                prices[item["id"]] = item["sell"]
                if section == "家具" and item["name"] in PRIORITY:
                    building_prices[item["name"]] = item["sell"]
            kind = data["kinds"][item["kind"]]
            categories[item["name"]] = [section, kind.get("group", ""), kind["name"], item.get("sub", "")]
            attributes[item["name"]] = set(item.get("colors", []) + item.get("materials", []))
    creatures = load("creatures")["creatures"]
    for creature in creatures:
        categories[creature["names"]["zh-CN"]] = ["生物", creature["kind"]]
    flowers = load("flowerDetails")["variants"]
    for name in flowers:
        categories[name] = ["花卉"]
    for recipe in recipes:
        categories[recipe["name"]] = ["料理"]
    preferences = {}
    for npc in neighbors:
        groups = {"love": set(), "like": set(), "dislike": set()}
        for reaction, gifts in npc["gifts"].items():
            for gift in gifts:
                label = gift["name"]
                if gift["kind"] == "tag":
                    groups[reaction].update(tags["tags"].get(label, []))
                    groups[reaction].update(dishes.get(label.removeprefix("#"), ()))
                    groups[reaction].update(n for n, attrs in attributes.items() if label in attrs)
                else:
                    groups[reaction].add(label)
        for creature in creatures:
            tag = {"fish": "鱼", "shore": "赶海生物"}.get(creature["kind"])
            for reaction, gifts in npc["gifts"].items():
                if any(g["name"] == tag for g in gifts):
                    groups[reaction].add(creature["names"]["zh-CN"])
        for name, flower in flowers.items():
            for reaction, ids in flower["uses"]["gifts"].items():
                if npc["id"] in ids:
                    groups[reaction].add(name)
        love = groups["love"] - groups["dislike"]
        like = groups["like"] - groups["dislike"] - love
        # Use the exact gift ID: materials and live plants can share a display name.
        gift_prices = {gift["name"]: prices[gift["itemId"]] for gift in npc["gifts"]["love"]
                       if gift.get("itemId") in prices}
        favorites = sorted(love, key=lambda name: (gift_prices.get(name, float("inf")), name))
        preferences[npc["names"]["zh-CN"]] = {"love": favorites, "like": sorted(like), "prices": {**building_prices, **gift_prices}}
    return estimate_missing({
        "filters": FURNITURE_FILTERS, "unfiltered_furniture": UNFILTERED_FURNITURE,
        "sources": sources, "priority": sorted(PRIORITY, key=lambda n: building_prices.get(n, float("inf"))),
        "categories": categories, "preferences": preferences,
    })


def gift_options(targets, data):
    """Generate native nested controls for each named recipient."""
    options = {}
    # The case names and action parameters are persisted in user settings.
    # Only labels use the handbook IDs and the interface language dictionary.
    ids = {g["name"]: g["itemId"] for npc in load("neighbors") for g in npc["gifts"]["love"]}
    ids.update({i["name"]: i["id"] for i in load("furniture")["items"] if i["name"] in PRIORITY})
    priority = data["priority"]

    def override(**params):
        return {"Obsyc_NpcVisit": {"custom_action_param": params}}

    def choice(key, label, **params):
        return {"name": key, "label": label, "pipeline_override": override(**params)}

    for target in targets:
        key = target["name"]
        switch = "NpcVisit_Gift_" + key
        strategy = "NpcVisit_Strategy_" + key
        params = target["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]
        prefs = data["preferences"].get(params["target_mode"], {})
        buildings = [item for item in priority if item in prefs.get("like", [])]
        children = target.setdefault("option", [])
        if switch not in children:
            children.append(switch)
        enabled = choice("Yes", "$option.common.on", visit_gift=True)
        enabled["option"] = [strategy]
        options[switch] = {
            "type": "switch", "label": "$option.NpcVisit_Mode.gift", "default_case": "No",
            "cases": [enabled, choice("No", "$option.common.off", visit_gift=False)],
        }
        cases = [choice("budget", "$option.NpcVisit_Strategy.budget", gift_strategy="budget")]

        def label(item):
            return f"$option.NpcVisit_Gift.item_{ids[item]}"

        for item in buildings:
            cases.append(choice("building_" + item, label(item), gift_strategy="building", gift_name=item))
        cases.append(choice("love", "$option.NpcVisit_Strategy.love", gift_strategy="love"))
        for item in prefs.get("love", []):
            cases.append(choice("love_" + item, label(item), gift_strategy="favorite", gift_name=item))
        manual = choice("custom", "$option.NpcVisit_Strategy.custom", gift_strategy="custom")
        manual["option"] = ["NpcVisit_Item"]
        cases.append(manual)
        options[strategy] = {
            "type": "select", "label": "$option.NpcVisit_Strategy.label",
            "default_case": "budget", "cases": cases,
        }
    return options


def configure_matrix(options):
    """Give each row a separate switch, selector and custom text field."""
    import copy

    def row_override(key, **fields):
        return {"Obsyc_NpcVisit": {"custom_action_param": {"visit_rows": {key: fields}}}}

    editor = next(c for c in options["NpcVisit_EditMatrix"]["cases"] if c["name"] == "Yes")
    children = []
    for target in options["NpcVisit_Target"]["cases"]:
        key = target["name"]
        for case in options["NpcVisit_Call_" + key]["cases"]:
            if case["name"] == "name":
                case["label"] = target["label"]
            elif case["name"] == "nickname":
                case["label"] = "$option.NpcVisit_Call.nickname." + key
        row = "NpcVisit_Row_" + key
        if row not in options:
            continue
        options[row]["cases"] = [c for c in options[row]["cases"] if c["name"] != "gift"]
        switch = "NpcVisit_Send_" + key
        strategy = "NpcVisit_Pick_" + key
        manual = "NpcVisit_Name_" + key
        children.extend([row, switch])
        options[switch] = {
            "type": "switch", "label": "$option.NpcVisit_Mode.gift", "default_case": "No",
            "cases": [
                {"name": "Yes", "label": "$option.common.on", "option": [strategy],
                 "pipeline_override": row_override(key, gift=True)},
                {"name": "No", "label": "$option.common.off"},
            ],
        }
        options[strategy] = copy.deepcopy(options["NpcVisit_Strategy_" + key])
        for case in options[strategy]["cases"]:
            case["pipeline_override"] = row_override(key, choice=case["name"])
            if case["name"] == "custom":
                case["option"] = [manual]
        options[manual] = copy.deepcopy(options["NpcVisit_Item"])
        options[manual]["pipeline_override"] = row_override(key, custom="{gift_name}")
    editor["option"] = ["NpcVisit_Nicknames"] + [
        key for i in range(0, len(children), 2)
        for key in ("NpcVisit_Call_" + children[i].removeprefix("NpcVisit_Row_"), *children[i:i+2])
    ] + ["NpcVisit_EditLevels"]


def update_tasks(data):
    path = Path("tasks/Routine.json")
    document = json.loads(path.read_text(encoding="utf8"))
    options = document["option"]
    options.update(gift_options(options["NpcVisit_Target"]["cases"], data))
    configure_matrix(options)
    # Preserve hand-formatted tasks and options outside the generated visit block.
    original = path.read_text(encoding="utf8")
    start = original.index('    "NpcVisit_Target": {')
    end = original.index('    "NpcChat_Target": {', start)
    generated = json.dumps(document, ensure_ascii=False, indent=2)
    block = generated[generated.index('    "NpcVisit_Target": {'):generated.index('    "NpcChat_Target": {')]
    updated = original[:start] + block + original[end:]
    if json.loads(updated) != document:
        raise ValueError("Neighbor options must form a single block before NpcChat_Target")
    path.write_text(updated, encoding="utf8", newline="\n")
    update_prices(options, data)


def update_prices(options, data):
    """Retain translated titles, refreshing the displayed price from the same catalog as sorting."""
    prices = {}
    for target in options["NpcVisit_Target"]["cases"]:
        name = target["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]["target_mode"]
        profile = data["preferences"][name]
        for case in options["NpcVisit_Strategy_" + target["name"]]["cases"]:
            params = case["pipeline_override"]["Obsyc_NpcVisit"]["custom_action_param"]
            item = params.get("gift_name")
            if item:
                prices[case["label"][1:]] = profile["prices"].get(item), item in profile.get("estimated", {})

    estimates = {"zh_cn": "估算", "zh_tw": "估算", "en_us": "est.", "ja_jp": "推定",
                 "ko_kr": "예상", "vi_vn": "ước tính"}
    for code, estimate in estimates.items():
        path = Path("resource/i18n") / f"{code}.json"
        source = path.read_text(encoding="utf8")
        labels = json.loads(source)
        for key, (price, estimated) in prices.items():
            title = labels[key].partition(" · ")[0]
            value = title if price is None else f"{title} · {estimate + ' ' if estimated else ''}{price:g}"
            if labels[key] != value:
                source = source.replace(f'"{key}": "{labels[key]}"', f'"{key}": "{value}"')
        path.write_text(source, encoding="utf8", newline="\n")


if __name__ == "__main__":
    output = Path("resource/neighbor_gifts.json")
    data = build()
    update_tasks(data)
    output.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf8", newline="\n")
