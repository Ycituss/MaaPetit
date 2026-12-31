"""Cooking exploration: recipe inventory."""
from itertools import permutations


FREE_SLOT_LIMIT = 3
QUALITY_KEYS = ("white", "blue", "purple", "gold")
SLOT_QUALITY = ("normal", "blue", "purple", "gold")
QUALITY_LABELS = ("白色", "蓝色", "紫色", "金色")


def slot_ranks(requirement, limit):
    if requirement == "normal":
        return tuple(range(limit + 1))
    if requirement in SLOT_QUALITY:
        rank = SLOT_QUALITY.index(requirement)
        if rank <= limit:
            return (rank,)
    return ()



# Category bar positions relative to its first fully visible icon.
INVENTORY_TABS = (
    ("全部", set()),
    ("水果类", set("any_fruit apple avocado blue_fruit blueberry cactus_fruit dragon_fruit green_fruit mango melon passion_fruit pineapple plum red_fruit strawberry yellow_fruit".split())),
    ("鲜花", {"flower"}),
    ("水生生物", {"any_fish", "freshwater_fish", "sea_fish"}),
    ("海岸生物", {"any_seafood", "crab", "lobster", "sea_urchin", "shellfish", "shrimp"}),
    ("谷物", {"any_grain", "corn", "rice", "wheat"}),
    ("蔬菜类", set("any_veg bamboo_shoot cabbage carrot chili cucumber eggplant garlic green_veg mushroom potato red_veg tomato yellow_veg".split())),
    ("其他", {"egg", "meat", "milk"}),
)


TAB_ALIASES = {
    "水果": 1, "鲜花类": 2, "花卉": 2, "鱼类": 3,
    "赶海生物": 4, "海鲜": 4, "拾潮生物": 4,
    "谷物类": 5, "蔬菜": 6, "其他食材": 7,
    "果物": 1, "果物類": 1, "果物类": 1, "果実類": 1, "果実类": 1,
    "花": 2, "魚類": 3, "魚": 3, "鱼": 3, "海岸生物": 4, "沿岸生物": 4,
    "穀物": 5, "穀物類": 5, "穀物类": 5, "野菜": 6, "野菜類": 6, "野菜类": 6,
    "その他": 7,
}


def category_index(text):
    return next((i for i, (label, _) in enumerate(INVENTORY_TABS) if label == text),
                TAB_ALIASES.get(text))


def inventory_tabs(accepts, appliance=None):
    """A slot can allow multiple categories. Never include the unfiltered list."""
    tags = set(accepts)
    if tags & {"veg_dish", "meat_dish"}:
        # Mixed dishes accept ingredients from all groups, except fish cannot enter a juicer.
        # Try short lists first.
        if appliance == "juicer":
            return (1, 5, 6, 2, 7, 4)
        return (1, 5, 6, 2, 7, 4, 3)
    tabs = tuple(i for i, (_, group) in enumerate(INVENTORY_TABS) if tags & group)
    if appliance == "juicer":
        return tuple(i for i in tabs if i != 3)
    return tabs


def matches_combination(chosen, groups):
    return len(chosen) == len(groups) and any(
        all(item in group for item, group in zip(order, groups))
        for order in permutations(chosen)
    )


def plan_ingredients(groups, stock, accept=None, *, requirements=None, limit=1):
    """Reserve units for constrained slots first so flexible slots cannot use them up."""
    if requirements is None:
        requirements = ["normal"] * len(groups)
    if len(requirements) != len(groups):
        return None
    choices = [sorted(key for key, count in stock.items()
                      if count > 0 and key[1] in group and key[0] in slot_ranks(req, limit))
               for group, req in zip(groups, requirements)]
    order = sorted(range(len(groups)), key=lambda i: len(choices[i]))
    if any(not options for options in choices):
        return None
    remaining = stock.copy()
    plan: list[tuple[int, str]] = [(-1, "")] * len(groups)

    tried = set()

    def reserve(pos):
        if len(tried) >= 256:
            return False
        if pos == len(order):
            if accept is None:
                return True
            items = tuple(sorted(plan))
            if items in tried:
                return False
            tried.add(items)
            return accept(items)
        i = order[pos]
        for key in choices[i]:
            if remaining[key] <= 0:
                continue
            plan[i] = key
            remaining[key] -= 1
            if reserve(pos + 1):
                return True
            remaining[key] += 1
        return False

    return plan if reserve(0) else None


def stack_count(frame, center, read, *, unreadable=0):
    x, y = center
    number = read(frame, (x + 10, y + 8, 23, 18))
    return int(number) if number and len(number) <= 4 and number.isdecimal() else unreadable


def alternative_recipes(name, recipes, slots):
    """Specific recipes outrank mixed dishes. Within each group, compare quality."""
    dish = recipes[name]
    tier = max(SLOT_QUALITY.index(i["quality"]) for i in dish["ingredients"])
    mixed = any("veg_dish" in i["accepts"] for i in dish["ingredients"])
    conflicts = []
    for other, groups in slots.items():
        if other == name or other not in recipes or len(groups) != len(slots[name]):
            continue
        recipe = recipes[other]
        if recipe["appliance"] != dish["appliance"]:
            continue
        # Specific dishes take precedence. Mixed dishes also compete with higher tiers.
        other_mixed = any("veg_dish" in i["accepts"] for i in recipe["ingredients"])
        if not mixed and other_mixed:
            continue
        requirements = [i["quality"] for i in recipe["ingredients"]]
        if requirements and ((mixed and not other_mixed) or max(SLOT_QUALITY.index(q) for q in requirements) >= tier):
            conflicts.append((groups, requirements))
    return conflicts


def conflicting_plan(plan, conflicts):
    for groups, requirements in conflicts:
        if any(all(item in group and rank in slot_ranks(req, 3)
                   for (rank, item), group, req in zip(order, groups, requirements))
               for order in permutations(plan)):
            return True
    return False


def drink_ingredients(recipes, slots):
    """For mixed drinks use foods explicitly listed by ordinary juicer recipes."""
    allowed = set()
    for name, recipe in recipes.items():
        if recipe["appliance"] != "juicer":
            continue
        for slot, group in zip(recipe["ingredients"], slots.get(name, [])):
            tabs = inventory_tabs(slot["accepts"], "juicer")
            if tabs and set(tabs) <= {1, 2, 5, 6, 7}:
                allowed.update(group)
    return allowed


def batch_candidates(recipes, slots, stock, excluded, supported, limit=1, *, blocked=None):
    drink_items = drink_ingredients(recipes, slots)
    candidates = []
    for name, recipe in recipes.items():
        if name in excluded or not supported(name) or len(slots[name]) > FREE_SLOT_LIMIT:
            continue
        conflicts = alternative_recipes(name, recipes, slots)
        generic = any("veg_dish" in i["accepts"] for i in recipe["ingredients"])
        rejected = (blocked or {}).get(recipe["appliance"], set())
        available = {k: count for k, count in stock.items() if k[1] not in rejected}
        if generic and recipe["appliance"] == "juicer":
            available = {k: count for k, count in available.items() if k[1] in drink_items}
        plan = plan_ingredients(slots[name], available, lambda items: not conflicting_plan(items, conflicts),
                                requirements=[i["quality"] for i in recipe["ingredients"]], limit=limit)
        if plan:
            candidates.append((generic, len(plan), sum(k[0] for k in plan), name, plan))
    return [(name, plan) for _, _, _, name, plan in sorted(candidates)]

def usable_stock(stock, reserve):
    return {key: count - reserve for key, count in stock.items() if count > reserve}


def single_portion(lines):
    return [line for line in lines if "份" in line] == ["可烹饪1份"]


def within_reserve(count, chosen, key, reserve, initial=None):
    # Some stacks display the total, others the remaining quantity. Keep the
    # initial budget even if the display switches between those two values.
    used = chosen.count(key)
    if initial is None:
        initial = count
    return count in (initial, initial - used) and initial - used > reserve
