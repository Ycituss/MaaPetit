"""Read-only census of recipe cards observed during one cooking session."""

import json

import cv2

from obsyc.agent.zh_text import normalize_zh_ocr


PICKER_LABEL_ROI = (129, 10, 98, 27)
PICKER_NAME_ROI = (130, 39, 238, 35)


def read_exploration_picker(read_roi, *, japanese_only=False):
    """Identify the dedicated exploration picker by its title and dish name."""
    label = "".join(normalize_zh_ocr(read_roi(PICKER_LABEL_ROI)).split())
    if label == "料理探求":
        return read_roi((130, 39, 300, 35)).strip()
    if japanese_only or label != "探索菜肴":
        return ""
    return read_roi(PICKER_NAME_ROI).strip()


def read_card(frame, vision, read_text):
    if frame is None or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    if not h or abs(w / h - 16 / 9) > 0.025:
        return None
    frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    if vision.detect_explore_button(frame):
        state = "待探索"
    elif vision.detect_cook_button(frame):
        def read_roi(roi):
            x, y, w, h = roi
            return read_text(frame[y:y+h, x:x+w])

        dish = read_exploration_picker(read_roi)
        if dish:
            return dish, "待探索"
        # Ingredient pickers and free cooking share the cook button.
        label = read_text(frame[652:706, 80:218])
        if "切换至自由烹饪" not in "".join(normalize_zh_ocr(label).split()):
            return None
        state = "已掌握"
    else:
        return None
    name = read_text(frame[175:223, 475:670]).strip()
    return (name, state) if name else None


class RecipeSurvey:
    def __init__(self, recipes, unlock_file, key, format_recipe):
        self.recipes = recipes
        self.unlocks = json.loads(unlock_file.read_text(encoding="utf-8"))
        self.key = key
        self.format_recipe = format_recipe
        self.previous = None
        self.seen = {}

    def update(self, observation):
        stable = observation and self.previous == observation
        self.previous = observation
        if not observation:
            return "菜谱补全预览\n等待菜谱 · 可在菜谱列表或探索选料页查看"
        if not stable:
            return "菜谱补全预览\n正在确认当前菜谱…"
        text, state = observation
        recipe = self.recipes.get(self.key(text))
        if not recipe:
            return f"菜谱补全预览\n识别到「{text}」，本地配方未匹配"
        name = recipe["name"]
        self.seen[name] = state
        mastered = sum(value == "已掌握" for value in self.seen.values())
        pending = len(self.seen) - mastered
        card = self.format_recipe(recipe).splitlines()
        card[0] += "  ·  " + state
        card.append(self.unlocks.get(name, "解锁条件待核实"))
        card.append(f"本次已掌握 {mastered}  ·  待探索 {pending}  ·  未查看 {len(self.recipes) - len(self.seen)}")
        return "\n".join(card)
