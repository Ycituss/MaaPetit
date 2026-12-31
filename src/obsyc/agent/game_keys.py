"""Semantic game inputs shared by tasks and routes for Petit Planet."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import re

from obsyc.agent.client_config import node_action_params


# Official fixed PC control bindings for 《星布谷地》(Petit Planet), verified from
# in-game Settings -> Control screenshots (custom key rebinding not yet supported).
DEFAULTS: dict[str, tuple[str, str]] = {
    # Core UI & Phone shortcuts
    "phone": ("Esc", "手机"),
    "menu": ("Esc", "关闭当前界面"),
    "tool_ring": ("Tab", "工具环"),
    "backpack": ("E", "背包"),
    "footprints": ("L", "络米足迹"),
    "construction": ("K", "星球建设"),
    "star_bay": ("X", "星湾"),
    "camera": ("C", "相机"),
    "map": ("M", "地图"),
    "memo": ("J", "备忘录"),
    "emote": ("Q", "表情动作"),
    "action_wheel": ("Q", "表情动作"),
    "chat": ("Enter", "聊天打字"),
    "life_guide": ("G", "生活指南"),
    "events": ("F2", "活动中心"),
    "gacha": ("F3", "星海唤舟"),
    # World interaction & tools
    "interact": ("F", "交互／拾取"),
    "skip": ("F", "跳过／推进对话"),
    "skip_cutscene": ("Esc", "跳过动画"),  # the ``[Esc] 跳过`` badge, whatever key ``skip`` is set to
    "jump": ("Space", "翻越"),
    "food": ("Z", "便携餐食"),
    "cursor": ("Alt", "显示鼠标"),
    "stow_tool": ("R", "快速收起工具"),
    "slow_walk": ("LCtrl", "慢走"),
    "toggle_run": ("LShift", "切换跑步"),
    "sprint": ("MouseRight", "冲刺／取消冲刺"),
    # Movement
    "forward": ("W", "移动（上）"),
    "left": ("A", "移动（左）"),
    "backward": ("S", "移动（下）"),
    "right": ("D", "移动（右）"),
    # Primary / secondary tool actions
    "primary_action": ("MouseLeft", "使用手持工具"),
    "secondary_action": ("MouseRight", "冲刺／取消冲刺"),
}

NODE_ALIASES: dict[str, str] = {
    "phone": "Obsyc_Key_Phone",
    "map": "Obsyc_Key_Map",
    "backpack": "Obsyc_Key_Backpack",
    "footprints": "Obsyc_Key_Footprints",
    "memo": "Obsyc_Key_Memo",
    "camera": "Obsyc_Key_Camera",
    "chat": "Obsyc_Key_Chat",
    "menu": "Obsyc_Key_Menu",
    "interact": "Obsyc_Key_Interact",
    "tool_ring": "Obsyc_Key_ToolRing",
    "action_wheel": "Obsyc_Key_ActionWheel",
    "skip": "Obsyc_Key_Skip",
    "sprint": "Obsyc_Key_Sprint",
    "jump": "Obsyc_Key_Jump",
}

from obsyc.paths import app_root

_GAME_KEYS_PIPELINE = app_root() / "resource" / "pipeline" / "game_keys.json"


@lru_cache(maxsize=1)
def _pipeline_key_nodes() -> frozenset[str] | None:
    try:
        data = json.loads(_GAME_KEYS_PIPELINE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return frozenset(name for name in data if not name.startswith("$"))

SPECIAL = {
    "ESC": 27, "ESCAPE": 27, "SPACE": 32, "ENTER": 13, "RETURN": 13,
    "BACKSPACE": 8, "TAB": 9, "SHIFT": 16, "CTRL": 17, "CONTROL": 17,
    "ALT": 18, "CAPSLOCK": 20, "UP": 38, "DOWN": 40, "LEFT": 37, "RIGHT": 39,
    "INSERT": 45, "DELETE": 46, "HOME": 36, "END": 35, "PAGEUP": 33, "PAGEDOWN": 34,
    "LSHIFT": 160, "RSHIFT": 161, "LCTRL": 162, "RCTRL": 163, "LALT": 164, "RALT": 165,
    "WIN": 91, "META": 91, "LWIN": 91, "RWIN": 92, "APPS": 93,
    "PAUSE": 19, "PRINTSCREEN": 44, "NUMLOCK": 144, "SCROLLLOCK": 145,
    "BACKQUOTE": 192, "MINUS": 189, "EQUAL": 187, "BRACKETLEFT": 219,
    "BRACKETRIGHT": 221, "BACKSLASH": 220, "SEMICOLON": 186, "QUOTE": 222,
    "COMMA": 188, "PERIOD": 190, "SLASH": 191,
    "NUMPADADD": 107, "NUMPADSUBTRACT": 109, "NUMPADMULTIPLY": 106,
    "NUMPADDIVIDE": 111, "NUMPADDECIMAL": 110,
}
MOUSE = {
    "MOUSELEFT": 0, "MOUSERIGHT": 1, "MOUSEMIDDLE": 2,
    "MOUSEX1": 3, "MOUSEX2": 4, "THUMB1": 3, "THUMB2": 4,
    "左键": 0, "右键": 1, "中键": 2, "侧键1": 3, "侧键2": 4,
}


_LABELS = {
    27: "Esc", 32: "Space", 13: "Enter", 8: "Backspace", 9: "Tab", 16: "Shift", 17: "Ctrl",
    18: "Alt", 20: "CapsLock", 38: "Up", 40: "Down", 37: "Left", 39: "Right", 160: "LShift",
    161: "RShift", 162: "LCtrl", 163: "RCtrl", 164: "LAlt", 165: "RAlt",
}
_MOUSE_LABELS = ("MouseLeft", "MouseRight", "MouseMiddle", "MouseX1", "MouseX2")


def key_label(kind: str, code: int) -> str:
    """A short ASCII name for a binding, as a user would type it (``parse_key`` reads it back)."""
    if kind == "mouse":
        return _MOUSE_LABELS[code] if 0 <= code < len(_MOUSE_LABELS) else f"Mouse{code}"
    if 48 <= code <= 57 or 65 <= code <= 90:
        return chr(code)
    if 112 <= code <= 135:
        return f"F{code - 111}"
    if 96 <= code <= 105:
        return f"Numpad{code - 96}"
    if code in _LABELS:
        return _LABELS[code]
    special = next((name for name, value in SPECIAL.items() if value == code), None)
    return special.capitalize() if special else f"VK{code}"


@dataclass(frozen=True)
class Binding:
    kind: str
    code: int


def parse_key(value: str) -> Binding:
    if not isinstance(value, str):
        raise ValueError("请输入单个键名。")
    name = value.strip().upper()
    if name in MOUSE:
        return Binding("mouse", MOUSE[name])
    if re.fullmatch(r"[A-Z0-9]", name):
        return Binding("key", ord(name))
    if name in SPECIAL:
        return Binding("key", SPECIAL[name])
    if re.fullmatch(r"F([1-9]|1[0-9]|2[0-4])", name):
        return Binding("key", 111 + int(name[1:]))
    if re.fullmatch(r"NUMPAD[0-9]", name):
        return Binding("key", 96 + int(name[-1]))
    raise ValueError("键名无效；支持字母、数字、F1–F24、Space、Esc、Enter、Backspace、Shift 和鼠标键，不支持组合键。")


def node_name(name: str) -> str:
    if name in NODE_ALIASES:
        return NODE_ALIASES[name]
    parts = "".join(part.capitalize() for part in name.split("_") if part)
    return "Obsyc_Key_" + parts


class GameKeys:
    def __init__(self, context=None, values=None):
        self.context = context
        self.values = values or {}
        self.cache: dict[str, Binding] = {}

    def get(self, name: str) -> Binding:
        if name not in DEFAULTS:
            raise ValueError(f"未登记的游戏动作：{name}。")
        if name not in self.cache:
            value = self.values.get(name, DEFAULTS[name][0])
            target_node = node_name(name)
            nodes = _pipeline_key_nodes()
            if self.context is not None and (nodes is None or target_node in nodes):
                params = node_action_params(self.context, target_node)
                value = params.get("key", params.get("value", value))
            try:
                self.cache[name] = parse_key(value)
            except ValueError as error:
                raise ValueError(f"游戏键位“{DEFAULTS[name][1]}”：{error}") from error
        return self.cache[name]
