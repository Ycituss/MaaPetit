"""Virtual-Key code to CGKeyCode translation.

Obsyc binds game actions with Win32 virtual-key codes (see game_keys.py).
ObsycMacOSControlUnit forwards the key argument straight to `CGEventCreateKeyboardEvent`,
which expects a CGKeyCode. Feeding a VK code there types the wrong character, so every
key that reaches the macOS controller passes through this table first.
"""
from __future__ import annotations

_LETTERS = {
    0x41: 0, 0x53: 1, 0x44: 2, 0x46: 3, 0x48: 4, 0x47: 5, 0x5A: 6, 0x58: 7,
    0x43: 8, 0x56: 9, 0x42: 11, 0x51: 12, 0x57: 13, 0x45: 14, 0x52: 15,
    0x59: 16, 0x54: 17, 0x4F: 31, 0x55: 32, 0x49: 34, 0x50: 35, 0x4C: 37,
    0x4A: 38, 0x4B: 40, 0x4E: 45, 0x4D: 46,
}

_DIGITS = {
    0x30: 29, 0x31: 18, 0x32: 19, 0x33: 20, 0x34: 21,
    0x35: 23, 0x36: 22, 0x37: 26, 0x38: 28, 0x39: 25,
}

_PUNCTUATION = {
    0xBA: 41,  # ;
    0xBB: 24,  # =
    0xBC: 43,  # ,
    0xBD: 27,  # -
    0xBE: 47,  # .
    0xBF: 44,  # /
    0xC0: 50,  # `
    0xDB: 33,  # [
    0xDC: 42,  # backslash
    0xDD: 30,  # ]
    0xDE: 39,  # '
}

_SPECIAL = {
    0x08: 51,  # backspace
    0x09: 48,  # tab
    0x0D: 36,  # return
    0x1B: 53,  # escape
    0x20: 49,  # space
    0x10: 56,  # shift
    0xA0: 56,  # left shift
    0xA1: 60,  # right shift
    0x11: 59,  # control
    0xA2: 59,  # left control
    0xA3: 62,  # right control
    0x12: 58,  # alt / option
    0xA4: 58,  # left alt
    0xA5: 61,  # right alt
    0x14: 57,  # caps lock
    0x5B: 55,  # left win -> command
    0x5C: 54,  # right win -> right command
    0x25: 123, 0x26: 126, 0x27: 124, 0x28: 125,  # arrows
    0x2D: 114, 0x2E: 117, 0x24: 115, 0x23: 119, 0x21: 116, 0x22: 121,
}

# F1..F20 only: macOS has no F21..F24 virtual key codes.
_FKEYS = {
    0x70: 122, 0x71: 120, 0x72: 99, 0x73: 118, 0x74: 96, 0x75: 97, 0x76: 98,
    0x77: 100, 0x78: 101, 0x79: 109, 0x7A: 103, 0x7B: 111, 0x7C: 105,
    0x7D: 107, 0x7E: 113, 0x7F: 106, 0x80: 64, 0x81: 79, 0x82: 80, 0x83: 90,
}

_NUMPAD = {
    0x60: 82, 0x61: 83, 0x62: 84, 0x63: 85, 0x64: 86,
    0x65: 87, 0x66: 88, 0x67: 89, 0x68: 91, 0x69: 92,
    0x6A: 67, 0x6B: 69, 0x6D: 78, 0x6E: 65, 0x6F: 75,
}

TABLE: dict[int, int] = {}
for _part in (_LETTERS, _DIGITS, _PUNCTUATION, _SPECIAL, _FKEYS, _NUMPAD):
    TABLE.update(_part)
del _part


def to_cgkeycode(vk: int) -> int | None:
    """Return the CGKeyCode for a Win32 virtual-key code, or None when unmapped."""
    try:
        return TABLE.get(int(vk))
    except (TypeError, ValueError):
        return None


def require_cgkeycode(vk: int) -> int:
    code = to_cgkeycode(vk)
    if code is None:
        raise ValueError(
            f"macOS 没有与虚拟键 {vk} 对应的按键；请在键位设置里改用受支持的键。"
        )
    return code
