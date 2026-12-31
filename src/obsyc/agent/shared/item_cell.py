"""One cell of the game's item lists: the number at the lower right of its disc and the stars at the upper left.

The game draws these cells alike wherever it lists items, so this is no part of one page and sends no input.
Every stack of two or more shows a number, a single item none.

``digits`` finds all that looks like a digit there, by its shape and its colours. ``read_number`` then
decides, in this order:

1. Plain digits that stand as the game places them are the number.
2. Where nothing looks like the last digit of one, the item is single.
3. Otherwise two looks of OCR decide, together with the digits that were found: a selected item is
   drawn larger, and some artwork has the shape of a digit.

What stays open is None, never a guess. A cursor over the number is for the caller to notice, by
comparing several pictures of a cell (``BackpackPanel.count`` of ``l2.backpack_panel``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re

import cv2
import numpy as np

from obsyc.agent.img_types import Frame, MaskBool

CELL = 64  # a cell's picture, its disc's centre in the middle

# The most units one stack shows. The recorded lists have many stacks at 99 (several
# ingredients) and none above; one unit shows no number at all, so a count drawn on a stack
# is 2 to 99 without a leading zero.
MAX_STACK = 99
# Digits as the game draws them on a stack: 9x13 px in 16 shades, 0 darkest.
GLYPHS = {
    "0": "ccccccccdcc988acceda31129dfc505505cfa13ab22bf905bc30ae805bc40ae914bb31afb317704cfd811119efdc9669dffdeeeeefffeffffffff",
    "1": "ccccddcccccca9cdcdc85239ddab52019dd9ca9319dcaddb419dc9cdb419dc9cdb419dcccdb419ddacdb529ddacdc99bddccdddddddeccccccdef",
    "2": "789bcccccaa878bcdda63215bdba767318dacbcc717dcdddb628ddcdb725cdddb625adddb50269bdd9201337cdb88888adddddddddeeccccccdef",
    "3": "accccccccccbaabddcc73225addb655307dccbcc716dbddb733addcca4139deddcb824cfc9ab813bea423216dfc85457cefddccddeffcccefffff",
    "4": "bbcdccddcbccca9cddccc922bddcca401adddb6332bddc93752bdda448529de7124204ae9655315becccc63aefdddda9cefccddddeffcccefffff",
    "5": "78abbbbaaaa88889bcc810115bcc803779ddc80489bddc812216cddb898219ecccdc508ec979711aec721106cfcb9779cefcddddefffcccefffff",
    "6": "b7788abaaa8bba9bcc8a95349ceba3368bdfc616abdefb325449dfa214404cfa229a21beb428922bfc822216dfcc9667cefbddddefffcefffffff",
    "7": "dddddcddddaaaaaacec633324bec877404cfddcd717dfdcdc32befccd915dffcdc529effcda24cfffdd617dfffdd97cefffdeedeffffeffffffff",
    "8": "cccccccccdc9768cdcc910106ceb506602bec615714cfca20107dfb624524bfb22ac518eb3067208ec711105cfdca879dffcceeeffffcefffffff",
    "9": "ccccccccdccb9abdddc93114adeb305405cea12aa22aea217600aec601201aedc97614cfdcb9418efc94216cffda669cfffddddeffffeffffffff",
}
GLYPH_SIZE = (9, 13)
STROKE = 9  # shades up to this one are strokes
# Where the middle of a digit is looked for, from the disc's centre, every half pixel: left, right, top, bottom.
# Further left there is only artwork.
AREA = (12.0, 26.5, 12.5, 20.5)
APART = 4.5  # two digits are further apart than this
# A digit is compared by its strokes and the light outline next to them: what is further off is the
# disc or the item. How alike they are goes from -1 to 1.
FAINT = 0.50  # less is nothing like a digit; a number that hardly stands out from its item had 0.59
LIKE = 0.65   # enough to be one of a number's digits
CLEAR = 0.75  # with less OCR has to read the number the same twice
PLAIN, LEAD = 0.80, 0.05  # needs no OCR, with the next digit that far behind: 779 of 785 numbers on recordings
# Strokes are brown and the outline is cream on every disc, artwork that has the shape of a digit need not
# be: how much more red than blue the strokes have, and how much more green than the mean of both the
# outline. 22 to 48 and -14 to 22 for 499 numbers, also half a pixel off and as large as on a selected item.
# The skirts of a pink tent, much like a 7, have 90 and -28, the edge of a green screen, like a 1, 24 and 39.
STROKE_RED, OUTLINE_GREEN = (10, 65), (-21, 30)
# Where digits stand: a number of one digit, and the two of a longer one, with the space between them.
SINGLE, TENS, UNITS, PITCH = (17.0, 21.5), (12.0, 16.0), (19.5, 23.5), (6.0, 9.0)
LAST = 17.0  # the last digit of any number is further right, of a selected item too
LEVEL = 1.5  # the digits of a number are at one height
LOW = 14.0   # and nearly always further down than this; the end of a bridge, further up, is like a 7 (0.79)
LOOKS = ((50, 48, 23, 18), (48, 46, 27, 22))  # what OCR looks at, on a cell with ``BORDER`` more on every side
BORDER = 8
SURE_READ = 0.95     # its score of a number, on both looks, when the digits seen are not clear
# Of a digit it reads where none is clear: the item may not be single. The first when hardly anything
# like one is seen. Numbers of selected items were read with 0.69 or more, most artwork with 0.53 or less.
DOUBTFUL_READ = 0.9, 0.6
EDGES = " -–—*"      # what it makes of the edge of an item next to the number


def shown_count(text: str) -> int | None:
    """The count a stack's number says, or None when the game never draws that number."""
    if text.isascii() and text.isdecimal() and not text.startswith("0") and 2 <= int(text) <= MAX_STACK:
        return int(text)
    return None


def _glyph(shades: str) -> Frame:
    width, height = GLYPH_SIZE
    return np.array([int(shade, 16) for shade in shades], np.float32).reshape(height, width)


def _around(glyph: Frame) -> Frame:
    """1 for the strokes of a digit and the pixels next to them, 0 elsewhere."""
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate((glyph < STROKE).astype(np.uint8), cross).astype(np.float32)


def _parts(glyph: Frame, compared: MaskBool) -> tuple[MaskBool, MaskBool]:
    """Where the darkest and the lightest fifth of the pixels are that a digit is compared by."""
    dark, light = np.quantile(glyph[compared], (0.2, 0.8))
    return compared & (glyph <= dark), compared & (glyph >= light)


DIGIT_TEMPLATES = {digit: _glyph(shades) for digit, shades in GLYPHS.items()}
_COMPARED = {digit: _around(glyph) for digit, glyph in DIGIT_TEMPLATES.items()}
_PARTS = {digit: _parts(glyph, _COMPARED[digit] > 0) for digit, glyph in DIGIT_TEMPLATES.items()}
_NAMES = tuple(GLYPHS)
_WEIGHT = np.array([_COMPARED[digit].ravel() / _COMPARED[digit].sum() for digit in _NAMES], np.float64)
_SHADES = np.array([DIGIT_TEMPLATES[digit].ravel() for digit in _NAMES], np.float64)
_SHADES -= (_SHADES * _WEIGHT).sum(axis=1, keepdims=True)
_SPREAD = (_SHADES * _SHADES * _WEIGHT).sum(axis=1)


@dataclass(frozen=True)
class Digit:
    """Something that looks like a digit, its middle ``x`` right of the disc's centre and ``y`` below."""

    x: float
    y: float
    digit: str
    score: float  # how alike they are
    lead: float   # how far the next digit is behind

    @property
    def plain(self) -> bool:
        return self.score >= PLAIN and self.lead >= LEAD


def _search(cell: Frame) -> tuple[Frame, Frame]:
    """``AREA`` of the cell with twice as many pixels, and how much every place in it is like each digit."""
    (left, right, top, bottom), (width, height) = AREA, GLYPH_SIZE
    across, down = round((right - left) * 2) + 1, round((bottom - top) * 2) + 1
    at = np.array(((0.5, 0, CELL // 2 + left - width // 2), (0, 0.5, CELL // 2 + top - height // 2)), np.float32)
    fine = cv2.warpAffine(cell, at, (across + 2 * width - 2, down + 2 * height - 2),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(fine, cv2.COLOR_BGR2GRAY).astype(np.float64)
    places = np.lib.stride_tricks.sliding_window_view(gray, (2 * height - 1, 2 * width - 1))[:, :, ::2, ::2]
    places = places.reshape(down * across, height * width)
    spread = (places * places) @ _WEIGHT.T - (places @ _WEIGHT.T) ** 2
    scores = places @ (_SHADES * _WEIGHT).T / np.sqrt(np.maximum(spread, 1.0) * _SPREAD)  # 1: all of one colour
    return fine, scores.reshape(down, across, len(_NAMES))


def _has_colours(patch: Frame, digit: str) -> bool:
    """Whether what has the shape of ``digit`` on ``patch`` has the colours of a number, too."""
    (stroke_blue, _, stroke_red), (blue, green, red) = (
        np.median(patch[where].astype(np.float32), axis=0) for where in _PARTS[digit])
    return bool(STROKE_RED[0] <= stroke_red - stroke_blue <= STROKE_RED[1]
                and OUTLINE_GREEN[0] <= green - (blue + red) / 2 <= OUTLINE_GREEN[1])


def digits(cell: Frame) -> list[Digit]:
    """All that looks like a digit where a number may stand, from the left."""
    fine, scores = _search(cell)
    height, width = 2 * GLYPH_SIZE[1] - 1, 2 * GLYPH_SIZE[0] - 1
    reach, found = round(APART * 2), []
    while True:
        y, x, best = (int(at) for at in np.unravel_index(int(scores.argmax()), scores.shape))
        score = float(scores[y, x, best])
        if score < FAINT:
            return sorted(found, key=lambda digit: digit.x)
        if not _has_colours(fine[y:y + height:2, x:x + width:2], _NAMES[best]):
            scores[y, x, best] = -1
            continue
        around = scores[max(0, y - 2):y + 3, max(0, x - 2):x + 3].max(axis=(0, 1))
        around[best] = -1
        found.append(Digit(AREA[0] + x / 2, AREA[2] + y / 2, _NAMES[best], score, score - float(around.max())))
        scores[:, max(0, x - reach):x + reach + 1] = -1


def _placed(line: list[Digit]) -> int | None:
    """The number ``line`` is, when all of it is plain and stands where the game draws a number."""
    if not all(digit.plain for digit in line):
        return None
    if len(line) == 1 and SINGLE[0] <= line[0].x <= SINGLE[1]:
        return shown_count(line[0].digit)
    if len(line) == 2:
        tens, units = line
        if (TENS[0] <= tens.x <= TENS[1] and UNITS[0] <= units.x <= UNITS[1]
                and PITCH[0] <= units.x - tens.x <= PITCH[1]):
            return shown_count(tens.digit + units.digit)
    return None


def plain_number(cell: Frame) -> int | None:
    """How many the cell says there are; None where only OCR can tell."""
    found = digits(cell)
    return _placed(found) if found else 1


def _fits(text: str, line: list[Digit]) -> bool:
    """Whether what OCR read can be ``line``: as many digits, and no other one where one is clear."""
    return len(text) == len(line) and all(seen.digit == read or seen.score < CLEAR for seen, read in zip(line, text))


def read_number(cell: Frame, read: Callable[[Frame, tuple[int, int, int, int]], tuple[str, float]]) -> int | None:
    """How many the cell says there are; None when that is not certain. ``read`` is OCR on a part of a
    picture: the text there and its score."""
    found = digits(cell)
    last = max((digit for digit in found if digit.x >= LAST), key=lambda digit: digit.score, default=None)
    if last is None:
        return 1
    line = [digit for digit in found if digit.score >= LIKE and abs(digit.y - last.y) <= LEVEL]
    number = _placed(line)
    if number is not None:
        return number
    wide = cv2.copyMakeBorder(cell, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_REPLICATE)
    looks = [(text.strip(EDGES), score) for text, score in (read(wide, part) for part in LOOKS)]
    if line and all(digit.score >= CLEAR for digit in line):
        for text, _ in looks:
            if _fits(text, line) and shown_count(text) is not None:
                return shown_count(text)
    (text, score), (again, sure) = looks
    if text == again and min(score, sure) >= SURE_READ and (not line or _fits(text, line)):
        return shown_count(text)
    if last.score >= (CLEAR if last.y >= LOW else PLAIN):
        return None
    # "1" speaks against a single item as well: the game never shows that one.
    doubtful = DOUBTFUL_READ[bool(line)]
    return None if any(re.search(r"\d", text) and score >= doubtful for text, score in looks) else 1


# ── stars ───────────────────────────────────────────────────────────────
# The stars of a creature, from the first on, and how many of the 25 pixels there are cream when one
# is: 11 or more for 517 stars on a recording, 2 at most without one. They may stand a little off.
STARS = ((-17, -23), (-23, -17), (-10, -26))
STAR_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)
MIN_STAR = 7
RING_SHOWN = 0.6  # of the ring round a selected cell; the cursor may cover some
_ringed = np.hypot(*np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2])
_SELECTED_CELL = (_ringed > 30.5) & (_ringed < 32.0)  # what a cell's picture shows of the ring


def star_mask(patch, *, detail=False):
    """The list and the detail card share the cream star colour. On the card
    also accept tone-mapped highlights. Shape and area are checked there."""
    cream = cv2.inRange(patch, np.array((183, 238, 238), np.uint8), np.array((244, 255, 255), np.uint8))
    if not detail:
        return cream
    # A lower exposure moves all three channels together. Keep the blue deficit
    # of a cream highlight and reject blue sky and saturated yellow decorations.
    blue, green, red = cv2.split(patch.astype(np.int16))
    pale = ((green >= 180) & (red >= 180) & (np.abs(green - red) <= 22)
            & (blue >= np.minimum(green, red) - 75) & (blue <= np.minimum(green, red) + 3))
    return cv2.bitwise_or(cream, pale.astype(np.uint8) * 255)


def stars(cell: Frame) -> int:
    """How many stars the cell shows, 1 to 3; 0 when that is not certain, as for a selected cell,
    whose ring has the colour of the stars and passes through them."""
    if star_mask(cell)[_SELECTED_CELL].mean() >= 255 * RING_SHOWN:
        return 0
    pixels, middle = cell.astype(np.float32), CELL // 2
    for count, (x, y) in enumerate(STARS):
        shown = max(cv2.countNonZero(star_mask(
            cv2.getRectSubPix(pixels, (5, 5), (middle + x + dx, middle + y + dy)).round().astype(np.uint8)))
            for dx in STAR_STEPS for dy in STAR_STEPS)
        if shown < MIN_STAR:
            return count
    return len(STARS)
