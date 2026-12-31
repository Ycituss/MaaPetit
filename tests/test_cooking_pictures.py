"""The layered package's own card, ingredient and name helpers, on drawn screens.

``cooking_cards``, ``cooking_ingredients`` and ``native_input`` started as copies of the stable
recipe explorer's helpers (854ebd5e). Their tests came along from
``test_recipe_hint``, so that file can go with the stable explorer.
"""
from __future__ import annotations

import contextlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from obsyc.agent.game_view import GameViewport
from obsyc.agent.layers.l1.native_input import native_input
from obsyc.agent.cooking.vision.recipe_cards import (
    card_rows,
    card_selected,
    find_cards,
    recipe_thumb,
    dish_title_roi,
)
from obsyc.agent.cooking.catalog import INVENTORY_TABS
from obsyc.agent.cooking.names import recipe_key
from obsyc.agent.cooking.vision.ingredients import (
    SWATCHES,
    IngredientAtlas,
    category_index,
    minus_centers,
    quantity_has_digit,
    stack_count,
    stack_stars,
)
from obsyc.agent.cooking.ingredient_pictures import ingredient_pictures

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "resource" / "data"
PANEL = (209, 234, 237)


def screen() -> np.ndarray:
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def with_thumb(top: int) -> np.ndarray:
    frame = screen()
    frame[top:top + 139, 431:441] = 170
    return frame


def bright_card(frame, x, y) -> None:
    frame[y:y + 143, x:x + 120] = (224, 248, 254)
    frame[y + 7:y + 135, x + 6:x + 114] = (187, 181, 132)


def dimmed_card(frame, x, y, *, locked=False, icon=(120, 120, 110)) -> None:
    frame[y:y + 143, x:x + 121] = (147, 156, 159)
    frame[y + 7:y + 118, x + 7:x + 114] = icon
    if locked:
        cx, cy = x + 62, y + 120
        frame[cy - 10:cy + 11, cx - 9:cx + 9] = (66, 105, 137)


class CardTest(unittest.TestCase):
    def test_a_dimmed_card_needs_its_hats_and_its_column(self):
        frame = screen()
        frame[503:646, 37:158] = (148, 157, 159)
        frame[510:639, 44:151] = (139, 128, 136)
        self.assertEqual(find_cards(frame), [])
        frame[619:630, 91:103] = (146, 158, 158)
        self.assertEqual(find_cards(frame), [(97, 567, False)])
        self.assertEqual(find_cards(np.roll(frame, 40, axis=1)), [])

    def test_dimmed_cards_are_found_but_not_padlocks_or_grey_noise(self):
        frame = screen()
        frame[90:185, 40:158] = (224, 248, 254)  # a bright card cut by the top edge
        dimmed_card(frame, 37, 196)
        dimmed_card(frame, 168, 196, locked=True)
        dimmed_card(frame, 300, 196)
        frame[360:502, 110:230] = (147, 156, 159)  # off the columns
        frame[360:370, 120:220] = (40, 40, 40)
        frame[360:503, 300:421] = (147, 156, 159)  # on a column, its rim broken
        frame[360:366, 320:380] = (40, 40, 40)
        self.assertEqual(find_cards(frame, include_dimmed=False), [])
        self.assertEqual(find_cards(frame), [(97, 260, False), (360, 260, False)])
        rows = card_rows(frame, (1., 1.), [(97, 260), (360, 260)], None)
        self.assertEqual([(row.y, {column for column, card in row.cards.items() if card is None}) for row in rows], [(260, {1})])

        mixed = screen()
        bright_card(mixed, 37, 92)
        dimmed_card(mixed, 37, 296)
        dimmed_card(mixed, 300, 296)
        self.assertEqual(find_cards(mixed, include_dimmed=False), [(97, 156, False)])
        self.assertEqual(find_cards(mixed), [(97, 156, False), (97, 360, False), (360, 360, False)])

    def test_the_ribbon_and_the_selection_border_survive_the_residual_squeeze(self):
        for sx, sy in ((1., 1.), (1., .9), (.75, 1.), (.744, 1.)):
            with self.subTest(sx=sx, sy=sy):
                source = screen()
                source[145:288, 37:157] = (224, 248, 254)
                source[152:280, 43:151] = (187, 181, 132)
                source[254:278, 45:139] = (157, 168, 80)
                source[157:245, 31:37] = source[157:245, 157:163] = (50, 120, 180)
                frame = np.zeros_like(source)
                top = round(360 * (1 - sy))
                w, h = round(1280 * sx), round(720 * sy)
                frame[top:top + h, :w] = cv2.resize(source, (w, h))
                [(x, y, pending)] = find_cards(frame, (sx, sy))
                self.assertTrue(pending)
                self.assertTrue(card_selected(frame, x, y, (sx, sy)))
                frame[y - 15:y + 20] = 0
                self.assertFalse(find_cards(frame, (sx, sy)))

    def test_a_1152_by_720_window_needs_its_scales(self):
        viewport = GameViewport((1152, 720), 0, 720)
        raw = np.zeros((720, 1152, 3), np.uint8)
        raw[83:212, 33:142] = (224, 248, 254)
        raw[89:204, 39:136] = (187, 181, 132)
        frame = viewport.normalize(raw)
        self.assertEqual(find_cards(frame), [])
        self.assertEqual(len(find_cards(frame, (viewport.horizontal_scale, viewport.vertical_scale))), 1)

    def test_padlocked_rows(self):
        frame = with_thumb(339)
        for x in (99, 231, 362):
            for y in (118, 271, 425, 579):
                frame[y - 10:y + 11, x - 9:x + 9] = (66, 105, 137)
        rows = card_rows(frame, (1., 1.), [], None)  # the upper edge cuts the first one
        self.assertEqual([(row.y, row.cards) for row in rows], [(y - 56, dict.fromkeys(range(3))) for y in (271, 425, 579)])

    def test_the_title_roi_follows_the_panel_or_the_left_hud(self):
        roi = (450, 173, 230, 51)
        self.assertEqual(dish_title_roi(roi, 1., 1.), roi)
        self.assertEqual(dish_title_roi(roi, 1., 1., picker=True), roi)
        left, top, width, height = dish_title_roi(roi, .75, 1.)
        self.assertGreater(left, dish_title_roi(roi, .75, 1., picker=True)[0])
        self.assertEqual((top, width, height), (173, round(230 * .75), 51))


class ScrollTest(unittest.TestCase):
    def test_the_thumb(self):
        self.assertIsNone(recipe_thumb(screen()))
        thumb = recipe_thumb(with_thumb(161))
        assert thumb is not None
        self.assertAlmostEqual(thumb[0], 161, delta=1)
        self.assertAlmostEqual(thumb[1], 299, delta=1)


class IngredientTest(unittest.TestCase):
    def cell(self, name: str, rank: int, center=(136, 243)) -> np.ndarray:
        frame = np.full((320, 410, 3), PANEL, np.uint8)
        cv2.circle(frame, center, 29, SWATCHES[rank], -1)
        icon = cv2.resize(ingredient_pictures().by_name[name], (58, 58), interpolation=cv2.INTER_AREA)
        alpha = icon[:, :, 3:] / 255.
        x, y = center
        patch_ = frame[y - 29:y + 29, x - 29:x + 29]
        patch_[:] = icon[:, :, :3] * alpha + patch_ * (1 - alpha)
        return frame

    def test_every_icon_is_named_on_its_own_quality_colour(self):
        atlas = ingredient_pictures().atlas
        ranks = {item["name"]: item["quality"] for item in json.loads(
            (DATA / "material_prices.json").read_bytes())["items"]}
        slots = json.loads((DATA / "cuisine_slot_items.json").read_bytes())
        self.assertLessEqual({name for groups in slots.values() for group in groups for name in group}, set(atlas.names))
        wrong = [name for name in atlas.names
                 if atlas.identify(self.cell(name, ranks.get(name, 0)), (136, 243), SWATCHES[ranks.get(name, 0)]) != name]
        self.assertEqual(wrong, [])

    def test_a_tinted_capture_still_names_the_icon(self):
        atlas = ingredient_pictures().atlas
        for name, rank in (("丰硕土豆", 2), ("珠贝", 0), ("竹蛏", 0)):
            for tint in (-17, 17):
                with self.subTest(name=name, tint=tint):
                    frame = np.clip(self.cell(name, rank).astype(np.int16) + tint, 0, 255).astype(np.uint8)
                    self.assertEqual(atlas.identify(frame, (136, 243), SWATCHES[rank]), name)

    def test_sizes_of_one_crop_are_told_apart_by_quality_only(self):
        pictures = ingredient_pictures()
        crops = {item["name"]: item["quality"] for item in json.loads(
            (DATA / "material_prices.json").read_bytes())["items"] if item["category"] == "crop"}
        atlas = IngredientAtlas(pictures.names, pictures.icons, crops)
        frame = np.full((100, 100, 3), 100, dtype=np.uint8)
        scores = np.full_like(atlas.backgrounds[SWATCHES[1]], 155)
        atlas.backgrounds[SWATCHES[1]] = scores
        scores[atlas.names.index("瘦小水稻")] = 105
        scores[atlas.names.index("水稻")] = 107
        self.assertEqual(atlas.identify(frame, (50, 50), SWATCHES[1]), "水稻")
        scores[atlas.names.index("小麦")] = 108
        self.assertIsNone(atlas.identify(frame, (50, 50), SWATCHES[1]))
        scores[atlas.names.index("水稻")] = 122
        self.assertIsNone(atlas.identify(frame, (50, 50), SWATCHES[1]))

    def test_stars(self):
        center = (136, 243)
        for stars in range(4):
            frame = np.full((720, 1280, 3), PANEL, np.uint8)
            cv2.circle(frame, center, 29, SWATCHES[2], -1)
            for dx, dy in ((-17, -23), (-23, -17), (-10, -26))[:stars]:
                frame[center[1] + dy - 2:center[1] + dy + 3, center[0] + dx - 2:center[0] + dx + 3] = (215, 254, 254)
            with self.subTest(stars=stars):
                self.assertEqual(stack_stars(frame, center), stars)
        self.assertEqual(stack_stars(None, center), 0)

    def test_an_empty_count_area_is_told_from_ink(self):
        center = (136, 243)
        frame = np.full((720, 1280, 3), PANEL, np.uint8)
        cv2.circle(frame, center, 29, SWATCHES[2], -1)
        self.assertIs(quantity_has_digit(frame, center), False)
        self.assertIsNone(quantity_has_digit(frame[:260], center))
        frame[256:262, 155:160] = (45, 50, 70)
        self.assertIs(quantity_has_digit(frame, center), True)

    def test_the_tip_of_a_tail_is_no_number(self):
        frame, center = np.full((720, 1280, 3), PANEL, np.uint8), (204, 300)
        cv2.circle(frame, center, 29, SWATCHES[2], -1)
        x, y = center
        frame[y + 13:y + 15, x + 19:x + 21] = (40, 60, 80)  # 4 dark pixels
        self.assertIs(quantity_has_digit(frame, center), False)
        frame[y + 11:y + 25, x + 22:x + 40] = (0, 200, 250)  # the pointer lies over the spot
        self.assertIsNone(quantity_has_digit(frame, center))

    def test_counts(self):
        for text, count in (("12", 12), ("", 0), ("x3", 0), ("12345", 0)):
            with self.subTest(text=text):
                self.assertEqual(stack_count(None, (100, 100), Mock(return_value=text)), count)
        self.assertEqual(stack_count(None, (100, 100), Mock(return_value=""), unreadable=7), 7)

    def test_the_minus_badge(self):
        patch_ = np.full((60, 60, 3), (90, 90, 90), np.uint8)
        cv2.circle(patch_, (30, 30), 13, (70, 130, 230), -1)
        self.assertEqual(list(minus_centers(patch_)), [])
        cv2.rectangle(patch_, (24, 28), (36, 32), (210, 235, 245), -1)
        self.assertEqual(list(minus_centers(patch_)), [(30, 30)])

    def test_tab_names(self):
        self.assertEqual([category_index(label) for label, _ in INVENTORY_TABS], list(range(len(INVENTORY_TABS))))
        self.assertEqual(category_index("蔬菜"), category_index("蔬菜类"))
        self.assertIsNone(category_index("家具"))


class NameKeyTest(unittest.TestCase):
    def test_punctuation_width_case_and_script_do_not_matter(self):
        self.assertEqual(recipe_key("什锦饮（果）"), recipe_key(" 什锦饮(果) "))
        self.assertEqual(recipe_key("ＡＢ·c"), "abc")
        self.assertEqual(recipe_key("時魚湯"), recipe_key("时鱼汤"))
        self.assertNotEqual(recipe_key("时鱼汤"), recipe_key("时蔬汤"))


class FakeRuntime:
    """What ``native_input`` uses of ``Runtime``: the foreground adapter and the viewport."""

    frame_size = (1280, 720)

    def __init__(self, *, foreground=True, cursor=(40, 50), window=7):
        self.stopped = False
        self.sent: list[tuple] = []
        self.logs: list[str] = []
        self.sleeps: list[float] = []
        lease = Mock()

        class User32:
            @staticmethod
            def GetCursorPos(ref):
                ref._obj.x, ref._obj.y = cursor
                return 1

            @staticmethod
            def WindowFromPoint(_point):
                return window

        def click_mouse(button, *, seconds):
            self.sent.append(("click", button))
            return True

        self.adapter = SimpleNamespace(
            hwnd=7, user32=User32(), foreground=lambda: foreground, click_mouse=click_mouse,
            _window_point_coords=lambda x, y, ref_size: (0, 40, 50, 0, 0),
            _borrowed_cursor=lambda x, y, **_: contextlib.nullcontext(lease),
            _per_monitor_dpi=contextlib.nullcontext)

    def _foreground_guard(self, *, require_foreground):
        assert require_foreground

    def _foreground_input(self):
        return self.adapter

    def _input_viewport(self):
        return SimpleNamespace(to_capture=lambda x, y: (x, y), frame_size=self.frame_size)

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def log(self, text):
        self.logs.append(text)


class NativeInputTest(unittest.TestCase):
    def send(self, runtime, *args, platform="win32", **kwargs):
        def wheel(_user32, _flags, *, data):
            runtime.sent.append(("wheel", data))
            return True

        with patch("obsyc.agent.daily.runtime.Runtime", FakeRuntime), \
                patch("obsyc.agent.layers.l1.native_input.sys.platform", platform), \
                patch("obsyc.agent.navigation.controller.send_mouse", wheel, create=True):
            return native_input(runtime, *args, **kwargs)

    def test_click_and_wheel_are_sent_where_the_cursor_was_put(self):
        runtime = FakeRuntime()
        self.assertTrue(self.send(runtime, 10, 20))
        self.assertTrue(self.send(runtime, 10, 20, wheel=-480))
        self.assertEqual(runtime.sent, [("click", 0), ("wheel", -480)])

    def test_nothing_is_sent_when_the_game_would_not_get_it(self):
        moved, covered = FakeRuntime(cursor=(400, 50)), FakeRuntime(window=8)
        behind, stopped = FakeRuntime(foreground=False), FakeRuntime()
        stopped.stopped = True
        for name, runtime in {"moved": moved, "covered": covered, "behind": behind, "stopped": stopped}.items():
            with self.subTest(name):
                self.assertFalse(self.send(runtime, 10, 20))
                self.assertEqual(runtime.sent, [])
        self.assertIn("鼠标未停在游戏目标位置", moved.logs[0])

    def test_other_systems_have_no_such_input(self):
        runtime = FakeRuntime()
        self.assertFalse(self.send(runtime, 10, 20, platform="linux"))
        self.assertEqual(runtime.sent, [])


if __name__ == "__main__":
    unittest.main()
