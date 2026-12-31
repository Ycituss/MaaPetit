"""Exercise recipe hints, ingredient navigation and task registration."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from obsyc.agent.recipe_vision import selected_ingredients, verified_slots, verified_tray
from obsyc.agent.recipe_result import finish_cooking, skip_cutscene, rejected_ingredient, RejectedIngredient
from obsyc.agent.recipe_history import load_names, save_names, history_path
from obsyc.agent.recipe_inventory import (
    INVENTORY_TABS, category_index, inventory_tabs, slot_ranks, stack_count, batch_candidates,
    matches_combination, plan_ingredients, single_portion, usable_stock, within_reserve,
)

from obsyc.agent.action.recipe_explore import (
    _ExploreSession, automatic_quality, finish_batch, settled_catalog, portion_confirmed, confirm_selection, ingredient_missing, InventoryStalled, inventory_pages, inventory_thumb,
    back_to_catalog, clear_ingredients, scan_free_inventory, prepare_appliance,
    select_inventory_tab, tab_position,
    RecipeExploreAction, catalog_cards, category_locked, scan_catalog,
    shift_catalog, catalog_moved, catalog_walk, locked_rows, wait_for_cooking,
)
from obsyc.agent.cooking.vision import IngredientSlotInspection
from obsyc.agent.action.recipe_hint import read_dish, recipe_card, recipe_key


ROOT = Path(__file__).resolve().parents[1]


class JapaneseRecipeRegressionTests(unittest.TestCase):
    def test_names_and_first_craft_sentences(self):
        from obsyc.agent.action.recipe_hint import JA_RECIPE_NAMES, JA_DISPLAY_NAMES, recipe_overlay_text
        from obsyc.agent.recipe_result import result_page
        recipes = {r["name"] for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_bytes())}
        self.assertEqual(len(JA_RECIPE_NAMES), 165)
        self.assertEqual(set(JA_RECIPE_NAMES.values()), recipes)
        vision = Mock()
        for method in ("detect_reward", "detect_cook_button", "detect_explore_button"):
            getattr(vision, method).return_value = None
        def page(name, *lines):
            return result_page(vision, None, lambda _f, roi: [recipe_key(line) for line in lines]
                               if roi == (320, 504, 640, 57) else [], name)
        for jp, cn in JA_RECIPE_NAMES.items():
            self.assertEqual(recipe_key(jp), cn)
            self.assertEqual(JA_DISPLAY_NAMES[cn], jp)
            self.assertEqual(recipe_overlay_text(cn, True), jp)
            self.assertEqual(recipe_overlay_text(cn, False), cn)
            self.assertEqual(page(cn, "初めて", jp, "を作った！", "説明文"), ("初回制作", (640, 610), True))
        self.assertEqual(recipe_key("スパイシーサルサラッフ"), "莎莎酱辣卷饼")
        self.assertEqual(recipe_key("トマト入リハッシュドポテト"), "番茄烤薯饼")
        self.assertEqual(page("禾夏米麦奶", "初めてへシャ米の小麦ミルクを作った！", "材料はへシャ特産のイネと小麦"),
                         ("初回制作", (640, 610), True))
        self.assertEqual(page("禾夏米麦奶", "初めて違う料理を作った！", "ヘシャ米の小麦ミルク"),
                         ("初回制作", (640, 610), False))

    def test_normalized_japanese_aliases_are_collision_free(self):
        from obsyc.agent.action.recipe_hint import JA_RECIPE_NAMES, JA_RECIPE_OCR_ALIASES, _recipe_text_key
        from obsyc.agent.zh_text import normalize_zh_recipe_name
        known = {}
        for title, canonical in (JA_RECIPE_NAMES | JA_RECIPE_OCR_ALIASES).items():
            for key in (_recipe_text_key(title), normalize_zh_recipe_name(_recipe_text_key(title))):
                self.assertEqual(known.setdefault(key, canonical), canonical)
                self.assertEqual(recipe_key(key), canonical)
        for canonical in JA_RECIPE_NAMES.values():
            self.assertEqual(recipe_key(canonical), canonical)

    def test_split_normalized_japanese_title_in_selection_and_result(self):
        from obsyc.agent.recipe_result import result_page
        # OCR can emit simplified glyphs in both lines of a Japanese title.
        # Neither line alone is a recipe name.
        title = "魚介と野菜の大盛りラーメン"
        canonical = "鱼蔬大拉面"
        lines = [recipe_key("魚介と野菜の"), recipe_key("大盛りラーメン")]
        self.assertEqual(recipe_key(title), canonical)
        self.assertEqual(recipe_key("".join(lines)), canonical)
        hits = [SimpleNamespace(text=line, score=.99, box=(0, i*20, 100, 20))
                for i, line in enumerate(lines)]
        session = _ExploreSession(Mock(), {}, Mock())
        session.recipes = {canonical: {}}
        with patch("obsyc.agent.action.recipe_explore.ocr_roi", return_value=hits):
            self.assertEqual(session.selected(None), canonical)
        vision = Mock()
        for method in ("detect_reward", "detect_cook_button", "detect_explore_button"):
            getattr(vision, method).return_value = None
        def texts(_frame, roi):
            return {(28, 26, 190, 65): ["料理成功"],
                    (129, 135, 105, 25): ["料理探求"],
                    (129, 157, 325, 45): lines}.get(roi, [])
        self.assertEqual(result_page(vision, None, texts, canonical), ("料理成功", (970, 420), True))
        self.assertEqual(result_page(vision, None, texts, "其他菜"), ("料理成功", (970, 420), False))

    @patch("obsyc.agent.action.recipe_explore.tray_remove_point", side_effect=lambda _f, center, _s: center)
    def test_single_portion_requires_exact_count_and_safe_quality(self, badge):
        from obsyc.agent.action.recipe_explore import japanese_unmastered_single_portion
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        slots = [IngredientSlotInspection((1204, y), "blue") for y in (278, 372, 464)]
        button = SimpleNamespace(enabled=True, kind="start")
        def ready(planned, selected, **kwargs):
            opts = dict(picker=True, start_label=True, quantity_plus=None)
            opts.update(kwargs)
            return japanese_unmastered_single_portion(frame, [], button=button,
                report=SimpleNamespace(allowed=True, slots=selected), planned=planned, **opts)
        self.assertTrue(ready(2, slots[:2]))
        self.assertTrue(ready(3, slots))
        self.assertFalse(ready(2, slots))
        self.assertFalse(ready(4, slots))
        self.assertFalse(ready(3, [slots[0], slots[1], slots[1]]))
        self.assertFalse(ready(3, [slots[0], slots[1], IngredientSlotInspection((1204, 464), "purple")]))
        self.assertFalse(ready(3, slots, quantity_plus=(1, 2)))
        self.assertFalse(ready(3, slots, picker=False))

    @patch("obsyc.agent.action.recipe_explore.tray_remove_point", side_effect=lambda _f, center, _s: center)
    def test_bare_context_checks_japanese_identity_start_quantity_and_quality(self, badge):
        from obsyc.agent.action.recipe_explore import _JapaneseExploreVision
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = Mock(stopped=False, frame_viewport=None)
        session = _ExploreSession(rt, {}, Mock())
        session.vision = Mock(spec=_JapaneseExploreVision)
        session.vision._label.return_value = object()
        session.vision.detect_quantity_plus_button.return_value = None
        name = "恬恬米果酿"
        session.header_details = Mock(return_value=(name, recipe_key("料理探求")))
        button = SimpleNamespace(enabled=True, kind="start")
        slots = [IngredientSlotInspection((1204, y), "blue") for y in (278, 372)]
        report = SimpleNamespace(allowed=True, slots=slots)
        def context(lines=(), planned=2):
            return session.bare_portion_context(frame, button, report, name, planned, lines)
        self.assertEqual(context(), "ja")
        self.assertIsNone(context(["y"]))
        self.assertIsNone(context(planned=3))
        session.vision._label.return_value = None
        self.assertIsNone(context())
        session.vision._label.return_value = object()
        session.vision.detect_quantity_plus_button.return_value = object()
        self.assertIsNone(context())
        session.vision.detect_quantity_plus_button.return_value = None
        report.slots = [slots[0], IngredientSlotInspection((1204, 372), "purple")]
        self.assertIsNone(context())
        report.slots = slots
        session.header_details.return_value = ("其他菜", recipe_key("料理探求"))
        self.assertIsNone(context())
        session.header_details.return_value = (name, "")
        self.assertIsNone(context())
        session.header_details.return_value = (name, recipe_key("探索菜肴"))
        self.assertEqual(context(), "zh")


class RecipeHintTests(unittest.TestCase):
    def test_batch_summary_visible_for_five_seconds_and_interruptible(self):
        rt, show = Mock(stopped=False), Mock()
        self.assertTrue(finish_batch(rt, show, "自由烹饪", "当前没有更多可解锁菜谱", 1, 0))
        self.assertIn("正常结束", rt.log.call_args.args[0])
        self.assertIn("解锁 1 道", show.call_args.args[0])
        self.assertEqual(sum(c.args[0] for c in rt.sleep.call_args_list), 5)
        rt.sleep.reset_mock()
        rt.sleep.side_effect = lambda _: setattr(rt, "stopped", True)
        self.assertFalse(finish_batch(rt, show, "批量解锁", "未发现待掌握菜谱"))
        rt.sleep.assert_called_once()

    def test_free_planner_skips_four_slots_and_prefers_specific_mixed_tier(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_bytes())}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_bytes())
        stock = usable_stock({(0, item): 2 for item in ["小麦", "水稻", "香菇", "竹笋"]}, 1)
        self.assertIsNotNone(plan_ingredients(slots["年糕蔬菇面"], stock))
        self.assertEqual(batch_candidates(recipes, slots, stock, set(), lambda n: n == "年糕蔬菇面"), [])
        stock = usable_stock({(2, "奇异辣椒"): 5}, 1)
        allowed = {"家常什锦烧烤", "珍稀什锦烧烤"}
        plans = dict(batch_candidates(recipes, slots, stock, set(), allowed.__contains__, 2))
        self.assertEqual(set(plans), {"珍稀什锦烧烤"})
        self.assertFalse(batch_candidates(recipes, slots, stock, {"珍稀什锦烧烤"}, allowed.__contains__, 2))

    @patch("obsyc.agent.action.recipe_explore.remove_button", return_value=(1228, 254))
    def test_hq_template_requires_consent_and_verified_rare_slot(self, badge):
        import cv2
        from obsyc.agent.cooking.vision import CookingVision
        frame = np.full((720, 1280, 3), (120, 130, 140), dtype=np.uint8)
        path = ROOT / "resource/image/cooking/cook_start_btn_hq.png"
        button = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        h, w = button.shape[:2]
        frame[647:647+h, 1052:1052+w] = button
        hit = CookingVision().detect_cook_button(frame)
        self.assertEqual(hit.kind, "start_hq")
        report = SimpleNamespace(allowed=True, slots=[IngredientSlotInspection((1204, 278), "purple")])
        def ready(allow):
            return portion_confirmed(frame, [], free=True, button=hit, report=report, planned=1, allow_rare=allow)
        self.assertFalse(ready(False))
        self.assertTrue(ready(True))
        report.allowed = False
        self.assertFalse(ready(True))
        report.allowed = True
        report.slots = [IngredientSlotInspection((1204, 278), "blue")]
        self.assertFalse(ready(True))

    @patch("obsyc.agent.action.recipe_explore.selected_ingredients")
    def test_reserve_handles_both_display_conventions(self, selected):
        best = (1, "小麦", (272, 243))
        selected.return_value = [best]
        def check(initial, before, after, used):
            return confirm_selection(None, None, best, [best[:2]] * used, 1,
                                     Mock(return_value=str(after)), 1, before, initial)
        self.assertTrue(check(2, 2, 1, 0))
        self.assertTrue(check(2, 2, 2, 0))
        self.assertFalse(check(2, 1, 1, 1))
        self.assertFalse(check(2, 2, 2, 1))
        self.assertTrue(check(3, 2, 1, 1))
        self.assertTrue(check(3, 3, 3, 1))
        self.assertFalse(check(3, 2, 0, 1))

    def test_overlay_uses_fullscreen_profile_for_native_and_letterboxed_frames(self):
        from obsyc.agent.action.recipe_hint import overlay_frame
        from obsyc.agent.game_view import DisplayProfile
        frame = np.full((1200, 1920, 3), 180, dtype=np.uint8)
        self.assertEqual(overlay_frame(frame, DisplayProfile.FULLSCREEN).shape, (720, 1280, 3))
        frame[:60] = frame[-60:] = 0
        self.assertEqual(overlay_frame(frame, DisplayProfile.FULLSCREEN).min(), 180)
        self.assertIsNone(overlay_frame(frame, DisplayProfile.WINDOWED))

    def test_overlay_normalizes_ultrawide_frames(self):
        from obsyc.agent.action.recipe_hint import overlay_frame
        from obsyc.agent.game_view import DisplayProfile

        frame = np.full((1440, 3440, 3), 180, dtype=np.uint8)
        for profile in (DisplayProfile.ULTRAWIDE, DisplayProfile.WINDOWED):
            frame = frame.copy()
            self.assertEqual(overlay_frame(frame, profile).shape, (720, 1280, 3))
            self.assertEqual(overlay_frame(frame, profile).min(), 180)

        # 16:9 content pillarboxed inside a wide window must still be normalized.
        pillarbox = np.zeros((1440, 3440, 3), dtype=np.uint8)
        pillarbox[:, 440:3000] = 180
        self.assertEqual(overlay_frame(pillarbox, DisplayProfile.WINDOWED).shape, (720, 1280, 3))

    def test_reserve_is_per_stack_and_repeated_slots_accumulate(self):
        key = (1, "小麦")
        self.assertEqual(usable_stock({key: 3, (2, "小麦"): 1}, 1), {key: 2})
        self.assertTrue(within_reserve(3, [key], key, 1))
        self.assertFalse(within_reserve(2, [key], key, 1))
        self.assertFalse(within_reserve(0, [], key, 0))
        self.assertTrue(within_reserve(1, [], key, 0))

    @patch("obsyc.agent.action.recipe_explore.selected_ingredients", return_value=[])
    @patch("obsyc.agent.action.recipe_explore.verified_tray")
    def test_missing_badge_requires_consecutive_tray_matches_and_stock(self, tray, selected):
        from obsyc.agent.action.recipe_explore import verify_placement
        best = (1, "平菇", (272, 243))
        for frames, count, reserve, ok in [
            ([True, True], "3", 1, True),
            ([False, False, True, True], "4", 1, True),
            ([True, False, True, False], "4", 1, False),
            ([True] * 4, "", 1, False),
            ([True] * 4, "2", 1, False),
            ([True] * 4, "4", 4, False),
        ]:
            rt, vision = Mock(), Mock()
            vision.inspect_slots.return_value.slots = [1, 2]
            tray.side_effect = frames
            capture = Mock()
            result = verify_placement(rt, capture, vision, None, best, [(1, "小麦")], reserve,
                                      Mock(return_value=count), 1, "blue", 4, 4, (1., 1.))
            self.assertEqual(result is None, ok)
            self.assertEqual(capture.call_count, len(frames))
            rt.click.assert_not_called()
        selected.return_value = [(1, "小麦", best[2])]
        self.assertFalse(confirm_selection(None, None, best, [], 1, Mock(return_value="4"),
                                           1, 4, stable_tray=True))

    @patch("obsyc.agent.action.recipe_explore.selected_ingredients")
    def test_readback_requires_nearby_marker_and_consistent_stock(self, selected):
        best = (1, "小麦", (272, 243))
        selected.return_value = [best]
        for count, expected in [("4", True), ("3", True), ("2", False), ("", False), ("8", False)]:
            read = Mock(return_value=count)
            self.assertEqual(confirm_selection(None, None, best, [], 1, read, 1, 4), expected)
        selected.return_value = [(1, "小麦", (204, 243))]
        self.assertFalse(confirm_selection(None, None, best, [], 1, Mock(return_value="4"), 1, 4))

    @patch("obsyc.agent.action.recipe_explore.remove_button")
    def test_free_portion_requires_individual_verified_slots(self, badge):
        slots = [IngredientSlotInspection((1204, y), "normal") for y in (278, 372, 464)]
        report = SimpleNamespace(slots=slots, allowed=True)
        btn = SimpleNamespace(kind="start", enabled=True)
        badge.side_effect = lambda _, center: center

        def check(lines, free=True, planned=3):
            return portion_confirmed(None, lines, free=free, button=btn, report=report, planned=planned)

        self.assertTrue(check([""]))
        self.assertFalse(check([], free=False))
        self.assertTrue(check(["可烹饪1份"], free=False))
        self.assertFalse(check(["可烹饪2份"]))
        self.assertFalse(check(["2"]))
        self.assertFalse(check([], planned=2))
        btn.enabled = False
        self.assertFalse(check([]))
        btn.enabled = True
        badge.side_effect = lambda _, center: None if center[1] == 372 else center
        self.assertFalse(check([]))

    @staticmethod
    def cook_screen():
        """The bottom right of the cooking screen with 开始烹饪 alone: (frame, button)."""
        import numpy as np
        frame = np.full((720, 1280, 3), (70, 90, 80), np.uint8)
        frame[640:690, 1040:1220] = (60, 200, 250)
        return frame, SimpleNamespace(kind="start", enabled=True, box=(1040, 640, 180, 50), click_point=(1130, 665))

    def test_each_batch_control_is_seen(self):
        from obsyc.agent.action.recipe_explore import batch_controls_shown
        frame, button = self.cook_screen()
        vision = Mock()
        vision.detect_quantity_plus_button.return_value = None
        self.assertFalse(batch_controls_shown(frame, vision, button))
        for name, (y0, y1, x0, x1), color in (("bubble", (585, 630, 1080, 1183), (235, 245, 245)),
                                              ("bar", (658, 672, 770, 960), (60, 200, 250)),
                                              ("minus", (645, 685, 732, 772), (240, 245, 245))):
            shown = frame.copy()
            shown[y0:y1, x0:x1] = color
            with self.subTest(control=name):
                self.assertTrue(batch_controls_shown(shown, vision, button))
        vision.detect_quantity_plus_button.return_value = object()
        self.assertTrue(batch_controls_shown(frame, vision, button))

    def reread(self, *readings, controls=False, buttons=None, inspect=None, free=None, bare_context=None):
        """What ``checked_portions`` ends with when each picture's count reads as given: the lines, or None
        when it refuses. ``controls``: whether each picture shows a batch control."""
        frame, button = self.cook_screen()
        session = _ExploreSession.__new__(_ExploreSession)
        session.rt, session.free_target = Mock(stopped=False, frame_viewport=None), free
        session.vision = Mock()
        session.vision.detect_cook_button.side_effect = buttons or (lambda _: button)
        shown = {"side_effect": controls} if isinstance(controls, list) else {"return_value": controls}
        with patch.object(session, "portions", side_effect=[list(lines) for lines in readings]) as self.portions, \
                patch("obsyc.agent.action.recipe_explore.batch_controls_shown", **shown):
            checked = session.checked_portions(frame.copy, inspect or (lambda _: (button, object())), bare_context=bare_context)
        return None if checked is None else checked[2]

    def test_a_dish_without_batch_control_makes_one(self):
        self.assertEqual(self.reread([""], [""]), ["可烹饪1份"])
        self.assertEqual(self.portions.call_count, 2)  # no picture is read twice
        self.assertEqual(self.reread(["y"], [""]), ["可烹饪1份"])  # noise where nothing is written
        self.assertEqual(self.reread([""], ["可烹饪1份"]), ["可烹饪1份"])  # the bubble opened late
        self.assertEqual(self.reread(["可烹"], ["可烹饪1份"]), ["可烹饪1份"])

    def test_bare_context_must_be_verified_on_two_consecutive_frames(self):
        verified = Mock(side_effect=["ja", "ja"])
        self.assertEqual(self.reread([""], [""], bare_context=verified), ["可烹饪1份"])
        self.assertEqual(verified.call_count, 2)
        self.assertIsNot(verified.call_args_list[0].args[0], verified.call_args_list[1].args[0])
        for contexts in ([None] * 4, ["ja", None, "ja", None], ["ja", "zh", "ja", "zh"]):
            with self.subTest(contexts=contexts):
                self.assertFalse(single_portion(self.reread(
                    *[[""]] * 5, bare_context=Mock(side_effect=contexts))))
        self.assertEqual(self.reread([""], [""], [""], bare_context=Mock(
            side_effect=["ja", "zh", "zh"])), ["可烹饪1份"])

    def test_batch_control_seen_once_blocks_even_verified_bare_context(self):
        verified = Mock(return_value="ja")
        self.assertFalse(single_portion(self.reread(
            *[[""]] * 5, controls=[True, False, False, False], bare_context=verified)))
        verified.assert_not_called()

    def test_an_unread_batch_control_is_never_taken_for_one(self):
        self.assertFalse(single_portion(self.reread(*[[""]] * 5, controls=True)))
        for text in ("可烹饪5份", "可烹", "5"):
            with self.subTest(text=text):
                self.assertFalse(single_portion(self.reread(*[[text]] * 5)))
        self.assertFalse(single_portion(self.reread([""], ["可烹饪2份"], [""], ["可烹饪2份"], [""])))
        self.assertFalse(single_portion(self.reread([""], buttons=[None])))  # the button went away

    def test_a_count_seen_once_rules_out_a_dish_without_one(self):
        # What followed was blank, but the dish does have a count: 5 portions, or one not read.
        self.assertEqual(self.reread(["可烹饪5份"], [""], [""]), ["可烹饪5份"])
        self.assertEqual(self.portions.call_count, 1)  # another count is an answer: no more waiting
        self.assertFalse(single_portion(self.reread(["5"], [""], [""], [""], [""])))
        self.assertFalse(single_portion(self.reread([""], ["可烹"], [""], [""], [""])))
        self.assertFalse(single_portion(self.reread(*[[""]] * 5, controls=[True, False, False, False])))
        self.assertTrue(single_portion(self.reread(*[[""]] * 4, ["可烹饪1份"], controls=[True, False, False, False])))

    def test_after_the_wait_the_tray_and_the_appliance_are_checked_again(self):
        ready = (self.cook_screen()[1], "slots")
        for readings in ([[""], [""]], [[""], ["可烹饪1份"]]):
            seen = Mock(side_effect=[ready, None])
            self.assertIsNone(self.reread(*readings, inspect=seen))
            self.assertEqual(seen.call_count, 2)
            self.assertIsNot(seen.call_args_list[0].args[0], seen.call_args_list[1].args[0])
        seen = Mock(return_value=ready)
        self.assertEqual(self.reread(["可烹饪1份"], inspect=seen), ["可烹饪1份"])
        seen.assert_called_once()  # nothing was waited for
        self.assertIsNone(self.reread(inspect=lambda _: None))
        self.assertEqual(self.reread([""], free="草莓挞"), [""])  # free cooking counts its slots instead

    def test_portion_requires_positive_unambiguous_evidence(self):
        self.assertTrue(single_portion(["可烹饪1份"]))
        for result in ([], [""], ["1"], ["可烹饪11份"], ["可烹饪1份", "2份"]):
            self.assertFalse(single_portion(result))

    @patch("obsyc.agent.action.recipe_explore.selected_ingredients", return_value=[])
    @patch("obsyc.agent.recipe_vision.selected_icon")
    def test_unknown_mushroom_needs_left_evidence_and_stable_tray(self, identify, selected):
        import numpy as np
        from obsyc.agent.action.recipe_explore import verify_placement
        from obsyc.agent.recipe_vision import icon_sample
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[270:290, 1190:1210] = 200
        frame[235:255, 194:214] = 200
        best = (1, "平菇", (204, 243))
        report = SimpleNamespace(allowed=True, slots=[IngredientSlotInspection((1200, 280), "blue")])
        rt, vision = Mock(), Mock()
        vision.inspect_slots.return_value = report
        refs = {}

        def place():
            return verify_placement(rt, Mock(return_value=frame), vision, None, best, [], 1,
                                    Mock(return_value="4"), 1, "blue", 4, 4, (1., 1.),
                                    references=refs, source_icon=icon_sample(frame, best[2]))

        identify.return_value = None
        self.assertIsNotNone(place())
        selected.return_value = [best]
        identify.return_value = "小麦"
        self.assertIsNotNone(place())
        identify.return_value = None
        report.allowed = False
        self.assertIsNotNone(place())
        report.allowed = True
        self.assertFalse(refs)
        selected.return_value = []
        with patch("obsyc.agent.action.recipe_explore.minus_centers", return_value=[(217, 220)]):
            self.assertIsNone(place())
        self.assertTrue(verified_tray(frame, None, report, [best[:2]], 1, references=refs))
        report.slots.append(IngredientSlotInspection((1200, 370), "blue"))
        identify.side_effect = [None, "小麦"]
        chosen = [best[:2], (1, "小麦")]
        self.assertTrue(verified_tray(frame, None, report, chosen, 1, references=refs))
        frame[270:290, 1190:1210] = 70
        identify.side_effect = None
        self.assertFalse(verified_tray(frame, None, report, chosen, 1, references=refs))
        rt.click.assert_not_called()

    @patch("obsyc.agent.recipe_vision.selected_icon")
    def test_same_quality_wrong_item_or_duplicate_is_blocked(self, identify):
        slot = IngredientSlotInspection((1204, 278), "blue")
        report = SimpleNamespace(allowed=True, slots=[slot, slot])
        chosen = [(1, "小麦"), (1, "水稻")]
        for items, ok in [(["小麦","小麦"], False), (["水稻",None], False), (["水稻","小麦"], True)]:
            identify.side_effect = items
            self.assertEqual(verified_tray(None, None, report, chosen, 1), ok)

    def test_result_retries_partial_title_without_resubmitting(self):
        rt, vision = Mock(stopped=False), Mock()
        rt.capture.side_effect = ["early", "ready", "ready", "free"]
        vision.detect_high_quality_warning.return_value = vision.detect_skip.return_value = None
        vision.detect_reward.return_value = vision.detect_cook_button.return_value = None
        vision.detect_explore_button.return_value = None

        def read(frame, roi):
            if frame == "free":
                return []
            if roi[0] == 28:
                return ["探索成功"]
            return ["2" if frame == "early" else "多彩萃蔬汁"]

        self.assertTrue(finish_cooking(rt, vision, "多彩萃蔬汁", read, Mock(), lambda f: f == "free", True))
        rt.click.assert_called_once_with(970, 420)
        rt.press_key.assert_not_called()

    def test_wrong_result_stops_before_click(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_high_quality_warning.return_value = vision.detect_skip.return_value = None
        vision.detect_reward.return_value = vision.detect_cook_button.return_value = None
        vision.detect_explore_button.return_value = None
        read = lambda _, roi: ["探索成功"] if roi[0] == 28 else ["其他菜"]
        self.assertFalse(finish_cooking(rt, vision, "汤", read, Mock(), Mock(), True))
        rt.click.assert_not_called()

    def test_reads_title_on_pending_card(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = Mock()
        vision = Mock()
        vision.detect_explore_button.return_value = None
        vision.detect_cook_button.return_value = None
        vision.hud_roi.side_effect = lambda roi, **_: roi
        runtime.ocr.return_value = []
        self.assertEqual(read_dish(runtime, vision, frame), "")
        runtime.ocr.assert_not_called()
        runtime.ocr.reset_mock()

        vision.detect_explore_button.return_value = object()
        runtime.ocr.return_value = [SimpleNamespace(score=0.99, text="番茄烤薯饼")]
        self.assertEqual(read_dish(runtime, vision, frame), "番茄烤薯饼")
        self.assertEqual(runtime.ocr.call_args.kwargs["frame"].shape, (96, 390, 3))
        self.assertEqual(read_dish(runtime, vision, frame[:, :1152]), "")
        self.assertEqual(runtime.ocr.call_count, 1)

    def test_reads_exploration_picker_but_rejects_free_cooking(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = Mock()
        vision = Mock()
        vision.detect_explore_button.return_value = None
        vision.detect_cook_button.return_value = object()
        vision.hud_roi.side_effect = lambda roi, **_: roi
        runtime.ocr.side_effect = [
            [SimpleNamespace(score=0.99, text="探索菜肴")],
            [SimpleNamespace(score=0.99, text="恬恬米果酿")],
            [],
        ]
        self.assertEqual(read_dish(runtime, vision, frame), "恬恬米果酿")
        runtime.ocr.reset_mock()
        self.assertEqual(read_dish(runtime, vision, frame), "")
        runtime.ocr.assert_called_once()

    def test_teal_japanese_exploration_card_requires_labels(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[632:704, 1030:1260] = (170, 170, 60)
        runtime = Mock()
        vision = Mock()
        vision.detect_explore_button.return_value = None
        vision.detect_cook_button.return_value = None
        vision.hud_roi.side_effect = lambda roi, **_: roi
        def hit(text):
            return [SimpleNamespace(score=.99, text=text)]
        runtime.ocr.side_effect = [hit("料理スキル"), hit("調理してみる"), hit("魚のトマト煮")]
        self.assertEqual(read_dish(runtime, vision, frame), "魚のトマト煮")
        self.assertEqual(runtime.ocr.call_count, 3)
        runtime.ocr.reset_mock()
        runtime.ocr.side_effect = [hit("別画面")]
        self.assertEqual(read_dish(runtime, vision, frame), "")
        runtime.ocr.assert_called_once()

    def test_teal_japanese_picker_with_disabled_start_button(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[10:37, 129:227] = (170, 170, 60)
        runtime = Mock()
        vision = Mock()
        vision.detect_explore_button.return_value = None
        vision.detect_cook_button.return_value = None
        vision.hud_roi.side_effect = lambda roi, **_: roi
        runtime.ocr.side_effect = [
            [SimpleNamespace(score=.99, text="料理探求")],
            [SimpleNamespace(score=.99, text="魚のトマト煮")],
        ]
        self.assertEqual(read_dish(runtime, vision, frame), "魚のトマト煮")
        self.assertEqual(runtime.ocr.call_count, 2)

    def test_shared_recipe_retains_ingredient_quality(self):
        recipes = json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf-8"))
        by_name = {recipe_key(recipe["name"]): recipe for recipe in recipes}
        self.assertEqual(len(by_name), len(recipes))
        card = recipe_card(by_name[recipe_key("海鲜 大铺面")])
        self.assertIn("煮锅", card)
        self.assertIn("海鲜 ×1  特优（紫色）", card)
        self.assertIn("小麦 ×1", card)

    def test_task_is_opt_in_and_windows_only(self):
        manifest = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertIn("tasks/Cooking.json", manifest["import"])
        cooking = json.loads((ROOT / "tasks/Cooking.json").read_text(encoding="utf-8"))
        self.assertEqual([task["name"] for task in cooking["task"] if task["name"].startswith("recipe_")], ["recipe_explore"])
        task = next(task for task in cooking["task"] if task["name"] == "recipe_explore")
        self.assertEqual(task["option"], ["RecipeExplore_Mode", "RecipeExplore_MaxQuality",
            "RecipeExplore_Reserve", "RecipeExplore_MaxRuns", "RecipeExplore_ConfirmRare", "RecipeExplore_Rescan"])
        quality = cooking["option"]["RecipeExplore_MaxQuality"]
        self.assertEqual(quality["default_case"], "blue")
        self.assertEqual([case["name"] for case in quality["cases"]], ["white","blue","purple","gold"])
        for case in quality["cases"]:
            self.assertEqual(case["pipeline_override"], {
                "Obsyc_RecipeExplore": {"attach": {"max_quality": case["name"]}}
            })
        mode = cooking["option"]["RecipeExplore_Mode"]
        self.assertEqual(mode["default_case"], "hint")
        self.assertEqual([c["name"] for c in mode["cases"]], ["hint", "current", "pending", "catalog"])
        self.assertFalse(task["default_check"])
        self.assertEqual(task["controller"], ["petit_windows"])
        pipeline = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline[task["entry"]]["custom_action"], "obsyc.recipe_explore")


    def test_free_cooking_matches_alternate_slot_order(self):
        self.assertTrue(matches_combination(["苹果", "小麦"], [["小麦"], ["苹果", "李子"]]))
        self.assertFalse(matches_combination(["苹果"], [["苹果"], ["苹果"]]))
        self.assertFalse(matches_combination(["苹果", "鱼"], [["小麦"], ["苹果"]]))


    @staticmethod
    def picker_with_slots(*ys):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for y in ys:
            frame[y-36:y-13, 1215:1242] = (71, 130, 250)
            frame[y-27:y-22, 1221:1236] = (225, 254, 255)
        return frame

    def test_clear_residual_ingredients_from_bottom_and_verify(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_high_quality_warning.return_value = None
        both, one, empty = (self.picker_with_slots(*ys) for ys in [(322, 415), (322,), ()])
        slots = {id(both): (322, 415), id(one): (322,), id(empty): ()}
        vision.inspect_slots.side_effect = lambda f: SimpleNamespace(
            slots=[IngredientSlotInspection(rarity="normal", center=(1204, y)) for y in slots[id(f)]])
        capture = Mock(side_effect=[both, one, one, empty, empty])
        self.assertTrue(clear_ingredients(rt, vision, capture, both))
        self.assertEqual([c.args for c in rt.click.call_args_list], [(1228, 390), (1228, 297)])
        rt.click.reset_mock()
        self.assertTrue(clear_ingredients(rt, vision, capture, empty))
        rt.click.assert_not_called()

    def test_clear_does_not_blindly_click_or_repeat(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_high_quality_warning.return_value = None
        vision.inspect_slots.return_value.slots = [IngredientSlotInspection(rarity="normal", center=(1204, 322))]
        frame = self.picker_with_slots(322)
        self.assertFalse(clear_ingredients(rt, vision, Mock(), self.picker_with_slots()))
        rt.click.assert_not_called()
        self.assertFalse(clear_ingredients(rt, vision, Mock(return_value=frame), frame))
        rt.click.assert_called_once_with(1228, 297)

    def test_batch_reserves_limited_ingredients_and_repeated_stacks(self):
        wheat, rice = (1, "小麦"), (0, "水稻")
        stock = {wheat: 1, rice: 1}
        self.assertEqual(plan_ingredients([["小麦", "水稻"], ["水稻"]], stock), [wheat, rice])
        self.assertIsNone(plan_ingredients([["小麦"], ["小麦"]], stock))
        self.assertEqual(plan_ingredients([["小麦"], ["小麦"]], {wheat: 2}), [wheat, wheat])
        self.assertEqual(stock[wheat], 1)
        self.assertEqual(stack_count(None, (136, 243), Mock(return_value="26")), 26)
        self.assertEqual(stack_count(None, (136, 243), Mock(return_value="")), 0)

    @patch("obsyc.agent.action.recipe_explore.RecipeHintAction")
    @patch("obsyc.agent.action.recipe_explore.Runtime")
    def test_hint_dispatch_never_starts_automation(self, runtime, hint):
        context, argv = object(), SimpleNamespace(custom_action_param='{"mode":"hint"}')
        RecipeExploreAction.run.__wrapped__(None, context, argv)
        hint.return_value.run_overlay.assert_called_once_with(context)
        runtime.assert_not_called()

    def test_mixed_tier_does_not_reuse_a_specific_lower_tier_recipe(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_bytes())}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_bytes())
        stock = {(2, "东星斑"): 2}
        allowed = {"时鱼汤", "珍稀什锦砂锅"}
        def plans(excluded):
            return dict(batch_candidates(recipes, slots, stock, excluded, allowed.__contains__, 2))
        self.assertEqual(set(plans(set())), {"时鱼汤"})
        self.assertFalse(plans({"时鱼汤"}))
        stock[0, "橙美人蕉"] = 1
        self.assertEqual(plans({"时鱼汤"})["珍稀什锦砂锅"], [(2, "东星斑"), (0, "橙美人蕉")])

    def test_mixed_drink_filters_fish_and_respects_rejection(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf8"))}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_text(encoding="utf8"))
        stock = {(2, "东星斑"): 52, (0, "橙美人蕉"): 6}
        def drinks(blocked=None):
            return batch_candidates(recipes, slots, stock, set(), lambda n: n == "珍稀什锦饮",
                                    2, blocked=blocked)
        self.assertEqual(drinks(), [])
        stock[2, "奇异茄子"] = 1
        self.assertEqual(drinks(), [("珍稀什锦饮", [(2, "奇异茄子"), (0, "橙美人蕉")])])
        self.assertEqual(drinks({"juicer": {"奇异茄子"}}), [])
        self.assertTrue(drinks({"pot": {"奇异茄子"}}))

    def test_rejection_requires_selected_item_and_current_tool(self):
        plan = [(2, "东星斑"), (0, "橙美人蕉")]
        message = "东星斑无法放入榨汁机中哦"
        self.assertIsNone(rejected_ingredient(message, "煮锅", plan))
        self.assertIsNone(rejected_ingredient(message, "榨汁机", plan[1:]))
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_high_quality_warning.return_value = None
        with self.assertRaisesRegex(RejectedIngredient, "东星斑"):
            finish_cooking(rt, vision, "珍稀什锦饮", Mock(), Mock(), Mock(), True,
                           check_rejection=lambda _: rejected_ingredient(message, "榨汁机", plan))
        rt.click.assert_not_called()
        rt.press_key.assert_not_called()

    def test_finish_clicks_each_result_once_and_returns(self):
        rt, vision, show = Mock(stopped=False), Mock(), Mock()
        rt.capture.side_effect = ["success"] * 3 + ["dialog"] * 2 + ["reward"] * 2 + ["catalog"]
        vision.detect_high_quality_warning.return_value = None
        vision.detect_skip.return_value = None
        vision.detect_reward.side_effect = lambda f: SimpleNamespace(click_point=(640,659)) if f == "reward" else None
        vision.detect_cook_button.return_value = vision.detect_explore_button.return_value = None
        def texts(frame, roi):
            return {("success", 28): ["探索成功"], ("success", 129): ["家常什锦烧烤"],
                    ("dialog", 352): ["第一次做出家常什锦烧烤了"]}.get((frame, roi[0]), [])
        self.assertTrue(finish_cooking(rt, vision, "家常什锦烧烤", texts, show, lambda f: f == "catalog", True))
        self.assertEqual([c.args for c in rt.click.call_args_list], [(970,420), (640,610), (640,659)])
        rt.press_key.assert_not_called()

    def test_first_cook_dialog_after_title_animation(self):
        rt, vision = Mock(stopped=False), Mock()
        rt.capture.side_effect = (["early"] * 4 + ["success"] * 2 + ["partial"]
                                  + ["dialog"] * 2 + ["reward"] * 2 + ["free"])
        vision.detect_high_quality_warning.return_value = vision.detect_skip.return_value = None
        vision.detect_cook_button.return_value = vision.detect_explore_button.return_value = None
        vision.detect_reward.side_effect = lambda f: SimpleNamespace(click_point=(640, 659)) if f == "reward" else None

        def texts(frame, roi):
            return {("early", 28): ["探索成功"], ("success", 28): ["探索成功"],
                    ("success", 129): ["珍蟹腌笃鲜"], ("partial", 352): ["第一次做出了珍蟹"],
                    ("dialog", 352): ["第一次做出了", "珍蟹腌笃鲜！"]}.get((frame, roi[0]), [])

        self.assertIs(finish_cooking(rt, vision, "珍蟹腌笃鲜", texts, Mock(), lambda f: f == "free", True), True)
        self.assertEqual([c.args for c in rt.click.call_args_list], [(970, 420), (640, 610), (640, 659)])
        rt.press_key.assert_not_called()

    def test_first_cook_dialog_requires_exact_name_even_after_success(self):
        rt, vision = Mock(stopped=False), Mock()
        rt.capture.side_effect = ["success"] * 2 + ["dialog"] * 5
        vision.detect_high_quality_warning.return_value = vision.detect_skip.return_value = None
        vision.detect_cook_button.return_value = vision.detect_explore_button.return_value = None
        vision.detect_reward.return_value = None

        def texts(frame, roi):
            return {("success", 28): ["探索成功"], ("success", 129): ["鱼汤"],
                    ("dialog", 352): ["第一次做出了时鱼汤！"]}.get((frame, roi[0]), [])

        self.assertFalse(finish_cooking(rt, vision, "鱼汤", texts, Mock(), Mock(), True))
        rt.click.assert_called_once_with(970, 420)

    def test_finish_does_not_click_after_reward_disappears(self):
        rt, vision = Mock(stopped=False), Mock()
        rt.capture.side_effect = ["reward", "catalog", "catalog"]
        vision.detect_high_quality_warning.return_value = vision.detect_skip.return_value = None
        vision.detect_reward.side_effect = [SimpleNamespace(click_point=(640,659)), None, None]
        self.assertTrue(finish_cooking(rt, vision, "汤", Mock(return_value=[]), Mock(), lambda f: f == "catalog", False))
        rt.click.assert_not_called()

    @patch("obsyc.agent.action.recipe_explore.progress_overlay")
    @patch("obsyc.agent.action.recipe_explore.Runtime")
    def test_quality_does_not_replace_mode(self, runtime, overlay):
        task, context = Mock(), Mock()
        context.get_node_data.return_value = {"attach": {"max_quality": "purple"}}
        argv = SimpleNamespace(node_name="Obsyc_RecipeExplore", custom_action_param='{"mode":"pending"}')
        RecipeExploreAction.run.__wrapped__(task, context, argv)
        self.assertEqual(task.explore.call_args.args[1], {"mode":"pending", "max_quality":"purple"})
        settings = dict(max_quality="gold", max_runs=3, reserve=2, confirm_rare=False, rescan=True)
        context.get_node_data.return_value = {"attach": settings}
        RecipeExploreAction.run.__wrapped__(task, context, argv)
        self.assertEqual(task.explore.call_args.args[1], dict(mode="pending", **settings))

    def test_rare_selection_needs_explicit_consent_even_without_a_dialog(self):
        for requested, restricted in (("white", "white"), ("blue", "blue"),
                                      ("purple", "blue"), ("gold", "blue")):
            for consent in (False, None, "true", "false", 1):
                self.assertEqual(automatic_quality(dict(max_quality=requested, confirm_rare=consent)), restricted)
            self.assertEqual(automatic_quality(dict(max_quality=requested, confirm_rare=True)), requested)
        self.assertEqual(automatic_quality({"max_quality": "gold"}), "blue")
        self.assertEqual(automatic_quality(dict(max_quality="gold", confirm_rare=True, ordinary_only=True)), "white")

    def test_fish_soup_plan_excludes_purple_fish_when_consent_off(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf8"))}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_text(encoding="utf8"))
        stock = {(0, "竹笋"): 2, (2, "东星斑"): 1}
        for enabled in (False, True):
            cap = automatic_quality(dict(max_quality="purple", confirm_rare=enabled))
            plans = batch_candidates(recipes, slots, stock, set(), lambda n: n == "鲜笃鱼汤",
                                     ("white", "blue", "purple", "gold").index(cap))
            self.assertEqual(bool(plans), enabled)

    @patch("obsyc.agent.action.recipe_explore.select_inventory_tab", return_value=None)
    def test_lost_inventory_tab_stops_before_planning(self, select):
        with self.assertRaises(InventoryStalled):
            scan_free_inventory(Mock(stopped=False), Mock(), Mock(), SimpleNamespace(names=[]), Mock(), Mock(), 1)
        select.assert_called_once()

    def test_quality_cap_applies_to_required_slots_and_inventory(self):
        group = [["小麦"]]
        stock = {(i, "小麦"): 1 for i in range(4)}
        for cap in range(4):
            self.assertEqual(slot_ranks("normal", cap), tuple(range(cap + 1)))
            self.assertEqual(plan_ingredients(group, stock, limit=cap), [(0, "小麦")])
            for rank, quality in ((2, "purple"), (3, "gold")):
                expected = [(rank, "小麦")] if rank <= cap else None
                self.assertEqual(plan_ingredients(group, stock, requirements=[quality], limit=cap), expected)
                self.assertEqual(plan_ingredients(group, {(rank,"小麦"):1}, limit=cap), expected)
        self.assertIsNone(plan_ingredients(group, {(3,"小麦"):1}, requirements=["purple"], limit=3))

    def test_slot_quality_checked_against_plan_and_limit(self):
        report = SimpleNamespace(allowed=True, slots=[SimpleNamespace(rarity="purple")])
        self.assertFalse(verified_slots(report, [2], 1))
        self.assertFalse(verified_slots(report, [1], 2))
        self.assertTrue(verified_slots(report, [2], 2))
        report.allowed = False
        self.assertFalse(verified_slots(report, [2], 3))

    def test_high_quality_prompt_requires_opt_in_and_stable_dialog(self):
        rt, vision = Mock(stopped=False), Mock()
        warning = SimpleNamespace(confirm_point=(813,540))
        vision.detect_high_quality_warning.return_value = warning
        self.assertFalse(finish_cooking(rt, vision, "汤", Mock(), Mock(), Mock(), False))
        rt.click.assert_not_called()
        vision.detect_high_quality_warning.side_effect = [warning, warning, None]
        vision.detect_skip.return_value = vision.detect_reward.return_value = None
        self.assertTrue(finish_cooking(rt, vision, "汤", Mock(return_value=[]), Mock(), lambda _: True, False, allow_rare=True))
        rt.click.assert_called_once_with(813,540)

    def test_selected_wheat_stack_stays_available(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[211:230, 274:296] = (71, 130, 250)
        frame[243, [241, 303]] = (225, 254, 255)
        frame[243, [247, 297]] = (187, 181, 132)
        atlas = Mock()
        atlas.identify.return_value = "小麦"
        self.assertEqual(list(selected_ingredients(frame, atlas, ["小麦"])), [(1, "小麦", (272, 243))])
        self.assertEqual(list(selected_ingredients(frame, atlas, ["番茄"])), [])
        frame[243, [247, 297]] = (165, 133, 159)
        self.assertEqual(list(selected_ingredients(frame, atlas, ["小麦"])), [])

    def test_return_from_partially_filled_picker_requires_catalog(self):
        rt, vision = Mock(stopped=False), Mock()
        rt.capture.side_effect = ["picker", "transition", "catalog"]
        vision.detect_high_quality_warning.return_value = False
        self.assertTrue(back_to_catalog(rt, vision, "汤面", lambda _: "汤面", lambda f: f == "catalog"))
        rt.click.assert_called_once_with(1221, 40)

    def test_recovery_never_clicks_unknown_dialog_or_warning(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_high_quality_warning.return_value = False
        self.assertFalse(back_to_catalog(rt, vision, "汤面", lambda _: None, lambda _: False))
        vision.detect_high_quality_warning.return_value = True
        self.assertFalse(back_to_catalog(rt, vision, "汤面", lambda _: "汤面", lambda _: False))
        rt.click.assert_not_called()

    def test_escape_only_for_visible_skip_prompt(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_skip.side_effect = [None, object(), object()]
        vision.detect_cook_button.return_value = None
        self.assertFalse(skip_cutscene(rt, vision, None))
        self.assertTrue(skip_cutscene(rt, vision, None))
        rt.stopped = True
        self.assertFalse(skip_cutscene(rt, vision, None))
        rt.press_key.assert_called_once_with(27, post_delay=.2)

    def test_no_escape_when_prompt_disappears_or_picker_visible(self):
        rt, vision = Mock(stopped=False), Mock()
        vision.detect_skip.side_effect = [object(), None, object()]
        vision.detect_cook_button.side_effect = [None, object()]
        self.assertFalse(skip_cutscene(rt, vision, None))
        self.assertFalse(skip_cutscene(rt, vision, None))
        rt.press_key.assert_not_called()

    def test_batch_excludes_competing_recipes_and_known_dishes(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf8"))}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_text(encoding="utf8"))
        stock = {(1, "小麦"): 2, (1, "奶"): 1, (1, "蛋"): 1}
        allowed = {"暖暖阳汤面", "禾夏米麦奶", "麦烘蛋糕", "家常什锦烧烤"}
        plans = dict(batch_candidates(recipes, slots, stock, {"麦烘蛋糕"}, allowed.__contains__))
        # Two wheat could also produce 谷物粥. Do not spend on an ambiguous combination.
        self.assertNotIn("暖暖阳汤面", plans)
        self.assertIn("麦烘蛋糕", dict(batch_candidates(recipes, slots, stock, set(), allowed.__contains__)))
        self.assertNotIn("禾夏米麦奶", plans)
        self.assertNotIn("麦烘蛋糕", plans)
        self.assertNotEqual(history_path("uid1234567"), history_path("uid1234568"))
        self.assertIsNone(history_path(""))

    @patch("obsyc.agent.action.recipe_explore.inventory")
    @patch("obsyc.agent.action.recipe_explore.inventory_pages")
    @patch("obsyc.agent.action.recipe_explore.select_inventory_tab")
    def test_batch_can_use_large_stack_without_adding_overlapping_pages(self, select, pages, items):
        frame = object()
        pages.return_value = [frame, frame]
        items.return_value = [(0, "珠贝", (136,243)), (0, "珠贝", (204,243))]
        stock = scan_free_inventory(Mock(stopped=False), lambda: frame,
            lambda _: INVENTORY_TABS[select.call_args.args[3]][0], SimpleNamespace(names=["珠贝"]),
            lambda f, roi: "2" if roi[0] == 146 else "7", Mock(), 1)
        self.assertEqual(usable_stock(stock, 2), {(0, "珠贝"): 5})

    @patch("obsyc.agent.action.recipe_explore.inventory")
    @patch("obsyc.agent.action.recipe_explore.inventory_pages")
    @patch("obsyc.agent.action.recipe_explore.select_inventory_tab")
    def test_scan_free_visits_each_category_once_and_deduplicates_pages(self, select, pages, items):
        frame = object()
        pages.return_value = [frame, frame]
        items.return_value = [(1, "小麦", (272,243)), (0, "苹果", (136,243)), (2, "小丑鱼", (340,519))]
        rt, show = Mock(stopped=False), Mock()
        stock = scan_free_inventory(rt, lambda: frame, lambda _: INVENTORY_TABS[select.call_args.args[3]][0],
                                    SimpleNamespace(names=["小麦","苹果"]), lambda f, roi: "30", show, 1)
        self.assertEqual([call.args[3] for call in select.call_args_list], list(range(1, 8)))
        self.assertEqual(stock, {(1,"小麦"):30, (0,"苹果"):30})
        rt.click.assert_not_called()
        self.assertTrue(any("小麦 ×30" in c.args[0] for c in show.call_args_list))
        self.assertTrue(any("小丑鱼 ×30 · 紫色跳过" in c.args[0] for c in show.call_args_list))


    def test_dim_mastered_card_requires_hat_and_grid(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[503:646, 37:158] = (148, 157, 159)
        frame[510:639, 44:151] = (139, 128, 136)
        self.assertEqual(catalog_cards(frame), [])
        frame[619:630, 91:103] = (146, 158, 158)
        self.assertEqual(catalog_cards(frame), [(97, 567, False)])
        self.assertEqual(catalog_cards(np.roll(frame, 40, axis=1)), [])

    def test_singleton_requires_a_visible_empty_quantity_area(self):
        import cv2
        from obsyc.agent.recipe_vision import SWATCHES
        from obsyc.agent.action.recipe_explore import visible_count
        frame = np.full((720, 1280, 3), (209, 234, 237), np.uint8)
        cv2.circle(frame, (136, 243), 29, SWATCHES[2], -1)
        read = Mock(return_value="")
        self.assertEqual(visible_count(frame, (136, 243), read), 1)
        self.assertEqual(visible_count(frame[:260], (136, 243), read), 0)
        frame[256:262, 155:160] = (45, 50, 70)
        self.assertEqual(visible_count(frame, (136, 243), read), 0)

    @patch("obsyc.agent.action.recipe_explore.inventory")
    @patch("obsyc.agent.action.recipe_explore.inventory_pages")
    @patch("obsyc.agent.action.recipe_explore.select_inventory_tab")
    def test_star_stacks_are_reserved_separately_and_counted_once(self, select, pages, items):
        import cv2
        from obsyc.agent.recipe_vision import SWATCHES
        frame = np.full((720, 1280, 3), (209, 234, 237), np.uint8)
        centers = [(136, 243), (204, 243), (272, 243)]
        offsets = [(-17, -23), (-23, -17), (-10, -26)]
        for stars, (x, y) in zip((3, 2, 1), centers):
            cv2.circle(frame, (x, y), 29, SWATCHES[2], -1)
            for dx, dy in offsets[:stars]:
                frame[y+dy-2:y+dy+3, x+dx-2:x+dx+3] = (215, 254, 254)
        items.return_value = [(2, "太阳鱼", center) for center in centers]
        pages.return_value = [frame, frame]
        for reserve, expected in [(0, 50), (1, 47), (50, 0)]:
            stock = scan_free_inventory(Mock(stopped=False), lambda: frame,
                lambda _: INVENTORY_TABS[select.call_args.args[3]][0], SimpleNamespace(names=["太阳鱼"]),
                lambda f, roi: {146: "", 214: "3", 282: "46"}[roi[0]], Mock(), 2, reserve=reserve)
            self.assertEqual(stock, {(2, "太阳鱼"): expected})

    def test_mushroom_quantity_ignores_bag_but_requires_consistent_digits(self):
        import cv2
        from obsyc.agent.recipe_vision import SWATCHES
        from obsyc.agent.action.recipe_explore import visible_count
        frame = np.full((720, 1280, 3), (209, 234, 237), np.uint8)
        center = (272, 382)
        cv2.circle(frame, center, 29, SWATCHES[0], -1)
        frame[390:397, 282:290] = (50, 68, 90)  # Edge of the mushroom bag.
        self.assertEqual(visible_count(frame, center, Mock(return_value="")), 1)
        frame[395:403, 291:294] = (45, 65, 85)
        for values, expected in [(("P9", "9", "9"), 9), (("", "19", "19"), 19),
                                 (("", "19", "9"), 0), (("", "9", ""), 0)]:
            self.assertEqual(visible_count(frame, center, Mock(side_effect=values)), expected)

    @patch("obsyc.agent.action.recipe_explore.prepare_appliance", return_value=True)
    @patch("obsyc.agent.action.recipe_explore.clear_ingredients", return_value=True)
    @patch("obsyc.agent.action.recipe_explore.verify_placement", return_value=None)
    @patch("obsyc.agent.action.recipe_explore.inventory")
    @patch("obsyc.agent.action.recipe_explore.inventory_pages")
    @patch("obsyc.agent.action.recipe_explore.select_inventory_tab")
    def test_banquet_normal_fish_checks_lower_stacks_before_rare(self, select, pages, items, verify, clear, prepare):
        from obsyc.agent.action.recipe_explore import _ExploreSession
        name = "鲜风龙虾锅"
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_bytes())}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_bytes())
        self.assertIn("平菇", slots[name][3])
        frames = [np.zeros((720, 1280, 3), np.uint8) for _ in range(5)]
        tabs = {4: 0, 3: 1, 6: 4}
        lobster, purple, white, shell, mushroom = frames
        entries = [
            [(2, "海螯虾", (136, 243))], [(2, "彩石鳑鲏", (204, 243))],
            [(0, "马口鱼", (272, 243))], [(0, "珠贝", (136, 243))],
            [(0, "平菇", (340, 243)), (0, "香菇", (272, 243))],
        ]
        for count, expected in [("2", "马口鱼"), ("1", "彩石鳑鲏"), ("", None)]:
            rt = Mock(stopped=False)
            session = _ExploreSession(rt, {"max_quality": "purple", "confirm_rare": True}, Mock())
            session.vision = session.atlas = Mock()
            session.recipes, session.slots, session.unlocks = recipes, slots, {name: "8"}
            session.header = Mock(return_value=name)
            session.snapshot = Mock()
            session.vision.inspect_slots.side_effect = lambda *a, **k: SimpleNamespace(slots=[1]*rt.click.call_count)
            session.vision.detect_cook_button.return_value = None  # Stop before cooking.
            def activate(frame):
                rt.capture.return_value = frame
                return frame
            def tab(rt, capture, read, index, free):
                return activate(shell if index == 4 and rt.click.call_count else frames[tabs[index]])
            def scroll(*args):
                yield activate(purple)
                yield activate(white)
            def lookup(frame, *args, **kwargs):
                return next(e for f, e in zip(frames, entries) if f is frame)
            select.side_effect, pages.side_effect, items.side_effect = tab, scroll, lookup
            session.inventory_category = lambda f: ("水生生物" if f is purple or f is white else
                                                    "蔬菜类" if f is mushroom else "海岸生物")
            session.inventory_text = lambda f, roi: count if f is white else "1" if roi[0] == 350 else "9"
            verify.reset_mock()
            self.assertFalse(session.explore_one())
            chosen = [c.args[4][1] for c in verify.call_args_list]
            if expected:
                self.assertEqual(chosen, ["海螯虾", expected, "珠贝", "香菇"])
                self.assertEqual(rt.click.call_count, 4)
            else:
                self.assertEqual(chosen, ["海螯虾"])
                self.assertIn("库存未确认", session.failure_reason)
                self.assertEqual(rt.click.call_count, 1)

    def test_catalog_history_and_unverified_attempts_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            save_names(path, {"时鱼汤"})
            save_names(path.with_suffix(".attempts.json"), {"家常什锦饮"})
            save_names(path.with_suffix(".pending.json"), {"时鱼汤", "禾夏米麦奶"})
            self.assertEqual(load_names(path.with_suffix(".pending.json")) - load_names(path), {"禾夏米麦奶"})
            self.assertNotIn("家常什锦饮", load_names(path))
            self.assertIn("家常什锦饮", load_names(path.with_suffix(".attempts.json")))

    @patch("obsyc.agent.action.recipe_explore.clear_ingredients", return_value=True)
    @patch("obsyc.agent.action.recipe_explore.scan_catalog")
    @patch("obsyc.agent.action.recipe_explore.history_path")
    @patch("obsyc.agent.action.recipe_explore.CookingVision")
    def test_normal_batch_refreshes_then_free_reuses_account(self, vision, path, scan, clear):
        rt = Mock(stopped=False)
        rt.ocr.side_effect = lambda frame, roi: [SimpleNamespace(
            text={1038: "烹饪能力", 65: "退出自由烹饪"}.get(roi[0], "uid1234567"), score=1)]
        def visit(*args, **kwargs):
            kwargs["records"].update({"时鱼汤": False, "烤米布丁": True})
            kwargs["on_record"]("时鱼汤", False)
            return iter(())
        scan.side_effect = visit
        with tempfile.TemporaryDirectory() as folder:
            path.return_value = Path(folder) / "account.json"
            run = RecipeExploreAction.explore
            save_names(path.return_value, {"绚烂果汁"})
            self.assertTrue(run(None, rt, {"mode": "pending"}, Mock()))
            self.assertEqual(load_names(path.return_value), {"时鱼汤", "绚烂果汁"})
            self.assertEqual(load_names(path.return_value.with_suffix(".pending.json")), {"烤米布丁"})
            self.assertTrue(run(None, rt, {"mode": "catalog", "verify_entry": True}, Mock()))
            scan.assert_called_once()
            save_names(path.return_value.with_suffix(".pending.json"), set())
            self.assertTrue(run(None, rt, {"mode": "catalog", "verify_entry": True}, Mock()))
            scan.assert_called_once()
            opts = {"mode": "catalog", "verify_entry": True, "rescan": True}
            self.assertTrue(run(None, rt, opts, Mock()))
            self.assertEqual(scan.call_count, 2)
            pending = path.return_value.with_suffix(".pending.json")
            self.assertEqual(load_names(pending), {"烤米布丁"})
            def missed(*args, **kwargs):
                kwargs["missed"].append(("简单", 1, 1))
                return iter(())
            scan.side_effect = missed
            self.assertFalse(run(None, rt, opts, Mock()))
            self.assertEqual(load_names(pending), {"烤米布丁"})
            scan.side_effect = lambda *a, **k: iter(())
            self.assertTrue(run(None, rt, opts, Mock()))
            self.assertEqual(load_names(pending), set())
            save_names(pending, {"烤米布丁"})
            self.assertTrue(run(None, rt, {"mode": "pending"}, Mock()))
            self.assertEqual(load_names(pending), set())
            scan.reset_mock()
            scan.side_effect = visit
            path.return_value = Path(folder) / "second-account.json"
            self.assertTrue(run(None, rt, {"mode": "catalog", "verify_entry": True}, Mock()))
            self.assertEqual(scan.call_count, 1)
            rt.click.assert_not_called()

    def test_settle_uses_final_scroll_position(self):
        rt = Mock(stopped=False)
        start, end = self.catalog_position(89), self.catalog_position(200)
        capture = Mock(side_effect=[end, end])
        self.assertIs(settled_catalog(rt, capture, start), end)
        self.assertEqual(capture.call_count, 2)

    def test_skip_states_required_and_seen_quality(self):
        reason = ingredient_missing("水果类", "水果", (2,), {"白色", "蓝色"})
        self.assertIn("要求紫色", reason)
        self.assertIn("蓝色", reason)

    def test_all_recipe_slots_use_specific_categories(self):
        recipes = json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf8"))
        for recipe in recipes:
            for ingredient in recipe["ingredients"]:
                tabs = inventory_tabs(ingredient["accepts"])
                self.assertTrue(tabs, ingredient)
                self.assertNotIn(0, tabs)
                app_tabs = inventory_tabs(ingredient["accepts"], recipe["appliance"])
                self.assertTrue(app_tabs, ingredient)
                self.assertNotIn(0, app_tabs)
                if recipe["appliance"] == "juicer":
                    self.assertNotIn(3, app_tabs, recipe["name"])
        self.assertEqual(inventory_tabs(["veg_dish", "meat_dish"], "juicer"), (1, 5, 6, 2, 7, 4))
        self.assertEqual(inventory_tabs(["veg_dish", "meat_dish"], "pot"), (1, 5, 6, 2, 7, 4, 3))
        self.assertEqual(inventory_tabs(["rice"]), (5,))
        self.assertEqual(inventory_tabs(["milk"]), (7,))
        self.assertEqual(inventory_tabs(["any_fruit", "flower"]), (1, 2))
        self.assertEqual(inventory_tabs(["tomato"]), (category_index("蔬菜类"),))
        self.assertEqual(inventory_tabs(["lobster"]), (category_index("海岸生物"),))
        self.assertEqual(inventory_tabs(["unknown"]), ())

    def test_tomato_then_lobster_on_shifted_category_strip(self):
        top = np.zeros((720, 1280, 3), dtype=np.uint8)
        top[632:648, 56:76] = (124, 230, 255)
        lower = np.zeros_like(top)
        lower[207:223, 56:76] = (124, 230, 255)
        veg = lower.copy()
        veg[521:571, 39:89] = (40, 65, 90)
        shore = lower.copy()
        labels = {id(top): "全部", id(lower): "全部", id(veg): "蔬菜类", id(shore): "海岸生物"}
        rt = Mock(stopped=False)
        read = lambda f: labels[id(f)]
        with patch("obsyc.agent.action.recipe_explore.native_inventory_input", return_value=False):
            self.assertIs(select_inventory_tab(rt, Mock(side_effect=[top, lower, veg]), read, 6, False), veg)
            self.assertIs(select_inventory_tab(rt, Mock(side_effect=[veg, shore]), read, 4, False), shore)
        self.assertEqual([c.args for c in rt.click.call_args_list], [(63, 546), (63, 416)])
        rt.swipe.assert_called_once()
        self.assertLess(rt.swipe.call_args.args[3], rt.swipe.call_args.args[1])
        self.assertEqual(tab_position(lower, 1, 5, False), (481, False))
        self.assertEqual(tab_position(lower, 7, 1, False), (215, True))
        self.assertIsNone(select_inventory_tab(rt, Mock(), read, 0, False))

    def test_free_strip_drags_both_directions_without_clicking_arrows(self):
        top = np.zeros((720, 1280, 3), dtype=np.uint8)
        top[588:604,56:76] = (124,230,255)
        top[545:595,39:89] = (40,65,90)
        bottom = np.zeros_like(top)
        bottom[125:141,56:76] = (124,230,255)
        other = bottom.copy()
        all_items = top.copy()
        labels = {id(top): "蔬菜类", id(bottom): "蔬菜类", id(other): "其他", id(all_items): "全部"}
        rt = Mock(stopped=False)
        with patch("obsyc.agent.action.recipe_explore.native_inventory_input", return_value=False):
            for target, frames in [(7,[top,bottom,other]), (0,[other,top,all_items])]:
                self.assertIs(select_inventory_tab(rt, Mock(side_effect=frames),
                              lambda f: labels[id(f)], target, True), frames[-1])
        self.assertEqual([c.args for c in rt.click.call_args_list], [(63,567), (63,180)])
        self.assertEqual([c.args for c in rt.swipe.call_args_list],
                         [(64,390,64,212), (64,390,64,568)])

    def test_catalog_filters_before_click_only_in_unlock_mode(self):
        frame = np.zeros((720,1280,3), dtype=np.uint8)
        for x in (37,169):
            frame[92:235,x:x+120] = (224,248,254)
            frame[99:227,x+6:x+114] = (187,181,132)
        frame[201:225,177:271] = (157,168,80)
        self.assertEqual(catalog_cards(frame), [(97,156,False),(229,156,True)])
        for pending, x in [(True,229),(False,97)]:
            screen = frame.copy()
            screen[104:192,x-66:x-60] = screen[104:192,x+60:x+66] = (50,120,180)
            rt, vision = Mock(stopped=False), Mock()
            rt.capture.return_value = screen
            vision.detect_explore_button.return_value = pending
            vision.detect_cook_button.return_value = not pending
            names = list(scan_catalog(rt, vision, lambda _: True, lambda _: "菜名", pending, Mock()))
            self.assertEqual(names, ["菜名"])
            clicks = [c.args for c in rt.click.call_args_list]
            self.assertEqual([c for c in clicks if c[1] == 50], [(80,50),(282,50),(336,50)])
            self.assertIn((229, 156), clicks)
            if pending:
                self.assertNotIn((97, 156), clicks)
            else:
                self.assertIn((97, 156), clicks)

    @patch("obsyc.agent.action.recipe_explore.clear_ingredients", return_value=True)
    @patch("obsyc.agent.action.recipe_explore.scan_catalog")
    @patch("obsyc.agent.action.recipe_explore.history_path")
    @patch("obsyc.agent.action.recipe_explore.CookingVision")
    def test_reconcile_only_confirmed_pending_after_complete_scan(self, vision, path, scan, clear):
        rt = Mock(stopped=False)
        rt.ocr.side_effect = lambda frame, roi: [SimpleNamespace(
            text={1038: "烹饪能力", 65: "退出自由烹饪"}.get(roi[0], "uid1234567"), score=1)]

        def visit(*args, **kwargs):
            kwargs["records"].update({"烤米布丁": True, "时鱼汤": True})
            if scan.call_count == 1:
                kwargs["missed"].append(("简单", 1, 3))
            return iter(())

        scan.side_effect = visit
        with tempfile.TemporaryDirectory() as folder:
            account = path.return_value = Path(folder) / "account.json"
            attempts = account.with_suffix(".attempts.json")
            pending = account.with_suffix(".pending.json")
            save_names(account, {"烤米布丁", "绚烂果汁"})
            save_names(attempts, {"时鱼汤", "家常什锦饮"})
            save_names(pending, set())
            run = RecipeExploreAction.explore
            opts = {"mode": "catalog", "verify_entry": True, "rescan": True}
            self.assertFalse(run(None, rt, opts, Mock()))
            self.assertEqual(load_names(account), {"烤米布丁", "绚烂果汁"})
            self.assertEqual(load_names(attempts), {"时鱼汤", "家常什锦饮"})
            self.assertEqual(load_names(pending), set())
            self.assertTrue(run(None, rt, opts, Mock()))
            self.assertEqual(load_names(account), {"绚烂果汁"})
            self.assertEqual(load_names(attempts), {"家常什锦饮"})
            self.assertEqual(load_names(pending), {"烤米布丁", "时鱼汤"})

    def test_unreadable_or_stalled_appliance_does_not_toggle_repeatedly(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        rt = Mock(stopped=False)
        self.assertFalse(prepare_appliance(rt, lambda: frame, lambda _: [], "oven"))
        rt.click.assert_not_called()
        self.assertFalse(prepare_appliance(rt, lambda: frame, lambda _: ["煮锅"], "oven"))
        rt.click.assert_called_once()

    @patch("obsyc.agent.action.recipe_explore.CATALOG_TABS", (("简单", "simple", 80),))
    @patch("obsyc.agent.action.recipe_explore.settled_catalog", side_effect=lambda rt, capture, frame: frame)
    @patch("obsyc.agent.action.recipe_explore.catalog_walk")
    def test_unlock_passes_mastered_page_and_rechecks_ribbon_before_click(self, walk, settle):
        learned = np.zeros((720, 1280, 3), dtype=np.uint8)
        learned[92:235, 37:157] = (224, 248, 254)
        learned[99:227, 43:151] = (187, 181, 132)
        learned[104:192, 31:37] = learned[104:192, 157:163] = (50, 120, 180)
        marked = learned.copy()
        marked[201:225, 45:139] = (157, 168, 80)
        for fresh, expected in [(marked, ["甲"]), (learned, [])]:
            rt, vision = Mock(stopped=False), Mock()
            rt.capture.return_value = fresh
            walk.side_effect = [[learned], [learned, marked]]
            names = list(scan_catalog(rt, vision, lambda _: True, lambda _: "甲", True, Mock()))
            self.assertEqual(names, expected)
            self.assertEqual(rt.click.call_count, 1 + len(expected))

    @patch("obsyc.agent.action.recipe_explore.CATALOG_TABS", (("简单", "simple", 80),))
    @patch("obsyc.agent.action.recipe_explore.catalog_walk")
    def test_catalog_overlap_does_not_bridge_skipped_pages(self, walk):
        def card(thumb, y, pending):
            frame = self.catalog_position(thumb)
            frame[y-64:y+79, 37:157] = (224, 248, 254)
            frame[y-57:y+71, 43:151] = (187, 181, 132)
            if pending:
                frame[y+45:y+69, 45:139] = (157, 168, 80)
            return frame

        locked = self.catalog_position(137)
        for x in (99, 231):
            locked[300:321, x-9:x+9] = (66, 105, 137)
        for label, gap in (("locked", locked), ("mastered", card(137, 310, False))):
            with self.subTest(gap=label):
                rt, vision = Mock(stopped=False), Mock()
                # A 75 px thumb shift would falsely match these two same-column cards.
                first, last = card(100, 464, True), card(175, 156, True)

                def pages():
                    for frame in (first, gap, last):
                        rt.capture.return_value = frame
                        yield frame

                def click(x, y, **kwargs):
                    if y != 50:
                        frame = rt.capture.return_value
                        frame[y-52:y+36, x-66:x-60] = frame[y-52:y+36, x+60:x+66] = (50, 120, 180)
                    return True

                rt.click.side_effect = click
                walk.side_effect = [[first], pages()]
                names = list(scan_catalog(rt, vision, lambda _: True, Mock(side_effect=["甲", "乙"]), True, Mock()))
                self.assertEqual(names, ["甲", "乙"])
                self.assertEqual([c.args for c in rt.click.call_args_list], [(80, 50), (97, 464), (97, 156)])

    @patch("obsyc.agent.action.recipe_explore.CATALOG_TABS", (("简单", "simple", 80),))
    @patch("obsyc.agent.action.recipe_explore.settled_catalog", side_effect=lambda rt, capture, frame: frame)
    @patch("obsyc.agent.action.recipe_explore.catalog_walk")
    def test_catalog_overlap_uses_selected_name_and_displacement(self, walk, settle):
        rt, vision = Mock(stopped=False), Mock()
        state = {"offset": 0, "selected": None}
        def capture():
            frame = np.zeros((720, 1280, 3), np.uint8)
            for row in range(3):
                y = 156 + 154*row
                frame[y-64:y+79,37:157] = (224,248,254)
                frame[y-57:y+71,43:151] = (187,181,132)
                if state["selected"] == row + state["offset"]:
                    frame[y-52:y+36,31:37] = frame[y-52:y+36,157:163] = (50,120,180)
            return frame

        def click(x, y, **kwargs):
            if y != 50:
                state["selected"] = state["offset"] + (y-156)//154
            return True

        def pages():
            yield capture()
            state["offset"] = 1
            yield capture()

        rt.click.side_effect = click
        rt.capture.side_effect = capture
        vision.detect_explore_button.return_value = False
        vision.detect_cook_button.return_value = True
        walk.side_effect = [[capture()], pages()]
        names = list(scan_catalog(rt, vision, lambda _: True, lambda _: str(state["selected"]), False, Mock()))
        self.assertEqual(names, ["0", "1", "2", "3"])
        self.assertEqual([c.args[1] for c in rt.click.call_args_list], [50, 156, 310, 464, 464])

    @patch("obsyc.agent.action.recipe_explore.clear_ingredients", return_value=True)
    @patch("obsyc.agent.action.recipe_explore.scan_free_inventory")
    @patch("obsyc.agent.action.recipe_explore.batch_candidates")
    def test_reward_only_counts_stock_not_unlock_and_continues(self, candidates, inventory, clear):
        from obsyc.agent.action.recipe_explore import _ExploreSession
        rt = Mock(stopped=False)
        session = _ExploreSession(rt, {"mode": "catalog"}, Mock())
        session.vision = session.atlas = Mock()
        session.enter_free = session.free_screen = Mock(return_value=True)
        session.recipes = {name: {"appliance": "pot"} for name in ("甲", "乙")}
        key = (0, "李子")
        inventory.return_value = {key: 2}  # Available after reserving one.
        candidates.return_value = [("甲", [key]), ("乙", [key])]
        session.records = {"甲": True, "乙": True}
        session.explore_one = Mock(side_effect=["unverified", True])
        session.attempted = {"甲"}
        with tempfile.TemporaryDirectory() as folder:
            session.account = Path(folder) / "account.json"
            session.pending_file = session.account.with_suffix(".pending.json")
            session.attempts_file = session.account.with_suffix(".attempts.json")
            self.assertTrue(session._run_free_batch())
            self.assertEqual(load_names(session.account), {"乙"})
            self.assertEqual(load_names(session.attempts_file), {"甲"})
            self.assertEqual(load_names(session.pending_file), {"甲"})
            self.assertEqual(inventory.call_args.kwargs["reserve"], 1)
            self.assertEqual(candidates.call_args.args[2][key], 0)

    def test_missing_selection_tracks_overlap_using_scrollbar(self):
        from obsyc.agent.action.recipe_explore import catalog_overlap
        # Same row positions on successive screens, despite scrolling by two rows.
        previous = {(x, 463): (str(x), False) for x in (97, 229, 360)}
        cards = [(x, y, False) for y in (155, 309, 462) for x in (97, 229, 360)]
        anchor = (360, 463, "360")
        frame = self.catalog_position(161)
        known, _ = catalog_overlap(frame, cards, previous, anchor, Mock(), (1., 1.), (86, 224))
        self.assertEqual(known, {(x, 155): (str(x), False) for x in (97, 229, 360)})
        for invalid in (None, (161, 299), (86, 256), (105, 243)):
            known, _ = catalog_overlap(frame, cards, previous, anchor, Mock(), (1., 1.), invalid)
            self.assertEqual(known, {})
        cards[0] = (97, 155, True)
        known, _ = catalog_overlap(frame, cards, previous, anchor, Mock(), (1., 1.), (86, 224))
        self.assertEqual(known, {})

    def test_catalog_at_1152_by_720_reports_raw_frame_and_normalized_card(self):
        from obsyc.agent.action.recipe_explore import catalog_diagnostics, display_scales
        from obsyc.agent.game_view import GameViewport
        viewport = GameViewport((1152, 720), 0, 720)
        rt = Mock(frame_viewport=viewport)
        raw = np.zeros((720, 1152, 3), np.uint8)
        raw[83:212, 33:142] = (224,248,254)
        raw[89:204, 39:136] = (187,181,132)
        frame = viewport.normalize(raw)
        scales = display_scales(rt)
        self.assertEqual(catalog_cards(frame), [])
        self.assertEqual(len(catalog_cards(frame, scales)), 1)
        detail = catalog_diagnostics(rt, frame, scales)
        self.assertIn("1152×720", detail)
        self.assertIn("候选卡框 1", detail)

    def test_full_catalog_reads_identical_icons_and_skips_whole_locked_tab(self):
        rt, vision, show = Mock(stopped=False), Mock(), Mock()
        blank = np.zeros((720,1280,3), dtype=np.uint8)
        frame = blank.copy()
        for x in (37,169):
            frame[92:235,x:x+120] = (224,248,254)
            frame[99:227,x+6:x+114] = (187,181,132)
        state = {"tab": 80, "x": None}

        def click(x, y, **kwargs):
            state["tab" if y == 50 else "x"] = x
            return True

        def capture():
            if state["tab"] != 80:
                return blank
            current = frame.copy()
            # A changing icon used to reject the card before any click was sent.
            current[130:181, 74:121] = 30 if rt.capture.call_count % 2 else 170
            x = state["x"]
            if x:
                current[104:192,x-66:x-60] = current[104:192,x+60:x+66] = (50,120,180)
            return current

        rt.click.side_effect = click
        rt.capture.side_effect = capture
        vision.detect_explore_button.side_effect = lambda _: state["x"] == 229
        vision.detect_cook_button.return_value = True
        records = {}
        known = {}
        names = list(scan_catalog(
            rt, vision, lambda _: True, lambda _: "甲" if state["x"] == 97 else "乙",
            False, show, records=records, on_record=known.__setitem__, read=lambda *_: ["烹饪能力达到8级后解锁"],
        ))
        self.assertEqual(names, ["甲"])
        self.assertEqual(known, {"甲": False, "乙": True})
        self.assertEqual(records, {"甲": False, "乙": True})
        self.assertEqual([c.args for c in rt.click.call_args_list if c.args[1] != 50],
                         [(97, 156), (229, 156)])

    @staticmethod
    def catalog_position(y):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[y:y+139, 431:441] = 170
        return frame

    @patch("obsyc.agent.action.recipe_explore.native_inventory_input")
    def test_catalog_stops_before_swiping_at_either_end(self, wheel):
        rt, capture = Mock(stopped=False), Mock()
        for y, down in [(89, False), (517, True)]:
            self.assertIsNone(shift_catalog(rt, capture, self.catalog_position(y), down))
        rt.swipe.assert_not_called()
        capture.assert_not_called()
        wheel.assert_not_called()

    @patch("obsyc.agent.action.recipe_explore.native_inventory_input")
    def test_catalog_reaching_bottom_needs_no_extra_movement(self, wheel):
        rt = Mock(stopped=False)
        end = self.catalog_position(517)
        capture = Mock(return_value=end)
        self.assertIs(shift_catalog(rt, capture, self.catalog_position(470), True), end)
        self.assertIsNone(shift_catalog(rt, capture, end, True))
        rt.swipe.assert_called_once()
        wheel.assert_not_called()

    @patch("obsyc.agent.action.recipe_explore.native_inventory_input")
    def test_catalog_ignores_background_motion_with_hidden_track(self, wheel):
        rt = Mock(stopped=False)
        frame = np.zeros((720,1280,3), dtype=np.uint8)
        frame[92:235,37:157] = (224,248,254)
        animated = frame.copy()
        animated[260:620,30:410] = 110
        self.assertFalse(catalog_moved(frame, animated, True))
        self.assertIsNone(shift_catalog(rt, Mock(return_value=animated), frame, True))
        rt.swipe.assert_called_once()
        wheel.assert_not_called()

    @patch("obsyc.agent.action.recipe_explore.shift_catalog")
    def test_catalog_cycle_is_not_a_complete_scan(self, shift):
        for frame in (self.catalog_position(300), np.zeros((720, 1280, 3), dtype=np.uint8)):
            shift.side_effect = [frame, None]
            with self.assertRaises(InventoryStalled):
                list(catalog_walk(Mock(stopped=False), lambda: frame, frame, True))

    def test_long_catalog_walk_continues_until_both_edges(self):
        positions = [89 + 18 * n for n in range(24)] + [517]
        for down in (False, True):
            order = positions if down else positions[::-1]
            rt = Mock(stopped=False)
            state = [0]

            def advance(*args, **kwargs):
                state[0] += 1

            rt.swipe.side_effect = advance
            capture = lambda: self.catalog_position(order[state[0]])
            pages = sum(1 for _ in catalog_walk(rt, capture, capture(), down))
            self.assertEqual(pages, len(order))
            self.assertEqual(rt.swipe.call_count, 24)

    def test_locked_catalog_does_not_fail_or_click_a_locked_recipe(self):
        frame = self.catalog_position(339)
        for x in (99, 231, 362):
            for y in (118, 271, 425, 579):
                frame[y-10:y+11,x-9:x+9] = (66,105,137)
        self.assertEqual(len(locked_rows(frame)), 12)
        rt, show = Mock(stopped=False), Mock()
        rt.capture.return_value = frame
        for pending in (False, True):
            self.assertEqual(list(scan_catalog(rt, Mock(), lambda _: True, Mock(), pending, show)), [])
        self.assertTrue(all(c.args[1] == 50 for c in rt.click.call_args_list))
        self.assertTrue(any("等级锁定" in c.args[0] for c in show.call_args_list))

    def test_startup_prompt_waits_without_input_and_resumes(self):
        rt, show = Mock(stopped=False), Mock()
        rt.capture.side_effect = ["world", "world", "catalog"]
        prompt = lambda f: "等待进入烹饪界面" if f == "world" else ""
        self.assertTrue(wait_for_cooking(rt, show, prompt))
        self.assertEqual(show.call_count, 2)
        rt.log.assert_called_once()
        rt.click.assert_not_called()
        rt.press_key.assert_not_called()
        rt.swipe.assert_not_called()
        rt.stopped = True
        self.assertFalse(wait_for_cooking(rt, show, prompt))

    def test_recognizes_scroll_thumb_without_confusing_track(self):
        frame = np.full((720, 1280, 3), (212, 234, 236), dtype=np.uint8)
        frame[209:658, 385] = (204, 225, 228)
        self.assertIsNone(inventory_thumb(frame))
        frame[209:312, 385] = (184, 207, 212)
        self.assertEqual(inventory_thumb(frame), (209, 311))

    @staticmethod
    def inventory_frame(y):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[209:657, 385] = (204, 225, 228)
        frame[y:y+93, 385] = (184, 207, 212)
        return frame

    def test_free_inventory_settles_at_shorter_track_without_extra_scroll(self):
        def frame(y, height=216):
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
            image[137:617, 385] = (204, 225, 228)
            image[y:y+height, 385] = (184, 207, 212)
            return image

        rt = Mock(stopped=False)
        capture = Mock(side_effect=[frame(265), frame(393), frame(425, 191), frame(400)])
        pages = list(inventory_pages(rt, capture, frame(137), True))
        self.assertEqual([inventory_thumb(f)[0] for f in pages], [137, 265, 393, 400])
        self.assertEqual(rt.scroll.call_count, 3)
        rt.swipe.assert_not_called()

    def test_persistent_thumb_distortion_still_stops(self):
        start = self.inventory_frame(209)
        short = start.copy()
        short[280:302, 385] = (204, 225, 228)
        with self.assertRaisesRegex(InventoryStalled, "异常变化"):
            list(inventory_pages(Mock(stopped=False), Mock(return_value=short), start, False))

    def test_inventory_scrolls_until_bottom_and_rewinds(self):
        rt = Mock(stopped=False)
        frames = [self.inventory_frame(y) for y in (209, 275, 356, 420, 490, 564)]
        pages = list(inventory_pages(rt, Mock(side_effect=frames), frames[1], False))
        self.assertEqual([inventory_thumb(f)[0] for f in pages], [209, 275, 356, 420, 490, 564])
        self.assertEqual([c.kwargs["steps"] for c in rt.scroll.call_args_list], [8] + [4]*5)
        self.assertEqual([c.kwargs["dy"] for c in rt.scroll.call_args_list], [120] + [-120]*5)

    @patch("obsyc.agent.action.recipe_explore.native_inventory_input", return_value=True)
    def test_stuck_inventory_does_not_report_missing(self, native):
        rt = Mock(stopped=False)
        start = self.inventory_frame(209)
        hover = start.copy()
        hover[300:350, 150:200] = 255
        with self.assertRaisesRegex(InventoryStalled, "未滚动"):
            list(inventory_pages(rt, Mock(return_value=hover), start, False))
        native.assert_called_once()
        self.assertEqual(rt.swipe.call_count, 2)

    @patch("obsyc.agent.action.recipe_explore.native_inventory_input", return_value=True)
    def test_windows_retry_when_wheel_ignored(self, native):
        rt = Mock(stopped=False)
        start, end = self.inventory_frame(209), self.inventory_frame(250)
        capture = Mock(side_effect=[start, start, end])
        pages = inventory_pages(rt, capture, start, False)
        self.assertIs(next(pages), start)
        self.assertIs(next(pages), end)
        native.assert_called_once()

    def test_inventory_jump_is_not_a_complete_search(self):
        with self.assertRaisesRegex(InventoryStalled, "跨度过大"):
            list(inventory_pages(Mock(stopped=False), Mock(return_value=self.inventory_frame(564)),
                                 self.inventory_frame(209), False))

    def test_closes_appliance_menu_before_selecting_ingredients(self):
        import cv2
        closed = np.zeros((720, 1280, 3), dtype=np.uint8)
        opened = closed.copy()
        cv2.circle(opened, (891, 519), 14, (80, 212, 254), -1)
        rt = Mock(stopped=False)
        self.assertTrue(prepare_appliance(rt, Mock(side_effect=[opened, closed]), lambda _: ["烤箱"], "oven"))
        rt.click.assert_called_once_with(827, 666)
        self.assertFalse(prepare_appliance(rt, lambda: opened, lambda _: ["烤箱"], "oven"))

    def test_scaled_catalog_preserves_ribbon_border_and_click_space(self):
        import cv2
        from obsyc.agent.action.recipe_explore import card_selected, inventory_point, inventory_view
        for sx, sy in ((1., 1.), (1., .9), (.75, 1.), (.744, 1.)):
            source = np.zeros((720, 1280, 3), np.uint8)
            source[145:288, 37:157] = (224,248,254)
            source[152:280, 43:151] = (187,181,132)
            source[254:278, 45:139] = (157,168,80)
            source[157:245, 31:37] = source[157:245, 157:163] = (50,120,180)
            frame = np.zeros_like(source)
            y0 = round(360*(1-sy))
            w, h = round(1280*sx), round(720*sy)
            frame[y0:y0+h, :w] = cv2.resize(source, (w,h))
            [(x, y, pending)] = catalog_cards(frame, (sx, sy))
            self.assertTrue(pending)
            self.assertTrue(card_selected(frame, x, y, (sx, sy)))
            px, py = inventory_point(97, 209, (sx, sy))
            self.assertLessEqual(max(abs(x-px), abs(y-py)), 2)
            self.assertTrue(catalog_cards(inventory_view(frame, (sx, sy)))[0][2])
            frame[y-15:y+20] = 0
            self.assertFalse(catalog_cards(frame, (sx, sy)))

    @staticmethod
    def ocr_session(width, height):
        from obsyc.agent.action.recipe_explore import _ExploreSession
        from obsyc.agent.daily.runtime import Runtime
        from obsyc.agent.game_view import GameViewport

        # Exercise the real search ROI and de-squashing, stubbing only the OCR backend.
        rt = Runtime.__new__(Runtime)
        rt.frame_viewport = GameViewport((width, height), 0, height)
        rt.context = SimpleNamespace(run_recognition=Mock(return_value=None))
        return _ExploreSession(rt, {}, Mock()), rt.context.run_recognition

    def test_ultrawide_dish_and_appliance_ocr_stay_inside_panel(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        session, recognize = self.ocr_session(3440, 1440)
        session.selected(frame)
        title, fallback = recognize.call_args_list
        # At 720p the natural panel is centred in 1720 px, with 220 px on either side.
        x, y, w, h = title.args[2]["Obsyc_Daily_OCR"]["roi"]
        self.assertAlmostEqual(x, 220 + 450, delta=1)
        self.assertAlmostEqual(w, 230, delta=1)
        self.assertEqual((y, h), (173, 51))
        self.assertAlmostEqual(fallback.args[1].shape[1], 460, delta=2)
        session.appliance(frame)
        x, y, w, h = recognize.call_args.args[2]["Obsyc_Daily_OCR"]["roi"]
        self.assertAlmostEqual(x, 220 + 776, delta=1)
        self.assertAlmostEqual(w, 100, delta=1)
        self.assertEqual((y, h), (650, 43))

    def test_inventory_ocr_preserves_natural_category_and_count_sizes(self):
        from obsyc.agent.action.recipe_explore import display_scales, inventory_view
        frame = np.zeros((720, 1280, 3), np.uint8)
        for size in ((1920, 1080), (1152, 720), (3440, 1440), (2560, 1080)):
            with self.subTest(size=size):
                session, recognize = self.ocr_session(*size)
                session.inventory_category(frame)
                panel = inventory_view(frame, display_scales(session.rt))
                stack_count(panel, (272, 382), session.inventory_text)
                for call, (w, h) in zip(recognize.call_args_list, [(290, 58), (46, 36)], strict=True):
                    actual_h, actual_w = call.args[1].shape[:2]
                    self.assertAlmostEqual(actual_w, w, delta=1)
                    self.assertEqual(actual_h, h)
                    self.assertEqual(call.args[2]["Obsyc_Daily_OCR"]["roi"], [0, 0, actual_w, h])

    def test_inventory_panel_samples_the_same_coordinates_as_clicks(self):
        from obsyc.agent.action.recipe_explore import inventory_point, inventory_view
        # Encode source coordinates as colours to check the inverse transform,
        # including the last column where a rounded resize accumulates error.
        y, x = np.indices((720, 1280), dtype=np.float32)
        frame = np.stack((x, y), axis=-1)
        for scales in ((1., .9), (1280 / 1720, 1.)):
            panel = inventory_view(frame, scales)
            for cx, cy in ((64, 215), (136, 243), (340, 589), (385, 640)):
                observed = panel[cy, cx]
                expected = cx * scales[0], 360 + (cy - 360) * scales[1]
                np.testing.assert_allclose(observed, expected, atol=.08)
                np.testing.assert_allclose(observed, inventory_point(cx, cy, scales), atol=.55)

    def test_portion_ocr_covers_bottom_right_control_and_enlarged_fallback(self):
        from obsyc.agent.cooking.vision import CookingVision
        frame = np.zeros((720, 1280, 3), np.uint8)
        for size in ((1920, 1080), (1152, 720), (3440, 1440)):
            with self.subTest(size=size):
                session, recognize = self.ocr_session(*size)
                vp = session.rt.frame_viewport
                session.vision = CookingVision(horizontal_scale_fn=lambda: vp.horizontal_scale,
                                               vertical_scale_fn=lambda: vp.vertical_scale)
                session.portions(frame)
                main, fallback = recognize.call_args_list
                x, y, w, h = main.args[2]["Obsyc_Daily_OCR"]["roi"]
                self.assertAlmostEqual(main.args[1].shape[1] - x - w, 40, delta=1)
                self.assertAlmostEqual(w, 240, delta=1)
                self.assertLessEqual(y, 575)
                self.assertGreaterEqual(y + h, 720 - round(78 * vp.vertical_scale))
                self.assertGreaterEqual(fallback.args[1].shape[0], 2 * (720 - round(80 * vp.vertical_scale) - 590))
                self.assertAlmostEqual(fallback.args[1].shape[1], 310, delta=3)

    def test_scaled_appliance_and_delayed_switch(self):
        import cv2
        from obsyc.agent.action.recipe_explore import open_appliance
        from obsyc.agent.game_view import GameViewport
        frame = np.zeros((720, 1280, 3), np.uint8)
        menu = frame.copy()
        cv2.ellipse(menu, (802, 539), (14, 12), 0, 0, 360, (10, 200, 246), -1)
        self.assertEqual(open_appliance(menu, (1., .9)), "pot")
        rt = Mock(stopped=False, frame_viewport=GameViewport((1152,720), 0, 720))
        final = frame.copy()
        capture = Mock(side_effect=[frame, frame, menu, final])
        self.assertTrue(prepare_appliance(rt, capture, lambda f: "榨汁机" if f is final else "煮锅", "juicer"))
        self.assertEqual([call.args for call in rt.click.call_args_list], [(827,671),(945,567)])
        rt.stopped = True
        self.assertFalse(prepare_appliance(rt, lambda: menu, lambda f: "煮锅", "oven"))
        self.assertEqual(rt.click.call_count, 2)

    @patch("obsyc.agent.action.recipe_explore.selected_ingredients")
    def test_zero_reserve_requires_readable_zero(self, selected):
        best = (1, "小麦", (272, 243))
        selected.return_value = [best]
        for reserve, number, expected in [(0, "0", True), (0, "", False), (0, "?", False), (1, "0", False)]:
            self.assertEqual(confirm_selection(None, None, best, [], reserve,
                                               Mock(return_value=number), 1, 1), expected)

    def test_crab_artwork_joined_to_minus_badges(self):
        from obsyc.agent.action.recipe_explore import remove_button
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for x, y in ((217,426), (1228,254)):
            frame[y-10:y+19,x-11:x+11] = (68, 126, 250)
            frame[y-2:y+3,x-6:x+6] = (220, 244, 255)
        frame[449, [173,235]] = (225,254,255)
        frame[449, [179,229]] = (165,133,159)
        atlas = Mock()
        atlas.identify.return_value = "普通黄道蟹"
        self.assertEqual(list(selected_ingredients(frame, atlas, {"普通黄道蟹"}, 2)),
                         [(2, "普通黄道蟹", (204,449))])
        self.assertEqual(remove_button(frame, (1204,278)), (1228,254))
        self.assertIsNone(remove_button(frame, (1193,278)))
        frame[252:257,1222:1234] = (68,126,250)
        self.assertIsNone(remove_button(frame, (1204,278)))
        frame[244:273,1217:1239] = 0
        frame[252:257,1222:1234] = (220,244,255)
        self.assertIsNone(remove_button(frame, (1204,278)))

    def test_purple_wheat_offset_keeps_stack_center_for_quantity_and_click(self):
        import cv2
        from obsyc.agent.recipe_vision import IngredientAtlas, SWATCHES, inventory
        data = ROOT / "resource/data"
        path = data / "cuisine_ingredient_icons.npz"
        atlas = IngredientAtlas(path)
        wheat = json.loads((data / "cuisine_slot_items.json").read_bytes())["美味海风披萨"][-1]
        self.assertCountEqual(wheat, ["丰硕小麦", "奇异小麦"])
        frame = np.full((320, 410, 3), (209, 234, 237), np.uint8)
        cv2.circle(frame, (204, 243), 29, SWATCHES[2], -1)
        with np.load(path) as source:
            icon = source["icons"][atlas.names.index("丰硕小麦")]
        icon = cv2.resize(icon, (58, 58), interpolation=cv2.INTER_AREA)
        alpha = icon[:, :, 3:] / 255.
        bg = frame[214:272, 172:230]
        bg[:] = icon[:, :, :3]*alpha + bg*(1-alpha)
        self.assertEqual(list(inventory(frame, atlas, wheat, limit=2)), [(2, "丰硕小麦", (204, 243))])
        self.assertFalse(list(inventory(frame, atlas, wheat, limit=1)))
        self.assertFalse(list(inventory(frame, atlas, ["奇异小麦"], limit=2)))

        for hits in (["丰硕小麦", None, None, None], ["丰硕小麦", "小麦", "丰硕小麦", None]):
            with patch.object(atlas, "identify", side_effect=[None, None, *hits, *([None]*9)]):
                self.assertFalse(list(inventory(frame, atlas, wheat, limit=2)))

    def test_scaled_thin_fish_requires_both_half_pixel_checks(self):
        import cv2
        from obsyc.agent.recipe_vision import IngredientAtlas, SWATCHES, inventory

        path = ROOT / "resource/data/cuisine_ingredient_icons.npz"
        atlas = IngredientAtlas(path)
        frame = np.full((320, 410, 3), (209, 234, 237), np.uint8)
        cv2.circle(frame, (204, 243), 29, SWATCHES[2], -1)
        with np.load(path) as source:
            icon = source["icons"][atlas.names.index("花鳅")]
        icon = cv2.resize(icon, (62, 62), interpolation=cv2.INTER_AREA)
        alpha = icon[:, :, 3:] / 255.
        bg = frame[212:274, 172:234]
        bg[:] = icon[:, :, :3]*alpha + bg*(1-alpha)
        frame = cv2.GaussianBlur(frame, (5, 5), .8)
        self.assertEqual(list(inventory(frame, atlas, {"花鳅"}, limit=2)), [(2, "花鳅", (204, 243))])
        self.assertFalse(list(inventory(frame, atlas, {"花鳅"}, limit=1)))
        self.assertFalse(list(inventory(frame, atlas, {"太阳鱼"}, limit=2)))
        for contrary in (None, "太阳鱼"):
            with self.subTest(contrary=contrary):
                # Exactly one integer offset matches. A single agreeing resample is insufficient.
                responses = [None, None, "花鳅", *([None]*10), "花鳅", contrary]
                with patch.object(atlas, "identify", side_effect=responses):
                    self.assertFalse(list(inventory(frame, atlas, {"花鳅"}, limit=2)))

    def test_crop_match_respects_quality_without_promoting_other_families(self):
        from obsyc.agent.recipe_vision import IngredientAtlas, SWATCHES
        atlas = IngredientAtlas(ROOT / "resource/data/cuisine_ingredient_icons.npz")
        frame = np.full((100,100,3), 100, dtype=np.uint8)
        scores = np.full_like(atlas.backgrounds[SWATCHES[1]], 155)
        atlas.backgrounds[SWATCHES[1]] = scores
        scores[atlas.names.index("瘦小水稻")] = 105
        scores[atlas.names.index("水稻")] = 107
        self.assertEqual(atlas.identify(frame, (50,50), SWATCHES[1]), "水稻")
        scores[atlas.names.index("小麦")] = 108
        self.assertIsNone(atlas.identify(frame, (50,50), SWATCHES[1]))
        scores[atlas.names.index("水稻")] = 122
        self.assertIsNone(atlas.identify(frame, (50,50), SWATCHES[1]))

    @patch("obsyc.agent.action.recipe_explore.clear_ingredients", return_value=True)
    def test_only_recover_unsubmitted_selection_with_verified_empty_tray(self, clear):
        from obsyc.agent.action.recipe_explore import _ExploreSession
        for submitted, remaining in [(False, []), (False, [1]), (True, [])]:
            session = _ExploreSession(Mock(stopped=False), {"mode":"catalog"}, Mock())
            session.submitted = submitted
            session.free_target = "甘蔬米酪"
            session.vision = Mock()
            session.vision.inspect_slots.side_effect = [SimpleNamespace(slots=[1]), SimpleNamespace(slots=remaining)]
            session.free_capture = Mock()
            session.snapshot = Mock()
            clear.reset_mock()
            self.assertFalse(session.selection_failed("水稻", "选中状态不明", 1))
            self.assertEqual(session.unsafe, submitted or bool(remaining))
            self.assertEqual(clear.call_count, int(not submitted))

    def test_all_catalog_icons_survive_split_rings_and_keep_centers(self):
        import cv2
        from obsyc.agent.recipe_vision import IngredientAtlas, SWATCHES, inventory
        data = ROOT / "resource/data"
        path = data / "cuisine_ingredient_icons.npz"
        atlas = IngredientAtlas(path)
        ranks = {item["name"]: item["quality"] for item in json.loads(
            (data / "material_prices.json").read_bytes())["items"]}
        slots = json.loads((data / "cuisine_slot_items.json").read_bytes())
        allowed = {name for groups in slots.values() for group in groups for name in group}
        self.assertFalse(allowed - set(atlas.names))
        # Four columns, with adjacent circles of the same quality. For icons
        # without price metadata, use a neutral background for this shape test.
        with np.load(path) as source:
            icons = source["icons"]
        indices = sorted(range(len(icons)), key=lambda n: ranks.get(atlas.names[n], 0))
        for start in range(0, len(indices), 4):
            frame = np.full((320, 410, 3), (209, 234, 237), np.uint8)
            expected = []
            for column, index in enumerate(indices[start:start+4]):
                name = atlas.names[index]
                rank = ranks.get(name, 0)
                x = 136 + column*68
                cv2.circle(frame, (x, 243), 29, SWATCHES[rank], -1)
                icon = cv2.resize(icons[index], (58, 58), interpolation=cv2.INTER_AREA)
                alpha = icon[:, :, 3:] / 255.
                bg = frame[214:272, x-29:x+29]
                bg[:] = icon[:, :, :3]*alpha + bg*(1-alpha)
                expected.append((rank, name, (x, 243)))
            found = list(inventory(frame, atlas, allowed, limit=3))
            self.assertCountEqual([row[:2] for row in found], [row[:2] for row in expected])
            for actual, planned in zip(sorted(found), sorted(expected)):
                self.assertLessEqual(max(abs(a-b) for a, b in zip(actual[2], planned[2])), 1, planned)

    def test_recipe_589_uses_global_competitors_under_tint(self):
        import cv2
        from obsyc.agent.recipe_vision import IngredientAtlas, SWATCHES, inventory, selected_icon
        data = ROOT / "resource/data"
        path = data / "cuisine_ingredient_icons.npz"
        atlas = IngredientAtlas(path)
        slots = json.loads((data / "cuisine_slot_items.json").read_bytes())
        shellfish = slots["拾贝粥"][0]
        potato = slots["蔬山土豆泥"][0]
        with np.load(path) as source:
            icons = source["icons"]
        for name, rank, allowed in [("丰硕土豆", 2, potato), ("珠贝", 0, shellfish),
                                    ("竹蛏", 0, shellfish), ("虎纹对虾", 0, shellfish)]:
            frame = np.full((320, 410, 3), (209, 234, 237), np.uint8)
            cv2.circle(frame, (136, 243), 29, SWATCHES[rank], -1)
            icon = cv2.resize(icons[atlas.names.index(name)], (58, 58), interpolation=cv2.INTER_AREA)
            alpha = icon[:, :, 3:] / 255.
            bg = frame[214:272, 107:165]
            bg[:] = icon[:, :, :3]*alpha + bg*(1-alpha)
            for tint in (-17, 0, 17):
                with self.subTest(name=name, tint=tint):
                    image = np.clip(frame.astype(np.int16)+tint, 0, 255).astype(np.uint8)
                    found = list(inventory(image, atlas, allowed, limit=2))
                    expected = [] if name == "虎纹对虾" else [(rank, name, (136, 243))]
                    self.assertEqual(found, expected)
                    self.assertEqual(selected_icon(image, atlas, (136, 243), rank), name)
                    if rank == 2:
                        self.assertFalse(list(inventory(image, atlas, allowed, limit=1)))

    def test_warm_counter_touching_badge_still_selects_juicer(self):
        import cv2
        from obsyc.agent.action.recipe_explore import open_appliance
        closed = np.zeros((720, 1280, 3), np.uint8)
        opened = closed.copy()
        opened[501:512, 784:820] = (152, 184, 216)
        cv2.circle(opened, (802, 519), 14, (95, 218, 250), -1)
        cv2.circle(opened, (802, 519), 9, (55, 59, 65), -1)
        cv2.line(opened, (802, 521), (811, 513), (95, 218, 250), 4)
        self.assertEqual(open_appliance(opened), "pot")
        final = closed.copy()
        rt = Mock(stopped=False)
        capture = Mock(side_effect=[closed, opened, final])
        self.assertTrue(prepare_appliance(rt, capture, lambda f: ["榨汁机" if f is final else "煮锅"], "juicer"))
        self.assertEqual([c.args for c in rt.click.call_args_list], [(827, 666), (945, 550)])
        cv2.circle(opened, (891, 519), 13, (105, 155, 175), -1)
        self.assertEqual(open_appliance(opened), "")

    def test_tinted_appliance_retries_only_visible_target_and_checks_label(self):
        import cv2
        from obsyc.agent.action.recipe_explore import open_appliance
        closed = np.zeros((720, 1280, 3), np.uint8)
        menu = closed.copy()
        cv2.circle(menu, (802, 519), 12, (105, 155, 175), -1)
        self.assertEqual(open_appliance(menu), "pot")
        rt = Mock(stopped=False)
        self.assertTrue(prepare_appliance(rt, Mock(side_effect=[menu]*5+[closed]), lambda _: ["榨汁机"], "juicer"))
        self.assertEqual([c.args for c in rt.click.call_args_list], [(945, 550)]*2)
        rt.click.reset_mock()
        self.assertFalse(prepare_appliance(rt, lambda: menu, lambda _: ["煮锅"], "juicer"))
        self.assertEqual(rt.click.call_count, 3)
        rt.click.reset_mock()
        cv2.circle(menu, (891, 519), 12, (105, 155, 175), -1)
        self.assertFalse(prepare_appliance(rt, lambda: menu, lambda _: ["榨汁机"], "juicer"))
        rt.click.assert_not_called()

    def test_atlas_covers_all_recipe_ingredients(self):
        data = ROOT / "resource/data"
        slots = json.loads((data / "cuisine_slot_items.json").read_bytes())
        required = {item for groups in slots.values() for group in groups for item in group}
        with np.load(data / "cuisine_ingredient_icons.npz") as atlas:
            self.assertFalse(required - set(atlas["names"].tolist()))
            self.assertEqual(len(atlas["names"]), len(atlas["icons"]))
            self.assertEqual(len({icon.tobytes() for icon in atlas["icons"]}), len(atlas["icons"]))
    @staticmethod
    def _draw_bright_card(frame, x, y, *, pending=False):
        frame[y:y+143, x:x+120] = (224, 248, 254)
        frame[y+7:y+135, x+6:x+114] = (187, 181, 132)
        if pending:
            frame[y+109:y+133, x+8:x+102] = (157, 168, 80)

    @staticmethod
    def _draw_dimmed_card(frame, x, y, *, locked=False, icon_color=(120, 120, 110)):
        frame[y:y+143, x:x+121] = (147, 156, 159)
        frame[y+7:y+118, x+7:x+114] = icon_color
        if locked:
            cx, cy = x + 62, y + 64
            frame[cy-10:cy+11, cx-9:cx+9] = (66, 105, 137)

    def test_catalog_cards_recognizes_dimmed_mastered_cards_but_excludes_padlocks_and_noise(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Top-left bright card clipped at top edge (too short to be complete, like issue #798 screen 7).
        frame[90:185, 40:158] = (224, 248, 254)
        # Row 2: col 1 dimmed mastered, col 2 dimmed level-locked (has padlock), col 3 dimmed mastered.
        self._draw_dimmed_card(frame, 37, 196)
        self._draw_dimmed_card(frame, 168, 196, locked=True)
        self._draw_dimmed_card(frame, 300, 196)
        # Row 3: irregular grey blobs (misaligned and column-aligned with broken rim) must be ignored.
        frame[360:502, 110:230] = (147, 156, 159)
        frame[360:370, 120:220] = (40, 40, 40)
        frame[360:503, 300:421] = (147, 156, 159)
        frame[360:366, 320:380] = (40, 40, 40)

        # include_dimmed=False returns only bright cards; default include_dimmed=True adds dimmed mastered cards.
        self.assertEqual(catalog_cards(frame, include_dimmed=False), [])
        self.assertEqual(catalog_cards(frame), [(97, 260, False), (360, 260, False)])
        self.assertEqual(catalog_cards(frame, include_dimmed=True), [(97, 260, False), (360, 260, False)])
        self.assertEqual(len(locked_rows(frame)), 1)

        # Bright and dimmed cards coexist without duplicating the bright card.
        mixed = np.zeros((720, 1280, 3), dtype=np.uint8)
        self._draw_bright_card(mixed, 37, 92)
        self._draw_dimmed_card(mixed, 37, 296)
        self._draw_dimmed_card(mixed, 300, 296)
        self.assertEqual(catalog_cards(mixed, include_dimmed=False), [(97, 156, False)])
        self.assertEqual(
            catalog_cards(mixed),
            [(97, 156, False), (97, 360, False), (360, 360, False)],
        )

    @patch("obsyc.agent.action.recipe_explore.shift_catalog")
    def test_dimmed_catalog_tracks_movement_settlement_and_walk_without_thumb(self, shift):
        page1 = np.zeros((720, 1280, 3), dtype=np.uint8)
        self._draw_dimmed_card(page1, 37, 196, icon_color=(120, 110, 90))
        self._draw_dimmed_card(page1, 300, 196, icon_color=(90, 120, 110))
        page1_bg = page1.copy()
        page1_bg[400:600, 40:400] = 110

        page2 = np.zeros((720, 1280, 3), dtype=np.uint8)
        self._draw_dimmed_card(page2, 37, 260, icon_color=(70, 95, 130))
        self._draw_dimmed_card(page2, 300, 260, icon_color=(130, 80, 100))

        self.assertFalse(catalog_moved(page1, page1_bg, True))
        self.assertTrue(catalog_moved(page1, page2, True))
        self.assertFalse(category_locked(page1, lambda *_: ["烹饪能力达到8级后解锁"]))

        # settled_catalog waits until dimmed card positions stop shifting even without a thumb.
        rt = Mock(stopped=False)
        capture = Mock(side_effect=[page2, page2])
        self.assertIs(settled_catalog(rt, capture, page1), page2)
        self.assertEqual(capture.call_count, 2)

        # Distinct all-dimmed pages walk cleanly; repeated all-dimmed pages raise a cycle stall.
        shift.side_effect = [page2, None]
        self.assertEqual(len(list(catalog_walk(Mock(stopped=False), lambda: page2, page1, True))), 2)
        shift.side_effect = [page1, None]
        with self.assertRaisesRegex(InventoryStalled, "重复页面"):
            list(catalog_walk(Mock(stopped=False), lambda: page1, page1, True))

        # Mid-track thumb with dimmed cards still catches a stalled scroll before the edge.
        stalled = self.catalog_position(300)
        self._draw_dimmed_card(stalled, 37, 196)
        shift.side_effect = [None]
        with self.assertRaisesRegex(InventoryStalled, "未到边界"):
            list(catalog_walk(Mock(stopped=False), lambda: stalled, stalled, True))

    @patch("obsyc.agent.action.recipe_explore.CATALOG_TABS", (("招牌", "signature", 282),))
    @patch("obsyc.agent.action.recipe_explore.settled_catalog", side_effect=lambda rt, capture, frame: frame)
    @patch("obsyc.agent.action.recipe_explore.catalog_walk")
    def test_scan_catalog_completes_on_dimmed_tail_page_and_excludes_locked_cards(self, walk, settle):
        tail = self.catalog_position(517)
        # Clipped top pending card + two dimmed mastered cards + one dimmed padlock card.
        tail[90:185, 40:158] = (224, 248, 254)
        self._draw_dimmed_card(tail, 37, 196)
        self._draw_dimmed_card(tail, 168, 196, locked=True)
        self._draw_dimmed_card(tail, 300, 196)

        # pending=True (batch unlock) completes without stalling and never clicks dimmed or locked cards.
        rt, vision, show = Mock(stopped=False), Mock(), Mock()
        rt.capture.return_value = tail
        walk.side_effect = [[tail], [tail]]
        records, missed = {}, []
        names = list(scan_catalog(
            rt, vision, lambda _: True, Mock(), True, show, records=records, missed=missed,
        ))
        self.assertEqual(names, [])
        self.assertEqual(records, {})
        self.assertEqual(missed, [])
        self.assertEqual([c.args for c in rt.click.call_args_list], [(282, 50)])

        # pending=False (full catalog) inspects dimmed mastered cards and skips the locked padlock card.
        state = {"clicked": None}
        rt, vision, show = Mock(stopped=False), Mock(), Mock()
        vision.detect_explore_button.return_value = None
        vision.detect_cook_button.return_value = object()

        def click_tail(x, y, **kwargs):
            if y != 50:
                state["clicked"] = (x, y)
            return True

        def capture_tail(base=tail):
            cur = base.copy()
            if state["clicked"] is not None:
                x, y = state["clicked"]
                cur[y-52:y+36, x-66:x-58] = cur[y-52:y+36, x+59:x+67] = (50, 120, 180)
            return cur

        rt.click.side_effect = click_tail
        rt.capture.side_effect = capture_tail
        walk.side_effect = [[tail], [tail]]
        records, missed = {}, []
        names = list(scan_catalog(
            rt, vision, lambda _: True, lambda _: {(97, 260): "灰卡甲", (360, 260): "灰卡乙"}[state["clicked"]],
            False, show, records=records, missed=missed,
        ))
        self.assertEqual(names, ["灰卡甲", "灰卡乙"])
        self.assertEqual(records, {"灰卡甲": False, "灰卡乙": False})
        self.assertEqual(missed, [])
        self.assertEqual([c.args for c in rt.click.call_args_list if c.args[1] != 50], [(97, 260), (360, 260)])

        # On a mixed page, pending=True clicks only the bright pending card; pending=False records bright + dimmed mastered.
        for pending, expected_clicks in ((True, [(97, 156)]), (False, [(97, 156), (97, 360), (360, 360)])):
            mixed = self.catalog_position(517)
            self._draw_bright_card(mixed, 37, 92, pending=pending)
            self._draw_dimmed_card(mixed, 37, 296)
            self._draw_dimmed_card(mixed, 168, 296, locked=True)
            self._draw_dimmed_card(mixed, 300, 296)
            state = {"clicked": None}
            rt, vision, show = Mock(stopped=False), Mock(), Mock()
            vision.detect_explore_button.return_value = object() if pending else None
            vision.detect_cook_button.return_value = None if pending else object()

            def click(x, y, **kwargs):
                if y != 50:
                    state["clicked"] = (x, y)
                return True

            def capture(base=mixed):
                cur = base.copy()
                if state["clicked"] is not None:
                    x, y = state["clicked"]
                    cur[y-52:y+36, x-66:x-58] = cur[y-52:y+36, x+59:x+67] = (50, 120, 180)
                return cur

            labels = {(97, 156): "待掌握菜" if pending else "亮卡菜", (97, 360): "灰卡一", (360, 360): "灰卡二"}
            rt.click.side_effect = click
            rt.capture.side_effect = capture
            walk.side_effect = [[mixed], [mixed]]
            records, missed = {}, []
            names = list(scan_catalog(
                rt, vision, lambda _: True, lambda _: labels[state["clicked"]], pending, show,
                records=records, missed=missed,
            ))
            expected_names = [labels[pos] for pos in expected_clicks]
            self.assertEqual(names, expected_names)
            self.assertEqual(records, {n: pending for n in expected_names})
            self.assertEqual(missed, [])
            self.assertEqual([c.args for c in rt.click.call_args_list if c.args[1] != 50], expected_clicks)

    def test_unsupported_reason_distinguishes_quality_cap_rare_consent_and_unlock(self):
        recipes = {r["name"]: r for r in json.loads((ROOT / "resource/data/cuisine_recipes.json").read_text(encoding="utf-8"))}
        slots = json.loads((ROOT / "resource/data/cuisine_slot_items.json").read_text(encoding="utf-8"))
        unlocks = json.loads((ROOT / "resource/data/cuisine_unlocks.json").read_text(encoding="utf-8"))

        def make_session(params):
            session = _ExploreSession(Mock(stopped=False), params, Mock())
            session.recipes = recipes
            session.slots = slots
            session.unlocks = unlocks
            return session

        # confirm_rare=True but max_quality=blue (issue #798 user configuration)
        s_blue = make_session({"mode": "current", "max_quality": "blue", "confirm_rare": True})
        reason_blue = s_blue.unsupported_reason("蒜香流心奶面包")
        self.assertIsNotNone(reason_blue)
        self.assertIn("需要紫色食材", reason_blue)
        self.assertIn("当前「食材品质上限」为蓝色", reason_blue)
        self.assertNotIn("未开启", reason_blue)
        self.assertFalse(s_blue.supported("蒜香流心奶面包"))

        # max_quality=purple but confirm_rare=False on purple dish
        s_no_rare = make_session({"mode": "current", "max_quality": "purple", "confirm_rare": False})
        reason_no_rare = s_no_rare.unsupported_reason("蒜香流心奶面包")
        self.assertIsNotNone(reason_no_rare)
        self.assertIn("需要紫色食材", reason_no_rare)
        self.assertIn("未开启「允许自动消耗紫色及以上食材」", reason_no_rare)
        self.assertIn("当前实际上限：蓝色", reason_no_rare)

        # max_quality=purple and confirm_rare=False on gold dish must report configured limit (purple), not clamped (blue)
        reason_purple_gold = s_no_rare.unsupported_reason("梦幻奇迹蒜龙虾")
        self.assertIsNotNone(reason_purple_gold)
        self.assertIn("需要金色食材", reason_purple_gold)
        self.assertIn("当前「食材品质上限」为紫色且未开启「允许自动消耗紫色及以上食材」", reason_purple_gold)
        self.assertNotIn("为蓝色", reason_purple_gold)

        # max_quality=gold and confirm_rare=False on gold dish
        s_gold_no_rare = make_session({"mode": "current", "max_quality": "gold", "confirm_rare": False})
        reason_gold_no_rare = s_gold_no_rare.unsupported_reason("梦幻奇迹蒜龙虾")
        self.assertIsNotNone(reason_gold_no_rare)
        self.assertIn("需要金色食材", reason_gold_no_rare)
        self.assertIn("未开启「允许自动消耗紫色及以上食材」", reason_gold_no_rare)
        self.assertIn("当前实际上限：蓝色", reason_gold_no_rare)

        # max_quality=blue and confirm_rare=False on purple & gold dishes
        s_both = make_session({"mode": "current", "max_quality": "blue", "confirm_rare": False})
        reason_blue_purple = s_both.unsupported_reason("蒜香流心奶面包")
        self.assertIsNotNone(reason_blue_purple)
        self.assertIn("需要紫色食材", reason_blue_purple)
        self.assertIn("当前「食材品质上限」为蓝色且未开启「允许自动消耗紫色及以上食材」", reason_blue_purple)
        reason_gold = s_both.unsupported_reason("梦幻奇迹蒜龙虾")
        self.assertIsNotNone(reason_gold)
        self.assertIn("需要金色食材", reason_gold)
        self.assertIn("当前「食材品质上限」为蓝色且未开启「允许自动消耗紫色及以上食材」", reason_gold)

        # max_quality=purple and confirm_rare=True on gold dish -> quality cap only
        s_ok = make_session({"mode": "current", "max_quality": "purple", "confirm_rare": True})
        reason_purple_only = s_ok.unsupported_reason("梦幻奇迹蒜龙虾")
        self.assertIsNotNone(reason_purple_only)
        self.assertIn("需要金色食材", reason_purple_only)
        self.assertIn("当前「食材品质上限」为紫色", reason_purple_only)
        self.assertNotIn("未开启", reason_purple_only)

        # ordinary_only=True overrides max_quality to white
        s_ordinary = make_session({"mode": "current", "max_quality": "gold", "confirm_rare": True, "ordinary_only": True})
        reason_ordinary = s_ordinary.unsupported_reason("蒜香流心奶面包")
        self.assertIsNotNone(reason_ordinary)
        self.assertIn("需要紫色食材", reason_ordinary)
        self.assertIn("当前「食材品质上限」为白色", reason_ordinary)
        self.assertNotIn("未开启", reason_ordinary)

        # confirm_rare=True and max_quality=purple -> supported on purple dish
        self.assertIsNone(s_ok.unsupported_reason("蒜香流心奶面包"))
        self.assertTrue(s_ok.supported("蒜香流心奶面包"))

        # Neighbor recipe unlock
        neighbor = next(name for name, u in unlocks.items() if "邻友" in u and name in recipes)
        self.assertIn("需先获取食谱", s_ok.unsupported_reason(neighbor))

        # Incomplete metadata
        s_missing = make_session({"mode": "current", "max_quality": "purple", "confirm_rare": True})
        s_missing.slots = {k: v for k, v in slots.items() if k != "蒜香流心奶面包"}
        self.assertIn("配方或解锁资料尚不完整", s_missing.unsupported_reason("蒜香流心奶面包"))
