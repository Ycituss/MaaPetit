"""Unit tests for Traditional Chinese (zh-TW) OCR normalization, pipelines, and agent matchers."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from obsyc.agent.action.assist.harvest_vision import extract_creature_dialogue_info
from obsyc.agent.action.assist.kinds.dialogue import match_dialogue_choice_blacklist
from obsyc.agent.action.assist.pickup_prompt import PickupDetector
from obsyc.agent.action.claim_tasks import _wait_redeem_submit_ready
from obsyc.agent.action.daily_tasks import InspectUIAction
from obsyc.agent.action.npc_chat import _compact_text, _is_chat_text, _is_exit_text, _is_submenu_text
from obsyc.agent.action.recipe_hint import recipe_key
from obsyc.agent.action.shop_bulk_buy import ITEM_EXACT_NAMES, _clean_ocr_label
from obsyc.agent.album.l2.album import canonical_name
from obsyc.agent.creature_catalog import lookup_creature, match_known_creature_in_text
from obsyc.agent.daily.catalog import (
    DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
    classify_daily_mission,
    resident_name_matches_text,
    route_for_daily_mission,
)
from obsyc.agent.daily.runtime import OCRHit, Runtime
from obsyc.agent.daily.t1_modules import _extract_ratio_near_crop
from obsyc.agent.daily.ui import GameUI
from obsyc.agent.fish_rarity import lookup_species_rarity, normalize_fish_lookup_name
from obsyc.agent.fishing_vision import (
    extract_catch_info,
    is_radiant_catch_text,
)
from obsyc.agent.network_recovery import classify_network_disconnect_hits
from obsyc.agent.recipe_survey import (
    PICKER_LABEL_ROI,
    PICKER_NAME_ROI,
    read_card,
    read_exploration_picker,
)
from obsyc.agent.redeem_codes import classify_redeem_message
from obsyc.agent.stamina.engine import _find_miracle_confirm_hit
from obsyc.agent.stamina.vision import (
    is_miracle_food_confirm_texts,
    is_overeat_confirm_texts,
)
from obsyc.agent.ui_overlays import (
    _has_summary_text,
    _matches_blocking_overlay_texts,
)
from obsyc.agent.visit_status import has_visit_skip_prompt, star_visit_rejection, visit_rejection, visit_status_text
from obsyc.agent.zh_text import (
    normalize_zh_ocr,
    normalize_zh_recipe_name,
    to_simplified,
    zh_text_matches,
)

ROOT = Path(__file__).resolve().parents[1]


class _StubRuntime(Runtime):
    def __init__(self, hits: list[OCRHit]):
        self._hits = hits

    def ocr(self, *, roi=(0, 0, 1280, 720), frame=None, anchor="auto", unfiltered=False) -> list[OCRHit]:
        del roi, frame, anchor, unfiltered
        return list(self._hits)


class ZhTwOcrTests(unittest.TestCase):
    def test_zh_text_normalization_and_ascii_safety(self):
        self.assertEqual(to_simplified("煥彩紅綠燈魚"), "焕彩红绿灯鱼")
        self.assertEqual(to_simplified("松毬鱼"), "松毬鱼")
        self.assertEqual(normalize_zh_ocr("網路異常，請重新登入(2001/4)"), "网络异常，请重新登录(2001/4)")
        self.assertEqual(normalize_zh_ocr("與伺服器中斷連線"), "与服务器断开")
        self.assertEqual(normalize_zh_ocr("奇物百貨"), "奇物商城")
        self.assertEqual(normalize_zh_ocr("顯示滑鼠"), "显示鼠标")
        self.assertEqual(normalize_zh_ocr("點擊畫面繼續"), "点击屏幕继续")
        self.assertEqual(normalize_zh_ocr("連線生機值已耗盡"), "联机生机值已耗尽")
        self.assertEqual(normalize_zh_ocr("前往儲值"), "前往充值")
        self.assertEqual(normalize_zh_ocr("UID: 123456789"), "UID: 123456789")
        self.assertEqual(normalize_zh_ocr("Tap anywhere to continue"), "Tap anywhere to continue")
        self.assertTrue(zh_text_matches("絡米足跡", "络米足迹", exact=True))
        self.assertTrue(zh_text_matches("活動中心", "活动中心"))
        self.assertTrue(zh_text_matches("奇物百貨", "奇物商城", exact=True))

    def test_pipeline_json_matches_zh_tw_prompts(self):
        common = json.loads((ROOT / "resource/pipeline/common.json").read_text(encoding="utf-8"))
        reward_expected = common["Obsyc_RewardLayer"]["expected"]
        for label in ("點擊螢幕繼續", "點擊畫面繼續", "點擊空白處繼續", "獲得物品", "領取獎勵"):
            self.assertIn(label, reward_expected)

        start_game = json.loads((ROOT / "resource/pipeline/start_game.json").read_text(encoding="utf-8"))
        self.assertRegex("點擊螢幕進入遊戲", start_game["Obsyc_StartGame_Enter"]["expected"])
        self.assertRegex("點擊開始遊戲", start_game["Obsyc_StartGame_Enter"]["expected"])
        self.assertRegex("載入中", start_game["Obsyc_StartGame_Loading"]["expected"])
        self.assertRegex("資源檔案需要更新", start_game["Obsyc_StartGame_UpdateBody"]["expected"])
        self.assertRegex("登入", start_game["Obsyc_StartGame_Login"]["expected"])

    def test_runtime_find_text_matches_zh_tw_plain_and_regex(self):
        hits = [
            OCRHit("活動中心", (950, 20, 80, 30)),
            OCRHit("奇物百貨", (120, 200, 80, 30)),
            OCRHit("顯示滑鼠", (20, 650, 70, 24)),
            OCRHit("點擊畫面繼續", (520, 610, 140, 30)),
            OCRHit("奇蹟的盛宴！", (500, 300, 120, 40)),
        ]
        rt = _StubRuntime(hits)
        self.assertIsNotNone(rt.find_text("活动中心"))
        self.assertIsNotNone(rt.find_text("奇物商城", exact=True))
        self.assertIsNotNone(rt.find_text("显示鼠标"))
        self.assertIsNotNone(rt.find_text("点击屏幕继续"))
        self.assertIsNotNone(rt.find_text(r"奇迹的盛宴", regex=True))
        # Preserve raw hit text without mutating OCRHit.text.
        hit = rt.find_text("奇物商城", exact=True)
        assert hit is not None
        self.assertEqual(hit.text, "奇物百貨")

    def test_network_disconnect_modal_zh_tw(self):
        hits = [
            OCRHit("提示", (610, 210, 60, 28)),
            OCRHit("網路異常，請重新登入(2001/4)", (450, 290, 380, 36)),
            OCRHit("退出遊戲", (460, 435, 110, 36)),
            OCRHit("重新連線", (700, 435, 110, 36)),
        ]
        match = classify_network_disconnect_hits(hits)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.kind, "network_disconnect")
        self.assertEqual(match.click_xy, (755, 453))

        # Pure exit-game confirmation modal in zh-TW must still be rejected.
        exit_hits = [
            OCRHit("確定退出遊戲嗎？", (490, 290, 260, 36)),
            OCRHit("取消", (470, 435, 90, 36)),
            OCRHit("確認", (710, 435, 90, 36)),
        ]
        self.assertIsNone(classify_network_disconnect_hits(exit_hits))

    def test_fishing_and_harvest_zh_tw_dialogues_and_toasts(self):
        # Radiant dialogue & regional fish names
        self.assertTrue(is_radiant_catch_text(("煥發了新光彩！",)))
        radiant = extract_catch_info(
            ("煥發了新光彩！", "釣到了尾巴亮黃色的日光燈魚的煥彩個體！"),
            dialogue_only=True,
        )
        self.assertTrue(radiant.is_radiant)
        self.assertEqual(radiant.name, "红绿灯鱼")
        self.assertEqual(lookup_species_rarity("日光燈魚"), "purple")
        self.assertEqual(normalize_fish_lookup_name("褐鱒"), "亚东鲑")

        # Left-side gain toast in zh-TW
        toast = extract_catch_info(("獲得 奇力魚 ×1",))
        self.assertEqual(toast.name, "蓝刀鱼")

        # Shore / insect dialogue in zh-TW
        insect = extract_creature_dialogue_info(("第一次捕到了海倫娜閃蝶！",))
        self.assertIsNotNone(insect)
        assert insect is not None
        self.assertEqual(insect.name, "光明女神闪蝶")
        self.assertEqual(insect.kind, "insect")
        self.assertTrue(insect.is_new)

        # Creature catalog handles both Traditional & Simplified spellings
        self.assertIsNotNone(lookup_creature("酢漿灰蝶"))
        self.assertIsNotNone(lookup_creature("酢浆灰蝶"))
        self.assertIsNotNone(match_known_creature_in_text("捕獲了大王具足蟲"))

        # Blocking overlays in zh-TW
        self.assertEqual(
            _matches_blocking_overlay_texts(("種星月卡每日福利", "點擊空白處領取獎勵")),
            "monthly_card",
        )
        self.assertEqual(
            _matches_blocking_overlay_texts(("奇物百貨", "絡米足跡", "萬象收藏")),
            "phone_menu",
        )
        self.assertEqual(_matches_blocking_overlay_texts(("學會了",)), "guide_confirm")
        self.assertIsNone(_matches_blocking_overlay_texts(("儲值", "點擊空白處繼續")))
        self.assertTrue(_has_summary_text(("好友互動總結",)))
        self.assertTrue(_has_summary_text(("結成摯友",)))

    def test_food_overeat_and_miracle_prompts_zh_tw(self):
        self.assertTrue(is_overeat_confirm_texts(("現在似乎還不是很餓，需要吃飯嗎？",)))
        self.assertTrue(is_overeat_confirm_texts(("無法增加體力",)))
        self.assertTrue(is_miracle_food_confirm_texts(("難得烹飪出奇蹟般的美味，確認食用嗎？",)))
        hit = _find_miracle_confirm_hit(
            [
                OCRHit("難得烹飪出奇蹟般的美味，確認食用嗎？", (400, 300, 420, 40)),
                OCRHit("確定", (700, 420, 90, 38)),
            ]
        )
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.text, "確定")

    def test_pickup_dialogue_npc_and_phone_ui_zh_tw(self):
        detector = PickupDetector(exact_labels=("拾取", "采摘", "打开"))
        self.assertTrue(detector.is_whitelisted("採摘"))
        self.assertTrue(detector.is_whitelisted("打開"))
        self.assertFalse(detector.is_whitelisted("打開冰箱"))

        self.assertIsNotNone(
            match_dialogue_choice_blacklist(("去星空街市",), DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
        )
        self.assertIsNotNone(
            match_dialogue_choice_blacklist(("送份禮物",), DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
        )
        self.assertIsNotNone(
            match_dialogue_choice_blacklist(("沒什麼事",), DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
        )

        self.assertTrue(resident_name_matches_text("多傑朗", "多杰朗"))
        self.assertTrue(resident_name_matches_text("雲果", "云果"))
        self.assertEqual(_compact_text("找你閒聊"), "找你闲聊")
        self.assertTrue(_is_chat_text("找你聊天。"))
        self.assertTrue(_is_submenu_text("有事找你"))
        self.assertTrue(_is_exit_text("沒什麼事"))

        self.assertEqual(classify_daily_mission("釣魚生涯"), "D")
        self.assertEqual(route_for_daily_mission("攝影達人"), "quick_photo")

        rt = _StubRuntime(
            [
                OCRHit("奇物百貨", (120, 200, 80, 30)),
                OCRHit("絡米足跡", (220, 200, 80, 30)),
                OCRHit("活動中心", (320, 200, 80, 30)),
            ]
        )
        self.assertTrue(GameUI(rt).is_phone_open(np.zeros((720, 1280, 3), np.uint8)))

    def test_recipes_crops_shop_redeem_visit_and_album_zh_tw(self):
        # Recipes & crops official zh-TW regional names
        self.assertEqual(normalize_zh_recipe_name("雲朵小餅乾"), "云朵小饼干")
        self.assertEqual(normalize_zh_recipe_name("卡拉紅醬燉肉"), "卡拉红汁炖肉")
        self.assertEqual(normalize_zh_recipe_name("馬鈴薯"), "土豆")
        self.assertEqual(normalize_zh_recipe_name("鳳梨"), "菠萝")
        self.assertEqual(normalize_zh_recipe_name("高麗菜"), "卷心菜")
        self.assertEqual(normalize_zh_recipe_name("小黃瓜"), "黄瓜")
        self.assertEqual(recipe_key("夢幻流心鳳梨塔"), recipe_key("梦幻流心菠萝挞"))
        self.assertEqual(recipe_key("退出自由烹飪"), "退出自由烹饪")
        self.assertEqual(recipe_key("烹飪能力"), "烹饪能力")

        # Crop market ratio extraction with zh-TW crop name
        crop_hits = [
            OCRHit("馬鈴薯", (200, 300, 80, 30)),
            OCRHit("+80%", (320, 300, 60, 30)),
        ]
        self.assertEqual(_extract_ratio_near_crop(crop_hits, "土豆"), 180)

        # Shop modal labels
        self.assertEqual(_clean_ocr_label("購買"), "购买")
        self.assertIn(_clean_ocr_label("肉"), ITEM_EXACT_NAMES["meat"])

        # Redeem code classification
        self.assertEqual(classify_redeem_message("兌換成功！請前往飛件箱領取"), "redeemed")
        self.assertEqual(classify_redeem_message("該兌換碼已過期或失效"), "invalid")
        self.assertEqual(classify_redeem_message("網路連線逾時，請稍後重試"), "transient")

        # Visit status & skip prompt
        labels = [
            ("對方已關閉訪問權限", OCRHit("對方已關閉訪問權限", (460, 150, 260, 32))),
        ]
        self.assertEqual(visit_rejection(visit_status_text(labels)), "对方已关闭访问权限")
        self.assertEqual(star_visit_rejection("星旅碼無效"), "星空码无效或已过期")
        skip_labels = [
            ("Esc", OCRHit("Esc", (1120, 20, 40, 24))),
            ("跳過", OCRHit("跳過", (1175, 20, 50, 24))),
        ]
        self.assertTrue(has_visit_skip_prompt(skip_labels))

        # Names in the album scan
        self.assertEqual(canonical_name("fish", "日光燈魚"), "红绿灯鱼")
        self.assertEqual(canonical_name("dishes", "雲朵小餅乾"), "云朵小饼干")
        self.assertEqual(canonical_name("crop", "馬鈴薯"), "土豆")

    def test_wait_redeem_submit_ready_zh_tw(self):
        class _RedeemRuntime:
            stopped = False

            def __init__(self, frames_hits: list[list[OCRHit]]):
                self._frames_hits = list(frames_hits)
                self.captures = 0
                self.sleeps: list[float] = []

            def capture(self):
                self.captures += 1
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr(self, *, roi=(0, 0, 1280, 720), frame=None):
                del roi, frame
                idx = min(self.captures - 1, len(self._frames_hits) - 1)
                return self._frames_hits[idx]

            def sleep(self, seconds: float):
                self.sleeps.append(seconds)

        rt = _RedeemRuntime(
            [
                [OCRHit("兌換(4s)", (580, 420, 120, 40))],
                [OCRHit("兌換", (580, 420, 120, 40))],
            ]
        )
        self.assertTrue(_wait_redeem_submit_ready(rt, timeout=7.5))
        self.assertEqual(rt.captures, 2)
        self.assertEqual(len(rt.sleeps), 1)

    def test_recipe_survey_zh_tw_picker_and_card(self):
        # 1. Dedicated exploration picker in zh-TW (`探索菜餚`)
        def _read_picker_roi(roi):
            if roi == PICKER_LABEL_ROI:
                return "探索菜餚"
            if roi == PICKER_NAME_ROI:
                return "夢幻流心鳳梨塔"
            return ""

        self.assertEqual(read_exploration_picker(_read_picker_roi), "夢幻流心鳳梨塔")

        # 2. `read_card` recognizes both Traditional `探索菜餚` picker and `切換至自由烹飪` mastered card.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        vision = SimpleNamespace(
            detect_explore_button=lambda _f: None,
            detect_cook_button=lambda _f: True,
        )

        # Picker path (`探索菜餚`)
        picker_texts = iter(["探索菜餚", "雲朵小餅乾"])
        self.assertEqual(
            read_card(frame, vision, lambda _crop: next(picker_texts)),
            ("雲朵小餅乾", "待探索"),
        )

        # Mastered recipe card path (`切換至自由烹飪`)
        mastered_texts = iter(["", "切換至自由烹飪", "卡拉紅醬燉肉"])
        self.assertEqual(
            read_card(frame, vision, lambda _crop: next(mastered_texts)),
            ("卡拉紅醬燉肉", "已掌握"),
        )

    def test_inspect_ui_action_detects_zh_tw_phone_apps(self):
        zh_tw_phone_hits = [
            OCRHit("奇物百貨", (120, 200, 80, 30)),
            OCRHit("絡米足跡", (220, 200, 80, 30)),
            OCRHit("活動中心", (320, 200, 80, 30)),
            OCRHit("星訂單", (420, 200, 80, 30)),
            OCRHit("備忘錄", (520, 200, 80, 30)),
        ]
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        class _FakeInspectRuntime(_StubRuntime):
            def __init__(self, hits: list[OCRHit]):
                super().__init__(hits)
                self.context = Mock()
                self.context.run_recognition.return_value = None
                self.ui = GameUI(self)
                self.logs: list[str] = []

            def capture(self):
                return frame

            def log(self, text: str, *, detail: bool = False):
                del detail
                self.logs.append(text)

        fake_rt = _FakeInspectRuntime(zh_tw_phone_hits)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with (
                patch("obsyc.agent.action.daily_tasks.Executors", return_value=fake_rt),
                patch("obsyc.agent.action.daily_tasks.data_directory", return_value=data_dir),
                patch("obsyc.agent.action.daily_tasks.save_image", side_effect=lambda p, _img, **_kw: p),
            ):
                argv = SimpleNamespace(
                    node_name="InspectUI",
                    custom_action_param='{"save_snapshot": true, "tag": "zh_tw"}',
                )
                self.assertTrue(InspectUIAction.run.__wrapped__(InspectUIAction(), Mock(), argv))

            dumps = list((data_dir / "debug" / "calibration").glob("*-zh_tw.json"))
            self.assertEqual(len(dumps), 1)
            payload = json.loads(dumps[0].read_text(encoding="utf-8"))
            self.assertTrue(payload["is_phone_open"])
            self.assertEqual(
                set(payload["detected_phone_apps"]),
                {"curio_shop", "lemi_footprints", "activity_center", "star_express", "memo"},
            )
            # Raw Traditional Chinese texts must remain intact in ocr_hits for calibration diagnostics.
            self.assertEqual([h["text"] for h in payload["ocr_hits"]], [h.text for h in zh_tw_phone_hits])


if __name__ == "__main__":
    unittest.main()
