import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np

from obsyc.agent.action import auto_recovery
from obsyc.agent.action.auto_recovery import open_recovery_friend_list, request_recovery_planet_visit
from obsyc.agent.daily.runtime import FULL_ROI, OCRHit, Runtime
from obsyc.agent.navigation.controller import LinuxForegroundInput, NavigationError


class AutoRecoveryPhoneTests(TestCase):
    friends_tab = OCRHit("星空好友", (298, 32, 80, 20))
    interact = OCRHit("互动", (1140, 654, 42, 20))
    visit = OCRHit("拜访星球", (1080, 470, 75, 20))
    warning = OCRHit("该星球正在建设中暂时无法拜访。", (442, 172, 395, 24))
    phone_grid = [
        OCRHit("活动中心", (316, 252, 70, 18)),
        OCRHit("星湾", (418, 362, 42, 19)),
    ]
    friend = OCRHit("友呼", (331, 362, 32, 20))

    arrived = OCRHit("Esc 跳过", (1120, 26, 115, 24))

    def _start_rows(self):
        # Already at the top: two stationary drags with two stable snapshots each.
        return self._page(0) * 6 + [[self.friends_tab], [OCRHit("好友0", (124, 120, 70, 20))]]

    def make_runtime(self, frames):
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        self.enterContext(patch.object(auto_recovery.task_time, "monotonic", lambda: now))
        state = SimpleNamespace(selected=None)

        def click(x, y, **kwargs):
            if x == 200:
                state.selected = y
            return True

        def capture():
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            if state.selected is not None:
                y = state.selected
                frame[y-10:y+10, 23:35] = (20, 200, 245)
            return frame

        def swipe(*args, **kwargs):
            state.selected = None
            return True

        looks = iter(frames)

        def ocr(*, roi, **_):
            x, y, w, h = roi
            return [hit for hit in next(looks) if x <= hit.center[0] < x + w and y <= hit.center[1] < y + h]

        return SimpleNamespace(
            stopped=False, capture=Mock(side_effect=capture), ocr=Mock(side_effect=ocr),
            press_key=Mock(return_value=True), click=Mock(side_effect=click), swipe=Mock(side_effect=swipe),
            sleep=Mock(side_effect=sleep), log=Mock(),
            ui=SimpleNamespace(is_main_hud=Mock(return_value=False)),
            hold_key=Mock(return_value=True), controller=object(),
        )

    def test_fishing_deadline_expires_while_waiting_for_a_visit(self):
        runtime = self.make_runtime([
            [self.friends_tab], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit], [],
        ])
        expired = lambda: auto_recovery.task_time.monotonic() >= 0.6
        self.assertFalse(auto_recovery.recover_position(runtime, expired=expired))
        runtime.press_key.assert_not_called()
        runtime.hold_key.assert_not_called()
        self.assertEqual(runtime.click.call_count, 4)

    def test_expiry_during_input_does_not_report_a_failed_recovery(self):
        runtime = self.make_runtime([[]])
        runtime.ui.is_main_hud.return_value = True
        runtime.press_key.return_value = False
        self.assertFalse(open_recovery_friend_list(runtime, expired=lambda: runtime.press_key.called))
        runtime.press_key.assert_called_once()
        runtime.log.assert_not_called()

    def test_opens_phone_with_escape_then_clicks_above_the_ocr_label(self):
        runtime = self.make_runtime([[], self.phone_grid + [self.friend]])
        runtime.ui.is_main_hud.return_value = True
        self.assertTrue(open_recovery_friend_list(runtime))
        runtime.press_key.assert_called_once_with("Esc", post_delay=0.65)
        runtime.click.assert_called_once_with(347, 324, post_delay=0.65)

    def test_already_open_phone_is_not_closed_by_escape(self):
        runtime = self.make_runtime([self.phone_grid + [OCRHit("友 呼", self.friend.box)]])
        self.assertTrue(open_recovery_friend_list(runtime))
        runtime.press_key.assert_not_called()
        runtime.click.assert_called_once_with(347, 324, post_delay=0.65)

    def test_restarts_from_open_friends_panel_without_toggling_it_closed(self):
        runtime = self.make_runtime([
            [self.friends_tab], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit], [self.arrived],
        ])
        self.assertTrue(request_recovery_planet_visit(runtime))
        # The only Esc is the arrival intro skip, not another phone open.
        runtime.press_key.assert_called_once_with("Esc", post_delay=0.65)
        runtime.ui.is_main_hud.assert_not_called()
        self.assertEqual(runtime.click.call_args_list, [
            call(338, 42, post_delay=0.65), call(200, 135, post_delay=0.65), call(1161, 664, post_delay=0.65),
            call(1117, 480, post_delay=0.0),
        ])
        self.assertIn(call("自动复位：友呼已打开，直接继续。"), runtime.log.call_args_list)

    def test_retry_only_the_missed_tab_click_before_visiting(self):
        runtime = self.make_runtime([[self.friends_tab]] * 4 + self._start_rows()
                                    + [[self.interact], [self.visit], [self.arrived]])
        capture = runtime.capture.side_effect

        def switching():
            frame = capture()
            x = 66 if runtime.click.call_count < 2 else 268
            frame[25:55, x:x+144] = (80, 190, 235)
            return frame

        runtime.capture.side_effect = switching
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual([c.args for c in runtime.click.call_args_list],
                         [(338, 42), (338, 42), (200, 135), (1161, 664), (1117, 480)])
        self.assertEqual(runtime.swipe.call_count, 2)

    def test_stuck_visitor_tab_never_scrolls_or_visits(self):
        runtime = self.make_runtime([[self.friends_tab]] * 12)
        frame = runtime.capture()
        frame[25:55, 66:210] = (80, 190, 235)
        runtime.capture.side_effect = None
        runtime.capture.return_value = frame
        self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_args_list, [call(338, 42, post_delay=0.65)] * 3)
        runtime.swipe.assert_not_called()
        self.assertIn("未确认切到", runtime.log.call_args.args[0])

    def test_slow_list_waits_without_clicking_the_tab_again(self):
        runtime = self.make_runtime([[self.friends_tab]] * 2 + [[self.friends_tab], []] * 2
                                    + self._start_rows() + [[self.interact], [self.visit], [self.arrived]])
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_count, 4)

    def test_deadline_while_waiting_for_cards_prevents_further_input(self):
        runtime = self.make_runtime([[self.friends_tab]] * 3 + [[]])
        self.assertFalse(request_recovery_planet_visit(runtime, expired=lambda: runtime.sleep.called))
        runtime.click.assert_called_once()
        runtime.swipe.assert_not_called()
        self.assertNotIn("未发送拜访请求", runtime.log.call_args.args[0])

    def test_unknown_starting_ui_does_not_send_escape(self):
        runtime = self.make_runtime([[OCRHit("星空好友", (300, 300, 80, 20))]])
        self.assertFalse(open_recovery_friend_list(runtime))
        runtime.press_key.assert_not_called()
        runtime.click.assert_not_called()

    def test_does_not_click_unconfirmed_phone_or_ambiguous_labels(self):
        for hits in (
            [self.friend],
            self.phone_grid + [self.friend, OCRHit("友呼", (400, 362, 32, 20))],
            self.phone_grid + [OCRHit("友邻", self.friend.box)],
            self.phone_grid + [OCRHit("寻找友邻", self.friend.box)],
            self.phone_grid + [OCRHit("友呼", (700, 362, 32, 20))],
        ):
            with self.subTest(hits=hits):
                runtime = self.make_runtime([hits] * 7)
                self.assertFalse(open_recovery_friend_list(runtime))
                runtime.click.assert_not_called()

    def test_stop_during_ocr_never_sends_input(self):
        runtime = self.make_runtime([])

        def stop(**_):
            runtime.stopped = True
            return self.phone_grid + [self.friend]

        runtime.ocr.side_effect = stop
        self.assertFalse(open_recovery_friend_list(runtime))
        runtime.press_key.assert_not_called()
        runtime.click.assert_not_called()

    def test_requests_visit_through_the_three_labels_in_order(self):
        runtime = self.make_runtime([
            [], self.phone_grid + [self.friend], [],
            [OCRHit("星空好友", (298, 32, 80, 20))], *self._start_rows(),
            [OCRHit("好友互动", (1150, 146, 72, 20)), OCRHit("互动", (1140, 654, 42, 20))],
            [OCRHit("去找好友", (1080, 575, 75, 20)), OCRHit("拜访星球", (1080, 470, 75, 20))],
            [], [self.arrived],
        ])
        runtime.ui.is_main_hud.return_value = True
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_args_list, [
            call(347, 324, post_delay=0.65),
            call(338, 42, post_delay=0.65), call(200, 135, post_delay=0.65),
            call(1161, 664, post_delay=0.65),
            call(1117, 480, post_delay=0.0),
        ])

    def test_does_not_advance_when_interact_is_missing_or_outside_its_region(self):
        invalid = [OCRHit("好友互动", (1150, 146, 72, 20)), OCRHit("互动", (560, 654, 42, 20))]
        runtime = self.make_runtime([
            self.phone_grid + [self.friend],
            [OCRHit("星空好友", (298, 32, 80, 20))], *self._start_rows(),
        ] + [invalid] * 6)
        self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_args_list, [
            call(347, 324, post_delay=0.65), call(338, 42, post_delay=0.65), call(200, 135, post_delay=0.65),
        ])
        self.assertIn("未识别到唯一的「互动」", runtime.log.call_args.args[0])


    def test_version_mismatch_waits_for_toast_to_clear_then_visits_next_friend(self):
        warning = OCRHit("联机玩家客户端版本不一致，无法进行多人游戏", (420, 171, 440, 25))
        runtime = self.make_runtime([
            [self.friends_tab], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [OCRHit("联机玩家客户端版本不一致，", (420, 171, 230, 25)),
             OCRHit("无法进行多人游戏", (652, 171, 175, 25))],
            [warning], [], [self.friends_tab], [OCRHit("第二位好友", (124, 199, 70, 20))],
            [self.interact], [self.visit], [self.arrived],
        ])
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_args_list, [
            call(338, 42, post_delay=0.65), call(200, 135, post_delay=0.65), call(1161, 664, post_delay=0.65),
            call(1117, 480, post_delay=0.0), call(200, 229, post_delay=0.65),
            call(1161, 664, post_delay=0.65), call(1117, 480, post_delay=0.0),
        ])

    def test_delayed_warning_retries_next_friend_after_old_toast_clears(self):
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [], [OCRHit("该星球正在建设中，", (440, 171, 190, 25)),
                 OCRHit("暂时无法拜访。", (632, 171, 160, 25))],
            [self.warning], [], [self.friends_tab], [OCRHit("第二位好友", (124, 199, 70, 20))],
            [self.interact], [self.visit], [self.arrived],
        ])
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_args_list, [
            call(347, 324, post_delay=0.65), call(338, 42, post_delay=0.65), call(200, 135, post_delay=0.65),
            call(1161, 664, post_delay=0.65), call(1117, 480, post_delay=0.0),
            call(200, 229, post_delay=0.65),
            call(1161, 664, post_delay=0.65), call(1117, 480, post_delay=0.0),
        ])
        self.assertEqual(runtime.ocr.call_args.kwargs["roi"], FULL_ROI)

    def test_does_not_click_an_empty_second_row_after_rejection(self):
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [self.warning], [], [self.friends_tab], [],
        ])
        self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_count, 5)
        self.assertIn("无法确认下一个可见好友", runtime.log.call_args.args[0])

    def test_stale_warning_times_out_without_clicking_the_next_friend(self):
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            *([[self.warning]] * 15),
        ])
        self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.click.call_count, 5)
        self.assertIn("提示持续未消失", runtime.log.call_args.args[0])

    def test_rewind_from_saved_offset_selects_first_card_before_visiting(self):
        frames = [[self.friends_tab], [self.friends_tab]]
        frames += self._page(373) + self._page(104) * 2 + self._page(104) + self._page(0) * 2
        frames += self._start_rows() + [[self.interact], [self.visit], [self.arrived]]
        runtime = self.make_runtime(frames)
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.swipe.call_count, 4)
        self.assertTrue(all(c.args[1] < c.args[3] for c in runtime.swipe.call_args_list))
        self.assertEqual(runtime.click.call_args_list[1], call(200, 135, post_delay=0.65))

    def test_pinned_notice_offsets_five_cards_and_scrolls_before_the_sixth(self):
        # Real list ROI clips the first characters of the banner. The sixth
        # card is only partially visible at y=655 before the first down-scroll.
        notice = OCRHit("支将在友呼列表中置顶显示", (115, 96, 206, 20))
        top = self._page(-50)
        top[1].insert(0, notice)
        frames = [[self.friends_tab], [self.friends_tab]] + top * 6
        for i in range(5):
            frames.extend([[self.friends_tab], [OCRHit(f"好友{i}", (124, 165 + i * 94, 70, 20))],
                           [self.interact], [self.visit], [self.warning], []])
        frames += top + self._page(232) * 2
        frames.extend([[self.friends_tab], [OCRHit("好友5", (124, 353, 70, 20))],
                       [self.interact], [self.visit], [self.arrived]])
        runtime = self.make_runtime(frames)
        self.assertTrue(request_recovery_planet_visit(runtime))
        self.assertEqual([c.args[1] for c in runtime.click.call_args_list if c.args[0] == 200],
                         [185, 279, 373, 467, 561, 373])
        self.assertEqual(runtime.swipe.call_count, 3)

    def test_notice_alone_is_neither_a_card_nor_a_scroll_anchor(self):
        notice = OCRHit("反将在友呼列表中置顶显示", (115, 97, 225, 17))
        runtime = self.make_runtime([[self.friends_tab], [notice]])
        self.assertFalse(auto_recovery._click_friend_card(runtime, 135))
        runtime.click.assert_not_called()
        self.assertIsNone(auto_recovery._page_shift([(notice.text, 105)], [(notice.text, 105)]))
        runtime = self.make_runtime([[self.friends_tab]] * 2 + [[self.friends_tab], [notice]] * 8)
        self.assertFalse(request_recovery_planet_visit(runtime))
        runtime.swipe.assert_not_called()
        runtime.click.assert_called_once_with(338, 42, post_delay=0.65)

    def test_failed_rewind_never_selects_or_visits(self):
        for case in ("failed", "expired", "limit"):
            with self.subTest(case=case), patch.object(auto_recovery, "_MAX_FRIEND_SCROLLS", 1):
                runtime = self.make_runtime([[self.friends_tab], [self.friends_tab]] + self._page(0) * 3)
                runtime.swipe.side_effect = None
                runtime.swipe.return_value = case != "failed"
                expired = lambda: case == "expired" and runtime.swipe.called
                self.assertFalse(request_recovery_planet_visit(runtime, expired=expired))
                self.assertEqual(runtime.click.call_count, 1)

    def test_card_confirmation_retries_only_the_card(self):
        for retry_ok in (True, False):
            with self.subTest(retry_ok=retry_ok):
                frames = [[self.friends_tab], [self.friends_tab]] + self._start_rows()
                frames += [[self.friends_tab], [OCRHit("好友0", (124, 120, 70, 20))]]
                if retry_ok:
                    frames += [[self.interact], [self.visit], [self.arrived]]
                runtime = self.make_runtime(frames)
                with patch.object(auto_recovery, "_selected_y", side_effect=[229] * 3 + ([135] if retry_ok else [None] * 3)):
                    self.assertEqual(request_recovery_planet_visit(runtime), retry_ok)
                self.assertEqual(sum(c.args[0] == 200 for c in runtime.click.call_args_list), 2)
                self.assertEqual(sum(c.args[0] == 1117 for c in runtime.click.call_args_list), int(retry_ok))

    def test_selection_marker_and_both_card_colors(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for color in [(207, 226, 228), (184, 175, 107)]:
            frame[309:387, 130:325] = color
            self.assertEqual(auto_recovery._selected_y(frame), 348)
        frame[421:441, 23:36] = (20, 200, 245)
        self.assertEqual(auto_recovery._selected_y(frame), 431)
        frame[338:358, 23:36] = (20, 200, 245)
        self.assertIsNone(auto_recovery._selected_y(frame))

    def test_row_ocr_disagreement_rechecks_stable_page(self):
        runtime = self.make_runtime([[self.friends_tab], [OCRHit("不同切分", (124, 307, 75, 20))]] + self._page(0))
        self.assertEqual(auto_recovery._select_visible_friend(runtime, 323, [("好友2", 315)], lambda: False), 323)

    def _full_rejected_page(self):
        frames = [self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows()]
        for i, y in enumerate(auto_recovery._FRIEND_CARD_CENTERS_Y):
            if i:
                frames.extend([[self.friends_tab], [OCRHit(f"好友{i}", (124, y - 15, 70, 20))]])
            frames.extend([[self.interact], [self.visit], [self.warning], []])
        return frames

    def _page(self, shift):
        hits = [OCRHit(f"好友{i}", (124, 120 + 94 * i - shift, 70, 20)) for i in range(20)]
        return [[self.friends_tab], hits + [OCRHit("好友申请", (124, 662, 90, 20))]]

    def test_scroll_overlap_selects_only_new_rows_even_on_partial_last_page(self):
        for shift in (94, 245, 282):
            with self.subTest(shift=shift):
                frames = self._full_rejected_page() + self._page(0) + self._page(shift) * 2
                frames.extend([[self.friends_tab], [OCRHit("好友6", (124, 684 - shift, 70, 20))],
                               [self.interact], [self.visit], [self.arrived]])
                runtime = self.make_runtime(frames)
                self.assertTrue(request_recovery_planet_visit(runtime))
                self.assertEqual(runtime.swipe.call_count, 3)
                self.assertEqual([c.args[1] for c in runtime.click.call_args_list if c.args[0] == 200],
                                 [135, 229, 323, 417, 511, 605, 699 - shift])

    def test_six_rejections_end_without_clicking_friend_requests(self):
        runtime = self.make_runtime(self._full_rejected_page() + self._page(0) * 3)
        self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.swipe.call_count, 3)
        self.assertEqual([c.args[1] for c in runtime.click.call_args_list if c.args[0] == 200],
                         [135, 229, 323, 417, 511, 605])
        self.assertIn("所有可见好友", runtime.log.call_args.args[0])

    def test_scroll_aborts_on_failed_input_unknown_overlap_or_expiry(self):
        for case in ("failed", "ambiguous", "expired", "stopped", "changed"):
            with self.subTest(case=case):
                frames = self._full_rejected_page() + self._page(0)
                if case == "ambiguous":
                    frames += self._page(660) * 4
                if case == "changed":
                    frames += self._page(282) * 2 + [[self.friends_tab], [OCRHit("其他好友", (124, 402, 70, 20))]] + self._page(0)
                runtime = self.make_runtime(frames)
                if case in ("stopped", "failed"):
                    def swipe(x, y, x2, y2, **kwargs):
                        if y < y2:
                            return True
                        runtime.stopped = case == "stopped"
                        return case != "failed"
                    runtime.swipe.side_effect = swipe
                expired = lambda: case == "expired" and runtime.swipe.call_count == 3
                self.assertFalse(request_recovery_planet_visit(runtime, expired=expired))
                self.assertEqual(runtime.swipe.call_count, 3)
                self.assertEqual(sum(c.args[0] == 200 for c in runtime.click.call_args_list), 6)

    def test_scroll_corrects_ocr_drift_using_previous_selection_or_stops_on_conflict(self):
        for previous in (326, 229):
            with self.subTest(previous=previous):
                frames = self._full_rejected_page() + self._page(0) + self._page(269) * 2
                frames += [[self.friends_tab], [OCRHit("好友6", (124, 415, 70, 20))],
                           [self.interact], [self.visit], [self.arrived]]
                runtime = self.make_runtime(frames)
                highlights = [135, 229, 323, 417, 511, 605, previous, 420]
                with patch.object(auto_recovery, "_selected_y", side_effect=highlights):
                    self.assertEqual(request_recovery_planet_visit(runtime), previous == 326)
                self.assertEqual(sum(c.args[0] == 1117 for c in runtime.click.call_args_list),
                                 7 if previous == 326 else 6)
                if previous == 326:
                    self.assertIn(call(200, 420, post_delay=0.65), runtime.click.call_args_list)

    def test_multiple_scrolls_and_visit_limit(self):
        frames = self._full_rejected_page()
        for offset in (0, 282):
            frames += self._page(offset) + self._page(offset + 282) * 2
            for i in range(3):
                frames.extend([[self.friends_tab], [OCRHit(f"好友{6 + offset // 94 + i}", (124, 402 + i * 94, 70, 20))],
                               [self.interact], [self.visit], [self.warning], []])
        runtime = self.make_runtime(frames)
        with patch.object(auto_recovery, "_MAX_VISIT_ATTEMPTS", 10):
            self.assertFalse(request_recovery_planet_visit(runtime))
        self.assertEqual(runtime.swipe.call_count, 4)
        self.assertEqual(sum(c.args[0] == 1117 for c in runtime.click.call_args_list), 10)
        self.assertIn("次数上限", runtime.log.call_args.args[0])

    def test_request_pending_waits_for_busy_or_permissions_then_tries_next_friend(self):
        request_sent = OCRHit("访问请求已发出", (500, 174, 220, 24))
        for rejection in (
            [OCRHit("目标星球主人某位好友正忙，", (430, 172, 260, 24)),
             OCRHit("没有回应拜访请求。", (690, 172, 180, 24))],
            [OCRHit("对方已关闭访问权限", (505, 172, 235, 24))],
        ):
            with self.subTest(rejection=rejection):
                runtime = self.make_runtime([
                    self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
                    [request_sent], *([[]] * 12), rejection, [],
                    [self.friends_tab], [OCRHit("第二位好友", (124, 199, 70, 20))],
                    [self.interact], [self.visit],
                    [OCRHit("Esc", (1120, 22, 36, 24)), OCRHit("跳过", (1164, 24, 48, 24))],
                ])
                self.assertTrue(request_recovery_planet_visit(runtime))
                runtime.press_key.assert_called_once_with("Esc", post_delay=0.65)
                self.assertEqual(runtime.click.call_args_list[5], call(200, 229, post_delay=0.65))
                self.assertTrue(any("正在等待回应" in c.args[0] for c in runtime.log.call_args_list))

    def test_requests_without_arrival_confirmation_time_out_without_sending_again(self):
        request_sent = OCRHit("访问请求已发出", (500, 174, 220, 24))
        unrelated = [
            OCRHit("Esc 跳过", (240, 26, 100, 24)),
            OCRHit("跳过", (1164, 24, 48, 24)),
            OCRHit("Esc", (1120, 138, 36, 24)),
        ]
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [request_sent], *([unrelated] * 12),
        ])
        with patch.object(auto_recovery, "_VISIT_RESULT_TIMEOUT_S", 3.0):
            self.assertFalse(request_recovery_planet_visit(runtime))
        runtime.press_key.assert_not_called()
        self.assertEqual(runtime.click.call_count, 5)
        self.assertIn("等待拜访结果超时", runtime.log.call_args.args[0])

    def test_task_moves_only_after_two_ready_frames_and_a_stable_second(self):
        question = OCRHit("确认回家吗？", (585, 326, 98, 18))
        confirm = OCRHit("确认", (746, 438, 44, 21))
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [self.arrived], [confirm], [question, confirm],
            [question], [], [],
            *([[]] * 4),  # Four stable home frames over 1.05 seconds.
        ])
        self.enterContext(patch.object(auto_recovery, "return_home_icon", side_effect=[
            None, (798, 41), (798, 41), None, None, None, None, None,
        ]))
        # Still on the friend's planet, then one false-positive frame, then loading.
        runtime.ui.is_main_hud.side_effect = [True, True, True, False, True, True, True, True]
        inputs = Mock()
        inputs.attach_mock(runtime.press_key, "press_key")
        inputs.attach_mock(runtime.click, "click")
        inputs.attach_mock(runtime.ui.is_main_hud, "is_main_hud")
        inputs.attach_mock(runtime.hold_key, "hold_key")
        with patch.object(auto_recovery, "Runtime", return_value=runtime):
            action = auto_recovery.AutoRecoveryAction()
            self.assertTrue(action.run.__wrapped__(action, None, None))
        self.assertEqual([c[0] for c in inputs.mock_calls[-15:]], [
            "press_key", "click", "click", *(["is_main_hud"] * 8), *(["hold_key"] * 4),
        ])
        self.assertEqual(inputs.mock_calls[-15:-12], [
            call.press_key("Esc", post_delay=0.65),
            call.click(798, 41, post_delay=0.65, hold_alt=True),
            call.click(768, 448, post_delay=0.65, hold_alt=False),
        ])
        self.assertEqual(runtime.hold_key.call_args_list, [
            call("backward", 2.0), call("right", 0.7), call("backward", 2.5), call("right", 2.0),
        ])
        self.assertIn("已完成回家后的移动", runtime.log.call_args.args[0])

    def test_only_fishing_walks_forward_and_turns_after_recovery(self):
        for fishing in (False, True):
            runtime = self.make_runtime([])
            with (
                patch.object(auto_recovery, "request_recovery_planet_visit", return_value=True),
                patch.object(auto_recovery, "return_to_own_planet", return_value=True),
                patch.object(auto_recovery, "relative_camera", return_value=True) as camera,
            ):
                self.assertTrue(auto_recovery.recover_position(runtime, for_fishing=fishing))
            self.assertEqual(runtime.hold_key.call_count, 5 if fishing else 4)
            if fishing:
                runtime.hold_key.assert_called_with("forward", 1.0)
            self.assertEqual(camera.call_args_list, [call(runtime.controller, 240, 0)] * (3 if fishing else 0))

    def test_no_turn_when_forward_step_fails_or_deadline_expires(self):
        for moved in (False, True):
            runtime = self.make_runtime([])
            runtime.hold_key.return_value = moved
            with patch.object(auto_recovery, "relative_camera") as camera:
                self.assertFalse(auto_recovery._face_coast(runtime, lambda: runtime.hold_key.called))
                runtime.hold_key.assert_called_once()
                camera.assert_not_called()

    def test_turn_stops_on_camera_failure_or_task_stop(self):
        for success in (False, True):
            runtime = self.make_runtime([])
            runtime.sleep.side_effect = lambda _: setattr(runtime, "stopped", True)
            with patch.object(auto_recovery, "relative_camera", return_value=success) as camera:
                self.assertFalse(auto_recovery._face_coast(runtime, lambda: False))
                camera.assert_called_once_with(runtime.controller, 240, 0)

    def test_mac_home_requires_both_hud_icons(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for path, x, y in (("ui/multiplayer_entry.png", 100, 16), ("fishing/tool_tab.png", 1190, 580)):
            self.assertFalse(auto_recovery._mac_world_hud(frame))
            icon = auto_recovery.load_resource_bgr(path)
            h, w = icon.shape[:2]
            frame[y:y+h, x:x+w] = icon
        self.assertTrue(auto_recovery._mac_world_hud(frame))
        runtime = self.make_runtime([[]] * 24)
        runtime.capture.side_effect = lambda: frame
        runtime.controller = Mock(spec=auto_recovery.MacController)
        self.assertTrue(auto_recovery._wait_for_home_loaded(runtime))
        self.assertGreaterEqual(runtime.capture.call_count, 3)

    def test_mac_home_icons_do_not_override_return_button(self):
        runtime = self.make_runtime([[]] * 12)
        self.enterContext(patch.object(auto_recovery, "return_home_icon", return_value=(798, 41)))
        runtime.controller = Mock(spec=auto_recovery.MacController)
        with patch.object(auto_recovery, "_mac_world_hud", return_value=True), patch.object(auto_recovery, "_HOME_LOAD_TIMEOUT_S", 2):
            self.assertFalse(auto_recovery._wait_for_home_loaded(runtime))

    def test_task_does_not_move_if_home_never_finishes_loading(self):
        question = OCRHit("确认回家吗？", (585, 326, 98, 18))
        confirm = OCRHit("确认", (746, 438, 44, 21))
        runtime = self.make_runtime([
            self.phone_grid + [self.friend], [self.friends_tab], *self._start_rows(), [self.interact], [self.visit],
            [self.arrived], [question, confirm],
        ])
        self.enterContext(patch.object(auto_recovery, "return_home_icon", return_value=(798, 41)))
        with patch.object(auto_recovery, "Runtime", return_value=runtime),              patch.object(auto_recovery, "_HOME_LOAD_TIMEOUT_S", 1.0):
            action = auto_recovery.AutoRecoveryAction()
            self.assertFalse(action.run.__wrapped__(action, None, None))
        runtime.hold_key.assert_not_called()
        self.assertIn("未确认回家加载完成", runtime.log.call_args.args[0])

    def test_star_code_recovery_visits_before_return_and_custom_movement(self):
        runtime = self.make_runtime([])
        argv = SimpleNamespace(custom_action_param=json.dumps({
            "use_star_code": True, "star_code": " abcd1234 ", "movements": [["left", "1.25"]],
        }))
        events = Mock()
        with (
            patch.object(auto_recovery, "Runtime", return_value=runtime),
            patch.object(auto_recovery.sys, "platform", "win32"),
            patch.object(auto_recovery, "visit_by_star_code", return_value=True) as visit,
            patch.object(auto_recovery, "request_recovery_planet_visit") as friends,
            patch.object(auto_recovery, "return_to_own_planet", return_value=True) as home,
        ):
            events.attach_mock(visit, "visit")
            events.attach_mock(home, "home")
            events.attach_mock(runtime.hold_key, "move")
            action = auto_recovery.AutoRecoveryAction()
            self.assertTrue(action.run.__wrapped__(action, None, argv))
        friends.assert_not_called()
        self.assertEqual(events.mock_calls, [call.visit(runtime, "ABCD1234"), call.home(runtime), call.move("left", 1.25)])

    def test_star_code_recovery_never_falls_back_on_invalid_or_failed_visit(self):
        for enabled, code, platform, attempts in (
            (True, "", "win32", 0), (True, "12345678", "win32", 0), ("false", "ABCD1234", "win32", 0),
            (True, "ABCD1234", "linux", 0), (True, "ABCD1234", "win32", 1),
            (True, "12345678", "darwin", 0), (True, "ABCD1234", "darwin", 1),
        ):
            runtime = self.make_runtime([])
            argv = SimpleNamespace(custom_action_param=json.dumps({"use_star_code": enabled, "star_code": code}))
            with (
                self.subTest(enabled=enabled, platform=platform, attempts=attempts),
                patch.object(auto_recovery, "Runtime", return_value=runtime),
                patch.object(auto_recovery.sys, "platform", platform),
                patch.object(auto_recovery, "visit_by_star_code", return_value=False) as visit,
                patch.object(auto_recovery, "request_recovery_planet_visit") as friends,
                patch.object(auto_recovery, "return_to_own_planet") as home,
            ):
                action = auto_recovery.AutoRecoveryAction()
                self.assertFalse(action.run.__wrapped__(action, None, argv))
                self.assertEqual(visit.call_count, attempts)
                friends.assert_not_called()
                home.assert_not_called()
                runtime.hold_key.assert_not_called()
                self.assertNotIn("ABCD1234", str(runtime.log.call_args_list))

    def test_disabled_star_code_ignores_saved_destination(self):
        runtime = self.make_runtime([])
        argv = SimpleNamespace(custom_action_param=json.dumps({
            "use_star_code": False, "star_code": "ABCD1234", "custom_movement": False,
        }))
        with (
            patch.object(auto_recovery, "Runtime", return_value=runtime),
            patch.object(auto_recovery, "visit_by_star_code") as visit,
            patch.object(auto_recovery, "request_recovery_planet_visit", return_value=True) as friends,
            patch.object(auto_recovery, "return_to_own_planet", return_value=True),
        ):
            action = auto_recovery.AutoRecoveryAction()
            self.assertTrue(action.run.__wrapped__(action, None, argv))
        friends.assert_called_once_with(runtime)
        visit.assert_not_called()
        runtime.hold_key.assert_not_called()

    def test_custom_route_runs_in_order_after_return_and_skips_disabled_step(self):
        runtime = self.make_runtime([])
        events = Mock()
        events.attach_mock(runtime.hold_key, "hold_key")
        events.attach_mock(runtime.sleep, "sleep")
        steps = [["forward", "1.25"], ["off", "bad"], ["wait", "0.01"],
                 ["left", "30"], ["right", "2"], ["backward", "0.8"]]
        argv = SimpleNamespace(custom_action_param=json.dumps({
            "custom_movement": True, "movements": json.dumps(steps),
        }))
        with (
            patch.object(auto_recovery, "Runtime", return_value=runtime),
            patch.object(auto_recovery, "request_recovery_planet_visit", return_value=True),
            patch.object(auto_recovery, "return_to_own_planet", return_value=True) as home,
        ):
            events.attach_mock(home, "home")
            action = auto_recovery.AutoRecoveryAction()
            self.assertTrue(action.run.__wrapped__(action, None, argv))
        self.assertEqual(events.mock_calls, [
            call.home(runtime), call.hold_key("forward", 1.25), call.sleep(0.01), call.hold_key("left", 30),
            call.hold_key("right", 2), call.hold_key("backward", 0.8),
        ])

    def test_long_movement_holds_once_through_real_foreground_wait(self):
        # Only the physical controller and clock are simulated. The real wait
        # rejects individual intervals longer than eight seconds.
        for duration in (8, 8.01, 16, 30):
            with self.subTest(seconds=duration):
                now = 0.0
                device = Mock(info={"type": "Linux"}, connected=True)
                device.post_key_down.return_value.wait.return_value.succeeded = True
                device.post_key_up.return_value.wait.return_value.succeeded = True
                adapter = LinuxForegroundInput(device, lambda: False)
                runtime = Runtime.__new__(Runtime)
                runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
                runtime._input = adapter
                key = adapter.bindings.get("forward").code

                def advance(seconds):
                    nonlocal now
                    self.assertIn(key, adapter.held)
                    now += seconds

                steps = auto_recovery._home_movements({"movements": [["forward", duration]]})
                with (
                    patch.object(auto_recovery.task_time, "monotonic", side_effect=lambda: now),
                    patch.object(auto_recovery.task_time, "sleep", side_effect=advance),
                    patch.object(runtime, "log"),
                ):
                    self.assertTrue(auto_recovery._move_after_return(runtime, steps))
                self.assertAlmostEqual(now, duration)
                device.post_key_down.assert_called_once_with(key)
                device.post_key_up.assert_called_once_with(key)
                self.assertFalse(adapter.held)

    def test_pressed_many_releases_all_keys_when_stopped_during_hold(self):
        device = Mock(info={"type": "Linux"}, connected=True)
        device.post_key_down.return_value.wait.return_value.succeeded = True
        device.post_key_up.return_value.wait.return_value.succeeded = True
        adapter = LinuxForegroundInput(device, lambda: False)
        forward = adapter.bindings.get("forward").code
        right = adapter.bindings.get("right").code
        with self.assertRaises(RuntimeError):
            with adapter.pressed_many(("forward", "right")):
                self.assertIn(forward, adapter.held)
                self.assertIn(right, adapter.held)
                adapter.stopped = lambda: True
                raise RuntimeError("stop during hold")
        self.assertFalse(adapter.held)
        released = [call.args[0] for call in device.post_key_up.call_args_list]
        self.assertCountEqual(released, [forward, right])


    def test_movement_wait_limits_remain_bounded(self):
        device = Mock(info={"type": "Linux"}, connected=True)
        adapter = LinuxForegroundInput(device, lambda: False)
        with self.assertRaises(NavigationError):
            adapter.wait(8.01)
        with self.assertRaises(NavigationError):
            adapter.hold("forward", 30.01)
        with self.assertRaises(NavigationError):
            adapter.hold("jump", 8.01)
        device.post_key_down.assert_not_called()

    def test_all_disabled_stays_at_landing_point(self):
        runtime = self.make_runtime([])
        for params in ({"custom_movement": False, "movements": "invalid"},
                       {"movements": "[]"}, {"movements": [["off", "1"]]}):
            steps = auto_recovery._home_movements(params)
            self.assertTrue(auto_recovery._move_after_return(runtime, steps))
        runtime.hold_key.assert_not_called()
        runtime.sleep.assert_not_called()

    def test_invalid_step_rejected_before_visit(self):
        runtime = self.make_runtime([])
        invalid = [{"movements": [["forward", "1"], ["left", v]]}
                   for v in ("", "0", -1, "0.001", "30.01", "nan", "inf", True, None)]
        with (
            patch.object(auto_recovery, "Runtime", return_value=runtime),
            patch.object(auto_recovery, "request_recovery_planet_visit") as visit,
        ):
            action = auto_recovery.AutoRecoveryAction()
            for params in [*invalid, {"movements": [["Esc", "1"]]}, {"movements": "{"},
                           {"movements": [{}]}, {"movements": {}}, {"custom_movement": "false"}, "{"]:
                with self.subTest(params=params):
                    argv = SimpleNamespace(custom_action_param=params)
                    self.assertFalse(action.run.__wrapped__(action, None, argv))
            visit.assert_not_called()

    def test_stop_during_wait_skips_remaining_movements(self):
        runtime = self.make_runtime([])
        runtime.sleep.side_effect = lambda _: setattr(runtime, "stopped", True)
        steps = auto_recovery._home_movements({"movements": [["wait", "0.2"], ["left", "1"]]})
        self.assertFalse(auto_recovery._move_after_return(runtime, steps))
        runtime.hold_key.assert_not_called()

    def test_movement_stops_on_failed_input(self):
        runtime = self.make_runtime([])
        runtime.hold_key.side_effect = [True, False]
        self.assertFalse(auto_recovery._move_after_return(runtime, auto_recovery._home_movements({})))
        self.assertEqual(runtime.hold_key.call_args_list, [call("backward", 2.0), call("right", 0.7)])

    def test_return_home_never_confirms_an_unrelated_dialog(self):
        unrelated = [OCRHit("确认退出游戏吗？", (585, 326, 98, 18)),
                     OCRHit("确认", (746, 438, 44, 21))]
        runtime = self.make_runtime([unrelated] * 6)
        frame = runtime.capture()
        icon = auto_recovery.load_resource_bgr("ui/return_home.png")
        h, w = icon.shape[:2]
        frame[12:12+h, 773:773+w] = icon
        runtime.capture.side_effect = lambda: frame
        with patch.object(auto_recovery, "_HOME_DIALOG_TIMEOUT_S", 1.0):
            self.assertFalse(auto_recovery.return_to_own_planet(runtime))
        runtime.click.assert_called_once_with(798, 35, post_delay=0.65, hold_alt=True)
        self.assertIn("等待「确认回家」超时", runtime.log.call_args.args[0])

    def test_return_home_does_not_click_when_hud_button_never_appears(self):
        runtime = self.make_runtime([[OCRHit("回家", (300, 64, 27, 15))]] * 6)
        with patch.object(auto_recovery, "_HOME_BUTTON_TIMEOUT_S", 1.0):
            self.assertFalse(auto_recovery.return_to_own_planet(runtime))
        runtime.click.assert_not_called()
        self.assertIn("等待「回家」超时", runtime.log.call_args.args[0])
