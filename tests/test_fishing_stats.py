"""Offline regression tests for catch-name OCR filtering and the fishing stats ledger."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from obsyc.agent import fish_rarity as fr_mod
from obsyc.agent import fishing_stats as fs_mod
from obsyc.agent import stats_accounts
from obsyc.agent import fishing_vision as fv_mod
from obsyc.agent import task_control as tc_mod


@dataclass
class _FakeHit:
    text: str
    box: tuple[int, int, int, int]
    score: float


class _FakeRuntime:
    capture_vertical_scale = 1.0

    def __init__(self, responses: dict[tuple[int, int, int, int], list[_FakeHit]], live_frame=None):
        self.responses = responses
        self.live_frame = live_frame
        self.ocr_calls: list[tuple[int, int, int, int]] = []
        self.capture_calls = 0

    def ocr(self, *, roi=None, frame=None):
        del frame
        key = tuple(roi)
        self.ocr_calls.append(key)
        return list(self.responses.get(key, []))

    def capture(self):
        self.capture_calls += 1
        return self.live_frame


class CatchDialogueTests(unittest.TestCase):
    def test_radiant_is_read_on_later_pages_and_one_fish_is_recorded(self) -> None:
        first, second, third, idle = [object() for _ in range(4)]
        text_by_frame = {
            first: ["钓到了尾巴亮黄色的蓝唐王鱼。"],
            second: ["更好的生态让生物焕发了新光彩！"],
            third: ["钓到了尾巴亮黄色的蓝唐王鱼的焕彩个体。"],
        }

        for record_names in (True, False):
            with self.subTest(record_names=record_names):
                captured = iter((second, third, idle))
                reads = []
                skips = []

                def ocr(*, roi, frame):
                    self.assertGreaterEqual(roi[1], fv_mod.DIALOGUE_TEXT_ROI[1])
                    reads.append(frame)
                    return [_FakeHit(txt, (440, 598, 380, 28), 0.99) for txt in text_by_frame[frame]]

                runtime = SimpleNamespace(
                    stopped=False,
                    capture_vertical_scale=0.9,
                    ocr=ocr,
                    sleep=lambda _s: None,
                    capture=lambda: next(captured),
                    press_key=lambda key, **_kw: skips.append(key),
                )
                vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda frame: frame is idle)
                detect_dialogue = lambda frame: SimpleNamespace(kind="teardrop") if frame in text_by_frame else None
                directory = Path("test-screenshots")

                def save(rt, frame, destination, *, mask_uid, mask_phone_uid):
                    self.assertFalse(mask_phone_uid)
                    self.assertTrue(mask_uid)
                    self.assertEqual(destination, directory)
                    self.assertIs(rt, runtime)
                    self.assertIs(frame, second)
                    self.assertEqual(skips, ["skip"])  # Save before advancing the radiant page.

                with patch.object(fv_mod, "_save_radiant_screenshot", side_effect=save) as screenshot:
                    info = fv_mod.finish_catch_dialogue(
                        runtime, vision, detect_dialogue,
                        dialogue_frame=first, recognize_name=record_names,
                        screenshot_dir=directory,
                    )
                screenshot.assert_called_once_with(runtime, second, directory, mask_uid=True, mask_phone_uid=False)
                self.assertTrue(info.is_radiant)
                self.assertEqual(info.name, "蓝唐王鱼" if record_names else None)
                self.assertEqual(reads, [first, second, third])
                self.assertEqual(skips, ["skip"] * 3)

    def test_waits_for_typing_before_advancing_the_first_page(self) -> None:
        first = np.zeros((720, 1280, 3), dtype=np.uint8)
        complete = first.copy()
        complete[580:620, 450:550] = 220
        idle = np.zeros((720, 1280, 3), dtype=np.uint8)
        captured = iter((complete, idle))
        events = []
        def capture():
            frame = next(captured)
            events.append("frame")
            return frame

        def ocr(*, roi, frame):
            events.append("read")
            self.assertIs(frame, complete)
            return [_FakeHit("焕 彩 个体", (470, 598, 210, 28), 0.96)]

        runtime = SimpleNamespace(
            stopped=False, capture_vertical_scale=1.0, ocr=ocr, sleep=lambda _s: events.append("wait"), capture=capture,
            press_key=lambda *_a, **_kw: events.append("skip"),
        )
        vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda frame: frame is idle)
        def detect_dialogue(frame):
            if frame is idle:
                return None
            return SimpleNamespace(kind="typing" if frame is first else "teardrop")

        info = fv_mod.finish_catch_dialogue(runtime, vision, detect_dialogue, dialogue_frame=first)
        self.assertTrue(info.is_radiant)
        self.assertEqual(events, ["wait", "frame", "read", "skip", "frame"])

    def test_mid_typing_radiant_prefix_waits_or_recovers_real_species_from_later_frame(self) -> None:
        typing_frames = []
        for idx in range(6):
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
            fr[580:620, 440 + idx * 40 : 480 + idx * 40] = 220
            typing_frames.append(fr)
        typing_ids = {id(f) for f in typing_frames}
        complete = np.zeros((720, 1280, 3), dtype=np.uint8)
        complete[580:620, 440:780] = 220
        idle = np.zeros((720, 1280, 3), dtype=np.uint8)
        captured = iter((*typing_frames[1:], complete, idle))
        ocr_text = {
            id(typing_frames[-1]): ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的"],
            id(complete): ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的月亮鱼的焕彩个体！"],
        }

        def ocr(*, roi, frame):
            del roi
            return [_FakeHit(t, (430, 560 + i * 34, 380, 26), 0.98) for i, t in enumerate(ocr_text[id(frame)])]

        runtime = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            ocr=ocr,
            sleep=lambda _s: None,
            capture=lambda: next(captured),
            press_key=lambda *_a, **_kw: None,
        )
        vision = SimpleNamespace(tool_tab_ready=True, rod_action_ready=False, is_tool_visible=lambda frame: frame is idle)
        detect_dialogue = lambda frame: (
            None
            if frame is idle
            else SimpleNamespace(kind="typing" if id(frame) in typing_ids else "teardrop")
        )
        info = fv_mod.finish_catch_dialogue(
            runtime,
            vision,
            detect_dialogue,
            dialogue_frame=typing_frames[0],
            recognize_name=True,
        )
        self.assertEqual(info, fv_mod.CatchOcrResult(name="月亮鱼", is_radiant=True))

    def test_wait_for_catch_dialogue_settle_exits_on_pixel_stability_and_keeps_last_bubble(self) -> None:
        # 1. Changing pixels keep polling, then 3 consecutive stable frames break early even if still "typing".
        f0 = np.zeros((720, 1280, 3), dtype=np.uint8)
        f1 = f0.copy()
        f1[580:620, 450:550] = 220
        f2 = f1.copy()
        f2[580:620, 550:650] = 220
        f3, f4, f5 = f2.copy(), f2.copy(), f2.copy()
        captures = iter((f1, f2, f3, f4, f5))
        sleeps = []
        rt = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            sleep=lambda s: sleeps.append(s),
            capture=lambda: next(captures),
        )
        settled, hit = fv_mod.wait_for_catch_dialogue_settle(
            rt,
            lambda _fr: SimpleNamespace(kind="typing"),
            f0,
            max_polls=12,
        )
        self.assertIs(settled, f5)
        self.assertEqual(hit.kind, "typing")
        self.assertEqual(len(sleeps), 5)

        # 2. If the dialogue vanishes mid-wait, preserve the last frame that still contained the bubble.
        gone = np.zeros((720, 1280, 3), dtype=np.uint8)
        captures2 = iter((f1, gone))
        rt2 = SimpleNamespace(
            stopped=False,
            capture_vertical_scale=1.0,
            sleep=lambda _s: None,
            capture=lambda: next(captures2),
        )
        settled2, hit2 = fv_mod.wait_for_catch_dialogue_settle(
            rt2,
            lambda fr: None if fr is gone else SimpleNamespace(kind="typing"),
            f0,
        )
        self.assertIs(settled2, f1)
        self.assertIsNone(hit2)


class ReelToastBufferTests(unittest.TestCase):
    def test_initial_toast_is_suppressed_until_it_disappears(self) -> None:
        for cleared_at in (0.2, 0.7):
            with self.subTest(cleared_at=cleared_at):
                buf = fv_mod._ReelToastBuffer(0.0)
                old, new = np.ones(1), np.ones(1)
                with patch.object(fv_mod, "_own_catch_toast", side_effect=[(80, 411), (80, 411), None, (60, 411)]):
                    buf.observe(old, 0.0)
                    buf.observe(old, cleared_at - 0.16)
                    self.assertFalse(buf.detected)
                    self.assertEqual(buf.select(cleared_at), ())
                    buf.observe(np.zeros(1), cleared_at)
                    buf.observe(new, cleared_at + 0.2)
                self.assertTrue(buf.detected)
                self.assertIs(buf.select(1.0)[0], new)

    def test_late_first_capture_counts_and_evidence_outlives_ocr_window(self) -> None:
        buf = fv_mod._ReelToastBuffer(0.0)
        catch = np.ones(1)
        with patch.object(fv_mod, "_own_catch_toast", side_effect=[(90, 411), None]):
            buf.observe(catch, 0.35)
            self.assertTrue(buf.detected)
            buf.observe(np.zeros(1), 5.0)
        self.assertTrue(buf.detected)
        self.assertTrue(all(frame is not catch for frame in buf.select(5.0)))

    def test_continuous_toast_keeps_peak_and_best_separated_backup(self) -> None:
        buf = fv_mod._ReelToastBuffer(0.0)
        fade, backup, peak, adjacent = [np.full(1, n) for n in range(4)]
        with patch.object(fv_mod, "_own_catch_toast", side_effect=[(5, 411), (70, 411), (95, 411), (90, 411)]):
            buf.observe(fade, 0.4)
            buf.observe(backup, 0.6)
            buf.observe(peak, 1.0)
            buf.observe(adjacent, 1.2)
        selected = buf.select(1.5)
        self.assertEqual(len(selected), 2)
        self.assertIs(selected[0], peak)
        self.assertIs(selected[1], backup)


class _CaptureController:
    def __init__(self, resolution, cached_image=None, *, supported=True, succeeded=True, error=None):
        self.resolution = resolution
        self.cached_image = cached_image
        self.supported = supported
        self.succeeded = succeeded
        self.error = error
        self.events: list[str] = []

    def set_screenshot_use_raw_size(self, raw):
        self.events.append("raw" if raw else "restore")
        return self.supported

    def post_screencap(self):
        self.events.append("capture")
        if self.error:
            raise self.error
        return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=self.succeeded))


def _recognize_radiant_dialogue(controller, evidence, directory):
    rt = _FakeRuntime({
        fv_mod.DIALOGUE_TEXT_ROI: [_FakeHit("更好的生态让生物焕发了新光彩！", (400, 560, 360, 26), 0.96)],
    })
    rt.controller = controller
    rt.log = lambda _message: None
    info = fv_mod.recognize_catch_info(rt, dialogue_frame=evidence, screenshot_dir=directory, live_fallback=False)
    assert info.is_radiant


@pytest.mark.parametrize("stop_at", ["foreground", "capture"])
def test_original_capture_propagates_stop_without_leaving_raw_mode_on(stop_at, tmp_path) -> None:
    controller = _CaptureController((1920, 1080), error=tc_mod.TaskStopped())
    with patch("obsyc.agent.daily.runtime.active_session") as active:
        if stop_at == "foreground":
            active.return_value.wait.side_effect = tc_mod.TaskStopped()
        with pytest.raises(tc_mod.TaskStopped):
            _recognize_radiant_dialogue(controller, np.zeros((720, 1280, 3), np.uint8), tmp_path)
    assert controller.events == ([] if stop_at == "foreground" else ["raw", "capture", "restore"])
    assert not list(tmp_path.glob("*.png"))


class CatchOcrFilteringTests(unittest.TestCase):
    def test_extract_catch_name_rejects_single_char_water_noise(self) -> None:
        for noisy in ("一", "二", "心", "福", "中", "1K", "CH", "00"):
            self.assertIsNone(fv_mod.extract_catch_info([noisy]).name)
        self.assertEqual(fv_mod.extract_catch_info(["红衫鱼"]).name, "红衫鱼")
        self.assertEqual(fv_mod.extract_catch_info(["沙丁鱼"]).name, "沙丁鱼")
        self.assertEqual(fv_mod.extract_catch_info(["花鳉 ×1"]).name, "花鳉")
        self.assertEqual(
            fv_mod.extract_catch_info(["钓到了「红鲤鱼」！"], dialogue_only=True).name,
            "红鲤鱼",
        )

    def test_extract_catch_name_filters_left_hud_tracker_and_prefers_known_fish(self) -> None:
        self.assertIsNone(fv_mod.extract_catch_info(["显示布景提示"]).name)
        self.assertIsNone(fv_mod.extract_catch_info(["户外餐厅地 (13%)", "显示布景提示"]).name)
        self.assertEqual(
            fv_mod.extract_catch_info(["户外餐厅地", "显示布景提示", "蓝带荷包鱼"]).name,
            "蓝带荷包鱼",
        )

    def test_filter_catch_ocr_hits_rejects_full_roi_fallback_and_low_score(self) -> None:
        roi = fv_mod.CATCH_TOAST_ROI
        hits = [
            _FakeHit(text="红衫鱼", box=(69, 400, 60, 23), score=0.999),
            _FakeHit(text="一", box=roi, score=0.95),  # full-ROI fallback box
            _FakeHit(text="沙丁鱼", box=(67, 401, 62, 22), score=0.45),  # low score
        ]
        filtered = fv_mod.filter_catch_ocr_hits(hits, roi=roi)
        self.assertEqual(filtered, ["红衫鱼"])

    def test_recognize_catch_name_uses_buffered_toast_without_live_capture(self) -> None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime(
            {
                fv_mod.CATCH_TOAST_ROI: [
                    _FakeHit(text="沙丁鱼", box=(67, 401, 62, 22), score=0.998),
                ],
            },
            live_frame=dummy_frame,
        )
        name = fv_mod.recognize_catch_info(rt, toast_frames=(dummy_frame,), live_fallback=True).name
        self.assertEqual(name, "沙丁鱼")
        self.assertEqual(rt.capture_calls, 0)

    def test_recognize_catch_name_falls_back_to_stacked_roi(self) -> None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime(
            {
                fv_mod.CATCH_TOAST_ROI: [],
                fv_mod.CATCH_TOAST_STACK_ROI: [
                    _FakeHit(text="红衫鱼", box=(70, 342, 60, 22), score=0.995),
                ],
            },
        )
        name = fv_mod.recognize_catch_info(rt, toast_frames=(dummy_frame,), live_fallback=False).name
        self.assertEqual(name, "红衫鱼")

    def test_recognize_catch_info_ignores_coop_friend_toast_and_recovers_host_upper_slot(self) -> None:
        # 1. OCR sub-line in bottom slot (co-op friend catch) must be rejected, while host's upper-slot fish succeeds.
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime(
            {
                fv_mod.CATCH_TOAST_ROI: [
                    _FakeHit(text="沙丁鱼", box=(70, 393, 62, 17), score=0.98),
                    _FakeHit(text="FriendName", box=(70, 416, 88, 11), score=0.52),
                ],
                fv_mod.CATCH_TOAST_STACK_ROI: [
                    _FakeHit(text="东星斑", box=(70, 345, 66, 20), score=0.97),
                    _FakeHit(text="沙丁鱼", box=(70, 393, 62, 17), score=0.98),
                    _FakeHit(text="FriendName", box=(70, 416, 88, 11), score=0.52),
                ],
            },
        )
        info = fv_mod.recognize_catch_info(rt, toast_frames=(dummy_frame,), live_fallback=False)
        self.assertEqual(info.name, "东星斑")

        # 2. Pixel-level friend toast frame must be skipped by _ReelToastBuffer and inspect_catch_toast_rarity.
        import cv2

        def _synth(badge_bgr: tuple[int, int, int], *, friend: bool) -> np.ndarray:
            fr = np.full((720, 1280, 3), 180, dtype=np.uint8)
            fr[388:434, 66:260] = (45, 45, 45)
            if friend:
                for r in range(394, 410, 2):
                    fr[r, 72:160] = (244, 244, 244)
                for r in range(418, 428, 2):
                    fr[r, 72:148] = (168, 168, 168)
            else:
                for r in range(400, 422, 2):
                    fr[r, 72:160] = (248, 248, 248)
            cv2.circle(fr, (43, 411), 20, badge_bgr, -1)
            cv2.circle(fr, (43, 411), 20, (250, 250, 250), 2)
            cv2.circle(fr, (43, 411), 10, (20, 20, 20), 2)
            cv2.line(fr, (35, 405), (51, 417), (255, 255, 255), 2)
            cv2.line(fr, (51, 405), (35, 417), (255, 255, 255), 2)
            return fr

        friend_gold = _synth((60, 166, 207), friend=True)
        host_purple = _synth((165, 133, 159), friend=False)
        buf = fv_mod._ReelToastBuffer(0.0)
        buf.observe(friend_gold, 1.0)
        self.assertFalse(buf.detected)
        buf.observe(host_purple, 1.2)
        self.assertTrue(buf.detected)

        rarity, _ = fv_mod.inspect_catch_toast_rarity((friend_gold, host_purple))
        self.assertEqual(rarity, "purple")

        # 3. A friend's bottom toast must not hide our upper catch or supply its rarity.
        for bottom in (friend_gold, dummy_frame):
            stacked = bottom.copy()
            stacked[332:378] = host_purple[388:434]
            buf = fv_mod._ReelToastBuffer(0.0)
            buf.observe(stacked, 1.0)
            self.assertTrue(buf.detected)
            self.assertIs(buf.select(1.0)[0], stacked)
            self.assertEqual(fv_mod.inspect_catch_toast_rarity((stacked,))[0], "purple")

        friends_only = friend_gold.copy()
        friends_only[332:378] = friend_gold[388:434]
        buf = fv_mod._ReelToastBuffer(0.0)
        buf.observe(friends_only, 1.0)
        self.assertFalse(buf.detected)
        self.assertEqual(fv_mod.inspect_catch_toast_rarity((friends_only,)), (None, None))

    def test_extract_catch_info_descriptive_and_radiant_dialogues(self) -> None:
        # Real first-time dialogue mentioning a comparison fish ("鲷鱼") in its modifier.
        res1 = fv_mod.extract_catch_info(
            ["上钩了！第一次钓到了和海里的鲷鱼有点像的罗非鱼。"],
            dialogue_only=True,
        )
        self.assertEqual(res1, fv_mod.CatchOcrResult(name="罗非鱼", is_radiant=False, has_new_cue=True))

        # Real first-time dialogue without brackets using em-dash phrasing.
        res2 = fv_mod.extract_catch_info(
            ["呼、哈……钓到了——竟然是少见的白云金丝鱼！"],
            dialogue_only=True,
        )
        self.assertEqual(res2, fv_mod.CatchOcrResult(name="白云金丝鱼", is_radiant=False))

        # Species literally containing "炫彩" must not be misclassified as radiant ("焕彩").
        res3 = fv_mod.extract_catch_info(
            ["上钩了！第一次钓到了薄荷炫彩灯鱼。"],
            dialogue_only=True,
        )
        self.assertEqual(res3, fv_mod.CatchOcrResult(name="薄荷炫彩灯鱼", is_radiant=False, has_new_cue=True))

        # Real radiant ("焕彩个体") dialogue, including multi-line OCR split.
        res4 = fv_mod.extract_catch_info(
            ["更好的生态让生物焕发了新光彩！", "钓到了喜欢啃食螺蛳的青鱼的焕彩个体。"],
            dialogue_only=True,
        )
        self.assertEqual(res4, fv_mod.CatchOcrResult(name="青鱼", is_radiant=True))

        # Radiant variant of "薄荷炫彩灯鱼".
        res5 = fv_mod.extract_catch_info(
            ["更好的生态让生物焕发了新光彩！钓到了薄荷炫彩灯鱼的焕彩个体。"],
            dialogue_only=True,
        )
        self.assertEqual(res5, fv_mod.CatchOcrResult(name="薄荷炫彩灯鱼", is_radiant=True))

        # Future unknown species in radiant dialogue falls back to clause-tail regex.
        res6 = fv_mod.extract_catch_info(
            ["更好的生态让生物焕发了新光彩！钓到了神秘的星海荧光鱼的焕彩个体。"],
            dialogue_only=True,
        )
        self.assertEqual(res6, fv_mod.CatchOcrResult(name="星海荧光鱼", is_radiant=True))

        # Toast with radiant marker preserves clean species name + radiant flag.
        res7 = fv_mod.extract_catch_info(["青鱼（焕彩）"])
        self.assertEqual(res7, fv_mod.CatchOcrResult(name="青鱼", is_radiant=True))

    def test_extract_and_recognize_new_catch_cue_distinguishes_radiant_existing_species(self) -> None:
        # Radiant individual of an already-collected species carries no first-time cue.
        for lines, expected in (
            (["竟然是少见的青鱼的焕彩个体！"], fv_mod.CatchOcrResult(name="青鱼", is_radiant=True, has_new_cue=False)),
            (["首次钓到了青鱼。"], fv_mod.CatchOcrResult(name="青鱼", is_radiant=False, has_new_cue=True)),
            (["初次釣到了青魚！"], fv_mod.CatchOcrResult(name="青鱼", is_radiant=False, has_new_cue=True)),
            (["新圖鑑！钓到了青鱼。"], fv_mod.CatchOcrResult(name="青鱼", is_radiant=False, has_new_cue=True)),
            (
                ["第一次钓到了青鱼的焕彩个体！"],
                fv_mod.CatchOcrResult(name="青鱼", is_radiant=True, has_new_cue=True),
            ),
            (
                ["第一次钓到了难得一见的"],
                fv_mod.CatchOcrResult(name=None, is_radiant=False, has_new_cue=True),
            ),
            (
                ["My first Grass Carp!"],
                fv_mod.CatchOcrResult(name="草鱼", is_radiant=False, has_new_cue=True),
            ),
            (
                ["First time! Caught a Radiant variant of the Grass Carp."],
                fv_mod.CatchOcrResult(name="草鱼", is_radiant=True, has_new_cue=True),
            ),
        ):
            with self.subTest(lines=lines):
                self.assertEqual(fv_mod.extract_catch_info(lines, dialogue_only=True), expected)

        # recognize_catch_info preserves has_new_cue from dialogue when toast supplies the fish name.
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt_first_radiant = _FakeRuntime(
            {
                fv_mod.DIALOGUE_TEXT_ROI: [
                    _FakeHit(text="第一次钓到了焕发了新光彩的", box=(400, 560, 360, 26), score=0.96),
                ],
                fv_mod.CATCH_TOAST_ROI: [
                    _FakeHit(text="青鱼", box=(68, 400, 48, 22), score=0.99),
                ],
            },
        )
        self.assertEqual(
            fv_mod.recognize_catch_info(
                rt_first_radiant,
                dialogue_frame=dummy_frame,
                toast_frames=(dummy_frame,),
                live_fallback=False,
            ),
            fv_mod.CatchOcrResult(name="青鱼", is_radiant=True, has_new_cue=True),
        )

        # finish_catch_dialogue preserves has_new_cue even when recognize_name=False.
        from unittest.mock import Mock

        for recognize_name, expected_name in ((False, None), (True, "青鱼")):
            with self.subTest(recognize_name=recognize_name):
                rt_dlg = _FakeRuntime(
                    {
                        fv_mod.DIALOGUE_TEXT_ROI: [
                            _FakeHit(text="第一次钓到了青鱼的焕彩个体！", box=(400, 560, 360, 26), score=0.96),
                        ],
                    },
                )
                rt_dlg.stopped = False
                rt_dlg.sleep = lambda _s: None
                rt_dlg.press_key = lambda *_a, **_kw: True
                vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _f: True)
                detect = Mock(side_effect=[SimpleNamespace(kind="teardrop"), None])
                info = fv_mod.finish_catch_dialogue(
                    rt_dlg,
                    vision,
                    detect,
                    dialogue_frame=dummy_frame,
                    recognize_name=recognize_name,
                    detect_radiant=True,
                )
                self.assertEqual(
                    info,
                    fv_mod.CatchOcrResult(name=expected_name, is_radiant=True, has_new_cue=True),
                )

    def test_recognize_catch_info_combines_radiant_dialogue_with_toast_name(self) -> None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime(
            {
                fv_mod.DIALOGUE_TEXT_ROI: [
                    _FakeHit(text="更好的生态让生物焕发了新光彩！", box=(400, 560, 360, 26), score=0.96),
                ],
                fv_mod.CATCH_TOAST_ROI: [
                    _FakeHit(text="青鱼", box=(68, 400, 48, 22), score=0.99),
                ],
            },
        )
        info = fv_mod.recognize_catch_info(
            rt,
            dialogue_frame=dummy_frame,
            toast_frames=(dummy_frame,),
            live_fallback=False,
        )
        self.assertEqual(info, fv_mod.CatchOcrResult(name="青鱼", is_radiant=True))

    def test_radiant_dialogue_saves_original_pixels_and_restores_scale(self) -> None:
        evidence = np.full((720, 1280, 3), 42, dtype=np.uint8)
        for height in (1080, 1200):
            with self.subTest(height=height), tempfile.TemporaryDirectory() as tmp:
                raw = np.full((height, 1920, 3), 127, dtype=np.uint8)
                raw[1, 1] = (5, 17, 33)
                controller = _CaptureController((1920, height), raw)
                _recognize_radiant_dialogue(controller, evidence, Path(tmp))
                path, = Path(tmp).glob("*.png")
                saved = fv_mod.cv2.imdecode(np.fromfile(path, dtype=np.uint8), fv_mod.cv2.IMREAD_COLOR)
                self.assertEqual(saved.shape, raw.shape)
                np.testing.assert_array_equal(saved[:-60], raw[:-60])
                self.assertFalse(saved[-1, -1].any())
                self.assertTrue(raw[-1, -1].all())
                self.assertEqual(controller.events, ["raw", "capture", "restore"])

    def test_original_capture_falls_back_without_leaving_raw_mode_on(self) -> None:
        evidence = np.zeros((720, 1280, 3), dtype=np.uint8)
        for case in ("same_size", "unavailable", "unsupported", "failed", "mismatch", "exception"):
            with self.subTest(case=case), patch.object(fv_mod, "save_image") as save:
                resolution = {"same_size": (1280, 720), "unavailable": (0, 0)}.get(case, (1920, 1080))
                controller = _CaptureController(
                    resolution, evidence.copy(),
                    supported=case != "unsupported",
                    succeeded=case != "failed",
                    error=RuntimeError("capture failed") if case == "exception" else None,
                )
                _recognize_radiant_dialogue(controller, evidence, Path("unused"))
                self.assertIs(save.call_args.args[1], evidence)
                expected = {"same_size": [], "unavailable": [], "unsupported": ["raw"]}
                self.assertEqual(controller.events, expected.get(case, ["raw", "capture", "restore"]))

    def test_radiant_toast_uses_original_only_while_visible(self) -> None:
        evidence = np.zeros((720, 1280, 3), dtype=np.uint8)
        evidence[398:408, 70:125] = 255
        fv_mod.cv2.circle(evidence, (43, 411), 15, (255, 255, 255), -1)
        for visible in (True, False):
            with self.subTest(visible=visible), patch.object(fv_mod, "save_image") as save:
                raw = fv_mod.cv2.resize(evidence, (2560, 1440)) if visible else np.zeros((1440, 2560, 3), np.uint8)
                controller = _CaptureController((2560, 1440), raw)
                rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [_FakeHit("青鱼（焕彩）", (68, 400, 100, 22), 0.99)]})
                rt.controller = controller
                rt.log = lambda _message: None
                fv_mod.recognize_catch_info(rt, toast_frames=(evidence,), screenshot_dir=Path("unused"), mask_screenshot_uid=False)
                save.assert_called_once()
                self.assertIs(save.call_args.args[1], raw if visible else evidence)
                self.assertFalse(save.call_args.kwargs["full_frame"])

    def test_letterboxed_radiant_toast_keeps_native_pixels_and_masks_content_uid(self) -> None:
        raw = np.zeros((1600, 2560, 3), np.uint8)
        content = raw[80:-80]
        content[:] = 45
        # The top of the toast text band falls outside the ROI if the bars are resized with it.
        content[792:798, 140:250] = 255
        fv_mod.cv2.circle(content, (86, 822), 30, (255, 255, 255), -1)
        content[-40:, -280:] = 240
        evidence = fv_mod.cv2.resize(content, (1280, 720), interpolation=fv_mod.cv2.INTER_AREA)
        controller = _CaptureController((2560, 1600), raw)
        rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [_FakeHit("青鱼（焕彩）", (68, 400, 100, 22), 0.99)]})
        rt.controller = controller
        rt.log = lambda _message: None
        with tempfile.TemporaryDirectory() as tmp:
            info = fv_mod.recognize_catch_info(rt, toast_frames=(evidence,), screenshot_dir=Path(tmp))
            self.assertTrue(info.is_radiant)
            path, = Path(tmp).glob("*.png")
            saved = fv_mod.cv2.imdecode(np.fromfile(path, np.uint8), fv_mod.cv2.IMREAD_COLOR)
        expected = content.copy()
        expected[-40:, -280:] = 0
        np.testing.assert_array_equal(saved, expected)

    def test_pillarboxed_radiant_dialogue_keeps_only_the_game_and_masks_its_uid(self) -> None:
        raw = np.zeros((1440, 3440, 3), np.uint8)
        content = raw[:, 440:-440]
        content[:] = 45
        content[-40:, -280:] = 240
        with tempfile.TemporaryDirectory() as tmp:
            _recognize_radiant_dialogue(_CaptureController((3440, 1440), raw), np.zeros((720, 1280, 3), np.uint8), Path(tmp))
            path, = Path(tmp).glob("*.png")
            saved = fv_mod.cv2.imdecode(np.fromfile(path, np.uint8), fv_mod.cv2.IMREAD_COLOR)
        expected = content.copy()
        expected[-40:, -280:] = 0
        np.testing.assert_array_equal(saved, expected)

    def test_radiant_toast_preserves_evidence_without_controller(self) -> None:
        frame = np.full((720, 1280, 3), 127, dtype=np.uint8)
        rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [
            _FakeHit("Regal Tang (Radiant) x1", (68, 400, 160, 22), 0.99),
        ]})
        messages = []
        rt.log = messages.append
        with tempfile.TemporaryDirectory() as tmp, patch.object(fv_mod, "app_root", return_value=Path(tmp)):
            directory = fv_mod.radiant_screenshot_dir("  ")
            self.assertEqual(directory, Path(tmp) / "screenshots" / "fishing")
            info = fv_mod.recognize_catch_info(rt, toast_frames=(frame,), screenshot_dir=directory)
            paths = list(directory.glob("*.png"))
            self.assertEqual(len(paths), 1)
            saved = fv_mod.cv2.imdecode(np.fromfile(paths[0], dtype=np.uint8), fv_mod.cv2.IMREAD_COLOR)
            # Compare to the same full-size frame, independently of any diagnostic UID crop changes.
            self.assertEqual(saved.shape, frame.shape)
            np.testing.assert_array_equal(saved[:680], frame[:680])
            self.assertFalse(saved[-1, -1].any())
            self.assertTrue(frame[-1, -1].all())
            self.assertIn(paths[0].name, messages[0])
        self.assertEqual(info, fv_mod.CatchOcrResult(name="蓝唐王鱼", is_radiant=True))
        self.assertEqual(rt.capture_calls, 0)

    def test_radiant_screenshot_can_keep_uid_pixels(self) -> None:
        frame = np.full((720, 1280, 3), 127, dtype=np.uint8)
        rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [
            _FakeHit("青鱼（焕彩）", (68, 400, 100, 22), 0.99),
        ]})
        rt.log = lambda _message: None
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            info = fv_mod.recognize_catch_info(
                rt, toast_frames=(frame,), screenshot_dir=directory, mask_screenshot_uid=False,
            )
            self.assertTrue(info.is_radiant)
            saved_path, = directory.glob("*.png")
            saved = fv_mod.cv2.imdecode(np.fromfile(saved_path, dtype=np.uint8), fv_mod.cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(saved, frame)

    def test_disabled_screenshot_still_recognizes_radiant(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [
            _FakeHit("青鱼（焕彩）", (68, 400, 100, 22), 0.99),
        ]})
        with patch.object(fv_mod, "save_image") as save:
            info = fv_mod.recognize_catch_info(rt, toast_frames=(frame,))
        self.assertTrue(info.is_radiant)
        save.assert_not_called()

    def test_custom_screenshot_directory_resolves_absolute_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(fv_mod, "app_root", return_value=Path(tmp)):
            custom = Path(tmp) / "自选截图库"
            self.assertEqual(fv_mod.radiant_screenshot_dir(str(custom)), custom)
            self.assertEqual(fv_mod.radiant_screenshot_dir("my captures"), Path(tmp) / "my captures")

    def test_radiant_screenshot_failure_does_not_discard_catch(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _FakeRuntime({fv_mod.CATCH_TOAST_ROI: [
            _FakeHit("青鱼（焕彩）", (68, 400, 100, 22), 0.99),
        ]})
        messages = []
        rt.log = messages.append
        with patch.object(fv_mod, "save_image", side_effect=OSError("disk full")):
            info = fv_mod.recognize_catch_info(rt, toast_frames=(frame,), screenshot_dir=Path("unused"))
        self.assertEqual(info, fv_mod.CatchOcrResult(name="青鱼", is_radiant=True))
        self.assertIn("截图保存失败", messages[0])

    def test_extract_catch_info_rejects_incomplete_radiant_prefixes_and_handles_color_splits(self) -> None:
        # All real mid-typing radiant dialogue prefixes must never be recorded as species names.
        for lines in (
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的"],
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了会发生"],
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了可能在伪"],
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了尾巴亮黄色的蓝唐"],
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了……的大黄"],
            ["更好的生态让生物焕发了新光彩！", "钓到了和草鱼有点像的"],
        ):
            with self.subTest(lines=lines):
                self.assertEqual(
                    fv_mod.extract_catch_info(lines, dialogue_only=True),
                    fv_mod.CatchOcrResult(name=None, is_radiant=True),
                )

        # Complete radiant dialogues (including OCR spaces around teal highlights).
        for lines, expected_name in (
            (["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的月亮鱼的焕彩个体！"], "月亮鱼"),
            (["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的 月亮鱼 的 焕彩 个体！"], "月亮鱼"),
            (["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了可重达一吨的鳇鱼的焕彩个体。"], "鳇鱼"),
            (["更好的生态让生物焕发了新光彩！", "钓到了喜欢啃食螺蛳的青鱼的焕彩个体。"], "青鱼"),
        ):
            with self.subTest(expected_name=expected_name, lines=lines):
                self.assertEqual(
                    fv_mod.extract_catch_info(lines, dialogue_only=True),
                    fv_mod.CatchOcrResult(name=expected_name, is_radiant=True),
                )

        # Same-line color-split boxes with 1-3px vertical jitter must stay left-to-right.
        hits = [
            _FakeHit(text="的焕彩个体！", box=(670, 597, 110, 25), score=0.98),
            _FakeHit(text="呼、哈……更好的生态让生物焕发了新光彩！", box=(430, 562, 410, 25), score=0.97),
            _FakeHit(text="钓到了难得一见的", box=(440, 599, 165, 25), score=0.99),
            _FakeHit(text="月亮鱼", box=(608, 598, 60, 25), score=0.95),
        ]
        ordered = fv_mod.filter_catch_ocr_hits(hits, roi=fv_mod.DIALOGUE_TEXT_ROI, single_line=False)
        self.assertEqual(
            ordered,
            ["呼、哈……更好的生态让生物焕发了新光彩！", "钓到了难得一见的", "月亮鱼", "的焕彩个体！"],
        )
        self.assertEqual(
            fv_mod.extract_catch_info(ordered, dialogue_only=True),
            fv_mod.CatchOcrResult(name="月亮鱼", is_radiant=True),
        )

    def test_toast_ocr_filters_stray_labels_resolves_aliases_and_unique_truncations(self) -> None:
        # Stray player nicknames, statuses, and left-HUD labels must be rejected by catalog gating.
        for noise in ("怪猫柒柒", "睡小觉", "量子", "户外餐厅地", "太阳", "月亮", "地图"):
            with self.subTest(noise=noise):
                self.assertEqual(fv_mod.extract_catch_info([noise]), fv_mod.CatchOcrResult())

        # Mid-screen nameplates far to the right of the left-side toast icon are rejected by geometry.
        hits = [
            _FakeHit(text="怪猫柒柒", box=(240, 400, 96, 24), score=0.99),
            _FakeHit(text="蓝唐王鱼", box=(68, 400, 88, 24), score=0.97),
        ]
        self.assertEqual(
            fv_mod.filter_catch_ocr_hits(hits, roi=fv_mod.CATCH_TOAST_ROI, single_line=True),
            ["蓝唐王鱼"],
        )

        # Wiki / former-beta / zh-TW / real OCR aliases resolve to canonical ledger species.
        for raw, canonical in (
            ("金黄突额隆头鱼", "金黄突额隆头鱼"),
            ("黄金鲽鱼", "黄金蝶鱼"),
            ("玫瑰鲏", "玫瑰鿕"),
            ("玫瑰斑馬魚", "玫瑰鿕"),
            ("彩石螃皱", "彩石鳑鲏"),
            ("彩石螃鲏", "彩石鳑鲏"),
            ("彩虹鱗", "彩虹鱥"),
            ("彩虹鳅", "彩虹鱥"),
            ("赤釘", "赤魟"),
            ("花鲻", "花鮨"),
            ("豹鲽", "豹鳎"),
            ("青鳝", "青鳉"),
            ("鰶鱼", "鳀鱼"),
            ("擬刺尾鯛", "蓝唐王鱼"),
            ("虱目魚", "遮目鱼"),
            ("吳郭魚", "罗非鱼"),
        ):
            with self.subTest(alias=raw):
                self.assertEqual(fv_mod.extract_catch_info([raw]).name, canonical)
        self.assertEqual(fr_mod.lookup_species_rarity("金黄突额隆头鱼"), "gold")

        # Unique OCR-clipped fragments resolve cleanly; ambiguous ones stay None unless rarity disambiguates.
        for frag, rarity, expected in (
            ("口鱼", None, "马口鱼"),
            ("虎鱼", None, "水虎鱼"),
            ("衫鱼", None, "红衫鱼"),
            ("丁鱼", None, "沙丁鱼"),
            ("目鱼", None, "遮目鱼"),
            ("脚立", None, "黄脚立"),
            ("软棘鱼", None, "黑带软棘鱼"),
            ("唐王鱼", None, "蓝唐王鱼"),
            ("黄鱼", None, None),
            ("黄鱼", "purple", "大黄鱼"),
            ("黄鱼", "normal", "小黄鱼"),
        ):
            with self.subTest(frag=frag, rarity=rarity):
                self.assertEqual(
                    fv_mod.extract_catch_info([frag], observed_rarity=rarity).name,
                    expected,
                )


class FishingStatsMultiAccountUidTests(unittest.TestCase):
    def test_normalize_account_key_and_roi_scaling(self) -> None:
        self.assertEqual(fs_mod.normalize_account_key(None), "default")
        self.assertEqual(fs_mod.normalize_account_key(""), "default")
        self.assertEqual(fs_mod.normalize_account_key("default"), "default")
        self.assertEqual(fs_mod.normalize_account_key("CN:123456789"), "CN:123456789")
        self.assertEqual(fs_mod.normalize_account_key("123456789"), "CN:123456789")
        self.assertEqual(fs_mod.normalize_account_key("CN:../etc"), "default")
        self.assertEqual(fs_mod.normalize_account_key("12345"), "default")

        # 16:9 720p, 16:10 800p, 16:9 1080p, and ultrawide 720p all anchor cleanly to bottom-right.
        self.assertEqual(fs_mod.compute_uid_ocr_roi((720, 1280)), (1040, 680, 240, 40))
        self.assertEqual(fs_mod.compute_uid_ocr_roi((800, 1280)), (1040, 760, 240, 40))
        self.assertEqual(fs_mod.compute_uid_ocr_roi((1080, 1920)), (1560, 1020, 360, 60))
        self.assertEqual(fs_mod.compute_uid_ocr_roi((720, 1603)), (1363, 680, 240, 40))

    def test_extract_uid_from_texts_requires_explicit_prefix(self) -> None:
        for texts, expected in (
            (["UID: 123456789"], "123456789"),
            (["UID：123456789"], "123456789"),
            (["UID:123456789"], "123456789"),
            (["JID:123456789"], "123456789"),
            (["U1D 200000002"], "200000002"),
            (["UID:", "123456789"], "123456789"),
            # Leading `U` clipped by the bottom-right HUD icon edge -> `ID:` + digits.
            (["ID:", "123456789"], "123456789"),
            (["ID:123456789"], "123456789"),
            (["1D: 200000002"], "200000002"),
            # Word-ending `id` or bare unknown numbers must never fabricate an account file.
            (["valid 123456789"], None),
            (["123456789"], None),
            (["FPS 120", "99999999"], None),
            (["UID: 12345"], None),
            (["沙丁鱼"], None),
        ):
            with self.subTest(texts=texts):
                self.assertEqual(fs_mod.extract_uid_from_texts(texts), expected)

        # Strict 9-digit UID validation: reject truncated <9-digit and trailing-noise >9-digit strings.
        for bad_uid in ("", "12345", "123456", "12345678", "1234567890", "123456789012345", "12345678a", "１２３４５６７８９", None):
            with self.subTest(bad_uid=bad_uid):
                self.assertFalse(fs_mod.is_valid_game_uid(bad_uid))
        self.assertTrue(fs_mod.is_valid_game_uid("102337275"))

        for texts, expected in (
            (["UID: 102337"], None),
            (["UID: 10233727"], None),
            (["UID: 1023372750"], None),
            (["UID: 123456789012"], None),
            (["ID: 1023372750"], None),
            # Strict full-label mode (used by orchard ownership checks) preserves 6-15 digit support.
        ):
            with self.subTest(strict_reject=texts):
                self.assertEqual(fs_mod.extract_uid_from_texts(texts), expected)
        self.assertEqual(fs_mod.extract_uid_from_texts(["UID: 1234567890"], require_full_label=True), "1234567890")
        self.assertIsNone(fs_mod.extract_uid_from_texts(["UID: 1234567890123456"], require_full_label=True))

        # When the entire `UID:` prefix is clipped, allow exact fallback only to a known local 9-digit UID;
        # labelled 6-8 digit prefixes repair uniquely against known 9-digit UIDs, while exact 9-digit
        # joined labels win over prefix repair.
        known = ("102337275", "102337", "1023372750")
        for texts, expected in (
            ([":102337275"], "102337275"),
            (["102337275"], "102337275"),
            (["0", "102337275"], "102337275"),
            (["UID: 102337"], "102337275"),
            (["UID: 102337", "999"], "102337999"),
            (["UID: 1023372750"], None),
            (["1023372750"], None),
            (["999999999"], None),
            (["10233727"], None),
        ):
            with self.subTest(texts=texts, known=known):
                self.assertEqual(fs_mod.extract_uid_from_texts(texts, known_uids=known), expected)

    def test_detect_account_key_clipped_prefix_and_known_uid_fallback(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        roi = fs_mod.compute_uid_ocr_roi(frame.shape)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Clipped leading `U`: PaddleOCR splits into `ID:` + `102337275`.
            rt_clipped_u = _FakeRuntime(
                {
                    roi: [
                        _FakeHit("0", (1144, 686, 15, 17), 0.26),
                        _FakeHit("ID:", (1158, 707, 14, 9), 0.84),
                        _FakeHit("102337275", (1175, 703, 71, 15), 0.9999),
                    ]
                },
                live_frame=frame,
            )
            self.assertEqual(
                fs_mod.detect_account_key(rt_clipped_u, frame=frame, root=root),
                "CN:102337275",
            )

            # Prefix clipped entirely: rejected when no local ledger exists yet, matched once known.
            rt_bare = _FakeRuntime(
                {roi: [_FakeHit(":102337275", (1170, 703, 76, 15), 0.95)]},
                live_frame=frame,
            )
            self.assertIsNone(fs_mod.detect_account_key(rt_bare, frame=frame, root=root))

            ledger = fs_mod.stats_path(root, "CN:102337275")
            ledger.parent.mkdir(parents=True, exist_ok=True)
            ledger.write_text("{}", encoding="utf-8")

            self.assertEqual(
                fs_mod.detect_account_key(rt_bare, frame=frame, root=root),
                "CN:102337275",
            )
            tracker = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
            self.assertEqual(tracker.try_detect_account(rt_bare, frame=frame), "CN:102337275")

    def test_detect_account_key_and_isolated_account_ledgers(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        roi = fs_mod.compute_uid_ocr_roi(frame.shape)

        rt_a = _FakeRuntime({roi: [_FakeHit("UID: 123456789", (1120, 697, 130, 18), 0.99)]}, live_frame=frame)
        rt_b = _FakeRuntime({roi: [_FakeHit("UID: 200000002", (1120, 697, 130, 18), 0.97)]}, live_frame=frame)
        rt_none = _FakeRuntime({roi: [_FakeHit("12345678", (1120, 697, 90, 18), 0.99)]}, live_frame=frame)

        self.assertEqual(fs_mod.detect_account_key(rt_a, frame=frame), "CN:123456789")
        self.assertEqual(fs_mod.detect_account_key(rt_b), "CN:200000002")
        self.assertIsNone(fs_mod.detect_account_key(rt_none, frame=frame))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker_a = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
            self.assertEqual(tracker_a.try_detect_account(rt_a, frame=frame), "CN:123456789")
            tracker_a.record_catch("月亮鱼", is_radiant=True, casts=2)
            tracker_a.finish(status="completed")

            tracker_b = fs_mod.FishingSessionTracker(
                "spot", root=root, min_flush_interval_s=0.0, account_key="CN:200000002",
            )
            tracker_b.record_catch("蓝唐王鱼", casts=1)
            # Once flushed, rebinding must not split the active session across files.
            self.assertFalse(tracker_b.bind_account_key("CN:123456789"))
            tracker_b.finish(status="completed")

            tracker_default = fs_mod.FishingSessionTracker("assist", root=root, min_flush_interval_s=0.0)
            tracker_default.try_detect_account(rt_none, frame=frame)
            tracker_default.record_catch("红衫鱼", casts=1)
            tracker_default.finish(status="completed")

            doc_a = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
            doc_b = json.loads(fs_mod.stats_path(root, "CN:200000002").read_text(encoding="utf-8"))
            doc_def = json.loads(fs_mod.stats_path(root, "default").read_text(encoding="utf-8"))

            self.assertEqual(doc_a["account_key"], "CN:123456789")
            self.assertEqual(doc_a["totals"]["total_catches"], 1)
            self.assertEqual(list(doc_a["totals"]["fish"].keys()), ["月亮鱼"])

            self.assertEqual(doc_b["account_key"], "CN:200000002")
            self.assertEqual(doc_b["totals"]["total_catches"], 1)
            self.assertEqual(list(doc_b["totals"]["fish"].keys()), ["蓝唐王鱼"])

            self.assertEqual(doc_def["account_key"], "default")
            self.assertEqual(doc_def["totals"]["total_catches"], 1)
            self.assertEqual(list(doc_def["totals"]["fish"].keys()), ["红衫鱼"])

    def test_late_uid_bind_before_empty_cast_flush_and_short_circuit_after_bind(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        roi = fs_mod.compute_uid_ocr_roi(frame.shape)
        ocr_calls = 0

        class _CountingRuntime:
            def __init__(self, responses):
                self._responses = list(responses)

            def capture(self):
                return frame

            def ocr(self, *, roi, frame=None):
                nonlocal ocr_calls
                ocr_calls += 1
                del frame
                return self._responses.pop(0) if self._responses else []

        rt = _CountingRuntime([
            [],  # Startup missed UID (e.g. popup/loading overlay)
            [_FakeHit("UID: 123456789", (1120, 697, 130, 18), 0.99)],  # Available before first empty-cast flush
        ])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker("bazaar_bridge", root=root, min_flush_interval_s=0.0)
            self.assertEqual(tracker.try_detect_account(rt, frame=frame), "default")
            self.assertEqual(ocr_calls, 1)

            # Empty casts (catches=0, casts=3) must bind UID before the first successful write.
            self.assertEqual(tracker.try_detect_account(rt), "CN:123456789")
            self.assertEqual(ocr_calls, 2)
            tracker.sync(casts=3, catches=0, escaped=3)
            self.assertTrue(tracker.flush(force=True))

            # Once bound, repeated checks must short-circuit without invoking OCR again.
            self.assertEqual(tracker.try_detect_account(rt), "CN:123456789")
            self.assertEqual(ocr_calls, 2)
            tracker.finish(status="completed")

            self.assertFalse(fs_mod.stats_path(root, "default").exists())
            doc = json.loads(fs_mod.stats_path(root, "CN:123456789").read_text(encoding="utf-8"))
            self.assertEqual(doc["account_key"], "CN:123456789")
            self.assertEqual(doc["totals"]["total_casts"], 3)

    def test_sync_and_finish_do_not_overwrite_new_catches_with_total_catches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)

            # 模拟巡海/绕桥钓鱼：普通上鱼不递增 new_catches，仅通过 sync(catches=...) 同步总数
            tracker.sync(casts=3, catches=3, fish={"沙丁鱼": 3})
            self.assertEqual(tracker.catches, 3)
            self.assertEqual(tracker.new_catches, 0)

            # 显式同时传 catches 和 new_catches 时，两者应独立生效、互不覆盖
            tracker.sync(casts=5, catches=5, new_catches=1, fish={"沙丁鱼": 4, "花尾燕魟": 1})
            self.assertEqual(tracker.catches, 5)
            self.assertEqual(tracker.new_catches, 1)

            # 结束结算传入 catches 时，也不应把 new_catches 改写成总上鱼数
            tracker.finish(status="completed", casts=6, catches=6, fish={"沙丁鱼": 5, "花尾燕魟": 1})
            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            self.assertEqual(doc["totals"]["total_catches"], 6)
            self.assertEqual(doc["totals"]["total_new_catches"], 1)
            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(day_doc["sessions"][0]["new_catches"], 1)

    def test_account_resolver_repairs_truncated_uids_and_guards_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fish_cn = root / "config" / "fishing_stats" / "CN" / "102337275.json"
            fish_cn.parent.mkdir(parents=True, exist_ok=True)
            fish_cn.write_text("{}", encoding="utf-8")

            resolver = fs_mod.ResidentAccountResolver(root=root)
            # Right-edge OCR truncation uniquely matching an existing local UID repairs immediately.
            self.assertEqual(resolver.resolve("CN:102337"), "CN:102337275")
            self.assertEqual(resolver.resolve("CN:10233727"), "CN:102337275")
            self.assertEqual(resolver.resolve("CN:102337"), "CN:102337275")
            # A single noisy read of a different UID must not switch accounts.
            self.assertEqual(resolver.resolve("CN:200000002"), "CN:102337275")
            # A second consecutive hit of the new 9-digit UID confirms the switch.
            self.assertEqual(resolver.resolve("CN:200000002"), "CN:200000002")

            # Ambiguous prefix matching multiple local accounts is ignored rather than creating a stub file.
            other_cn = root / "config" / "fishing_stats" / "CN" / "102337999.json"
            other_cn.write_text("{}", encoding="utf-8")
            ambig = fs_mod.ResidentAccountResolver(root=root)
            self.assertIsNone(ambig.resolve("CN:102337"))

            # On a clean directory, a single truncated <9-digit read is suppressed until confirmed or full.
            empty_root = root / "empty"
            empty_root.mkdir()
            fresh = fs_mod.ResidentAccountResolver(root=empty_root)
            self.assertIsNone(fresh.resolve("CN:102337"))
            self.assertEqual(fresh.resolve("CN:102337275"), "CN:102337275")
            self.assertEqual(fresh.resolve("CN:10233727"), "CN:102337275")

    def test_binding_and_disabling_reset_pending_switch_but_a_read_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = fs_mod.ResidentAccountResolver(root=Path(tmp))
            first, second = "CN:123456789", "CN:234567890"
            resolver.confirm_account(first)
            self.assertEqual(resolver.resolve(second), first)
            resolver.confirm_account(first)
            self.assertEqual(resolver.resolve(second), first)
            self.assertEqual(resolver.account_for(first, enabled=True), first)
            self.assertEqual(resolver.resolve(second), second)
            self.assertEqual(resolver.resolve(first), second)
            self.assertIsNone(resolver.account_for(first, enabled=False))
            self.assertIsNone(resolver.account_for(enabled=True))
            resolver.confirm_account(second)
            self.assertEqual(resolver.resolve(first), second)
            resolver.confirm_account("default")
            self.assertIsNone(resolver.account_for(enabled=True))

    def test_account_resolver_guards_trailing_noise_and_resets_pending_on_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolver = fs_mod.ResidentAccountResolver(root=root)

            # Confirm a full 9-digit UID first.
            self.assertEqual(resolver.resolve("CN:102337275"), "CN:102337275")

            # Trailing OCR noise (10 digits) must NEVER hijack or bind even across repeated frames,
            # and also resets any pending switch candidate because it starts with the confirmed UID.
            self.assertEqual(resolver.resolve("CN:1023372750"), "CN:102337275")
            self.assertEqual(resolver.resolve("CN:1023372750"), "CN:102337275")
            self.assertEqual(resolver.resolve("CN:1023372750"), "CN:102337275")

            # Non-consecutive unrelated 9-digit UID separated by a truncated prefix or trailing noise does not switch.
            other_res = fs_mod.ResidentAccountResolver(root=root)
            self.assertEqual(other_res.resolve("CN:102337275"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:200000002"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:102337"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:200000002"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:1023372750"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:200000002"), "CN:102337275")
            self.assertEqual(other_res.resolve("CN:200000002"), "CN:200000002")

            # Unrepaired <9-digit UIDs must NEVER bind even after repeated hits, until a real 9-digit UID appears.
            short_res = fs_mod.ResidentAccountResolver(root=root)
            for _ in range(5):
                self.assertIsNone(short_res.resolve("CN:102337"))
                self.assertIsNone(short_res.resolve("CN:1023372750"))
            self.assertEqual(short_res.resolve("CN:102337275"), "CN:102337275")

            # Malformed historical files on disk (<9 or >9 digits) are ignored by list_known_account_uids
            # and never poison prefix repair or cold-start binding.
            cn_dir = root / "config" / "fishing_stats" / "CN"
            cn_dir.mkdir(parents=True, exist_ok=True)
            (cn_dir / "102337275.json").write_text("{}", encoding="utf-8")
            (cn_dir / "102337.json").write_text("{}", encoding="utf-8")
            (cn_dir / "1023372750.json").write_text("{}", encoding="utf-8")
            self.assertEqual(fs_mod.list_known_account_uids(root), ("102337275",))

            known_res = fs_mod.ResidentAccountResolver(root=root)
            known_res.confirm_account("CN:102337275")
            self.assertEqual(known_res.resolve("CN:1023372750"), "CN:102337275")

            # When local 9-digit account(s) already exist, a single-frame 1-digit OCR substitution on cold start
            # must NOT bind a ghost account; two consecutive hits confirm a genuine second account.
            glitch_res = fs_mod.ResidentAccountResolver(root=root)
            self.assertIsNone(glitch_res.resolve("CN:102837275"))
            self.assertEqual(glitch_res.resolve("CN:102337275"), "CN:102337275")

            second_acct_res = fs_mod.ResidentAccountResolver(root=root)
            self.assertIsNone(second_acct_res.resolve("CN:200000002"))
            self.assertEqual(second_acct_res.resolve("CN:200000002"), "CN:200000002")

            # Cold-start resolve() only scans the stats directory once.
            scan_calls = 0
            orig_list = fs_mod.list_known_account_uids

            def _counting_list(scan_root=None):
                nonlocal scan_calls
                scan_calls += 1
                return orig_list(scan_root)

            with patch.object(stats_accounts, "list_known_account_uids", side_effect=_counting_list):
                cold_res = fs_mod.ResidentAccountResolver(root=root)
                self.assertIsNone(cold_res.resolve("CN:999888"))
                self.assertEqual(scan_calls, 1)

    def test_multi_account_stats_disabled_forces_default_ledger_and_skips_uid_ocr(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocr_calls = 0

        class _CountingRuntime:
            def capture(self):
                return frame

            def ocr(self, *, roi, frame=None):
                nonlocal ocr_calls
                del roi, frame
                ocr_calls += 1
                return [_FakeHit("UID: 102337275", (1120, 697, 130, 18), 0.99)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Default (missing config or omitted field) keeps multi-account stats enabled.
            self.assertTrue(fs_mod.is_multi_account_stats_enabled(root))

            cfg_path = root / "config" / "mxu-Obsyc.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": True}}), encoding="utf-8")
            self.assertTrue(fs_mod.is_multi_account_stats_enabled(root))

            cfg_path.write_text(json.dumps({"settings": {"multiAccountStats": False}}), encoding="utf-8")
            self.assertFalse(fs_mod.is_multi_account_stats_enabled(root))

            rt = _CountingRuntime()
            tracker = fs_mod.FishingSessionTracker(
                "coastal",
                root=root,
                min_flush_interval_s=0.0,
                account_key="CN:102337275",
            )
            self.assertEqual(tracker.account_key, "default")
            self.assertFalse(tracker.bind_account_key("CN:102337275"))
            self.assertEqual(tracker.try_detect_account(rt, frame=frame), "default")
            self.assertEqual(ocr_calls, 0)

            tracker.record_catch("月亮鱼", casts=1)
            tracker.finish(status="completed")
            self.assertTrue(fs_mod.stats_path(root, "default").is_file())
            self.assertFalse(fs_mod.stats_path(root, "CN:102337275").exists())


class FishingStatsLegacyMigrationTests(unittest.TestCase):
    @staticmethod
    def _seed_session(
        root: Path,
        *,
        account_key: str,
        day_key: str,
        session_id: str,
        started_at: str,
        casts: int,
        catches: int,
        fish: dict[str, int],
        mode: str = "coastal",
        radiant_fish: dict[str, int] | None = None,
        status: str = "completed",
    ) -> None:
        ok = fs_mod.upsert_fishing_session(
            session_id=session_id,
            mode=mode,
            started_at=started_at,
            day_key=day_key,
            casts=casts,
            catches=catches,
            duration_secs=300,
            status=status,
            fish=fish,
            radiant_fish=radiant_fish,
            ended_at=started_at,
            root=root,
            account_key=account_key,
        )
        assert ok

    def test_fresh_upgrade_auto_merges_default_into_first_uid_and_archives_legacy_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-08",
                session_id="coastal-legacy-1",
                started_at="2026-12-08T09:00:00+08:00",
                casts=12,
                catches=10,
                fish={"沙丁鱼": 7, "东星斑": 2},
            )
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-09",
                session_id="spot-legacy-2",
                started_at="2026-12-09T11:00:00+08:00",
                casts=5,
                catches=4,
                fish={"月亮鱼": 1, "红衫鱼": 3},
                mode="spot",
                radiant_fish={"月亮鱼": 1},
            )

            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            roi = fs_mod.compute_uid_ocr_roi(frame.shape)
            rt = _FakeRuntime({roi: [_FakeHit("UID: 100000001", (1120, 697, 130, 18), 0.99)]}, live_frame=frame)

            tracker = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
            self.assertEqual(tracker.try_detect_account(rt, frame=frame), "CN:100000001")

            # Legacy default.json is already migrated & archived on bind, even before first catch.
            self.assertFalse(fs_mod.stats_path(root, "default").exists())
            archives = list(fs_mod.stats_dir(root).glob("default.migrated-*.json"))
            self.assertEqual(len(archives), 1)

            tracker.record_catch("青衣鱼", casts=2)
            tracker.finish(status="completed")

            doc = json.loads(fs_mod.stats_path(root, "CN:100000001").read_text(encoding="utf-8"))
            self.assertEqual(doc["schema_version"], fs_mod.SCHEMA_VERSION)
            self.assertEqual(doc["account_key"], "CN:100000001")
            self.assertEqual(doc["legacy_sources"], ["default"])
            self.assertTrue(isinstance(doc.get("migrated_at"), str) and doc["migrated_at"])
            self.assertEqual(doc["totals"]["total_sessions"], 3)
            self.assertEqual(doc["totals"]["total_catches"], 15)
            # 1 unidentified catch from coastal-legacy-1 (10 - 9 = 1) must be recomputed accurately.
            self.assertEqual(doc["totals"]["total_unidentified_catches"], 1)
            self.assertEqual(doc["totals"]["total_purple_catches"], 2)
            self.assertEqual(doc["totals"]["total_gold_rarity_catches"], 2)
            self.assertEqual(doc["totals"]["total_radiant_catches"], 1)
            self.assertEqual(doc["totals"]["first_recorded_at"], "2026-12-08T09:00:00+08:00")

    def test_existing_beta_split_merges_overlapping_days_deduplicates_sessions_and_stays_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulate v0.2.5 legacy history + v0.2.6-beta.1 split UID ledger already on disk.
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-07",
                session_id="coastal-d1",
                started_at="2026-12-07T08:00:00+08:00",
                casts=10,
                catches=8,
                fish={"沙丁鱼": 6, "大黄鱼": 1},
            )
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-10",
                session_id="coastal-overlap",
                started_at="2026-12-10T09:00:00+08:00",
                casts=4,
                catches=3,
                fish={"沙丁鱼": 3},
            )
            # Write an existing CN ledger manually (as created by v0.2.6-beta.1 before this fix)
            # containing both a newer version of `coastal-overlap` and a distinct evening session.
            cn_path = fs_mod.stats_path(root, "CN:100000001")
            overlap_newer = {
                "id": "2026-12-10-coastal-overlap",
                "session_id": "coastal-overlap",
                "mode": "coastal",
                "started_at": "2026-12-10T09:00:00+08:00",
                "updated_at": "2026-12-10T09:30:00+08:00",
                "ended_at": "2026-12-10T09:30:00+08:00",
                "duration_secs": 600,
                "status": "completed",
                "stop_reason": "",
                "casts": 6,
                "catches": 5,
                "gold_catches": 0,
                "purple_catches": 0,
                "gold_rarity_catches": 0,
                "radiant_catches": 0,
                "new_catches": 0,
                "unidentified_catches": 0,
                "eats": 0,
                "escaped": 0,
                "timeouts": 0,
                "red_pauses": 0,
                "record_harvest": True,
                "fish": {"沙丁鱼": 5},
            }
            evening_session = {
                **overlap_newer,
                "id": "2026-12-10-assist-eve",
                "session_id": "assist-eve",
                "mode": "assist",
                "started_at": "2026-12-10T20:00:00+08:00",
                "updated_at": "2026-12-10T20:20:00+08:00",
                "ended_at": "2026-12-10T20:20:00+08:00",
                "casts": 2,
                "catches": 2,
                "fish": {"月亮鱼": 2},
            }
            existing_days = {"2026-12-10": fs_mod._recompute_day({"sessions": [overlap_newer, evening_session]})}
            existing_doc = {
                "schema_version": fs_mod.SCHEMA_VERSION,
                "scope": "fishing_stats",
                "account_key": "CN:100000001",
                "updated_at": "2026-12-10T20:20:00+08:00",
                "totals": fs_mod._recompute_totals(existing_days),
                "days": existing_days,
            }
            fs_mod.write_json(cn_path, existing_doc)
            # Ensure legacy `coastal-overlap` has an older updated_at so the target version wins dedupe.
            legacy_path = fs_mod.stats_path(root, "default")
            legacy_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            legacy_raw["days"]["2026-12-10"]["sessions"][0]["updated_at"] = "2026-12-10T09:10:00+08:00"
            fs_mod.write_json(legacy_path, legacy_raw)

            self.assertTrue(fs_mod.migrate_legacy_default_ledger("CN:100000001", root=root))
            self.assertFalse(legacy_path.exists())

            merged = json.loads(cn_path.read_text(encoding="utf-8"))
            self.assertEqual(merged["schema_version"], 1)
            self.assertEqual(merged["legacy_sources"], ["default"])
            self.assertEqual(sorted(merged["days"].keys()), ["2026-12-07", "2026-12-10"])
            # 3 unique sessions total: coastal-d1 (8) + coastal-overlap newer (5) + assist-eve (2) = 15 catches.
            self.assertEqual(merged["totals"]["total_sessions"], 3)
            self.assertEqual(merged["totals"]["total_catches"], 15)
            self.assertEqual(merged["totals"]["total_unidentified_catches"], 1)
            self.assertEqual(merged["totals"]["total_purple_catches"], 1)
            self.assertEqual(merged["totals"]["total_gold_rarity_catches"], 2)
            self.assertEqual(
                [s["session_id"] for s in merged["days"]["2026-12-10"]["sessions"]],
                ["coastal-overlap", "assist-eve"],
            )

            # A subsequent OCR miss creating a new default.json MUST NOT be auto-merged again,
            # even if the archive file is later removed (protected by both archive and legacy_sources).
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-12",
                session_id="assist-later-miss",
                started_at="2026-12-12T10:00:00+08:00",
                casts=1,
                catches=1,
                fish={"红衫鱼": 1},
            )
            self.assertFalse(fs_mod.migrate_legacy_default_ledger("CN:100000001", root=root))
            for arc in fs_mod.stats_dir(root).glob("default.migrated-*.json"):
                arc.unlink()
            self.assertFalse(fs_mod.migrate_legacy_default_ledger("CN:100000001", root=root))
            self.assertTrue(fs_mod.stats_path(root, "default").is_file())

    def test_multi_account_beta_upgrade_targets_earliest_uid_and_skips_newer_default_or_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Legacy default (Dec 7), first recognized UID 100000001 (Dec 10), second UID 200000002 (Dec 11).
            self._seed_session(
                root,
                account_key="default",
                day_key="2026-12-07",
                session_id="legacy-s1",
                started_at="2026-12-07T08:00:00+08:00",
                casts=3,
                catches=3,
                fish={"沙丁鱼": 3},
            )
            for uid, day, started, fish in (
                ("CN:100000001", "2026-12-10", "2026-12-10T09:00:00+08:00", {"青衣鱼": 1}),
                ("CN:200000002", "2026-12-11", "2026-12-11T09:00:00+08:00", {"东星斑": 1}),
            ):
                p = fs_mod.stats_path(root, uid)
                day_doc = fs_mod._recompute_day(
                    {
                        "sessions": [
                            {
                                "id": f"{day}-seed",
                                "session_id": f"seed-{uid}",
                                "mode": "spot",
                                "started_at": started,
                                "updated_at": started,
                                "ended_at": started,
                                "duration_secs": 120,
                                "status": "completed",
                                "stop_reason": "",
                                "casts": 1,
                                "catches": 1,
                                "fish": fish,
                            }
                        ]
                    }
                )
                fs_mod.write_json(
                    p,
                    {
                        "schema_version": 1,
                        "scope": "fishing_stats",
                        "account_key": uid,
                        "updated_at": started,
                        "totals": fs_mod._recompute_totals({day: day_doc}),
                        "days": {day: day_doc},
                    },
                )

            # Even when fishing starts on the second UID, legacy default merges into the FIRST UID (100000001).
            self._seed_session(
                root,
                account_key="CN:200000002",
                day_key="2026-12-11",
                session_id="second-new",
                started_at="2026-12-11T15:00:00+08:00",
                casts=2,
                catches=2,
                fish={"红衫鱼": 2},
            )
            self.assertFalse(fs_mod.stats_path(root, "default").exists())
            doc_first = json.loads(fs_mod.stats_path(root, "CN:100000001").read_text(encoding="utf-8"))
            doc_second = json.loads(fs_mod.stats_path(root, "CN:200000002").read_text(encoding="utf-8"))
            self.assertEqual(doc_first["legacy_sources"], ["default"])
            self.assertEqual(doc_first["totals"]["total_catches"], 4)
            self.assertNotIn("legacy_sources", doc_second)
            self.assertEqual(doc_second["totals"]["total_catches"], 3)

        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            # Brand-new v0.2.6 user (CN ledger Dec 11) who hits a later OCR miss (default Dec 13) -> do NOT merge.
            self._seed_session(
                root2,
                account_key="CN:100000001",
                day_key="2026-12-11",
                session_id="uid-first",
                started_at="2026-12-11T10:00:00+08:00",
                casts=2,
                catches=2,
                fish={"沙丁鱼": 2},
            )
            self._seed_session(
                root2,
                account_key="default",
                day_key="2026-12-13",
                session_id="later-ocr-miss",
                started_at="2026-12-13T10:00:00+08:00",
                casts=1,
                catches=1,
                fish={"红衫鱼": 1},
            )
            self.assertFalse(fs_mod.migrate_legacy_default_ledger("CN:100000001", root=root2))
            self.assertTrue(fs_mod.stats_path(root2, "default").is_file())

        with tempfile.TemporaryDirectory() as tmp3:
            root3 = Path(tmp3)
            # Empty default.json (0 sessions) must not be archived or create empty legacy_sources.
            fs_mod.write_json(fs_mod.stats_path(root3, "default"), fs_mod._blank_ledger("default"))
            self.assertFalse(fs_mod.migrate_legacy_default_ledger("CN:100000001", root=root3))
            self.assertTrue(fs_mod.stats_path(root3, "default").is_file())
            self.assertFalse(fs_mod.stats_path(root3, "CN:100000001").exists())


class FishingStatsPollutedNewCatchesCleanupTests(unittest.TestCase):
    @staticmethod
    def _write_raw_ledger(
        root: Path,
        *,
        account_key: str,
        days_sessions: dict[str, list[dict[str, object]]],
        migrations: list[str] | None = None,
    ) -> Path:
        days: dict[str, dict[str, object]] = {}
        for day_key, sessions in days_sessions.items():
            days[day_key] = fs_mod._recompute_day({"sessions": sessions})
        doc: dict[str, object] = {
            "schema_version": fs_mod.SCHEMA_VERSION,
            "scope": "fishing_stats",
            "account_key": account_key,
            "updated_at": "2026-12-11T10:00:00+08:00",
            "totals": fs_mod._recompute_totals(days),
            "days": days,
        }
        if migrations is not None:
            doc["migrations"] = migrations
        path = fs_mod.stats_path(root, account_key)
        fs_mod.write_json(path, doc)
        return path

    @staticmethod
    def _make_session(
        session_id: str,
        *,
        mode: str = "coastal",
        started_at: str = "2026-12-11T01:00:00+08:00",
        updated_at: str | None = None,
        catches: int,
        new_catches: int,
        fish: dict[str, int] | None = None,
        radiant_fish: dict[str, int] | None = None,
    ) -> dict[str, object]:
        stamp = updated_at or started_at
        entry: dict[str, object] = {
            "id": f"day-{session_id}",
            "session_id": session_id,
            "mode": mode,
            "started_at": started_at,
            "updated_at": stamp,
            "ended_at": stamp,
            "duration_secs": 600,
            "status": "completed",
            "stop_reason": "",
            "casts": max(catches, 1),
            "catches": catches,
            "gold_catches": 0,
            "new_catches": new_catches,
            "eats": 0,
            "escaped": 0,
            "timeouts": 0,
            "red_pauses": 0,
            "record_harvest": True,
            "fish": dict(fish or {}),
        }
        if radiant_fish:
            entry["radiant_fish"] = dict(radiant_fish)
        return entry

    def test_polluted_sessions_cleaned_with_backup_and_other_fields_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_math = self._make_session(
                "coastal-392",
                started_at="2026-12-11T00:30:00+08:00",
                catches=392,
                new_catches=392,
                fish={"沙丁鱼": 200, "红衫鱼": 190, "月亮鱼": 2},
                radiant_fish={"月亮鱼": 1},
            )
            s_window = self._make_session(
                "coastal-25-empty-fish",
                started_at="2026-12-11T08:00:00+08:00",
                catches=25,
                new_catches=25,
                fish={},
            )
            s_partial = self._make_session(
                "coastal-25-partial-fish",
                started_at="2026-12-12T08:00:00+08:00",
                catches=25,
                new_catches=25,
                fish={"沙丁鱼": 1, "红衫鱼": 1},
            )
            s_normal = self._make_session(
                "spot-normal-50",
                mode="spot",
                started_at="2026-12-11T09:00:00+08:00",
                catches=50,
                new_catches=3,
                fish={"沙丁鱼": 47, "东星斑": 3},
            )
            ledger_path = self._write_raw_ledger(
                root,
                account_key="CN:100000001",
                days_sessions={
                    "2026-12-11": [s_math, s_window, s_normal],
                    "2026-12-12": [s_partial],
                },
            )
            original_raw = ledger_path.read_text(encoding="utf-8")

            cleaned = fs_mod.cleanup_polluted_new_catches_ledger("CN:100000001", root=root)
            self.assertEqual(cleaned, 3)

            backups = list(ledger_path.parent.glob("100000001.new-catches-backup-*.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), original_raw)

            doc = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertIn(fs_mod.POLLUTED_NEW_CATCHES_MIGRATION_ID, doc["migrations"])
            self.assertEqual(doc["totals"]["total_catches"], 492)
            self.assertEqual(doc["totals"]["total_new_catches"], 3)
            self.assertEqual(doc["totals"]["total_radiant_catches"], 1)
            self.assertEqual(doc["totals"]["total_gold_rarity_catches"], 2)
            self.assertEqual(doc["totals"]["total_purple_catches"], 3)
            self.assertEqual(doc["totals"]["fish"]["沙丁鱼"]["count"], 248)
            self.assertEqual(doc["totals"]["by_mode"]["coastal"]["new_catches"], 0)
            self.assertEqual(doc["totals"]["by_mode"]["spot"]["new_catches"], 3)
            self.assertEqual(doc["days"]["2026-12-11"]["summary"]["new_catches"], 3)
            self.assertEqual(doc["days"]["2026-12-12"]["summary"]["new_catches"], 0)

    def test_genuine_beginner_normal_and_pre_bug_sessions_are_not_modified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_beginner = self._make_session(
                "spot-beginner-2",
                mode="spot",
                started_at="2026-12-11T08:00:00+08:00",
                catches=2,
                new_catches=2,
                fish={"沙丁鱼": 1, "红衫鱼": 1},
            )
            s_normal = self._make_session(
                "coastal-normal-50",
                started_at="2026-12-11T09:00:00+08:00",
                catches=50,
                new_catches=3,
                fish={"沙丁鱼": 50},
            )
            s_pre_bug = self._make_session(
                "spot-pre-bug-10",
                mode="spot",
                started_at="2026-12-10T22:59:59+08:00",  # 14:59:59Z, before window
                catches=10,
                new_catches=10,
                fish={},
            )
            ledger_path = self._write_raw_ledger(
                root,
                account_key="default",
                days_sessions={
                    "2026-12-10": [s_pre_bug],
                    "2026-12-11": [s_beginner, s_normal],
                },
            )
            before = ledger_path.read_text(encoding="utf-8")

            cleaned = fs_mod.cleanup_polluted_new_catches_ledger("default", root=root)
            self.assertEqual(cleaned, 0)
            self.assertEqual(ledger_path.read_text(encoding="utf-8"), before)
            self.assertEqual(list(ledger_path.parent.glob("default.new-catches-backup-*.json")), [])

    def test_pre_bug_mathematically_impossible_session_is_still_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_impossible = self._make_session(
                "pre-bug-impossible",
                started_at="2026-12-09T10:00:00+08:00",
                catches=10,
                new_catches=10,
                fish={"沙丁鱼": 2, "红衫鱼": 1},  # max_possible = 2 + (10 - 3) = 9 < 10
            )
            ledger_path = self._write_raw_ledger(
                root,
                account_key="default",
                days_sessions={"2026-12-09": [s_impossible]},
            )
            self.assertEqual(fs_mod.cleanup_polluted_new_catches_ledger("default", root=root), 1)
            doc = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["totals"]["total_new_catches"], 0)

    def test_distinct_high_count_and_post_window_sessions_are_not_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # (a) catches >= 10 with unidentified == 0 (all distinct fish): Rule 1 proves valid,
            # Rule 2 must NOT override it even inside the beta.1 time window.
            distinct_10 = {f"测试鱼种{i}": 1 for i in range(1, 11)}
            s_all_distinct = self._make_session(
                "spot-all-distinct-10",
                mode="spot",
                started_at="2026-12-11T08:00:00+08:00",
                catches=10,
                new_catches=10,
                fish=distinct_10,
            )
            # (b) post-window high-count session with unidentified > 0 must NOT be cleared.
            s_post_window = self._make_session(
                "coastal-post-window-15",
                started_at="2026-12-13T00:00:01+08:00",  # 2026-12-12T16:00:01Z, past upper bound
                catches=15,
                new_catches=15,
                fish={},
            )
            ledger_path = self._write_raw_ledger(
                root,
                account_key="CN:100000001",
                days_sessions={
                    "2026-12-11": [s_all_distinct],
                    "2026-12-13": [s_post_window],
                },
            )
            before = ledger_path.read_text(encoding="utf-8")

            self.assertFalse(fs_mod.is_polluted_new_catches_session(s_all_distinct))
            self.assertFalse(fs_mod.is_polluted_new_catches_session(s_post_window))
            self.assertEqual(fs_mod.cleanup_polluted_new_catches_ledger("CN:100000001", root=root), 0)
            self.assertEqual(ledger_path.read_text(encoding="utf-8"), before)
            self.assertEqual(list(ledger_path.parent.glob("100000001.new-catches-backup-*.json")), [])

    def test_idempotency_and_post_migration_sessions_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_polluted = self._make_session(
                "coastal-polluted",
                started_at="2026-12-11T01:00:00+08:00",
                catches=20,
                new_catches=20,
                fish={"沙丁鱼": 20},
            )
            ledger_path = self._write_raw_ledger(
                root,
                account_key="CN:100000001",
                days_sessions={"2026-12-11": [s_polluted]},
            )

            self.assertEqual(fs_mod.cleanup_polluted_new_catches_ledger("CN:100000001", root=root), 1)
            backups_after_first = list(ledger_path.parent.glob("100000001.new-catches-backup-*.json"))
            self.assertEqual(len(backups_after_first), 1)

            # Second cleanup must be a no-op with no second backup.
            self.assertEqual(fs_mod.cleanup_polluted_new_catches_ledger("CN:100000001", root=root), 0)
            self.assertEqual(len(list(ledger_path.parent.glob("100000001.new-catches-backup-*.json"))), 1)

            # Post-migration session with catches == new_catches == 12 must NOT be mutated
            # because the ledger is already marked migrated.
            ok = fs_mod.upsert_fishing_session(
                session_id="post-migration-12",
                mode="spot",
                started_at="2026-12-12T10:00:00+08:00",
                day_key="2026-12-12",
                casts=12,
                catches=12,
                new_catches=12,
                duration_secs=300,
                status="completed",
                fish={},
                root=root,
                account_key="CN:100000001",
            )
            self.assertTrue(ok)
            self.assertEqual(fs_mod.cleanup_polluted_new_catches_ledger("CN:100000001", root=root), 0)
            doc = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["totals"]["total_new_catches"], 12)
            self.assertEqual(len(list(ledger_path.parent.glob("100000001.new-catches-backup-*.json"))), 1)

    def test_upsert_and_legacy_default_merge_trigger_cleanup_automatically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_raw_ledger(
                root,
                account_key="default",
                days_sessions={
                    "2026-12-11": [
                        self._make_session(
                            "legacy-polluted",
                            started_at="2026-12-11T01:00:00+08:00",
                            catches=40,
                            new_catches=40,
                            fish={"沙丁鱼": 40},
                        )
                    ]
                },
            )
            # Upserting into the first recognized UID merges default.json and cleans polluted new_catches.
            ok = fs_mod.upsert_fishing_session(
                session_id="uid-clean-1",
                mode="coastal",
                started_at="2026-12-12T09:00:00+08:00",
                day_key="2026-12-12",
                casts=5,
                catches=5,
                new_catches=1,
                duration_secs=300,
                status="completed",
                fish={"红衫鱼": 5},
                root=root,
                account_key="CN:100000001",
            )
            self.assertTrue(ok)
            doc = json.loads(fs_mod.stats_path(root, "CN:100000001").read_text(encoding="utf-8"))
            self.assertEqual(doc["totals"]["total_catches"], 45)
            self.assertEqual(doc["totals"]["total_new_catches"], 1)
            self.assertIn(fs_mod.POLLUTED_NEW_CATCHES_MIGRATION_ID, doc["migrations"])

        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            self._write_raw_ledger(
                root2,
                account_key="default",
                days_sessions={
                    "2026-12-11": [
                        self._make_session("d-polluted", catches=15, new_catches=15, fish={"沙丁鱼": 15})
                    ]
                },
            )
            self._write_raw_ledger(
                root2,
                account_key="CN:200000002",
                days_sessions={
                    "2026-12-11": [
                        self._make_session("cn-polluted", catches=30, new_catches=30, fish={"红衫鱼": 30})
                    ]
                },
            )
            res = fs_mod.cleanup_all_polluted_new_catches_ledgers(root=root2)
            self.assertEqual(res, {"default": 1, "CN:200000002": 1})
            # Running again returns empty dict.
            self.assertEqual(fs_mod.cleanup_all_polluted_new_catches_ledgers(root=root2), {})


class FishingSessionAppVersionTests(unittest.TestCase):
    def test_tracker_records_normalized_app_version_from_env_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict("os.environ", {"PI_OBSYC_APP_VERSION": " v0.2.6-beta.8 ", "PI_OBSYC_FISHING_STATS": "1"}):
                tracker = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
                tracker.record_catch("沙丁鱼", casts=1)
                self.assertTrue(tracker.finish(status="completed", casts=1, catches=1))

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc = next(iter(doc["days"].values()))
            self.assertEqual(day_doc["sessions"][0]["app_version"], "0.2.6-beta.8")

        # Without env var, falls back to interface.json version even if an earlier call saw a missing ROOT.
        import os

        with tempfile.TemporaryDirectory() as missing_root, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_without = {k: v for k, v in os.environ.items() if k != "PI_OBSYC_APP_VERSION"}
            env_without["PI_OBSYC_FISHING_STATS"] = "1"
            with patch.dict("os.environ", env_without, clear=True):
                with patch.object(fs_mod, "ROOT", Path(missing_root)):
                    self.assertIsNone(fs_mod.resolve_session_app_version())
                tracker2 = fs_mod.FishingSessionTracker("bazaar_bridge", root=root, min_flush_interval_s=0.0)
                tracker2.record_catch("虹鳟", casts=1)
                self.assertTrue(tracker2.finish(status="completed", casts=1, catches=1))

            doc2 = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            day_doc2 = next(iter(doc2["days"].values()))
            interface_ver = json.loads((fs_mod.ROOT / "interface.json").read_text(encoding="utf-8"))["version"]
            self.assertEqual(day_doc2["sessions"][0]["app_version"], interface_ver)

    def test_historical_app_version_is_preserved_across_new_sessions_and_upserts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict("os.environ", {"PI_OBSYC_APP_VERSION": "0.2.6-beta.6", "PI_OBSYC_FISHING_STATS": "1"}):
                t1 = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
                t1.record_catch("沙丁鱼", casts=2)
                self.assertTrue(t1.finish(status="completed", casts=2, catches=1))

            with patch.dict("os.environ", {"PI_OBSYC_APP_VERSION": "0.2.6-beta.8", "PI_OBSYC_FISHING_STATS": "1"}):
                t2 = fs_mod.FishingSessionTracker("coastal", root=root, min_flush_interval_s=0.0)
                t2.record_catch("青衣鱼", casts=1)
                self.assertTrue(t2.finish(status="completed", casts=1, catches=1))

            # Updating t1 without app_version must preserve its historical "0.2.6-beta.6" tag.
            self.assertTrue(
                fs_mod.upsert_fishing_session(
                    session_id=t1.session_id,
                    mode="coastal",
                    started_at=t1.started_at,
                    day_key=t1.day_key,
                    casts=2,
                    catches=1,
                    duration_secs=60,
                    status="completed",
                    fish={"沙丁鱼": 1},
                    root=root,
                )
            )

            doc = json.loads(fs_mod.stats_path(root).read_text(encoding="utf-8"))
            sessions = doc["days"][t1.day_key]["sessions"]
            self.assertEqual([s.get("app_version") for s in sessions], ["0.2.6-beta.6", "0.2.6-beta.8"])


if __name__ == "__main__":
    unittest.main()
