"""Offline tests for radiant-catch client event propagation."""

from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from obsyc.agent import client_events as ce
from obsyc.agent import fishing_shared as fs
from obsyc.agent import fishing_vision as fv
from obsyc.agent.action import coastal_fishing as cf
from obsyc.agent.action.coastal_patrol import casting as casting_mod
from obsyc.agent.network_recovery import NetworkReconnectGuard
from tests._fishing_fakes import FakeDialogueDetector, FakeFishingVision


class _Runtime:
    def __init__(self) -> None:
        self.stopped = False
        self.logs: list[str] = []

    def log(self, message: str, **_kwargs) -> None:
        self.logs.append(message)

    def sleep(self, _seconds: float) -> None:
        pass


class ClientEventTests(unittest.TestCase):
    def test_radiant_catch_event_has_versioned_wire_contract(self) -> None:
        with patch.object(ce, "_write_event_line") as write_line:
            ce.emit_radiant_catch(
                mode="coastal",
                fish_name=" 青鱼\n焕彩个体 ",
                cast_index=12,
            )

        wire = write_line.call_args.args[0]
        self.assertTrue(wire.startswith(ce.CLIENT_EVENT_PREFIX))
        event = json.loads(wire.removeprefix(ce.CLIENT_EVENT_PREFIX))
        self.assertEqual(event["v"], 1)
        self.assertEqual(event["kind"], "fishing.radiant_catch")
        self.assertEqual(event["data"], {
            "mode": "coastal",
            "fish_name": "青鱼 焕彩个体",
            "cast_index": 12,
        })
        self.assertEqual(len(event["event_id"]), 32)

    def test_radiant_catch_event_normalizes_unknown_name_and_negative_cast(self) -> None:
        with patch.object(ce, "_write_event_line") as write_line:
            ce.emit_radiant_catch(mode="coastal", fish_name="  ", cast_index=-3)

        event = json.loads(
            write_line.call_args.args[0].removeprefix(ce.CLIENT_EVENT_PREFIX)
        )
        self.assertIsNone(event["data"]["fish_name"])
        self.assertEqual(event["data"]["cast_index"], 0)

    def test_radiant_catch_event_encodes_inland_lake_mode(self) -> None:
        with patch.object(ce, "_write_event_line") as write_line:
            ce.emit_radiant_catch(mode="inland_lake", fish_name="鲤鱼", cast_index=4)

        event = json.loads(
            write_line.call_args.args[0].removeprefix(ce.CLIENT_EVENT_PREFIX)
        )
        self.assertEqual(event["data"], {
            "mode": "inland_lake",
            "fish_name": "鲤鱼",
            "cast_index": 4,
        })

    def test_radiant_catch_event_rejects_unsupported_mode(self) -> None:
        with patch.object(ce, "_write_event_line") as write_line:
            with self.assertRaisesRegex(ValueError, "unsupported radiant-catch mode"):
                ce.emit_radiant_catch(mode="spot", fish_name="青鱼", cast_index=1)  # type: ignore[arg-type]
        write_line.assert_not_called()


class CoastalRadiantEmissionTests(unittest.TestCase):
    def _call_wrapper(self, outcome: fs.CastReelOutcome):
        runtime = _Runtime()
        action = cf.CoastalFishingAction()
        with patch.object(casting_mod, "finish_cast_and_reel", return_value=outcome):
            return action._finish_cast_and_reel(
                runtime,
                SimpleNamespace(),
                SimpleNamespace(),
                SimpleNamespace(detect=lambda _frame: None),
                SimpleNamespace(),
                bite_timeout=10.0,
                reel_timeout=10.0,
                record_harvest=False,
                cast_idx=7,
                tracker=cf.CoastalAdaptiveTracker(),
                network_guard=NetworkReconnectGuard(),
            )

    def test_emits_once_for_completed_coastal_radiant_catch(self) -> None:
        outcome = fs.CastCaught(name="青鱼", is_radiant=True)
        with patch.object(casting_mod, "emit_radiant_catch") as emit:
            result = self._call_wrapper(outcome)

        self.assertIs(result, outcome)
        emit.assert_called_once_with(mode="coastal", fish_name="青鱼", cast_index=7)

    def test_does_not_emit_for_normal_or_stopped_catch(self) -> None:
        with patch.object(casting_mod, "emit_radiant_catch") as emit:
            self._call_wrapper(fs.CastCaught(name="沙丁鱼"))
            self._call_wrapper(
                fs.CastCaught(name="青鱼", is_radiant=True, stopped=True)
            )

        emit.assert_not_called()

    def test_detect_radiant_keeps_detection_when_harvest_recording_is_off(self) -> None:
        runtime = _Runtime()
        recognize = Mock(
            return_value=fv.CatchOcrResult(name="青鱼", is_radiant=True)
        )

        with (
            patch.object(fv, "inspect_catch_toast_rarity", return_value=(None, None)),
            patch.object(fv, "recognize_catch_info", recognize),
        ):
            result = fs.settle_catch_outcome(
                runtime,
                FakeFishingVision(),
                FakeDialogueDetector(),
                reel_outcome="caught",
                cast_idx=1,
                red_pauses=0,
                record_harvest=False,
                detect_radiant=True,
                toast_frames=("frame",),
            )

        recognize.assert_called_once()
        self.assertTrue(result.is_radiant)
        self.assertIsNone(result.name)

    def test_dialogue_miss_checks_toast_without_recording_or_screenshots(self) -> None:
        runtime = Mock(stopped=False, capture_vertical_scale=1.0)
        vision = Mock(tool_tab_ready=True)
        vision.is_tool_visible.return_value = True
        detector = Mock()
        detector.detect.side_effect = [SimpleNamespace(kind="teardrop"), None]
        toast_frames = ("toast",)
        with (
            patch.object(fv, "_read_catch_dialogue", return_value=fv.CatchOcrResult("青鱼")),
            patch.object(fv, "recognize_catch_info", return_value=fv.CatchOcrResult("青鱼", True)) as fallback,
            patch.object(fv, "inspect_catch_toast_rarity", return_value=(None, None)),
        ):
            result = fs.settle_catch_outcome(
                runtime,
                vision,
                detector,
                reel_outcome="new_catch",
                cast_idx=1,
                red_pauses=0,
                record_harvest=False,
                detect_radiant=True,
                dialogue_frame="dialogue",
                toast_frames=toast_frames,
            )

        fallback.assert_called_once_with(
            runtime, toast_frames=toast_frames, live_fallback=False, screenshot_dir=None,
            mask_screenshot_uid=True, mask_phone_uid=False,
        )
        self.assertTrue(result.is_radiant)
        self.assertIsNone(result.name)

    def test_harvest_recording_off_still_skips_ocr_without_radiant_detection(self) -> None:
        recognize = Mock()

        with (
            patch.object(fv, "inspect_catch_toast_rarity", return_value=(None, None)),
            patch.object(fv, "recognize_catch_info", recognize),
        ):
            result = fs.settle_catch_outcome(
                _Runtime(),
                FakeFishingVision(),
                FakeDialogueDetector(),
                reel_outcome="caught",
                cast_idx=1,
                red_pauses=0,
                record_harvest=False,
                toast_frames=("frame",),
            )

        recognize.assert_not_called()
        self.assertFalse(result.is_radiant)


if __name__ == "__main__":
    unittest.main()
