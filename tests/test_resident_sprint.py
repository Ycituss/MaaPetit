"""Offline regression coverage for the resident auto-sprint toggle."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from obsyc.agent.game_view import GameViewport
from obsyc.agent.navigation.beacon_nav import sprint_button_state

ROOT = Path(__file__).resolve().parents[1]


def sprint_frame(*, running: bool) -> np.ndarray:
    frame = np.full((720, 1280, 3), (48, 52, 58), dtype=np.uint8)
    if running:
        cv2.circle(frame, (1224, 670), 21, (32, 170, 235), thickness=-1)
        cv2.circle(frame, (1224, 670), 15, (42, 200, 244), thickness=-1)
    runner = np.array([
        (1218, 651), (1221, 655), (1228, 655), (1234, 660),
        (1236, 665), (1231, 671), (1225, 672), (1233, 677),
        (1238, 675), (1240, 680), (1233, 688), (1228, 684),
        (1222, 677), (1218, 674), (1212, 682), (1207, 680),
        (1209, 674), (1215, 668), (1219, 667), (1217, 661),
    ], dtype=np.int32)
    cv2.fillPoly(frame, [runner], (220, 241, 253))
    return frame


class TestResidentAutoSprint(unittest.TestCase):
    def test_option_defaults_off_and_sets_only_the_resident_node(self) -> None:
        config = json.loads((ROOT / "tasks/Exploration.json").read_text(encoding="utf-8"))
        option = config["option"]["AssistAutoSprint"]
        self.assertEqual(option["default_case"], "No")
        self.assertEqual(
            {case["name"]: case["pipeline_override"] for case in option["cases"]},
            {
                "Yes": {"Obsyc_Assist_AutoSprint": {"custom_action_param": {"value": True}}},
                "No": {"Obsyc_Assist_AutoSprint": {"custom_action_param": {"value": False}}},
            },
        )

    def test_runner_and_glow_in_windowed_and_fullscreen_capture(self) -> None:
        viewport = GameViewport((1280, 800), 0, 800)
        missing = np.full((720, 1280, 3), (48, 52, 58), dtype=np.uint8)
        cv2.circle(missing, (1224, 670), 21, (32, 170, 235), thickness=-1)
        for frame, expected in ((sprint_frame(running=False), False), (sprint_frame(running=True), True), (missing, None)):
            with self.subTest(expected=expected):
                self.assertIs(sprint_button_state(frame), expected)
                full = cv2.copyMakeBorder(frame, 80, 0, 0, 0, cv2.BORDER_CONSTANT)
                self.assertIs(
                    sprint_button_state(viewport.normalize(full), vertical_scale=viewport.vertical_scale),
                    expected,
                )
