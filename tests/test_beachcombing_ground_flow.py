"""Synthetic 1280x720 rendered motion, independent of the game and controller."""
import cv2
import numpy as np
import pytest

from obsyc.agent.beachcombing.ground_flow import CrabGroundFlow
from obsyc.agent.beachcombing_ai import SEG_BEACH_SAND, SEG_SHALLOW_SHOAL, BeachDetection


def scene():
    texture = np.random.default_rng(7).integers(70, 170, (180, 320), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(texture, (1280, 720)), cv2.COLOR_GRAY2BGR)


def crab(x=640, y=300):
    return BeachDetection(1, 0.9, (x - 25, y - 20, x + 25, y + 20))


def seeded(kind=SEG_BEACH_SAND):
    tracker = CrabGroundFlow()
    tracker.seed(np.full((192, 320), kind, np.uint8))
    return tracker


@pytest.mark.parametrize("camera", [(0, 0), (-50, 0)])
def test_centered_crab_running_right_on_left_scrolling_sand(camera):
    tracker = seeded()
    a = scene()
    b = np.roll(a, -20, axis=1)
    tracker.project(a, b, crab(), camera, 0.1, 0)
    assert tracker.shift == pytest.approx((-20, 0), abs=1)
    tracker.observe(crab(), crab(), 0.1, 0)
    assert tracker.velocity == pytest.approx((200, 0), abs=10)
    # Camera stops. Crab remains hidden for two frames and the lead decays.
    tracker.project(b, b, crab(), (0, 0), 0.1, 0)
    assert tracker.shift == pytest.approx((20, 0), abs=2)
    tracker.project(b, b, crab(), (0, 0), 0.1, 1)
    assert tracker.shift == pytest.approx((33, 0), abs=2)
    tracker.observe(crab(), crab(680), 0.1, 2)
    assert tracker.velocity is None


def test_static_crab_translates_with_sand_and_prediction_expires():
    tracker = seeded()
    a = scene()
    b = np.roll(a, (12, 16), axis=(0, 1))
    tracker.project(a, b, crab(), (12, 3), 0.1, 0)
    tracker.observe(crab(), crab(656, 312), 0.1, 0)
    assert tracker.velocity == pytest.approx((0, 0), abs=10)
    for misses in range(4):
        tracker.project(b, b, crab(656, 312), (0, 0), 0.1, misses)
    assert tracker.shift is None and tracker.velocity is None


@pytest.mark.parametrize("reason", ["water", "player", "target", "turn", "long", "inconsistent"])
def test_no_prediction_from_unreliable_ground(reason):
    tracker = seeded(SEG_SHALLOW_SHOAL if reason == "water" else SEG_BEACH_SAND)
    a = scene()
    if reason in ("player", "target"):
        region = np.s_[300:535, 530:750] if reason == "player" else np.s_[280:320, 615:665]
        flat = np.full_like(a, 120)
        flat[region] = a[region]
        a = flat
    b = scene() if reason == "inconsistent" else np.roll(a, -16, axis=1)
    if reason == "inconsistent":
        b = np.flip(b, axis=1).copy()
    tracker.project(a, b, crab(), (500 if reason == "turn" else 0, 0), 0.25 if reason == "long" else 0.08, 0)
    assert tracker.shift is None and tracker.velocity is None
