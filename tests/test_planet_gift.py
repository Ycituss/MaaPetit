import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from obsyc.agent.action.assist import planet_gift as gift

ROOT = Path(__file__).resolve().parents[1]


def scene(*keys, vertical=1.0):
    frame = np.zeros((720, 1280, 3), np.uint8)
    templates = gift._templates(vertical)
    for key, x, y in keys:
        template = templates[key][0]
        h, w = template.shape
        frame[y:y+h, x:x+w] = template[:, :, None]
    return frame


def test_opt_in():
    options = json.loads((ROOT / "tasks/Exploration.json").read_text("utf8"))["option"]
    pipeline = json.loads((ROOT / "resource/pipeline/exploration.json").read_text("utf8"))
    key = "Obsyc_Assist_PlanetGift"
    option = options["AssistPlanetGift"]
    assert option["default_case"] == "No"
    assert pipeline[key]["custom_action_param"]["value"] is False
    for case in option["cases"]:
        assert case["pipeline_override"][key]["custom_action_param"]["value"] is (case["name"] == "Yes")


@pytest.mark.parametrize("vertical", [1., .9])
def test_send_cools_from_click_completion_even_at_same_stand(monkeypatch, vertical):
    now = 0.
    monkeypatch.setattr(gift, "wall_time", SimpleNamespace(monotonic=lambda: now))
    helper = gift.PlanetGift(lambda _: None)
    actions = []

    def click(x, y):
        nonlocal now
        actions.append((x, y))
        now += .125
        return True

    def interact():
        actions.append("F")
        return True

    def step(*keys):
        return helper.step(scene(*keys, vertical=vertical), vertical, interact, click)

    prompt = ("prompt", 890, 428)
    panel = ("panel", 915, 14)
    box = ("box", 918, 82)
    selected = [panel, ("name", 668, 213), ("send", 741, 460)]
    assert step(prompt)
    now = 1.
    assert step(panel, box)
    now = 2.
    assert step(*selected)
    assert actions == ["F", (936, 82 + round(28*vertical)//2), (765, 460 + round(30*vertical)//2)]
    now = 7.124
    assert not step(prompt)
    now = 7.125
    assert step(prompt)
    assert actions[-1] == "F"


def test_resume_only_when_name_and_send_align(monkeypatch):
    monkeypatch.setattr(gift, "wall_time", SimpleNamespace(monotonic=lambda: 10.))
    helper = gift.PlanetGift(lambda _: None)
    panel = ("panel", 915, 14)
    name = ("name", 668, 213)
    send = ("send", 741, 460)
    actions = []

    def click(x, y):
        actions.append((x, y))
        return True

    def step(*keys):
        return helper.step(scene(panel, *keys), 1., lambda: False, click)

    assert not step(name)
    assert not step(send)
    assert not step(name, ("send", 540, 460))
    assert not actions
    assert step(name, send)
    assert actions == [(765, 475)]


def test_selection_timeout_never_sends(monkeypatch):
    now = 0.
    monkeypatch.setattr(gift, "wall_time", SimpleNamespace(monotonic=lambda: now))
    helper = gift.PlanetGift(lambda _: None)
    panel = scene(("panel", 915, 14), ("box", 918, 82))
    assert helper.step(panel, 1., lambda: False, lambda x, y: True)
    now = 1.
    assert not helper.step(panel, 1., lambda: False, lambda x, y: pytest.fail("reselected"))
    now = 9.
    assert not helper.step(panel, 1., lambda: False, lambda x, y: pytest.fail("timed out"))
    assert helper.stage == gift.Stage.READY

@pytest.mark.parametrize("shape", [(0, 0), (195, 1200), (720, 750)])
def test_small_roi_never_matches(shape):
    assert gift._locate(np.zeros(shape, np.uint8), "prompt", gift._templates(1.)["prompt"])[0] < 0


def test_closed_panel_resets_after_two_misses_without_clicking_stale_details(monkeypatch):
    now = 0.
    monkeypatch.setattr(gift, "wall_time", SimpleNamespace(monotonic=lambda: now))
    helper = gift.PlanetGift(lambda _: None)
    panel = ("panel", 915, 14)
    assert helper.step(scene(panel, ("box", 918, 82)), 1., lambda: False, lambda x, y: True)
    for now, visible in [(1., False), (1.25, True), (1.5, False), (1.75, False)]:
        frame = scene(panel) if visible else scene(("name", 668, 213), ("send", 741, 460))
        assert not helper.step(frame, 1., lambda: False, lambda x, y: pytest.fail("stale click"))
        assert helper.stage == (gift.Stage.READY if now == 1.75 else gift.Stage.SELECTED)


def test_pause_invalidates_picture(monkeypatch):
    from obsyc.agent.action.assist import hands
    session = SimpleNamespace(generation=1, waiting=False)
    monkeypatch.setattr(hands, "active_session", lambda: session)
    fake = SimpleNamespace(stopped_by_now=False, window=SimpleNamespace(foreground=lambda: True), _viewport_generation=1)
    assert hands.Hands.picture_current(fake)
    session.waiting = True
    assert not hands.Hands.picture_current(fake)
    session.waiting = False
    session.generation += 1
    assert not hands.Hands.picture_current(fake)
