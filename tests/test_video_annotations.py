"""The video channel must use the same results and coordinate system as the action."""

import mmap
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from obsyc.agent import inland_fishing_vision, shop_layout_vision, task_video, video_annotations as annotations
from obsyc.agent.action import claim_tasks, inland_lake_fishing as pond
from obsyc.agent.coastal_ai import FishDetection
from obsyc.agent.video_annotations import Focus, Input, Label
from obsyc.agent.daily import runtime
from obsyc.agent.navigation.line_contour import LineContour2DPlan
from obsyc.agent.recognition import ui_template


@pytest.fixture
def clock(monkeypatch):
    # A slow scan or a descheduled test worker must not expire the viewer or its marks.
    clock = Mock(return_value=7.0)
    monkeypatch.setattr(annotations, "time", SimpleNamespace(monotonic=clock))
    return clock


@pytest.fixture
def channel(monkeypatch, clock):
    with mmap.mmap(-1, 2048) as shared:
        monkeypatch.setattr(annotations, "_channel", lambda: shared)
        assert annotations.snapshot() == {}
        yield shared


@pytest.fixture
def frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def test_ocr_restores_coordinates_without_sending_text_or_an_invented_score(channel, frame):
    detail = SimpleNamespace(
        filtered_results=[], all_results=[], best_result=None,
        raw_detail={"filtered": [{"text": "private-name", "box": [400, 100, 80, 40]}]},
    )
    action = runtime.Runtime.__new__(runtime.Runtime)
    action.context = Mock()
    action.context.run_recognition.return_value = detail
    action.frame_viewport = SimpleNamespace(horizontal_scale=0.75)
    hits = action.ocr(frame=frame, anchor="world")
    assert hits[0].text == "private-name"
    assert hits[0].box == (300, 100, 60, 40)
    assert annotations.snapshot() == {"boxes": [hits[0].box], "labels": [(Label.OCR, -1)]}
    assert b"private-name" not in channel[:]
    action.context.run_recognition.assert_called_once()


def test_only_normalized_frames_contribute_custom_matches(channel, frame, monkeypatch):
    icon = np.random.default_rng(14).integers(0, 2, (25, 65), dtype=np.uint8) * 255
    frame[20:45, 12:77] = icon[:, :, None]
    monkeypatch.setattr(ui_template, "prepared_template", lambda *a, **kw: SimpleNamespace(image=icon))
    detector = ui_template.UITemplateRecognition()
    argv = SimpleNamespace(image=frame[:200], custom_recognition_param={"template": "button.png"})
    box = (12, 20, 65, 25)
    assert tuple(detector.analyze(None, argv).box) == box
    assert annotations.snapshot() == {}
    argv.image = frame
    assert tuple(detector.analyze(None, argv).box) == box
    assert annotations.snapshot() == {"boxes": [box], "labels": [(Label.TEMPLATE, 1000)]}
    frame.fill(0)
    assert detector.analyze(None, argv).box is None
    assert annotations.snapshot() == {"boxes": [box], "labels": [(Label.TEMPLATE, 1000)]}


def test_shop_grid_draws_all_accepted_coins(channel, frame):
    icon = np.random.default_rng(7).integers(0, 256, (17, 19, 3), dtype=np.uint8)
    for x in (100, 705, 861):
        frame[307:324, x:x + 19] = icon
    centers = shop_layout_vision.detect_coin_centers(frame, template=icon, threshold=0.99)
    assert len(centers) == 2
    assert sorted(annotations.snapshot()["boxes"]) == [(705, 307, 19, 17), (861, 307, 19, 17)]
    assert annotations.snapshot()["labels"] == [(Label.COIN, 1000)] * 2


def test_single_probe_keeps_existing_result_on_miss_and_bounds_batch_size(channel):
    hit = SimpleNamespace(box=(30, 70, 12, 10))
    detect = annotations.show_box(lambda result: result)
    assert detect(hit) is hit
    assert detect(None) is None
    assert annotations.snapshot() == {"boxes": [hit.box], "labels": [(Label.MATCH, -1)]}
    results = [SimpleNamespace(box=(i, 70, 12, 10)) for i in range(50)]
    assert annotations.show_boxes(lambda: results)() is results
    assert annotations.snapshot()["boxes"] == [hit.box for hit in results[:32]]


def test_claim_match_includes_roi_offset_without_click(channel, frame):
    icon = np.random.default_rng(13).integers(0, 256, (30, 20, 3), dtype=np.uint8)
    frame[150:180, 280:300] = icon
    assert claim_tasks._match_template_center(frame, icon, (200, 100, 200, 150)) == (290, 165)
    assert annotations.snapshot() == {"boxes": [(280, 150, 20, 30)], "labels": [(Label.TEMPLATE, 1000)]}


def test_pond_scan_and_route_reach_renderer_with_hud_off(channel, frame, monkeypatch):
    detector = Mock()
    fish = FishDetection(310, 215, (290, 200, 40, 30), 1200, 0.95, False, 300)
    detector.detect.side_effect = [[fish], []]
    monkeypatch.setattr(inland_fishing_vision, "get_fish_detector", lambda: detector)
    monkeypatch.setattr(pond.debug_hud, "is_active", lambda: False)
    plan = LineContour2DPlan(found=True, at_dead_end=False, target_xy=(640, 300), preview_xy=(600, 220))
    pond._update_inland_patrol_hud(plan, Mock(), Mock())
    hits = inland_fishing_vision.detect_inland_fish_shadows(frame, use_inland_seg=False)
    assert len(hits) == detector.detect.call_count == 1
    marks = annotations.snapshot()
    assert marks["boxes"] == [hits[0].box] == [fish.box]
    assert marks["path"] == [pond.PLAYER_TILE_CENTER_XY, plan.target_xy, plan.preview_xy]
    rendered = task_video.render(frame, 1, 0, marks)
    assert marks["labels"] == [(Label.FISH, 950)]
    assert tuple(rendered[200, 290]) == (40, 178, 255)
    assert tuple(rendered[350, 640]) == (40, 204, 255)
    assert np.any(rendered[152:193, 290:420])
    assert np.any(rendered[246:267, 616:629, 1] > 220)
    assert inland_fishing_vision.detect_inland_fish_shadows(frame, use_inland_seg=False) == []
    assert annotations.snapshot() == {"path": marks["path"]}
    pond._update_inland_patrol_hud(LineContour2DPlan(False, False), Mock(), Mock())
    assert annotations.snapshot() == {}


def test_no_subscriber_does_not_read_detections(monkeypatch):
    monkeypatch.setattr(annotations, "_channel", lambda: None)

    class Unread:
        @property
        def box(self):
            raise AssertionError("inactive preview inspected a result")

    hits = [Unread()]
    assert annotations.show_boxes(lambda: hits)() is hits
    assert annotations.show_box(lambda: hits[0])() is hits[0]
    assert annotations.show_fish(lambda: hits)() is hits


@pytest.mark.parametrize("preview", [(0, 0), (640, 240)])
def test_route_skips_unset_or_duplicate_preview_points(channel, preview):
    annotations.publish_route((640, 450), (640, 240), preview)
    assert annotations.snapshot() == {"path": [(640, 450), (640, 240)]}


def test_scores_stay_with_their_scan_even_with_identical_timestamps(channel, frame):
    box = (390, 180, 72, 50)
    annotations.publish_frame_boxes(frame, [box], label=Label.OCR, scores=[0.765])
    before = annotations.snapshot()
    assert before["labels"] == [(Label.OCR, 765)]
    # Simulate a torn write: splice the previous score into the latest scan.
    offset = annotations._LAYERS["boxes"][0] + annotations._HEADER.size + 8
    old = channel[offset:offset + 6]
    annotations.publish_frame_boxes(frame, [box], label=Label.ITEM, scores=[0.985])
    assert annotations.snapshot()["labels"] == [(Label.ITEM, 985)]
    channel[offset:offset + 6] = old
    assert not annotations.snapshot()
    annotations.publish("boxes", [box])
    assert "labels" not in annotations.snapshot()
    annotations.publish_frame_boxes(frame, [], label=Label.OCR)
    assert not annotations.snapshot()


def test_busy_snapshot_preserves_all_layers_and_expires_them(channel, clock):
    spans = []
    for name, (start, columns) in annotations._LAYERS.items():
        size = columns * 4 * annotations._LIMIT
        if name == "boxes":
            size = annotations._LABELED_BOX.size * annotations._MAX_BOXES
        elif name == "path":
            size = size * 2 + 1
        elif name == "selection":
            size = 16
        spans.append((start, start + annotations._HEADER.size + size))
    spans.sort()
    assert spans[0][0] >= annotations._PULSE.size
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
    assert spans[-1][1] <= len(channel)
    boxes = [(i, 100, 20, 25) for i in range(40)]
    lane = [(400 + i, 400 - i) for i in range(32)]
    annotations.publish("boxes", boxes, details=((Label.OCR, 900 + i) for i in range(40)))
    annotations.publish_route((640, 450), (490, 300), (400, 270), lane=lane)
    annotations.publish("keys", [(0, 87), (1, 1)])
    annotations.publish("selection", boxes)
    annotations.publish_input(Input.SCROLL, -120, (510, 200))
    annotations.publish_focus(Focus.HIT, (310, 120), (312, 124), score=0.932)
    marks = annotations.snapshot()
    assert marks["boxes"] == boxes[:32]
    assert marks["labels"] == [(Label.OCR, 900 + i) for i in range(32)]
    assert marks["keys"] == [(0, 87), (1, 1)]
    assert marks["selection"] == boxes[:1]
    assert marks["lane"] == lane[:24]
    assert marks["input"] == [(Input.SCROLL, -120), (510, 200)]
    assert marks["focus"] == [(Focus.HIT, 932), (310, 120), (312, 124)]
    clock.return_value = 7.3
    annotations.publish("path", ())
    annotations.publish("click", [(500, 450)])
    assert "lane" not in annotations.snapshot()
    assert "input" not in annotations.snapshot()
    clock.return_value = 7.62
    assert annotations.snapshot() == {"click": [(500, 450)]}
    clock.return_value = 8.63
    assert not annotations.listening()
    annotations.publish("click", [(600, 400)])
    assert annotations.snapshot() == {}


def test_fish_decision_uses_existing_candidates_with_no_synthetic_score(channel, frame):
    fish = [
        SimpleNamespace(box=(x, 220, 46, 40), peak_contrast=86.7, source=src)
        for x, src in [(100, "ai_fish"), (530, "primary"), (1100, "ai_gold")]
    ]
    annotations.publish_fish(fish, fish[1], eligible=fish[:2])
    marks = annotations.snapshot()
    assert marks["labels"] == [(Label.ALTERNATIVE, 867), (Label.SELECTED, -1), (Label.FILTERED, 867)]
    result = task_video.render(frame, 1, 5, marks)
    assert tuple(result[220, 100]) == task_video._AMBER
    assert tuple(result[220, 530]) == task_video._GREEN
    assert tuple(result[220, 1100]) == (194, 197, 201)
    assert not frame.any()


@pytest.mark.parametrize(("kind", "metric", "value", "caption"), [
    (Label.OCR, 0.985, 985, "0.985 ocr"),
    (Label.OCR, 0.0, 0, "0.000 ocr"),
    (Label.TEMPLATE, float("nan"), -1, "template"),
    (Label.PLAYER, 52002, 52002, "player  rank 52002"),
    (Label.TILE, 1520, 1520, "tile  area 1520"),
    (Label.INGREDIENT, 6.341, 6341, "ingredient  MAE 6.34"),
    (Label.SOLD_OUT, 0.901, 901, "0.901 sold out"),
    (Label.BUTTON, None, -1, "button"),
])
def test_label_semantics_survive_rendering(channel, frame, monkeypatch, kind, metric, value, caption):
    annotations.publish_frame_boxes(frame, [(1200, 4, 70, 16)], label=kind, scores=[metric])
    marks = annotations.snapshot()
    assert marks["labels"] == [(kind, value)]
    put = Mock(wraps=task_video.cv2.putText)
    monkeypatch.setattr(task_video.cv2, "putText", put)
    task_video.render(frame, 1, 3, marks)
    labels = [c.args for c in put.call_args_list if c.args[1] == caption]
    assert labels
    _, text, (x, y), font, scale, *_ = labels[0]
    assert x + task_video.cv2.getTextSize(text, font, scale, 2)[0][0] <= 1280
    assert 20 < y < 681


def test_click_and_key_actions_preserve_recognition_data(channel, frame, monkeypatch):
    action = runtime.Runtime.__new__(runtime.Runtime)
    monkeypatch.setattr(action, "_foreground_guard", lambda **kwargs: None)
    monkeypatch.setattr(action, "_use_background_input", lambda: False)
    monkeypatch.setattr(action, "_input_viewport", lambda: runtime.REFERENCE_VIEWPORT)
    controller = Mock()
    monkeypatch.setattr(action, "controller", controller, raising=False)
    controller.post_click_key.return_value.wait.return_value.succeeded = False
    assert not action.press_key(27, post_delay=0)
    assert not annotations.snapshot()
    controller.post_click_key.return_value.wait.return_value.succeeded = True
    assert action.press_key(27, post_delay=0)
    assert annotations.snapshot()["input"] == [(Input.TAP, 27)]
    box = (400, 200, 100, 40)
    annotations.publish_frame_boxes(frame, [box], label=Label.OCR, scores=[0.826])
    assert action.click_box(box, post_delay=0)
    marks = annotations.snapshot()
    assert marks["labels"] == [(Label.OCR, 826)]
    assert marks["selection"] == [box]
    assert marks["click"] == [(450, 220)]
    assert "input" not in marks


def test_score_privacy_and_parity_between_window_and_video(channel, tmp_path, monkeypatch):
    from .test_task_video import packet

    raw = {"filtered": [{"text": "private-id", "box": [300, 300, 40, 40], "score": 0.937}]}
    detail = SimpleNamespace(filtered_results=[], all_results=[], best_result=None, raw_detail=raw)
    action = runtime.Runtime.__new__(runtime.Runtime)
    action.context = Mock()
    action.context.run_recognition.return_value = detail
    action.frame_viewport = SimpleNamespace(horizontal_scale=1.0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert action.ocr(frame=frame, anchor="world")[0].text == "private-id"
    assert b"private-id" not in channel[:]
    shown = []
    monkeypatch.setattr(task_video.Preview, "show", lambda _, image: shown.append(image))
    task_video.run(BytesIO(packet(0, preview=True)), tmp_path)
    log, = tmp_path.glob("*.jsonl")
    data = log.read_text(encoding="utf-8")
    assert "private-id" not in data
    assert json.loads(data)["marks"]["labels"] == [[Label.OCR, 937]]
    assert len(shown) == 1 and np.any(shown[0][250:290, 300:420] != 200)
    video, = tmp_path.glob("*.mp4")
    cap = task_video.cv2.VideoCapture(str(video))
    try:
        ok, recorded = cap.read()
        assert ok and np.any(recorded[190:216, 225:315, 0] < 100)
    finally:
        cap.release()


def test_shop_fixture_draws_every_slot_with_its_own_score(channel, monkeypatch):
    from .test_glenn_sell_vision import FIXTURE_UNDONATED, gv, read_image

    source = read_image(FIXTURE_UNDONATED)
    frame = task_video.cv2.resize(source, (1280, 720))
    slots = gv.detect_grid_slots(frame)
    marks = annotations.snapshot()
    assert len(slots) == len(marks["labels"]) == len(marks["boxes"]) == 32
    assert [value for _, value in marks["labels"]] == [round(s.score * 1000) for s in slots]
    assert sum(k in (Label.MARKED, Label.MARKED_WARNING) for k, _ in marks["labels"]) == 2
    text = Mock(wraps=task_video.cv2.putText)
    monkeypatch.setattr(task_video.cv2, "putText", text)
    task_video.render(frame, 1, 1, marks)
    assert [c.args[1] for c in text.call_args_list if c.args[1].startswith(("0.", "1."))] == [
        f"{v / 1000:.3f}" for _, v in marks["labels"]
    ]


def test_new_detectors_share_scores_by_default_and_never_forward_text(channel):
    hits = [
        SimpleNamespace(box=(20, 30, 40, 50), confidence=0.625, text="private-name"),
        SimpleNamespace(box=(120, 30, 40, 50), score=0.525, text="private-name"),
    ]
    assert annotations.show_boxes(lambda: hits)() is hits
    assert annotations.snapshot()["labels"] == [(Label.MATCH, 625), (Label.MATCH, 525)]
    assert b"private-name" not in channel[:]
    assert annotations.show_box(lambda: hits[0])() is hits[0]
    assert annotations.snapshot()["labels"] == [(Label.MATCH, 625)]


def test_aim_refresh_tracks_the_actual_target_and_forgets_occluded_detections(channel):
    from obsyc.agent import coastal_vision as cv

    reticle = cv.CastReticle("miss", 415, 265, 0.815, 0.95, 2, 0)
    target = cv.FishShadow(420, 260, 700, 83.1, (405, 240, 30, 40), 291, source="ai_fish")
    other = cv.FishShadow(320, 320, 800, 81.4, (300, 300, 40, 40), 322, source="ai_fish")
    phase = cv._ApproachTarget(cv._TrackedFish.from_initial(target, 1.0))
    phase = cv._refresh_phase_from_scan(
        phase, reticle, [other, target], 1.1, track_coastal_target=False, quality_policy="all", runtime=Mock(),
    )
    marks = annotations.snapshot()
    assert marks["labels"] == [(Label.ALTERNATIVE, 814), (Label.SELECTED, 831)]
    assert marks["focus"] == [(Focus.AIM, 815), (415, 265), (420, 260)]
    cv._refresh_phase_from_scan(
        phase, reticle, [], 1.2, track_coastal_target=False, quality_policy="all", runtime=Mock(),
    )
    assert annotations.snapshot() == {"focus": [(Focus.AIM, 815), (415, 265)]}


@pytest.mark.parametrize(("focus", "stage"), [
    (Focus.APPROACH, "APPROACH"), (Focus.HIT, "AIM   hit"), (Focus.RED, "AIM   red"),
    (Focus.FLOAT, "BITE"), (Focus.DANGER, "REEL   red line"),
])
def test_focus_and_input_captions_in_preview(channel, frame, focus, stage, monkeypatch):
    annotations.publish_focus(focus, (220, 160), (300, 220), score=0.956, duration_ms=320)
    annotations.publish_input(Input.TAP, 87)
    labels = Mock(wraps=task_video.cv2.putText)
    monkeypatch.setattr(task_video.cv2, "putText", labels)
    result = task_video.render(frame, 1, 3, annotations.snapshot())
    assert result[145:180, 205:240].any()
    assert any(c.args[1].startswith(stage) for c in labels.call_args_list)
    assert any(c.args[1] == "Tap  W" for c in labels.call_args_list)
    assert not frame.any()
