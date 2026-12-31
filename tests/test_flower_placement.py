from collections import Counter
import json
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from obsyc.agent.action import flower_placement as action
from obsyc.agent.action.flower_placement import (
    MAP_CENTER, SCREEN_CENTER, FlowerPlacement, PlacementError, Target, TilePreview, align_to_corners,
    corner_indices, drag_point, inventory_counts, layout_points, parse_targets,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.flower_vision import (
    DATA, FlowerVision, Grid, Stack, camera_moved, drop_visible, grid_near, preview_center,
)
from obsyc.agent.game_view import REFERENCE_VIEWPORT, GameViewport, parse_game_frame
from obsyc.agent.navigation.controller import Win32ForegroundInput, swipe_controller
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.task_control import TaskStopped


def stack(count, bud=True, name="白百合"):
    return Stack(name, bud, count, (69, 650))


def test_scan_counts_each_growth_stage_once_even_on_overlapping_pages():
    assert inventory_counts([stack(34), stack(20, False), stack(34)]) == {"白百合": 54}
    assert inventory_counts([stack(None), stack(20, False)]) == {}
    assert inventory_counts([stack(None), stack(20, False), stack(34)]) == {"白百合": 54}
    with pytest.raises(PlacementError):
        inventory_counts([stack(34), stack(33)])


def test_inventory_assets_and_card_recognition():
    vision = FlowerVision()
    assert len(vision.names) == len(set(vision.names)) == 93
    assert vision.icons.shape[0] == 186
    assert set(vision.ui["labels"]) == set(range(10))
    assert vision.stacks(np.zeros((720, 1280, 3), np.uint8)) == []


def test_inventory_matches_every_bud_and_bloom_in_the_atlas():
    vision = FlowerVision()
    frame = inventory_page(35, icons=[0])
    frame[610:690, 29:109] = (75, 83, 90)
    assert vision.stacks(frame) == []
    assert vision.unidentified_cards == 1

    for start in range(0, 2 * len(vision.names), 12):
        icons = range(start, min(start + 12, 2 * len(vision.names)))
        cards = vision.stacks(inventory_page(35, icons=icons))
        assert [(card.name, card.bud) for card in cards] == [
            (vision.names[i // 2], i % 2 == 0) for i in icons
        ]


@pytest.mark.parametrize("sy", [1., .9])
def test_inventory_cards_stay_separate_across_a_thin_toolbar_edge(sy):
    vision = FlowerVision(sy)
    frame = np.zeros((720, 1280, 3), np.uint8)
    height = round(80*sy)
    y = 720 - round(110*sy)
    cards = [(30 + 87*i, y, 80, height) for i in range(12)]
    for x, top, w, h in cards:
        frame[top:top+h, x:x+w] = (75, 83, 90)
    # At 1080p the toolbar edge can join all cards after resizing to 720p.
    frame[y+round(45*sy), 30:] = (80, 86, 84)
    frame[y:y+height, -35:] = (75, 83, 90)  # Clipped card at the right edge.
    assert vision.card_boxes(frame) == cards


@pytest.mark.parametrize(("sy", "sx"), [(1., 1.), (.9, 1.), (1., .744)])
def test_inventory_cards_stay_separate_over_sand_and_matching_ground(sy, sx):
    vision = FlowerVision(sy, sx)
    width, height = round(80*sx), round(80*sy)
    step = round(87*sx)
    y = 720 - round(110*sy)
    dock_top = 720 - round(64*sy)
    cards = [(round(35*sx) + step*i, y, width, height) for i in range(6)]

    # Neutral sand/paving inside the raw BGR box must not bridge or grow cards.
    sand = np.full((720, 1280, 3), (61, 64, 66), np.uint8)
    sand[:dock_top] = (78, 93, 91)
    for x, top, w, h in cards:
        sand[top:top+h, x:x+w] = (75, 83, 90)
    sand[y:y+height, :round(25*sx)] = (75, 83, 90)  # Clipped left edge card.
    sand[y:y+height, -round(35*sx):] = (75, 83, 90)  # Clipped right edge card.
    assert vision.card_boxes(sand) == cards
    assert vision.card_boxes(sand, highlighted=True) == []

    # Even exact warm-taupe ground above the dark dock splits cleanly via the dock-backed bottom strip.
    matching = np.full((720, 1280, 3), (61, 64, 66), np.uint8)
    matching[:dock_top] = (75, 83, 90)
    assert vision.card_boxes(matching) == []  # No cards on the dock => no false positives.
    for x, top, w, h in cards:
        matching[top:top+h, x:x+w] = (75, 83, 90)
    matching[y:y+height, :round(25*sx)] = (75, 83, 90)
    matching[y:y+height, -round(35*sx):] = (75, 83, 90)
    assert vision.card_boxes(matching) == cards

    # Highlighted card over matching warm-taupe background stays distinct and detectable.
    hover_frame = np.full((720, 1280, 3), (61, 64, 66), np.uint8)
    hover_frame[:dock_top] = (95, 104, 112)
    hx, hy, hw, hh = cards[2]
    hover_frame[hy:hy+hh, hx:hx+hw] = (95, 104, 112)
    assert vision.card_boxes(hover_frame) == []
    assert vision.card_boxes(hover_frame, highlighted=True) == [cards[2]]


def test_stock_ending_in_narrow_one_on_wide_card():
    vision = FlowerVision()
    frame = inventory_page(35, icons=[0])
    tile = frame[610:690, 29:109]
    tile[56:75, 34:73] = tile[0, 0]
    for label, x, w in [(3, 47, 7), (1, 58, 5)]:
        digit = vision.ui["digits"][vision.ui["labels"] == label][0]
        resized = cv2.resize(digit, (w, 12), interpolation=cv2.INTER_AREA)
        tile[58:70, x:x+w] = resized[:, :, None]
    card, = vision.stacks(frame)
    assert card.count == 31


def inventory_page(left, *, sy=1., cards=True, offset=0, icons=range(28), width=734, hover=None):
    frame = np.zeros((720, 1280, 3), np.uint8)
    if cards:
        with np.load(DATA / "flower_inventory.npz") as atlas, np.load(DATA / "flower_ui.npz") as ui:
            artwork = atlas["icons"]
            digit = ui["digits"][np.where(ui["labels"] == 2)[0][0]]
        for index, icon in enumerate(icons):
            x = 29 + index*87 - offset
            if not 0 <= x <= 1200:
                continue
            tile = frame[610:690, x:x+80]
            tile[:] = (95, 104, 112) if index == hover else (75, 83, 90)
            tile[6:75, 5:74] = cv2.resize(artwork[icon], (69, 69))
            tile[56:75, 49:73] = tile[0, 0]
            tile[58:70, 59:67] = np.stack([digit-8, digit, digit+7], axis=2)
    frame[699:709, left:left+width] = (120, 134, 140)
    # Text touching the right end of the bar must not change its measured height.
    frame[707:716, 1200:1205] = (120, 134, 140)
    if sy != 1.:
        height = round(230*sy)
        frame[-height:] = cv2.resize(frame[490:], (1280, height), interpolation=cv2.INTER_AREA)
    return frame


def inventory_runner(sy=1.):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = FlowerVision(sy)
    run.check_bar = Mock()
    return run


def scan_runner(monkeypatch):
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    return inventory_runner(), save


@pytest.mark.parametrize("sy", [1., .9])
def test_page_progress_only_informs_horizontal_left_mouse_drags_on_cards(sy):
    run = inventory_runner(sy)
    rt = run.rt
    first, last = inventory_page(35, sy=sy), inventory_page(511, sy=sy, offset=783)
    assert run.vision.page_progress(last) == (511, 1245)
    rt.capture.side_effect = [last, last, first, first]
    assert run.turn_page(first, -1) is None
    assert run.turn_page(first, 1) is last
    assert run.turn_page(last, 1) is None
    assert run.turn_page(last, -1) is first
    assert rt.swipe.call_count == 2
    for call, start, end in zip(rt.swipe.call_args_list, [1026, 243], [240, 1040]):
        x, y, tx, ty = call.args
        assert (x, tx) == (start, end)
        assert y == ty == 720 - round(70*sy)
        assert call.kwargs["contact"] == 0


def test_page_turn_waits_for_the_bar_and_overlapping_cards_to_settle():
    run = inventory_runner()
    first = inventory_page(35)
    missing_bar = first.copy()
    missing_bar[695:] = 0
    moving = inventory_page(278, offset=400)
    last = inventory_page(511, offset=783)
    run.rt.capture.side_effect = [missing_bar, moving, last, last]
    assert run.turn_page(first, 1) is last
    run.rt.swipe.assert_called_once()


def test_missing_bar_after_a_drag_is_not_a_single_page_inventory():
    run = inventory_runner()
    no_bar = inventory_page(35)
    no_bar[695:] = 0
    assert run.turn_page(no_bar, 1) is None
    run.rt.swipe.assert_not_called()
    run.rt.capture.return_value = no_bar
    with pytest.raises(PlacementError, match="翻页"):
        run.turn_page(inventory_page(35), 1)
    run.rt.swipe.assert_called_once()


def test_page_turn_with_only_one_overlapping_card_in_either_direction():
    run = inventory_runner()
    first = inventory_page(35, width=630)
    last = inventory_page(615, width=630, offset=13*87)
    run.rt.capture.side_effect = [last, last, first, first]
    assert run.turn_page(first, 1) is last
    assert run.turn_page(last, -1) is first


def test_card_shift_uses_centers_when_resizing_trims_a_border():
    vision = FlowerVision(.9)
    first = inventory_page(35, sy=.9)
    last = inventory_page(511, sy=.9, offset=783)
    last[621:693, 29] = 0
    assert vision.card_boxes(last)[0] == (30, 621, 79, 72)
    assert vision.card_shift(last, first, -1, 476, 734) == 783


@pytest.mark.parametrize("direction", [-1, 1])
def test_delayed_drag_skipping_a_page_cannot_write_partial_counts(monkeypatch, direction):
    run, save = scan_runner(monkeypatch)
    # The two edges show 白帝王花 and 奶桃帝王花 buds with nearly identical silhouettes.
    icons = [*range(0, 26, 2), 48, 3, 28, 30, 32, 54, *range(70, 84, 2), *range(150, 162, 2)]
    first = inventory_page(35, width=532, icons=icons)
    middle = inventory_page(374, width=532, icons=icons, offset=9*87)
    last = inventory_page(713, width=532, icons=icons, offset=18*87)
    run.rt.capture.side_effect = [middle, middle, last, last]
    counts = run.read_inventory(first)
    assert (len(counts), sum(counts.values()), counts["白百合"]) == (31, 64, 4)
    if direction < 0:
        first, last = last, first
    run.rt.swipe.reset_mock()
    run.rt.capture.side_effect = lambda: first if run.rt.swipe.call_count == 1 else last
    with pytest.raises(PlacementError, match="翻页"):
        run.scan(first, "skipped")
    assert run.rt.swipe.call_count == 2
    save.assert_not_called()


def test_one_lookalike_bud_is_not_an_overlap_even_with_matching_progress():
    run = inventory_runner()
    first = inventory_page(35, width=630, icons=[*range(13), 48])
    run.rt.capture.return_value = inventory_page(615, width=630, icons=[54, *range(70, 83)])
    with pytest.raises(PlacementError, match="翻页"):
        run.turn_page(first, 1)
    run.rt.swipe.assert_called_once()


def test_disproportionate_progress_cannot_confirm_matching_cards():
    run = inventory_runner()
    run.rt.capture.return_value = inventory_page(713, width=532, offset=9*87)
    with pytest.raises(PlacementError, match="翻页"):
        run.turn_page(inventory_page(35, width=532), 1)
    run.rt.swipe.assert_called_once()


@pytest.mark.parametrize("sy", [1., .9])
def test_page_waits_for_hover_to_clear_before_counting(sy):
    run = inventory_runner(sy)
    first = inventory_page(35, sy=sy)
    last = inventory_page(511, sy=sy, offset=783)
    run.rt.capture.side_effect = [inventory_page(511, sy=sy, offset=783, hover=i) for i in (18, 19)] + [last, last]
    assert sum(run.read_inventory(first).values()) == 23*2
    run.rt.swipe.assert_called_once()


def test_bright_normal_card_and_fading_hover_are_distinct():
    vision = FlowerVision()
    frame = inventory_page(35, cards=False)
    frame[610:690, 29:109] = (86, 94, 102)
    frame[610:690, 116:196] = (86, 95, 101)
    assert vision.card_boxes(frame) == [(29, 610, 80, 80)]
    assert vision.card_boxes(frame, highlighted=True) == [(116, 610, 80, 80)]


@pytest.mark.parametrize("on_first", [True, False])
def test_persistent_hover_never_syncs_an_incomplete_page(monkeypatch, on_first):
    run, save = scan_runner(monkeypatch)
    first = inventory_page(35, hover=10 if on_first else None)
    run.rt.capture.return_value = first if on_first else inventory_page(511, offset=783, hover=19)
    with pytest.raises(PlacementError, match="高亮"):
        run.scan(first, "hover")
    save.assert_not_called()
    assert run.rt.swipe.call_count == (0 if on_first else 1)


def test_small_progress_change_needs_confirmed_card_motion():
    run = inventory_runner()
    last = inventory_page(506, offset=10)
    run.rt.capture.return_value = last
    assert run.turn_page(inventory_page(504), 1) is last
    run.rt.swipe.assert_called_once()


@pytest.mark.parametrize("direction", [-1, 1])
def test_stalled_page_retries_on_different_cards_and_slows_down(direction):
    run = inventory_runner(.9)
    first = inventory_page(35, sy=.9)
    last = inventory_page(511, sy=.9, offset=783)
    if direction < 0:
        first, last = last, first
    run.rt.capture.side_effect = lambda: last if run.rt.swipe.call_count == 3 else first
    assert run.turn_page(first, direction) is last
    calls = run.rt.swipe.call_args_list
    assert len(calls) == len({c.args[0] for c in calls}) == 3
    assert calls[0].kwargs["duration_ms"] < calls[1].kwargs["duration_ms"] < calls[2].kwargs["duration_ms"]
    centers = {(x+w//2, y+h//2) for x, y, w, h in run.vision.card_boxes(first)}
    for call in calls:
        x, y, tx, ty = call.args
        assert (x, y) in centers and y == ty
        assert (x-tx)*direction >= 400 and call.kwargs["contact"] == 0


@pytest.mark.parametrize(("left", "offset"), [(35, 783), (511, 0), (36, 0), (35, -87)])
def test_conflicting_page_evidence_never_triggers_another_drag(left, offset):
    run = inventory_runner()
    run.rt.capture.return_value = inventory_page(left, offset=offset)
    with pytest.raises(PlacementError, match="翻页"):
        run.turn_page(inventory_page(35), 1)
    run.rt.swipe.assert_called_once()


def test_failed_page_turn_does_not_sync_partial_counts(monkeypatch):
    run, save = scan_runner(monkeypatch)
    run.vision.stacks = Mock(return_value=[stack(6)])
    first = inventory_page(35)
    run.rt.capture.return_value = first
    with pytest.raises(PlacementError, match="进度变化"):
        run.scan(first, "scan")
    save.assert_not_called()
    assert run.rt.swipe.call_count == 3


def test_recovered_page_is_counted_once_despite_obscured_neighbor(monkeypatch):
    run, save = scan_runner(monkeypatch)
    first, last = inventory_page(35), inventory_page(511, offset=783)
    first[610:690, 1073:1153] = 0
    run.vision.stacks = Mock(side_effect=[[stack(6)], [stack(6), stack(3, False)]])
    run.rt.capture.side_effect = lambda: first if run.rt.swipe.call_count == 1 else last
    run.scan(first, "scan")
    assert run.rt.swipe.call_count == 2
    save.assert_called_once()
    assert save.call_args.args[1] == {"id": "scan", "counts": {"白百合": 9}}


def test_stopped_during_page_check_never_retries_or_writes(monkeypatch):
    run, save = scan_runner(monkeypatch)
    first = inventory_page(35)
    run.rt.capture.side_effect = [first, TaskStopped("stop")]
    with pytest.raises(TaskStopped):
        run.scan(first, "scan")
    run.rt.swipe.assert_called_once()
    save.assert_not_called()


def test_page_limit_cannot_finish_a_partial_scan(monkeypatch):
    run, save = scan_runner(monkeypatch)
    run.vision.stacks = Mock(return_value=[stack(6)])
    middle = inventory_page(240)
    run.turn_page = Mock(return_value=middle)
    with pytest.raises(PlacementError, match="边界"):
        run.scan(middle, "scan")
    save.assert_not_called()


def test_page_turn_never_drags_indicator_when_cards_are_missing():
    run = inventory_runner()
    with pytest.raises(PlacementError, match="花卡"):
        run.turn_page(inventory_page(35, cards=False), 1)
    run.rt.swipe.assert_not_called()


def three_page_inventory(cards):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock(sx=1.)
    run.vision.card_boxes.return_value = []
    run.vision.stacks.side_effect = lambda page: cards[page]
    run.vision.page_progress.side_effect = lambda page: (35+400*page, 435+400*page)
    run.check_bar = Mock()
    run.check_camera = Mock()
    turns = []

    def turn(page, direction):
        dest = page + direction
        if 0 <= dest < len(cards):
            turns.append(dest)
            return dest
        return None

    run.turn_page = turn
    return run, turns


def test_place_visible_colors_then_nearest_page_preserving_calibrated_targets(monkeypatch):
    white = Stack("白百合", False, 3, (70, 650))
    blue = Stack("青百合", True, 2, (470, 650))
    pink = Stack("粉月季", True, 1, (900, 650))
    yellow = Stack("黄百合", True, 2, (160, 650))
    cards = [[white], [blue, pink], [yellow]]
    run, turns = three_page_inventory(cards)
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(action, "vision_for", lambda *_: run.vision)
    run.vision.names = [s.name for page in cards for s in page]
    run.rt.controller.resolution = (1920, 1080)
    run.rt.viewport = REFERENCE_VIEWPORT
    run.open_flowers = Mock(return_value=0)
    run.prepare_camera = Mock()
    run.preview_grid = CENTER_GRID
    sites = layout_points(CENTER_GRID, 3, 3)
    sites[8] = None  # Confirmed blocked corner.

    def locate(*args, **kwargs):
        assert turns == [1, 2]  # Full stock check.
        turns.clear()
        # Placement begins on the middle view. The yellow card has moved.
        cards[2] = [Stack(yellow.name, True, 2, (320, 650))]
        return sites

    run.find_site = locate
    run.park = Mock(side_effect=lambda **kw: turns[-1] if turns else 1)
    run.place = Mock(return_value=True)
    cells = [white.name, yellow.name, blue.name, None, pink.name, blue.name,
             white.name, yellow.name, white.name]
    run.run(dict(mode="place", rows=3, cols=3, cells=cells))
    assert turns == [2, 1, 0]
    visits = [call.args for call in run.place.call_args_list]
    assert [3*t.row+t.col for t, _, _ in visits] == [2, 4, 5, 1, 7, 0, 6]
    for target, pos, source in visits:
        index = 3*target.row + target.col
        assert source.name == target.name == cells[index]
        assert pos == sites[index]
        if source.name == yellow.name:
            assert source.center == (320, 650)
    assert run.skipped == [Target(white.name, 2, 2)]


def test_page_hint_is_only_a_direction_and_a_moved_card_is_reidentified():
    cards = [[], [], [stack(3)]]
    run, turns = three_page_inventory(cards)
    run.read_inventory(0, Counter({"白百合": 1}))
    turns.clear()
    moved = Stack("白百合", True, 2, (810, 650))
    cards[:] = [[moved], [stack(None)], [stack(3, name="黄百合")]]
    target = Target("白百合", 1, 0)
    assert run.find_stack([target], 1) == moved
    assert turns == [2, 1, 0]
    turns.clear()
    assert run.find_stack([target], 1) == moved
    assert turns == [0]


def test_same_color_stacks_have_independent_hints_and_scan_resets_them():
    cards = [[stack(1)], [], [stack(3, False)]]
    run, turns = three_page_inventory(cards)
    assert run.read_inventory(0, Counter({"白百合": 4})) == {"白百合": 4}
    assert len(run.stack_positions) == 2
    assert run.search_direction(1, ["白百合"]) == 1
    assert run.read_inventory(0) == {"白百合": 4}
    assert not run.stack_positions


@pytest.mark.parametrize(("rows", "cols"), [(16, 9), (9, 16), (16, 16)])
def test_oversized_layout_stops_before_game_capture_or_input(monkeypatch, rows, cols):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    rt = Mock(stopped=False)
    with pytest.raises(PlacementError, match=f"{rows}×{cols}.*15×15"):
        FlowerPlacement(rt).run(dict(mode="place", rows=rows, cols=cols, cells=["白百合"] * (rows*cols)))
    assert not rt.method_calls


def test_placement_preserves_empty_first_row_and_obstacles():
    params = dict(rows=2, cols=2, cells=[None, None, "白百合", None])
    assert parse_targets(params, ["白百合"]) == [Target("白百合", 0, 1)]
    with pytest.raises(PlacementError):
        parse_targets(params, ["红冰凌花"])
    with pytest.raises(PlacementError):
        parse_targets({**params, "rows": 3}, ["白百合"])


def lattice(step, rotation, vertical, radius=6, *, ground=(90, 95, 16),
            major=(183, 171, 164), minor=(125, 122, 66)):
    img = np.full((720, 1280, 3), ground, np.uint8)
    cx, cy = 640, 360
    for j in range(-4, 5):
        for k in range(-4, 5):
            x, y = int(cx+(j-.5)*step), int(cy+(k-.5)*step)
            for dx, color in [(0, major), (step//2, minor)]:
                cv2.line(img, (x+dx, y), (x+dx, y+step), color, 1)
                cv2.line(img, (x, y+dx), (x+step, y+dx), color, 1)
            pts = np.int32([[x-radius, y], [x, y+radius], [x+radius, y], [x, y-radius]])
            cv2.fillConvexPoly(img, pts, major)
    matrix = cv2.getRotationMatrix2D((cx, cy), rotation, 1.)
    matrix[1] *= vertical
    matrix[1, 2] += cy*(1-vertical)
    return cv2.warpAffine(img, matrix, (1280, 720))


@pytest.mark.parametrize("step,rotation,sy", [(52, 0, 1.), (52, 7, .90), (76, -6, 1.)])
def test_coarse_grid_rejects_half_steps_and_tracks_rotation(step, rotation, sy):
    origin = (640, 360)
    grid = grid_near(lattice(step, rotation, sy), origin, sy)
    assert grid is not None
    assert grid.center == pytest.approx(origin, abs=2)
    assert grid.pitch == pytest.approx(step, abs=2)
    assert grid.point(2, 0)[1] == pytest.approx(360-2*step*np.sin(np.radians(rotation))*sy, abs=3)


@pytest.mark.parametrize(("step", "sy"), [(40, 1.), (40, .90), (45, .90)])
def test_zoomed_out_grid_accepts_small_diamonds_but_not_plain_crossings(step, sy):
    # At full zoom-out each diamond can fill fewer than 49 of 81 pixels.
    frame = cv2.GaussianBlur(lattice(step, 0, sy, radius=4), (3, 3), .45)
    grid = grid_near(frame, SCREEN_CENTER, sy)
    assert grid is not None
    assert grid.center == pytest.approx(SCREEN_CENTER, abs=1)
    assert grid.pitch == pytest.approx(step, abs=1)
    assert grid.down[1] == pytest.approx(step*sy, abs=1)
    assert grid_near(lattice(step, 0, sy, radius=0), SCREEN_CENTER, sy) is None


def test_dirt_boundary_does_not_hide_smaller_grid_junctions():
    # The boundary strengthens nine junctions along one row. The smaller
    # diamonds above and below it are needed to measure the vertical step.
    frame = lattice(42, 0, 1., radius=4, ground=(58, 63, 58))
    cv2.line(frame, (440, 339), (800, 339), (157, 179, 168), 4)
    frame = cv2.GaussianBlur(frame, (3, 3), .45)
    grid = grid_near(frame, SCREEN_CENTER)
    assert grid is not None
    assert grid.center == pytest.approx(SCREEN_CENTER, abs=1)
    assert grid.point(-4, -3) == pytest.approx((472, 234), abs=1)


@pytest.mark.parametrize("sy", [1., .9])
def test_pale_ground_recovers_faint_diamonds_but_not_plain_crossings(sy):
    def pale(radius):
        frame = lattice(40, 0, sy, radius=radius, ground=(159, 162, 166),
                        major=(196, 193, 190), minor=(172, 174, 177))
        return cv2.GaussianBlur(frame, (3, 3), .45)

    grid = grid_near(pale(4), SCREEN_CENTER, sy)
    assert grid is not None
    assert grid.center == pytest.approx(SCREEN_CENTER, abs=1)
    assert grid.pitch == pytest.approx(40, abs=1)
    assert grid.down[1] == pytest.approx(40*sy, abs=1)
    assert grid_near(pale(0), SCREEN_CENTER, sy) is None


@pytest.mark.parametrize("step_y", [40, 36])
def test_pale_ground_rejects_uniform_thick_crossings(step_y):
    frame = np.full((720, 1280, 3), (159, 162, 166), np.uint8)
    color = (196, 193, 190)
    for i in range(-4, 6):
        x, y = 620 + 40*i, 360 - step_y//2 + step_y*i
        cv2.line(frame, (x, 150), (x, 570), color, 3)
        cv2.line(frame, (430, y), (850, y), color, 3)
    assert grid_near(frame, SCREEN_CENTER, step_y/40) is None


@pytest.mark.parametrize("sy", [1., .9])
def test_warm_soil_grid_with_low_red_contrast_needs_real_diamonds(sy):
    # Soil and the overlay have similar red values. The other channels
    # still distinguish the white grid from the ground.
    def soil(radius):
        frame = lattice(42, 0, sy, radius=radius, ground=(68, 136, 151))
        return cv2.GaussianBlur(frame, (3, 3), .45)

    grid = grid_near(soil(4), SCREEN_CENTER, sy)
    assert grid is not None
    assert grid.center == pytest.approx(SCREEN_CENTER, abs=1)
    assert grid.pitch == pytest.approx(42, abs=.5)
    assert grid.down[1] == pytest.approx(42*sy, abs=.5)
    assert grid_near(soil(0), SCREEN_CENTER, sy) is None


def test_missing_or_oblique_grid_not_accepted():
    assert grid_near(np.zeros((720, 1280, 3), np.uint8), (640, 360)) is None
    assert grid_near(lattice(76, 0, .65), (640, 360)) is None


def test_pointer_on_a_coarse_junction_still_locates_the_grid():
    grid = grid_near(lattice(52, 0, 1.), (666, 334))
    assert grid is not None
    assert grid.pitch == pytest.approx(52, abs=1)
    assert abs(grid.center[0]-666) == pytest.approx(26, abs=1)
    assert abs(grid.center[1]-334) == pytest.approx(26, abs=1)


def test_1080p_far_corner_grid_has_shorter_rows_than_the_center():
    frame = lattice(40, 0, .94, radius=4)
    frame = cv2.warpAffine(frame, np.float64([[1, 0, 406-640], [0, 1, 70-360]]), (1280, 720))
    grid = grid_near(frame, (397, 59))
    assert grid is not None and grid.center == pytest.approx((406, 70), abs=1)
    assert grid.down[1] == pytest.approx(37.6, abs=.5)


def test_1080p_projects_the_outer_rows_from_a_foreshortened_grid(monkeypatch):
    # Geometry measured with the 15 x 13 layout, zoomed out on a 1080p map.
    cols, rows = np.meshgrid(np.arange(-3.5, 4), np.arange(-3.5, 4))
    factor = 1 / (1 - .0055*rows)
    points = np.column_stack(((41.4*cols*factor).ravel(), (40.8*rows*factor).ravel()))
    monkeypatch.setattr("obsyc.agent.flower_vision._intersections", lambda _: np.rint(points + 210).astype(int))
    grid = grid_near(np.zeros((720, 1280, 3), np.uint8), (646, 345))
    assert grid is not None
    assert grid.point(-6, -7) == pytest.approx((406, 70), abs=3)
    assert grid.point(6, 7) == pytest.approx((905, 641), abs=3)
    assert len(layout_points(grid, 15, 13, 67, 653)) == 195


def test_preview_half_step_cannot_replace_the_coarse_grid():
    frame = lattice(52, 0, 1.)
    # The held flower adds a diamond where its top edge meets the thin line.
    frame[326:343, 632:649] = frame[326:343, 658:675]
    grid = grid_near(frame, SCREEN_CENTER)
    assert grid is not None
    assert grid.center == pytest.approx(SCREEN_CENTER, abs=1)
    assert grid.pitch == pytest.approx(52, abs=1)


def test_only_scan_skips_site_search_and_camera_and_writes_one_snapshot(monkeypatch):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    rt = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    run = FlowerPlacement(rt)
    run.park = Mock(return_value="first")
    run.reset_heading = Mock()
    run.prepare_camera = Mock()
    run.find_site = Mock()
    run.pages = Mock(return_value=["first", "second"])
    vision = Mock()
    vision.menu_stage.return_value = "flowers"
    vision.stacks.side_effect = [[stack(20, False)], [stack(20, False), stack(34)]]
    monkeypatch.setattr(action, "vision_for", lambda *_: vision)
    run.run({"mode": "scan", "scan_id": "test"})
    run.reset_heading.assert_not_called()
    rt.click.assert_not_called()
    run.prepare_camera.assert_not_called()
    assert save.call_args.args[1] == {"id": "test", "counts": {"白百合": 54}}
    rt.swipe.assert_not_called()
    rt.scroll.assert_not_called()
    rt.scroll_in_place.assert_not_called()
    rt.cursor_position.assert_not_called()
    run.find_site.assert_not_called()


def layout_with_inventory(monkeypatch, pages):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(action, "write_json", Mock())
    vision = Mock(names=["白百合", "黄百合", "青百合"])
    vision.stacks.side_effect = pages
    vision.page_progress.return_value = None
    monkeypatch.setattr(action, "vision_for", lambda *_: vision)
    run = FlowerPlacement(Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.))
    run.rt.controller.resolution = (2560, 1440)
    run.rt.viewport = REFERENCE_VIEWPORT
    run.open_flowers = Mock(return_value="flowers")
    run.pages = Mock(return_value=range(len(pages)))
    run.park = Mock(return_value=drop_frames()[0])
    run.find_stack = Mock(side_effect=lambda pending, _: stack(1, name=next(iter(pending)).name))
    run.prepare_camera = Mock()
    run.find_site = Mock(return_value=[(100 + i*52, 200) for i in range(6)])
    run.preview_grid = CENTER_GRID
    run.place = Mock()
    return run


@pytest.mark.parametrize("reserve", [[], {"白百合": True}, {"白百合": -1}, {"白百合": 100}])
def test_invalid_reserve_blocks_placement(monkeypatch, reserve):
    run = layout_with_inventory(monkeypatch, [[stack(8)]])
    with pytest.raises(PlacementError, match="预留母株数量无效"):
        run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"], reserve=reserve))
    run.place.assert_not_called()


def test_reserve_is_added_once_per_required_color(monkeypatch):
    run = layout_with_inventory(monkeypatch, [[stack(4)]])
    with pytest.raises(PlacementError, match="白百合需 5 株，识别到 4 株，缺 1 株"):
        run.run(dict(mode="place", rows=1, cols=2, cells=["白百合"] * 2, reserve={"白百合": 3}))
    run.place.assert_not_called()


def test_shortage_in_later_cells_blocks_whole_layout_and_reports_each_color(monkeypatch):
    run = layout_with_inventory(monkeypatch, [
        [stack(8), stack(1, name="黄百合")], [stack(1, name="黄百合")],
    ])
    with pytest.raises(PlacementError) as error:
        run.run(dict(mode="place", rows=2, cols=3,
                     cells=["白百合", None, "黄百合", "白百合", "黄百合", "青百合"]))
    assert "黄百合需 2 株，识别到 1 株，缺 1 株" in str(error.value)
    assert "青百合需 1 株，识别到 0 株，缺 1 株" in str(error.value)
    assert "白百合" not in str(error.value)
    run.prepare_camera.assert_not_called()
    run.rt.scroll.assert_not_called()
    run.rt.scroll_in_place.assert_not_called()
    run.find_site.assert_not_called()
    run.place.assert_not_called()
    action.write_json.assert_not_called()


@pytest.mark.parametrize(("pages", "message"), [
    ([[]], "未识别到花卡"),
    ([[], []], "未识别到花卡"),
    ([[], [stack(1, name="黄百合")]], "白百合需 1 株，识别到 0 株，缺 1 株"),
    ([[stack(None)]], "白百合需 1 株，库存数量未读清"),
    ([[stack(1)], [stack(2)]], "白百合的两次库存读数不一致"),
])
def test_unconfirmed_stock_never_starts_placement(monkeypatch, pages, message):
    run = layout_with_inventory(monkeypatch, pages)
    with pytest.raises(PlacementError, match=message):
        run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"]))
    run.prepare_camera.assert_not_called()
    run.place.assert_not_called()
    run.find_site.assert_not_called()
    action.write_json.assert_not_called()


def test_exact_combined_stock_allows_placement_without_changing_board(monkeypatch):
    run = layout_with_inventory(monkeypatch, [
        [stack(1), stack(2, name="青百合")],
        [stack(1), stack(1, False), stack(1, name="黄百合"), stack(3, name="青百合")],
    ])
    run.run(dict(mode="place", rows=1, cols=4,
                 cells=["白百合", None, "黄百合", "白百合"]))
    run.prepare_camera.assert_called_once()
    run.find_site.assert_called_once_with(1, 4, [], preferred_names={"白百合", "黄百合"})
    assert [call.args[0].name for call in run.place.call_args_list] == ["白百合", "黄百合", "白百合"]
    action.write_json.assert_not_called()


@pytest.mark.parametrize(("start", "key_presses", "clicks"), [
    ("hud", 1, [(800, 560), (265, 578)]),
    ("items", 0, [(800, 560), (265, 578)]),
    ("plants", 0, [(265, 578)]),
    ("flowers", 0, []),
])
def test_resume_at_visible_menu_without_toggling_completed_steps(start, key_presses, clicks):
    rt = Mock(stopped=False)
    rt.ui.is_main_hud.side_effect = lambda frame: frame == "hud"
    run = FlowerPlacement(rt)
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: None if frame == "hud" else (
        (800, 560) if name == "plant" else (265, 578))
    run.vision.menu_stage.side_effect = lambda frame: frame
    stages = ["items", "plants", "flowers"]
    run.park = Mock(side_effect=stages if start == "hud" else stages[stages.index(start):])
    assert run.open_flowers(start) == "flowers"
    assert rt.press_key.call_count == key_presses
    assert [call.args for call in rt.click.call_args_list] == clicks
    rt.swipe.assert_not_called()


@pytest.mark.parametrize(("sy", "sx"), [(1., 1.), (.9, 1.), (1., .744)])
def test_snow_menu_uses_letter_contrast_without_assuming_a_selected_tab(sy, sx):
    vision = FlowerVision(sy, sx)
    # Both the snow and the glyphs pass the original white mask.
    frame = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    plant = (round(797*sx), 720-round(203*sy))
    flower = (round(265*sx), 720-round(142*sy))
    ten = (1280-round(110*sx), round(131*sy))

    def draw(name, point, ink=(217, 250, 255), background=None):
        glyph = cv2.resize(vision.ui[name], None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
        h, w = glyph.shape
        x, y = point[0]-w//2, point[1]-h//2
        patch = frame[y:y+h, x:x+w]
        if background is not None:
            patch[:] = background
        patch[glyph > 127] = ink

    draw("selector", (1280-round(50*sx), round(131*sy)), background=(63, 69, 71))
    assert vision.menu_stage(frame) is None
    assert vision.button(frame, "flower") is None
    assert vision.button(frame, "ten") is None
    draw("plant", plant)
    draw("ten", ten)
    assert vision.button(frame, "plant") == plant
    assert vision.button(frame, "ten") == ten
    assert vision.menu_stage(frame) == "items"

    x, y = plant
    underline = frame[y+round(15*sy):y+round(21*sy), x-18:x+18]
    underline[:] = (95, 231, 255)
    # Other selected categories also show a yellow disk.
    axes = (round(24*sx), round(24*sy))
    cv2.ellipse(frame, (63, flower[1]), axes, 0, 0, 360, (95, 231, 255), -1)
    cv2.circle(frame, (63, flower[1]), 9, (50, 71, 90), -1)
    assert vision.menu_stage(frame) is None  # No visible flower button yet.
    draw("flower", flower)
    assert vision.button(frame, "flower") == flower
    assert vision.menu_stage(frame) == "plants"
    assert vision.menu_stage(cv2.convertScaleAbs(frame, alpha=.65, beta=90)) == "plants"
    # Warm ground can look like the selected disk behind a white, inactive flower.
    cv2.ellipse(frame, flower, axes, 0, 0, 360, (110, 180, 190), -1)
    draw("flower", flower)
    assert vision.button(frame, "flower") == flower
    assert not vision.flowers_open(frame)
    assert vision.menu_stage(frame) == "plants"
    cv2.ellipse(frame, flower, axes, 0, 0, 360, (95, 231, 255), -1)
    draw("flower", flower, ink=(50, 71, 90))
    assert vision.flowers_open(frame)
    assert vision.menu_stage(frame) == "flowers"
    assert vision.menu_stage(cv2.convertScaleAbs(frame, alpha=.65, beta=90)) == "flowers"
    # The menu is still fading in after a recall.
    underline[:] = (89, 178, 195)
    cv2.ellipse(frame, flower, axes, 0, 0, 360, (88, 190, 193), -1)
    draw("flower", flower, ink=(55, 78, 92))
    assert vision.menu_stage(frame) == "flowers"


def tab_sequence(frames):
    rt = Mock(stopped=False)
    rt.capture.side_effect = frames
    run = FlowerPlacement(rt)
    run.vision = Mock()
    run.vision.menu_stage.side_effect = lambda frame: frame[0]
    run.vision.button.side_effect = lambda frame, name: frame[1] if name in ("plant", "flower") else None
    return run


def test_late_tab_transitions_do_not_repeat_a_click():
    items = ("items", (797, 560))
    plants = ("plants", (265, 578))
    flowers = ("flowers", None)
    loading = (None, None)
    run = tab_sequence([items, items, loading, plants, plants, flowers])
    assert run.open_flowers(items) == flowers
    assert [c.args for c in run.rt.click.call_args_list] == [items[1], plants[1]]


def test_tab_retries_use_fresh_positions_and_separate_budgets():
    items = ("items", (797, 560))
    moved = ("items", (798, 517))
    plants = ("plants", (265, 578))
    flowers = ("flowers", None)
    run = tab_sequence([items] * 3 + [moved] * 4 + [plants] * 7 + [flowers])
    assert run.open_flowers(items) == flowers
    assert [c.args for c in run.rt.click.call_args_list] == [items[1], moved[1], moved[1]] + [plants[1]] * 3


@pytest.mark.parametrize(("stage", "label"), [("items", "植物"), ("plants", "花卉栏")])
def test_unchanged_menu_stops_at_the_failed_tab(stage, label):
    initial = (stage, (797, 560) if stage == "items" else (265, 578))
    run = tab_sequence([initial] * 10)
    with pytest.raises(PlacementError, match=label):
        run.open_flowers(initial)
    assert [c.args for c in run.rt.click.call_args_list] == [initial[1]] * 3
    run.rt.press_key.assert_not_called()
    run.rt.drag_with_preview.assert_not_called()


@pytest.mark.parametrize("last", [(None, None), ("items", (797, 560)), ("plants", None)])
def test_unconfirmed_or_changed_tab_never_reuses_old_coordinates(last):
    plants = ("plants", (265, 578))
    run = tab_sequence([plants, plants, plants, last])
    with pytest.raises(PlacementError):
        run.open_flowers(plants)
    run.rt.click.assert_called_once_with(*plants[1], post_delay=.55)


def test_stop_during_tab_confirmation_prevents_retry():
    items = ("items", (797, 560))
    run = tab_sequence([items, items, TaskStopped("stop")])
    with pytest.raises(TaskStopped):
        run.open_flowers(items)
    run.rt.click.assert_called_once_with(*items[1], post_delay=.55)


@pytest.mark.parametrize(("sy", "sx"), [(1., 1.), (.9, 1.), (1., .744)])
def test_raised_bottom_bar_detects_stage_and_collapse_button_across_scales(monkeypatch, sy, sx):
    vision = FlowerVision(sy, sx)
    publish = Mock()
    monkeypatch.setattr("obsyc.agent.flower_vision.video_annotations.publish_frame_boxes", publish)
    frame = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    raised_y = 720 - round(450 * sy)
    plant = (round(797 * sx), raised_y)
    collapse = (1280 - round(53 * sx), raised_y)

    def draw(canvas, name, point, ink=(217, 250, 255), background=None, *, flip_v=False):
        glyph = cv2.resize(vision.ui[name], None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
        if flip_v:
            glyph = glyph[::-1]
        h, w = glyph.shape
        x, y = point[0] - w // 2, point[1] - h // 2
        patch = canvas[y:y+h, x:x+w]
        if background is not None:
            patch[:] = background
        patch[glyph > 127] = ink

    def draw_collapse_pill(canvas, point, *, flip_v=False, pill_bg=(54, 60, 58)):
        if pill_bg is not None:
            cv2.ellipse(canvas, point, (round(20 * sx), round(20 * sy)), 0, 0, 360, pill_bg, -1)
        draw(canvas, "collapse", point, flip_v=flip_v)

    def draw_adjacent_sort_and_filter_pills(canvas, row_y):
        # Draw bright sort-like lines and a filter-like funnel inside dark circular pills
        # to the left of the collapse toggle on the same category row.
        sort_center = (1280 - round(174 * sx), row_y)
        filter_center = (1280 - round(114 * sx), row_y)
        for center in (sort_center, filter_center):
            cv2.ellipse(canvas, center, (round(20 * sx), round(20 * sy)), 0, 0, 360, (54, 60, 58), -1)
        sx0, sy0 = sort_center
        for dy, width in ((-6, 12), (-1, 8), (4, 5)):
            cv2.rectangle(
                canvas,
                (sx0 - round(7 * sx), sy0 + round(dy * sy)),
                (sx0 - round((7 - width) * sx), sy0 + round((dy + 2) * sy)),
                (217, 250, 255),
                -1,
            )
        fx0, fy0 = filter_center
        funnel = np.array([
            [fx0 - round(6 * sx), fy0 - round(7 * sy)],
            [fx0 + round(6 * sx), fy0 - round(7 * sy)],
            [fx0 + round(2 * sx), fy0],
            [fx0 + round(2 * sx), fy0 + round(7 * sy)],
            [fx0 - round(2 * sx), fy0 + round(7 * sy)],
            [fx0 - round(2 * sx), fy0],
        ], np.int32)
        cv2.fillPoly(canvas, [funnel], (217, 250, 255))

    # Raised "plant" without construction "selector" must not trigger raised-bar detection.
    draw(frame, "plant", plant)
    draw_adjacent_sort_and_filter_pills(frame, raised_y)
    draw_collapse_pill(frame, collapse)
    assert vision.menu_stage(frame) is None
    publish.reset_mock()
    assert vision.collapse_button(frame) is None
    publish.assert_not_called()

    # With selector present, raised bar is detected regardless of whether "植物" is underlined,
    # and collapse_button publishes exactly one verified collapse box.
    draw(frame, "selector", (1280 - round(50 * sx), round(131 * sy)), background=(63, 69, 71))
    assert vision.button(frame, "plant") is None
    assert vision.menu_stage(frame) == "raised"
    publish.reset_mock()
    found = vision.collapse_button(frame)
    assert found == pytest.approx(collapse, abs=2)
    publish.assert_called_once()
    pub_boxes = publish.call_args.args[1]
    assert len(pub_boxes) == 1
    bx, by, bw, bh = pub_boxes[0]
    assert (bx + bw // 2, by + bh // 2) == found

    with_underline = frame.copy()
    ux, uy = plant
    with_underline[uy+round(15*sy):uy+round(21*sy), ux-18:ux+18] = (95, 231, 255)
    assert vision.menu_stage(with_underline) == "raised"
    assert vision.collapse_button(with_underline) == pytest.approx(collapse, abs=2)
    assert vision.menu_stage(cv2.convertScaleAbs(with_underline, alpha=.65, beta=90)) == "raised"
    assert vision.collapse_button(cv2.convertScaleAbs(with_underline, alpha=.65, beta=90)) == pytest.approx(collapse, abs=2)

    # Adjacent sort/filter pills alone (without collapse icon) must not be falsely selected.
    sort_filter_only = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    draw(sort_filter_only, "selector", (1280 - round(50 * sx), round(131 * sy)), background=(63, 69, 71))
    draw(sort_filter_only, "plant", plant)
    draw_adjacent_sort_and_filter_pills(sort_filter_only, raised_y)
    assert vision.menu_stage(sort_filter_only) == "raised"
    publish.reset_mock()
    assert vision.collapse_button(sort_filter_only) is None
    publish.assert_not_called()

    # An expand-up glyph (vertically flipped) or a glyph without its dark circular pill is rejected
    # and must not leak any video_annotations boxes.
    up_only = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    draw(up_only, "selector", (1280 - round(50 * sx), round(131 * sy)), background=(63, 69, 71))
    draw(up_only, "plant", plant)
    draw_adjacent_sort_and_filter_pills(up_only, raised_y)
    draw_collapse_pill(up_only, collapse, flip_v=True)
    assert vision.menu_stage(up_only) == "raised"
    publish.reset_mock()
    assert vision.collapse_button(up_only) is None
    publish.assert_not_called()

    no_pill = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    draw(no_pill, "selector", (1280 - round(50 * sx), round(131 * sy)), background=(63, 69, 71))
    draw(no_pill, "plant", plant)
    draw_collapse_pill(no_pill, collapse, pill_bg=None)
    assert vision.menu_stage(no_pill) == "raised"
    publish.reset_mock()
    assert vision.collapse_button(no_pill) is None
    publish.assert_not_called()

    # Normal single-row bar is never misclassified as raised and never exposes collapse_button or publishes boxes.
    normal = np.full((720, 1280, 3), (202, 218, 223), np.uint8)
    normal_y = 720 - round(203 * sy)
    draw(normal, "selector", (1280 - round(50 * sx), round(131 * sy)), background=(63, 69, 71))
    draw(normal, "plant", (round(797 * sx), normal_y))
    draw_collapse_pill(normal, (1280 - round(53 * sx), normal_y), flip_v=True)
    assert vision.menu_stage(normal) == "items"
    publish.reset_mock()
    assert vision.collapse_button(normal) is None
    assert vision._match_in(normal, "collapse", (1275, 100, 1275, 120)) is None
    publish.assert_not_called()


def raised_sequence(frames):
    rt = Mock(stopped=False)
    rt.capture.side_effect = frames
    run = FlowerPlacement(rt)
    run.vision = Mock()
    run.vision.menu_stage.side_effect = lambda frame: frame[0]
    run.vision.button.side_effect = lambda frame, name: (
        (1230, 131) if name == "selector"
        else frame[1] if name in ("plant", "flower") and frame[0] != "raised"
        else None
    )
    run.vision.collapse_button.side_effect = lambda frame: frame[1] if frame[0] == "raised" else None
    return run


@pytest.mark.parametrize(("landed", "expected_clicks"), [
    ("items", [(1227, 270), (797, 560), (265, 578)]),
    ("plants", [(1227, 270), (265, 578)]),
    ("flowers", [(1227, 270)]),
])
def test_open_flowers_collapses_raised_bar_then_opens_remaining_tabs(landed, expected_clicks):
    raised = ("raised", (1227, 270))
    items = ("items", (797, 560))
    plants = ("plants", (265, 578))
    flowers = ("flowers", None)
    seq = {"items": [raised, items, plants, flowers],
           "plants": [raised, plants, flowers],
           "flowers": [raised, flowers]}[landed]
    run = raised_sequence(seq)
    assert run.open_flowers(raised) == flowers
    assert [c.args for c in run.rt.click.call_args_list] == expected_clicks
    run.rt.press_key.assert_not_called()


def test_raised_bar_collapse_waits_for_slow_animation_without_reclicking():
    raised = ("raised", (1227, 270))
    plants = ("plants", (265, 578))
    flowers = ("flowers", None)
    run = raised_sequence([raised, raised, plants, flowers])
    assert run.open_flowers(raised) == flowers
    assert [c.args for c in run.rt.click.call_args_list] == [(1227, 270), (265, 578)]


def test_raised_bar_collapse_retries_and_reports_clear_errors():
    raised_a = ("raised", (1227, 270))
    raised_b = ("raised", (1226, 271))
    flowers = ("flowers", None)
    run = raised_sequence([raised_a] * 3 + [raised_b] * 4 + [flowers])
    assert run.open_flowers(raised_a) == flowers
    assert [c.args for c in run.rt.click.call_args_list] == [(1227, 270), (1226, 271), (1226, 271)]

    stuck = raised_sequence([raised_a] * 12)
    with pytest.raises(PlacementError, match="拉高展开.*未能自动收起"):
        stuck.open_flowers(raised_a)
    assert [c.args for c in stuck.rt.click.call_args_list] == [(1227, 270)] * 3

    no_button = ("raised", None)
    obscured = raised_sequence([no_button])
    with pytest.raises(PlacementError, match="拉高展开.*未识别到右侧收起按钮"):
        obscured.open_flowers(no_button)
    obscured.rt.click.assert_not_called()

    stopped = raised_sequence([raised_a, raised_a, TaskStopped("stop")])
    with pytest.raises(TaskStopped):
        stopped.open_flowers(raised_a)
    stopped.rt.click.assert_called_once_with(1227, 270, post_delay=.55)


@pytest.mark.parametrize(("scenario", "start", "captures", "expected_clicks"), [
    (
        "raised_on_entry",
        "raised",
        ["collapsed", "collapsed", "paint", "menu_items", "menu_plants", "menu_flowers"],
        [(1227, 270), (175, 37), (80, 39), (797, 560), (265, 578)],
    ),
    (
        "late_raise_first_poll",
        "loading",
        ["raised", "collapsed", "paint", "menu_items", "menu_plants", "menu_flowers"],
        [(1227, 270), (175, 37), (80, 39), (797, 560), (265, 578)],
    ),
    (
        "late_raise_final_poll",
        "loading",
        ["loading"] * 5 + ["raised", "collapsed", "paint", "menu_items", "menu_plants", "menu_flowers"],
        [(1227, 270), (175, 37), (80, 39), (797, 560), (265, 578)],
    ),
    (
        "road_into_raised_items",
        "road",
        ["raised", "collapsed", "collapsed", "paint", "menu_items", "menu_plants", "menu_flowers"],
        [(87, 35), (1227, 270), (175, 37), (80, 39), (797, 560), (265, 578)],
    ),
])
def test_open_flowers_with_reset_heading_collapses_raised_bar_before_brush(
    scenario, start, captures, expected_clicks,
):
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    frames = {
        "road": {"selector": (1230, 131), "moon": (87, 35)},
        "loading": {"selector": (1230, 131), "brush": (175, 37)},
        "raised": {"selector": (1230, 131), "items": (87, 37), "brush": (175, 37)},
        "collapsed": {"selector": (1230, 131), "items": (87, 37), "brush": (175, 37), "plant": (797, 560)},
        "paint": {"selector": (1230, 131), "moon": (80, 39)},
        "menu_items": {"selector": (1230, 131), "plant": (797, 560)},
        "menu_plants": {"selector": (1230, 131), "plant": (797, 517), "flower": (265, 578)},
        "menu_flowers": {"selector": (1230, 131), "plant": (797, 517), "flower": (265, 578)},
    }
    stages = {
        "raised": "raised", "collapsed": "items",
        "menu_items": "items", "menu_plants": "plants", "menu_flowers": "flowers",
    }
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: frames[frame].get(name)
    run.vision.menu_stage.side_effect = stages.get
    run.vision.collapse_button.side_effect = lambda frame: (1227, 270) if frame == "raised" else None
    rt.capture.side_effect = captures
    assert run.open_flowers(start, reset_heading=True) == "menu_flowers"
    assert [c.args for c in rt.click.call_args_list] == expected_clicks


def test_open_flowers_scan_from_road_into_raised_items_collapses_cleanly():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    frames = {
        "road": {"selector": (1230, 131), "moon": (87, 35)},
        "raised": {"selector": (1230, 131)},
        "collapsed": {"selector": (1230, 131), "plant": (797, 517), "flower": (265, 578)},
        "menu_flowers": {"selector": (1230, 131), "plant": (797, 517), "flower": (265, 578)},
    }
    stages = {"raised": "raised", "collapsed": "plants", "menu_flowers": "flowers"}
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: frames[frame].get(name)
    run.vision.menu_stage.side_effect = stages.get
    run.vision.collapse_button.side_effect = lambda frame: (1227, 270) if frame == "raised" else None
    rt.capture.side_effect = ["raised", "raised", "collapsed", "menu_flowers"]
    assert run.open_flowers("road", reset_heading=False) == "menu_flowers"
    assert [c.args for c in rt.click.call_args_list] == [(87, 35), (1227, 270), (265, 578)]


def test_unrecognized_screen_never_toggles_construction():
    rt = Mock(stopped=False)
    rt.ui.is_main_hud.return_value = False
    run = FlowerPlacement(rt)
    run.vision = FlowerVision()
    with pytest.raises(PlacementError, match="主界面"):
        run.open_flowers(np.zeros((720, 1280, 3), np.uint8))
    rt.press_key.assert_not_called()
    rt.click.assert_not_called()
    rt.swipe.assert_not_called()


@pytest.mark.parametrize("sy", [1., .9])
@pytest.mark.parametrize(("icon", "x"), [("brush", 155), ("moon", 62), ("items", 69)])
def test_camera_icon_matches_only_in_the_toolbar(icon, x, sy):
    vision = FlowerVision(sy)
    frame = np.zeros((720, 1280, 3), np.uint8)
    tile = cv2.resize(vision.ui[icon], None, fx=1., fy=sy, interpolation=cv2.INTER_AREA)
    h, w = tile.shape[:2]
    frame[250:250+h, x:x+w] = tile
    assert vision.button(frame, icon) is None
    frame[20:20+h, x:x+w] = tile
    assert vision.button(frame, icon) == (x+w//2, 20+h//2)
    assert vision.button(frame, "moon" if icon == "brush" else "brush") is None


def test_items_category_needs_no_return_click():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    run.vision = Mock()
    run.vision.button.side_effect = lambda _, name: {"items": (87, 37), "brush": (175, 37)}.get(name)
    assert run.return_to_items("items") == "items"
    rt.click.assert_not_called()
    rt.capture.assert_not_called()


def test_road_category_clicks_moon_to_return_to_items():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    frames = {
        "road": {"selector": (1230, 131), "moon": (87, 35)},
        "loading": {"selector": (1230, 131), "moon": (87, 35)},
        "items": {"selector": (1230, 131), "items": (87, 37), "brush": (175, 37), "plant": (797, 516)},
    }
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: frames[frame].get(name)
    rt.capture.side_effect = ["loading", "items"]
    assert run.return_to_items("road") == "items"
    assert rt.click.call_args.args == (87, 35)
    assert rt.click.call_count == 1


def test_open_flowers_from_road_category_returns_to_items_then_resets():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    frames = {
        "road": {"selector": (1230, 131), "moon": (87, 35)},
        "items": {"selector": (1230, 131), "items": (87, 37), "brush": (175, 37), "plant": (797, 516)},
        "paint": {"selector": (1230, 131), "brush": (175, 37), "plant": (797, 516)},
        "moon": {"selector": (1230, 131), "brush": (175, 37), "plant": (797, 516), "moon": (80, 39)},
        "menu_items": {"selector": (1230, 131), "plant": (797, 516), "flower": (265, 578)},
        "menu_plants": {"selector": (1230, 131), "flower": (265, 578)},
        "menu_flowers": {"selector": (1230, 131), "flower": (265, 578), "plant": (797, 516)},
    }
    stages = {"menu_items": "items", "menu_plants": "plants", "menu_flowers": "flowers"}
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: frames[frame].get(name)
    run.vision.menu_stage.side_effect = stages.get
    rt.capture.side_effect = ["items", "paint", "moon", "menu_items", "menu_plants", "menu_flowers"]
    assert run.open_flowers("road", reset_heading=True) == "menu_flowers"
    assert [call.args for call in rt.click.call_args_list] == [
        (87, 35), (175, 37), (80, 39), (797, 516), (265, 578)]
    rt.press_key.assert_not_called()


@pytest.mark.parametrize("start", ["hud", "items", "plants", "flowers"])
@pytest.mark.parametrize(("returned", "remaining"), [
    ("items", [(800, 560), (265, 578)]),
    ("plants", [(265, 578)]),
    ("flowers", []),
])
def test_place_resets_heading_before_selecting_tabs_and_counting(monkeypatch, start, returned, remaining):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    vision = Mock(names=["白百合"])
    monkeypatch.setattr(action, "vision_for", lambda *_: vision)
    rt = Mock(stopped=False)
    rt.controller.resolution = (1920, 1080)
    rt.viewport = REFERENCE_VIEWPORT
    run = FlowerPlacement(rt)
    rt.ui.is_main_hud.side_effect = lambda frame: frame == "hud"
    rt.capture.side_effect = [start, "sliding", "before", "animating", "paint"]
    buttons = {"brush": (175, 37), "moon": (80, 39), "plant": (800, 560), "flower": (265, 578)}
    vision.button.side_effect = lambda frame, name: (
        None if frame in ("hud", "sliding", "animating") else buttons.get(name)
    )
    vision.flowers_open.return_value = False  # The brush is available before opening Flowers.
    stages = ["items", "plants", "flowers"]
    run.park = Mock(side_effect=stages[stages.index(returned):] + ["flowers"])
    run.find_stack = Mock(return_value=stack(1))
    vision.menu_stage.side_effect = lambda frame: frame
    events = []
    rt.press_key.side_effect = lambda key, **_: events.append(key) or True
    rt.click.side_effect = lambda x, y, **_: events.append((x, y)) or True
    run.read_inventory = Mock(side_effect=lambda frame, required: events.append(("stock", frame)))
    run.prepare_camera = Mock(side_effect=lambda *_: events.append("zoom"))
    run.find_site = Mock(return_value=[(640, 360)])
    run.preview_grid = CENTER_GRID
    run.place = Mock()
    run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"]))
    entry = ["construction"] if start == "hud" else []
    assert events == [*entry, (175, 37), (80, 39), *remaining, ("stock", "flowers"), "zoom"]
    assert run.drag_top == 67
    run.place.assert_called_once()


@pytest.mark.parametrize(("missing", "message", "clicks"), [
    ("brush", "画笔", 0), ("plant", "物品", 0), ("moon", "月亮", 1), ("items", "无法确认当前步骤", 2),
])
def test_unconfirmed_reset_stops_before_camera_drag_or_placement(missing, message, clicks):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.button.side_effect = lambda _, name: None if name == missing else (175, 37)
    run.vision.menu_stage.return_value = None
    run.grid = Mock()
    with pytest.raises(PlacementError, match=message):
        run.open_flowers("start", reset_heading=True)
    assert run.rt.click.call_count == clicks
    run.rt.press_key.assert_not_called()
    run.rt.swipe.assert_not_called()
    run.grid.assert_not_called()


def test_stop_while_waiting_for_moon_never_clicks_again():
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.button.return_value = (175, 37)
    run.rt.capture.side_effect = ["before", TaskStopped("stop")]
    with pytest.raises(TaskStopped):
        run.reset_heading()
    run.rt.click.assert_called_once()


@pytest.mark.parametrize("at_ten", [True, False])
@pytest.mark.parametrize("rows", [9, 15])
def test_camera_tilts_twice_after_zoom_before_any_grid_measurement(at_ten, rows):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.reset_heading = Mock()
    run.hover_grid = Mock(return_value=Grid((640, 360), (41., 0.), (0., 41.)))
    run.rt.attach_mock(run.hover_grid, "hover_grid")
    run.park = Mock(side_effect=["initial", "level_ten"])
    run.vision.button.side_effect = lambda frame, name: (
        None if name == "ten" and frame == "initial" and not at_ten else (1230, 130)
    )
    run.prepare_camera(rows, 9)
    run.reset_heading.assert_not_called()
    run.rt.hold_key.assert_not_called()
    assert run.rt.click.call_count == int(not at_ten)
    steps = [c[0] for c in run.rt.method_calls if c[0] in ("swipe", "scroll_in_place", "hover_grid")]
    expected = ["scroll_in_place", "swipe", "swipe"]
    if not at_ten:
        expected.insert(0, "swipe")
        assert run.rt.swipe.call_args_list[0].kwargs.get("contact", 0) == 0
    if rows == 15:
        expected.append("hover_grid")
    assert steps == expected
    run.rt.scroll_in_place.assert_called_once_with(*SCREEN_CENTER, dy=-120, steps=12)
    for tilt in run.rt.swipe.call_args_list[-2:]:
        assert tilt.kwargs["contact"] == 1
        x1, y1, x2, y2 = tilt.args
        assert x1 == x2 and y2 > y1


def wheel_runtime():
    rt = Mock(stopped=False)
    rt.cursor_position.return_value = SCREEN_CENTER
    adapter = Mock(spec=Win32ForegroundInput)
    adapter.user32 = object()
    adapter.wheel_tick.side_effect = Win32ForegroundInput.wheel_tick.__get__(adapter)
    rt._foreground_input.return_value = adapter
    return rt, adapter


def test_wheel_keeps_pointer_over_map_without_controller_scroll(monkeypatch):
    rt, adapter = wheel_runtime()
    send = Mock(return_value=True)
    monkeypatch.setattr("obsyc.agent.navigation.controller.send_mouse", send)
    assert Runtime.scroll_in_place(rt, *SCREEN_CENTER, dy=-120, steps=12)
    rt.move.assert_called_once_with(*SCREEN_CENTER)
    rt.controller.post_scroll.assert_not_called()
    assert send.call_count == 12
    for tick in send.call_args_list:
        assert tick.args == (adapter.user32, 0x0800)
        assert tick.kwargs == {"data": -120}


@pytest.mark.parametrize("interruption", ["focus", "pointer", "stop", "input"])
def test_wheel_interrupts_before_further_ticks(monkeypatch, interruption):
    rt, adapter = wheel_runtime()

    def first_tick(*args, **kwargs):
        if interruption == "focus":
            adapter.poll_input_focus.return_value = False
        if interruption == "pointer":
            rt.cursor_position.return_value = (0, 0)
        if interruption == "stop":
            rt.stopped = True
        return interruption != "input"

    send = Mock(side_effect=first_tick)
    monkeypatch.setattr("obsyc.agent.navigation.controller.send_mouse", send)
    assert not Runtime.scroll_in_place(rt, *SCREEN_CENTER, dy=-120, steps=12)
    send.assert_called_once()


def test_failed_wheel_zoom_stops_before_dragging():
    run = preview_fixture()
    run.hover_grid = Mock(return_value=CENTER_GRID)
    run.rt.scroll_in_place.return_value = False
    with pytest.raises(PlacementError, match="拉远镜头"):
        run.prepare_camera(15, 15)
    run.rt.swipe.assert_not_called()
    run.hover_grid.assert_not_called()
    run.rt.drag_with_preview.assert_not_called()
    run.rt.hold_key.assert_not_called()


@pytest.mark.parametrize("failed_drag", [1, 2])
def test_failed_tilt_stops_before_next_drag_or_grid_measurement(failed_drag):
    run = preview_fixture()
    run.hover_grid = Mock(return_value=CENTER_GRID)
    run.rt.swipe.side_effect = [True] * (failed_drag - 1) + [False]
    with pytest.raises(PlacementError, match="俯视"):
        run.prepare_camera(15, 15)
    assert run.rt.swipe.call_count == failed_drag
    run.rt.scroll_in_place.assert_called_once()
    run.hover_grid.assert_not_called()
    run.rt.drag_with_preview.assert_not_called()
    run.rt.hold_key.assert_not_called()


@pytest.mark.parametrize(("y", "key"), [(332, "backward"), (335, "forward")])
def test_clipped_rows_nudge_towards_the_nearest_row_then_measure_again_while_held(y, key):
    run = preview_fixture(mock_grid=False)
    clipped = Grid((666, y), (52.63, 0.), (0., 52.5))
    assert not layout_points(clipped, 13, 13)
    actual = Grid((666, 360), (52.7, 0.), (0., 52.5))
    run.grid = Mock(side_effect=[clipped, Grid((666, 355), clipped.right, clipped.down), actual])
    run.prepare_camera(13, 13)
    run.rt.hold_key.assert_called_once_with(key, .065)
    run.rt.drag_with_preview.assert_not_called()
    run.preview_tile = Mock(side_effect=TilePreview)
    site = run.find_site(13, 13, [])
    assert run.preview_grid == actual
    assert len(set(site)) == 169
    assert run.preview_tile.call_count == 4
    assert run.rt.drag_with_preview.call_count == 1
    run.rt.hold_key.assert_called_once()


@pytest.mark.parametrize("grid", [
    None,
    Grid((649, 361), (52.53, 0.), (0., 52.51)),
    Grid((658, 332), (53., 0.), (0., 53.)),
])
def test_missing_grid_fitting_grid_or_horizontal_obstruction_does_not_pan(grid):
    run = preview_fixture(mock_grid=False)
    run.grid = Mock(return_value=grid)
    run.prepare_camera(13, 13)
    run.rt.hold_key.assert_not_called()


def test_nudge_rechecks_before_a_second_tap_and_never_chases_the_grid():
    run = preview_fixture()
    grid = Grid((666, 332), (52.63, 0.), (0., 52.5))
    run.hover_grid = Mock(return_value=Grid((666, 335), grid.right, grid.down))
    run.align_rows(grid, 13, 13)
    assert [c.args for c in run.rt.hold_key.call_args_list] == [("backward", .065), ("forward", .065)]
    run.hover_grid.assert_called_once()
    run.rt.drag_with_preview.assert_not_called()


def test_alignment_remeasures_after_level_change_zoom_and_tilt():
    run = preview_fixture(mock_grid=False)
    run.vision.selector_open.return_value = True
    run.rt.capture.side_effect = None
    run.park.side_effect = ["initial", "level_ten"]
    run.vision.button.side_effect = lambda frame, name: (
        None if name == "ten" and frame == "initial" else (1230, 130)
    )
    run.hover_grid = Mock(side_effect=[
        Grid((666, 332), (52.63, 0.), (0., 52.5)),
        Grid((666, 355), (52.63, 0.), (0., 52.5)),
    ])
    run.prepare_camera(13, 13)
    assert run.hover_grid.call_count == 2
    run.rt.hold_key.assert_called_once_with("backward", .065)


def test_wheel_zoom_remeasures_at_level_ten_and_centers_even_rows_on_a_grid_line():
    run = preview_fixture()
    run.drag_top = 70
    clipped = Grid((638, 327), (46.5, 0.), (0., 46.5))
    aligned = Grid((638, 347), clipped.right, clipped.down)
    assert not layout_points(clipped, 14, 15, run.drag_top)
    assert len(layout_points(aligned, 14, 15, run.drag_top)) == 210
    run.hover_grid = Mock(side_effect=[clipped, aligned])
    run.prepare_camera(14, 15)
    run.rt.scroll_in_place.assert_called_once()
    assert run.rt.swipe.call_count == 2
    run.rt.hold_key.assert_called_once()
    assert run.rt.hold_key.call_args.args[0] == "forward"
    assert run.hover_grid.call_count == 2


def test_unconfirmed_camera_stops_before_site_search(monkeypatch):
    run = layout_with_inventory(monkeypatch, [[stack(1)]])
    run.prepare_camera.side_effect = PlacementError("未确认已切到 10 层")
    with pytest.raises(PlacementError, match="10 层"):
        run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"]))
    run.find_site.assert_not_called()
    run.place.assert_not_called()
    action.write_json.assert_not_called()


def test_failed_or_stopped_scan_never_writes(monkeypatch):
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.pages = Mock(return_value=["page"])
    run.vision.stacks.return_value = []
    with pytest.raises(PlacementError, match="未识别到花卡"):
        run.scan("page", "test")
    run.vision.stacks.return_value = [stack(None)]
    with pytest.raises(PlacementError, match="没有识别到可靠的花卉数量"):
        run.scan("page", "test")
    run.rt.stopped = True
    run.vision.stacks.return_value = [stack(9)]
    with pytest.raises(TaskStopped):
        run.scan("page", "test")
    save.assert_not_called()


def drop_frames():
    before = np.full((720, 1280, 3), (100, 110, 20), np.uint8)
    after = before.copy()
    after[133:147, 493:507] = (45, 160, 112)
    return before, after


def test_drop_confirmation_rejects_thin_grid_lines_and_adjacent_flowers():
    before, after = drop_frames()
    after[139:141] = 128
    after[:, 551:553] = 128
    assert drop_visible(before, after, (500, 140))
    assert not drop_visible(before, after, (552, 140))


def test_consecutive_map_checks_skip_only_the_redundant_move_and_wait():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    rt.cursor_position.side_effect = [(500, 140), (640, 704), None]
    rt.capture.side_effect = ["placed", "fresh", "repositioned"]
    assert run.park(clear_grid=True) == "placed"
    assert run.park(clear_grid=True) == "fresh"
    rt.move.assert_called_once_with(640, 704)
    rt.sleep.assert_called_once_with(.3)
    assert run.park(clear_grid=True) == "repositioned"
    assert rt.move.call_count == rt.sleep.call_count == 2


def drop_fixture(source=None):
    run = FlowerPlacement(Mock(stopped=False))
    run.preview_grid = Grid((500, 140), (52., 0.), (0., 52.))
    run.preview_tile = Mock(side_effect=lambda point, **kwargs: TilePreview(point))
    run.rt.drag_with_preview.side_effect = lambda start, check, **kwargs: check()
    run.check_bar = Mock()
    run.vision = Mock()
    if source is not None:
        run.find_stack = lambda pending, frame: source
    return run


def test_successful_drop_checks_correct_stack_without_hovering_back_on_flower(tmp_path):
    run = drop_fixture(stack(32, name="黄百合"))
    run.park = Mock(side_effect=drop_frames())
    run.vision.stacks.return_value = [stack(6, False, "黄百合"), stack(31, name="黄百合")]
    path = tmp_path / "flower_progress.json"
    run.checkpoint = path, {"cols": 2}

    def drag(start, check, **kwargs):
        before = json.loads(path.read_text(encoding="utf-8"))
        assert before["pending"] == 1 and before["confirmed"] == []
        return check()

    run.rt.drag_with_preview.side_effect = drag
    run.place_next({Target("黄百合", 1, 0): (500, 140)})
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["pending"] is None and after["confirmed"] == [1]
    run.preview_tile.assert_called_once_with((500, 140), extra_frames=0)
    run.rt.drag_with_preview.assert_called_once()
    assert run.placed == 1


def test_temporary_unreadable_count_only_rechecks_screenshot():
    run = drop_fixture(stack(32))
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after])
    run.rt.capture.return_value = after
    run.vision.stacks.side_effect = [[stack(None)], [stack(31)]]
    run.place_next({Target("白百合", 1, 0): (500, 140)})
    assert run.placed == 1
    run.preview_tile.assert_called_once_with((500, 140), extra_frames=0)
    run.rt.drag_with_preview.assert_called_once()


def test_stop_if_stock_changes_after_the_initial_check():
    run = drop_fixture()
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after, after])
    run.pages = Mock(return_value=["page"])
    run.vision.page_progress.return_value = None
    run.vision.card_boxes.return_value = []
    run.vision.stacks.side_effect = [[stack(1)], [], []]
    run.stack_positions = {("白百合", True): 200., ("白百合", False): 950.}
    run.place_next({Target("白百合", 0, 0): (500, 140)})
    assert run.stack_positions == {("白百合", False): 950.}
    with pytest.raises(PlacementError, match="第 1 行第 2 列.*白百合"):
        run.place_next({Target("白百合", 1, 0): (552, 140)})
    assert run.placed == 1
    run.rt.drag_with_preview.assert_called_once()
    assert run.rt.drag_with_preview.call_args.args[0] == (69, 650)


@pytest.mark.parametrize(("visible", "count", "details"), [
    (True, 2, "目标格已变化，花苞库存 2 → 2"),
    (True, None, "目标格已变化，花苞库存 2 → 未读到"),
    (False, 1, "未见目标格变化，花苞库存 2 → 1"),
])
def test_conflict_or_unverified_drop_does_not_retry(visible, count, details):
    run = drop_fixture(stack(2))
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after if visible else before])
    run.rt.capture.return_value = after if visible else before
    run.vision.stacks.return_value = [stack(count)]
    with pytest.raises(PlacementError, match=details + "。未重试"):
        run.place_next({Target("白百合", 2, 1): (500, 140)})
    run.rt.drag_with_preview.assert_called_once()
    run.preview_tile.assert_called_once_with((500, 140), extra_frames=0)


def test_locate_grid_moves_mouse_automatically_and_stops_if_no_grid():
    run = preview_fixture(mock_grid=False)
    rt = run.rt
    run.grid = Mock(return_value=None)
    with pytest.raises(PlacementError, match="粗网格"):
        run.locate_grid()
    assert rt.move.call_args_list[0].args == SCREEN_CENTER
    rt.swipe.assert_not_called()


CENTER_GRID = Grid((655, 353), (50.14, .16), (-.41, 49.65))


def test_grid_detection_starts_at_screen_center_and_can_use_a_nearby_grid():
    run = preview_fixture(mock_grid=False)
    rt = run.rt
    run.grid = Mock(side_effect=[None, CENTER_GRID])
    assert run.locate_grid() == CENTER_GRID
    assert [call.args for call in rt.move.call_args_list] == [(640, 360), MAP_CENTER]


@pytest.mark.parametrize("rows,cols", [(9, 9), (10, 9), (9, 10), (13, 13)])
def test_layout_position_is_independent_of_where_the_grid_was_read(rows, cols):
    grid = Grid((650, 350), (50., 0.), (0., 50.))
    nearby = Grid(grid.point(-1, -2), grid.right, grid.down)
    assert layout_points(grid, rows, cols) == layout_points(nearby, rows, cols)


def test_top_left_tile_can_be_reached_from_beside_the_name():
    grid = Grid((666, 360), (52.7, 0.), (0., 52.5))
    site = layout_points(grid, 13, 13)
    assert len(set(site)) == 169
    assert site[0] == (244, 45)
    assert drag_point(site[0]) == (248, 50)
    assert action.reachable(site[0], drag_point(site[0]), grid)


@pytest.mark.parametrize(("height", "limit"), [
    (0, 67), (720, 100), (900, 80), (1080, 67), (1200, 60), (1440, 50), (2160, 50),
])
def test_drag_top_reserves_at_least_100_client_pixels(height, limit):
    assert action.drag_top_limit(height) == limit
    assert drag_point((300, 30), limit) == (300, limit)
    assert drag_point((300, 690), limit) == (300, 670)
    if height:
        assert limit * height // 720 >= 100


def test_1080p_nudges_before_picking_up_if_top_row_cannot_be_reached_safely():
    run = preview_fixture()
    run.drag_top = action.drag_top_limit(1080)
    grid = Grid((666, 360), (52.7, 0.), (0., 52.5))
    assert layout_points(grid, 13, 13)[0] == (244, 45)
    assert not layout_points(grid, 13, 13, run.drag_top)
    run.preview_grid = grid
    assert run.preview_tile((244, 45)) is None
    run.rt.move.assert_not_called()
    aligned = Grid((666, 368), grid.right, grid.down)
    run.hover_grid = Mock(return_value=aligned)
    run.align_rows(grid, 13, 13)
    run.rt.hold_key.assert_called_once()
    key, duration = run.rt.hold_key.call_args.args
    assert key == "forward" and 0 < duration < .065
    run.hover_grid.assert_called_once()
    run.rt.drag_with_preview.assert_not_called()
    assert len(layout_points(aligned, 13, 13, run.drag_top)) == 169


def test_1080p_top_corners_and_actual_drop_use_the_same_safe_pointer():
    run = preview_fixture()
    run.drag_top = action.drag_top_limit(1080)
    grid = Grid((663, 367), (52.66, 0.), (-.03, 52.67))
    run.locate_grid.return_value = grid
    points = layout_points(grid, 13, 13, run.drag_top)
    corners = [points[i] for i in corner_indices(13, 13)]
    run.rt.capture.side_effect = [preview_frame(p) for p in corners]
    site = run.find_site(13, 13, [])
    assert len(set(site)) == 169 and site[0] == (242, 51)
    moves = [c.args for c in run.rt.move.call_args_list[-4:]]
    assert moves == [(248, 67), (874, 67), (873, 670), (242, 670)]
    assert all(action.can_preview(p, grid, run.drag_top) for p in site)
    run.rt.hold_key.assert_not_called()
    run.rt.capture.side_effect = lambda: preview_frame(site[0])
    run.find_stack = Mock(return_value=stack(7))
    run.vision.stacks.return_value = [stack(6)]
    assert run.place_next({Target("白百合", 0, 0): site[0]})
    run.rt.move.assert_called_with(248, 67)
    assert run.occupied == (248, 67)


def test_1080p_inward_probe_rejects_next_row_and_recall_stays_in_bounds():
    run = preview_fixture()
    run.drag_top = action.drag_top_limit(1080)
    run.preview_grid = Grid((663, 367), (52.66, 0.), (-.03, 52.67))
    point = (874, 51)
    run.rt.capture.side_effect = lambda: preview_frame((874, 104))
    assert run.preview_tile(point) is None
    run.rt.capture.side_effect = lambda: blocked_frame(point)
    run.rt.cursor_position.side_effect = lambda: (874, 66)
    assert run.preview_tile(point) == TilePreview(point, True)
    run.vision.flowers_open.side_effect = [False, True]
    run.confirm_cancel()
    assert all(m.args == (874, 67) for m in run.rt.move.call_args_list)


def test_letterboxed_16_10_uses_the_height_of_the_16_9_game_area():
    frame = np.zeros((800, 1280, 3), np.uint8)
    frame[40:760] = 128
    viewport, _ = parse_game_frame(frame)
    assert viewport.height == 720 and viewport.vertical_scale == 1.
    assert action.drag_top_limit(1200, viewport) == 67
    assert action.drag_top_limit(1600, viewport) == 50


@pytest.mark.parametrize("size", [(1280, 800), (1152, 720)])
def test_native_16_10_probes_below_the_load_meter_in_the_same_column(size):
    viewport = GameViewport(size, 0, size[1])
    run = preview_fixture()
    run.drag_top = action.drag_top_limit(1600, viewport)
    assert run.drag_top == action.drag_top_limit(1200, viewport) == 70
    # Measured at 2560×1600. The top-right tile sits under the load meter.
    grid = Grid((633, 298), (58.486, -.046), (-.048, 52.749))
    aligned = Grid((633, 317), grid.right, grid.down)
    assert not layout_points(grid, 13, 13, run.drag_top)
    run.hover_grid = Mock(return_value=aligned)
    run.align_rows(grid, 13, 13)
    run.rt.hold_key.assert_called_once()
    key, duration = run.rt.hold_key.call_args.args
    assert key == "forward" and .04 < duration < .065
    run.locate_grid.return_value = aligned
    points = layout_points(aligned, 13, 13, run.drag_top)
    corners = [points[i] for i in corner_indices(13, 13)]
    assert action.over_load_meter(corners[1])
    run.rt.capture.side_effect = [preview_frame(p) for p in corners]
    site = run.find_site(13, 13, [])
    assert len(set(site)) == 169 and site[12] == corners[1]
    moves = [m.args for m in run.rt.move.call_args_list[-4:]]
    assert moves == [(282, 70), (984, 71), (984, 670), (282, 670)]
    for point in points:
        cursor = action.drag_point(point, run.drag_top)
        mapped = viewport.to_reference(*viewport.to_capture(*cursor))
        assert action.reachable(point, mapped, aligned)


def test_obscured_load_meter_corner_needs_two_grid_readings_for_alignment_only():
    run = preview_fixture()
    run.drag_top = 70
    grid = Grid((633, 317), (58.486, -.046), (-.048, 52.749))
    run.locate_grid.return_value = grid
    points = layout_points(grid, 13, 13, run.drag_top)
    run.preview_tile = Mock(side_effect=[
        TilePreview(points[0]), None, TilePreview(points[-1]), TilePreview(points[-13]),
    ])
    run.held_frame = Mock(return_value=(None, (984, 70)))
    run.grid = Mock(return_value=Grid(points[12], grid.right, grid.down))
    site = run.find_site(13, 13, [])
    assert site[12] == points[12] and run.held_frame.call_count == 2
    assert not run.placed


def test_large_layout_stops_when_no_position_clears_both_remaining_controls():
    # In this view every 13x13 layout intersects either the item name or the load meter.
    grid = Grid((658, 360), (53., 0.), (0., 53.))
    assert len(layout_points(grid, 10, 9)) == 90
    assert not layout_points(grid, 13, 13)


def preview_frame(center, *, height=50, color=(50, 218, 109)):
    frame = np.full((720, 1280, 3), (48, 151, 71), np.uint8)
    x, y = center
    cv2.rectangle(frame, (x-24, y-height//2+1), (x+24, y+height//2-1), color, 2)
    return frame


@pytest.mark.parametrize("height", [40, 36])
def test_pale_ground_requires_a_green_outline_at_the_expected_tile(height):
    point = (671, 361)
    grid = Grid(point, (40., 0.), (0., float(height)))
    ground = (162, 166, 170)
    frame = np.full((720, 1280, 3), ground, np.uint8)
    top, bottom = point[1]-height//2, point[1]+height//2
    assert preview_center(frame, point, grid) is None
    cv2.rectangle(frame, (651, top), (691, bottom), (94, 225, 145), 2)
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(1, 0), grid) is None
    frame[bottom-2:] = ground
    assert preview_center(frame, point, grid) is None


def test_pale_ground_preview_does_not_accept_yellow_marks_or_grass():
    point = SCREEN_CENTER
    grid = Grid(point, (50., 0.), (0., 50.))
    assert preview_center(preview_frame(point, color=(94, 225, 145)), point, grid) is None
    frame = np.full((720, 1280, 3), (160, 165, 168), np.uint8)
    cv2.rectangle(frame, (615, 335), (665, 385), (94, 225, 222), 2)
    assert preview_center(frame, point, grid) is None


@pytest.mark.parametrize("shape", ["circle", "striped_circle", "solid_square", "missing_corners"])
def test_pale_ground_green_patches_do_not_authorize_a_drop(shape):
    frame = np.full((720, 1280, 3), (162, 166, 170), np.uint8)
    color = (94, 225, 145)
    if shape == "solid_square":
        cv2.rectangle(frame, (620, 340), (660, 380), color, -1)
    elif shape == "missing_corners":
        frame[351:370, [620, 660]] = color
        frame[[340, 380], 631:650] = color
    else:
        cv2.circle(frame, SCREEN_CENTER, 21, color, -1)
        if shape == "striped_circle":
            # A partial conflict overlay falls short of a confirmed red tile.
            stripes = np.indices((40, 40)).sum(axis=0) % 12 < 4
            frame[340:380, 620:660][stripes] = (50, 73, 206)
    run = preview_fixture()
    run.preview_grid = Grid(SCREEN_CENTER, (40., 0.), (0., 40.))
    run.rt.capture.side_effect = lambda: frame
    assert run.preview_tile(SCREEN_CENTER) is None


@pytest.mark.parametrize("height", [40, 36])
def test_blue_gray_paving_preview_detects_translucent_green_box_and_rejects_red(height):
    point = (566, 179)
    grid = Grid(point, (40., 0.), (0., float(height)))
    ground = (181, 155, 154)
    frame = np.full((720, 1280, 3), ground, np.uint8)
    top, bottom = point[1] - height//2, point[1] + height//2
    assert preview_center(frame, point, grid) is None
    # Real translucent green fill (B/G~0.76) plus brighter border (B/G~0.63).
    cv2.rectangle(frame, (546, top), (586, bottom), (150, 197, 142), -1)
    cv2.rectangle(frame, (546, top), (586, bottom), (136, 217, 150), 2)
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(1, 0), grid) is None
    missing = frame.copy()
    missing[bottom-2:] = ground
    assert preview_center(missing, point, grid) is None
    # Bottom-shaded paving (y >= BOTTOM_SHADE_Y) still locates the preview box.
    shaded = np.full((720, 1280, 3), (118, 101, 100), np.uint8)
    low = (566, 640)
    low_grid = Grid(low, (40., 0.), (0., float(height)))
    ltop, lbot = low[1] - height//2, low[1] + height//2
    cv2.rectangle(shaded, (546, ltop), (586, lbot), (98, 128, 92), -1)
    cv2.rectangle(shaded, (546, ltop), (586, lbot), (88, 141, 98), 2)
    assert preview_center(shaded, low, low_grid) == low
    # A blocked red tile on paving is classified as blocked, never green.
    red = np.full((720, 1280, 3), ground, np.uint8)
    cv2.rectangle(red, (546, top), (586, bottom), (89, 117, 205), -1)
    cv2.rectangle(red, (546, top), (586, bottom), (50, 73, 206), 2)
    assert preview_center(red, point, grid) is None
    assert preview_center(red, point, grid, blocked=True) == point


@pytest.mark.parametrize("pitch", [40, 60])
def test_emerald_grass_preview_detects_green_box_without_false_positives(pitch):
    point = (466, 150)
    grid = Grid(point, (float(pitch), 0.), (0., float(pitch)))
    grass = (75, 116, 36)
    half = pitch // 2
    # Empty emerald grass and a yellow-green plot boundary corner must not trigger.
    empty = np.full((720, 1280, 3), grass, np.uint8)
    cv2.line(empty, (200, point[1]-half), (900, point[1]-half), (99, 145, 87), 3)
    cv2.line(empty, (point[0]-half, point[1]-half), (point[0]-half, 500), (99, 145, 87), 3)
    assert preview_center(empty, point, grid) is None
    # A flat solid green foliage patch on emerald grass must not authorize a drop.
    foliage = np.full((720, 1280, 3), grass, np.uint8)
    cv2.rectangle(foliage, (point[0]-half, point[1]-half), (point[0]+half, point[1]+half), (76, 220, 118), -1)
    assert preview_center(foliage, point, grid) is None
    # Real translucent fill + bright green border (including bluer top edge over boundary line).
    frame = empty.copy()
    cv2.rectangle(frame, (point[0]-half, point[1]-half), (point[0]+half, point[1]+half), (66, 180, 70), -1)
    cv2.rectangle(frame, (point[0]-half, point[1]-half), (point[0]+half, point[1]+half), (76, 220, 118), 2)
    cv2.line(frame, (point[0]-half, point[1]-half), (point[0]+half, point[1]-half), (111, 220, 139), 2)
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(1, 0), grid) is None
    # Red conflict overlay on emerald grass must classify as blocked, never green.
    red = np.full((720, 1280, 3), grass, np.uint8)
    cv2.rectangle(red, (point[0]-half, point[1]-half), (point[0]+half, point[1]+half), (89, 117, 205), -1)
    cv2.rectangle(red, (point[0]-half, point[1]-half), (point[0]+half, point[1]+half), (50, 73, 206), 2)
    assert preview_center(red, point, grid) is None
    assert preview_center(red, point, grid, blocked=True) == point


@pytest.mark.parametrize(("point", "size"), [((612, 205), (46., 42.)), ((567, 244), (46., 46.))])
def test_bright_yellow_green_grass_preview_detects_green_box_without_false_positives(point, size):
    width, height = size
    grid = Grid(point, (width, 0.), (0., height))
    x, y = point
    half_w, half_h = round(width / 2), round(height / 2)
    noise = np.random.default_rng(7).integers(-4, 5, (720, 1280, 1), dtype=np.int16)
    grass = np.clip(np.array((40, 172, 142), np.int16) + noise, 0, 255).astype(np.uint8)
    # Plain bright yellow-green grass and a small bright noise patch must not trigger.
    assert preview_center(grass, point, grid) is None
    blob = grass.copy()
    cv2.rectangle(blob, (x-8, y-8), (x+8, y+8), (45, 214, 148), -1)
    assert preview_center(blob, point, grid) is None
    # Translucent green fill plus brighter border over bright yellow-green grass.
    frame = grass.copy()
    cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), (45, 200, 148), -1)
    cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), (52, 224, 156), 2)
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(1, 0), grid) is None
    # Missing bottom border or a missing corner must reject the preview.
    missing_bottom = frame.copy()
    missing_bottom[y+half_h-2:y+half_h+3] = grass[y+half_h-2:y+half_h+3]
    assert preview_center(missing_bottom, point, grid) is None
    missing_corner = grass.copy()
    cv2.rectangle(missing_corner, (x-half_w, y-half_h), (x+half_w, y+half_h), (52, 224, 156), 2)
    missing_corner[y-half_h-1:y-half_h+7, x-half_w-1:x-half_w+7] = grass[y-half_h-1:y-half_h+7, x-half_w-1:x-half_w+7]
    assert preview_center(missing_corner, point, grid) is None
    # A tile at a grass/dirt edge (grass ~54% of crop, tile >50% of grass) still uses the uncontaminated outer ring.
    edge = grass.copy()
    edge[:, :x-half_w-2] = (68, 136, 151)
    edge[:y-half_h-2, :] = (68, 136, 151)
    edge[:, x+half_w+10:] = (68, 136, 151)
    cv2.rectangle(edge, (x-half_w, y-half_h), (x+half_w, y+half_h), (45, 200, 148), -1)
    cv2.rectangle(edge, (x-half_w, y-half_h), (x+half_w, y+half_h), (52, 214, 152), 2)
    assert preview_center(edge, point, grid) == point
    # A blocked red tile on this grass must still classify as blocked, never green.
    red = grass.copy()
    cv2.rectangle(red, (x-half_w, y-half_h), (x+half_w, y+half_h), (89, 117, 205), -1)
    cv2.rectangle(red, (x-half_w, y-half_h), (x+half_w, y+half_h), (50, 73, 206), 2)
    assert preview_center(red, point, grid) is None
    assert preview_center(red, point, grid, blocked=True) == point


@pytest.mark.parametrize("case", [
    "bush_circle", "flower_pink_center", "flower_white_center", "flat_solid_square",
    "sunlit_circle", "yellow_solid", "yellow_hollow", "soil_oversized_foliage",
    "partial_red_stripes_over_foliage",
])
def test_bright_yellow_green_grass_rejects_foliage_sunlight_yellow_and_partial_red(case):
    point = (612, 205)
    x, y = point
    grid = Grid(point, (46., 0.), (0., 42.))
    half_w, half_h = 23, 21
    noise = np.random.default_rng(7).integers(-4, 5, (720, 1280, 1), dtype=np.int16)
    grass = np.clip(np.array((40, 172, 142), np.int16) + noise, 0, 255).astype(np.uint8)
    frame = grass.copy()
    if case == "bush_circle":
        cv2.circle(frame, point, 23, (48, 220, 145), -1)
    elif case == "flower_pink_center":
        cv2.circle(frame, point, 23, (48, 220, 145), -1)
        cv2.circle(frame, point, 8, (200, 160, 240), -1)
    elif case == "flower_white_center":
        cv2.circle(frame, point, 23, (48, 220, 145), -1)
        cv2.circle(frame, point, 8, (240, 245, 250), -1)
    elif case == "flat_solid_square":
        cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), (48, 220, 145), -1)
    elif case == "sunlit_circle":
        cv2.circle(frame, point, 23, (46, 198, 164), -1)
    elif case == "yellow_solid":
        cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), (40, 210, 200), -1)
    elif case == "yellow_hollow":
        cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), (40, 210, 200), 2)
    elif case == "soil_oversized_foliage":
        frame[:] = (68, 136, 151)
        cv2.rectangle(frame, (x-30, y-30), (x+30, y+30), (32, 150, 100), -1)
        cv2.rectangle(frame, (x-19, y-19), (x+19, y+19), (38, 190, 120), -1)
    elif case == "partial_red_stripes_over_foliage":
        cv2.circle(frame, point, 23, (48, 220, 145), -1)
        stripes = np.indices((46, 46)).sum(axis=0) % 12 < 3
        frame[y-23:y+23, x-23:x+23][stripes] = (50, 73, 206)
    assert preview_center(frame, point, grid) is None
    assert preview_center(frame, point, grid, blocked=True) is None


@pytest.mark.parametrize(("point", "ground", "fill", "border"), [
    ((600, 260), (32, 168, 152), (38, 194, 154), (48, 214, 160)),  # Warmer yellow-green grass.
    ((600, 260), (30, 146, 118), (34, 174, 122), (42, 194, 130)),  # Slightly darker yellow-green grass.
    ((600, 640), (20, 112, 92), (24, 136, 96), (32, 152, 102)),    # Bottom-shaded yellow-green grass.
])
def test_bright_yellow_green_grass_preview_across_shades_and_bottom_shade(point, ground, fill, border):
    grid = Grid(point, (46., 0.), (0., 42.))
    x, y = point
    half_w, half_h = 23, 21
    noise = np.random.default_rng(11).integers(-3, 4, (720, 1280, 1), dtype=np.int16)
    grass = np.clip(np.array(ground, np.int16) + noise, 0, 255).astype(np.uint8)
    assert preview_center(grass, point, grid) is None
    frame = grass.copy()
    cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), fill, -1)
    cv2.rectangle(frame, (x-half_w, y-half_h), (x+half_w, y+half_h), border, 2)
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(1, 0), grid) is None
    if y >= 600:
        red = grass.copy()
        cv2.rectangle(red, (x-half_w, y-half_h), (x+half_w, y+half_h), (64, 84, 148), -1)
        cv2.rectangle(red, (x-half_w, y-half_h), (x+half_w, y+half_h), (36, 52, 148), 2)
        assert preview_center(red, point, grid) is None
        assert preview_center(red, point, grid, blocked=True) == point


@pytest.mark.parametrize("height", [50, 45])
def test_drag_preview_requires_four_green_edges_at_the_expected_tile(height):
    grid = Grid((405, 54), (50., 0.), (0., float(height)))
    point = grid.point(12, 12)
    x, y = point
    frame = preview_frame(point, height=height)
    assert preview_center(frame, (x-6, y-8), grid) == point
    assert not preview_center(frame, (x-25, y), grid)
    assert not preview_center(preview_frame(point, color=(45, 60, 243)), point, grid)
    frame[y-6:y+6, x-5:x+5] = (50, 218, 109)
    frame[y+height//2-4:] = 0
    assert not preview_center(frame, point, grid)
    assert not preview_center(np.full_like(frame, (50, 218, 109)), point, grid)


def blocked_frame(point, height=50):
    x, y = point
    frame = preview_frame(point, height=height, color=(50, 73, 206))
    cv2.rectangle(frame, (x-23, y-height//2+2), (x+23, y+height//2-2), (89, 117, 205), -1)
    for d in (-16, 0, 16):
        cv2.line(frame, (x-20, y-20+d), (x+20, y+20+d), (50, 73, 206), 4)
    return frame


@pytest.mark.parametrize("height", [50, 45])
def test_only_a_full_red_tile_is_classified_as_blocked(height):
    grid = Grid((640, 360), (50., 0.), (0., float(height)))
    point = grid.center
    red = blocked_frame(point, height)
    assert preview_center(red, point, grid, blocked=True) == point
    assert preview_center(red, point, grid) is None
    assert preview_center(red, grid.point(1, 0), grid, blocked=True) is None
    for frame in (preview_frame(point, height=height),
                  preview_frame(point, height=height, color=(50, 73, 206)),
                  np.full_like(red, (50, 73, 206))):
        assert preview_center(frame, point, grid, blocked=True) is None


def test_top_row_ground_marking_cannot_pull_preview_away_from_its_grid():
    # At 16:10 the yellow marking above the top-left tile and its faint
    # lower edge combined into a plausible outline 13 pixels too high.
    grid = Grid((283, 52), (58., 0.), (0., 52.))
    expected = (282, 51)
    frame = np.zeros((720, 1280, 3), np.uint8)
    color = (31, 192, 110)
    frame[10:15, 266:308] = color
    frame[27:68, 255:312] = color
    frame[68:78, 291:312] = color
    assert preview_center(frame, expected, CENTER_GRID) is None
    assert preview_center(frame, expected, grid) == grid.center
    assert preview_center(frame, expected, grid, blocked=True) is None
    frame[68:78] = 0
    assert preview_center(frame, expected, grid) is None


def test_ground_marking_at_middle_height_requires_the_local_grid_and_color():
    # The lower-left corner of a 7x8 layout sits well above the inventory shade.
    point = (452, 525)
    grid = Grid(point, (52., 0.), (0., 52.))
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[500:538, 427:478] = (32, 195, 110)
    frame[538:551, 427:446] = (32, 195, 110)
    assert preview_center(frame, point, CENTER_GRID) is None
    assert preview_center(frame, point, grid) == point
    assert preview_center(frame, point, grid, blocked=True) is None
    assert preview_center(frame, grid.point(-1, 0), grid) is None
    frame[538:551] = 0
    assert preview_center(frame, point, grid) is None


def test_partial_name_overlay_requires_local_grid_and_all_four_edges():
    # In the recorded 13x13 top-left cell, the name covers 16 px of the
    # left side except for a narrow strip near the bottom.
    grid = Grid((244, 52), (52., 0.), (0., 52.))
    expected = (242, 51)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[27:78, 219:270] = (31, 192, 110)
    frame[27:61, 219:235] = (33, 41, 44)
    assert preview_center(frame, expected, CENTER_GRID) is None
    assert preview_center(frame, expected, grid) == grid.center
    assert preview_center(frame, grid.point(1, 0), grid) is None
    frame[61:78, 219:235] = 0
    assert preview_center(frame, expected, grid) is None


@pytest.mark.parametrize(("color", "blocked"), [((31, 192, 110), False), ((50, 73, 206), True)])
def test_load_meter_can_hide_part_of_one_edge_only_on_a_confirmed_local_grid(color, blocked):
    grid = Grid((984, 56), (58., 0.), (0., 52.))
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[31:82, 956:1013] = color
    frame[31:46, 974:1013] = 0  # Only the left part of the top edge remains.
    assert preview_center(frame, grid.center, CENTER_GRID, blocked=blocked) is None
    assert preview_center(frame, grid.center, grid, blocked=blocked) == grid.center
    assert preview_center(frame, grid.center, grid, blocked=not blocked) is None
    assert preview_center(frame, grid.point(-1, 0), grid, blocked=blocked) is None
    frame[46:63, 1006:1013] = 0  # A second weak edge is insufficient.
    assert preview_center(frame, grid.center, grid, blocked=blocked) is None
    frame[46:63, 1006:1013] = color
    frame[31:46, 956:974] = 0  # No top edge at all.
    assert preview_center(frame, grid.center, grid, blocked=blocked) is None


@pytest.mark.parametrize(("color", "blocked"), [((31, 192, 110), False), ((50, 73, 206), True)])
def test_meter_covering_a_corner_needs_two_strong_edges_and_four_visible_edges(color, blocked):
    # Recorded far-zoom footprint. The label leaves 10 px along the top
    # and 19 px on the right, with the left and bottom almost intact.
    grid = Grid((927, 60), (42., 0.), (0., 42.))
    frame = np.zeros((720, 1280, 3), np.uint8)
    tile = frame[39:82, 906:949]
    tile[2:41, 2:41] = color
    tile[2:10, 12:41] = 0
    tile[2:22, 35:41] = 0
    assert preview_center(frame, grid.center, grid, blocked=blocked) == grid.center
    assert preview_center(frame, grid.center, grid, blocked=not blocked) is None
    assert preview_center(frame, grid.center, CENTER_GRID, blocked=blocked) is None
    for area in (np.s_[:10, :12], np.s_[24:, 35:], np.s_[36:, :14], np.s_[15:30, :6]):
        damaged = frame.copy()
        damaged[39:82, 906:949][area] = 0
        assert preview_center(damaged, grid.center, grid, blocked=blocked) is None


@pytest.mark.parametrize(("color", "blocked"), [((22, 92, 55), False), ((39, 60, 110), True)])
def test_bottom_shading_needs_a_filled_preview_on_the_local_grid(color, blocked):
    point = (875, 685)
    grid = Grid(point, (52., 0.), (0., 52.))
    expected = (873, 683)
    frame = np.full((720, 1280, 3), (29, 95, 38), np.uint8)
    frame[660:711, 850:901] = color
    assert preview_center(frame, expected, CENTER_GRID, blocked=blocked) is None
    assert preview_center(frame, expected, grid, blocked=blocked) == point
    assert preview_center(frame, expected, grid, blocked=not blocked) is None
    assert preview_center(frame, grid.point(-1, 0), grid, blocked=blocked) is None
    frame[660:666] = 0
    assert preview_center(frame, expected, grid, blocked=blocked) is None
    frame[:] = color
    assert preview_center(frame, expected, grid, blocked=blocked) is None


def test_1080p_bottom_preview_uses_the_bright_outline_before_shaded_grass():
    # A dim strip of grass next to the bottom right preview also passes the
    # lower threshold. The four bright edges still identify the correct cell.
    frame = np.full((720, 1280, 3), (28, 104, 55), np.uint8)
    grid = Grid((646, 345), (41.4, 0.), (0., 40.8))
    expected = (895, 630)
    assert preview_center(frame, expected, grid) is None
    cv2.rectangle(frame, (885, 621), (925, 661), (22, 146, 84), 2)
    assert preview_center(frame, expected, grid) == (905, 641)
    assert preview_center(frame, (854, 630), grid) is None


def test_shaded_lily_needs_a_visible_bottom_edge_and_three_strong_edges():
    grid = Grid((875, 685), (52., 0.), (0., 52.))
    frame = np.zeros((720, 1280, 3), np.uint8)
    color = (22, 92, 55)
    frame[660:705, 850:901] = color
    frame[705:711, 850:864] = color
    assert preview_center(frame, grid.center, grid) == grid.center
    frame[705:711, 850:864] = 0
    assert preview_center(frame, grid.center, grid) is None
    frame[705:711, 850:864] = color
    frame[685:705, 895:901] = 0
    assert preview_center(frame, grid.center, grid) is None


def preview_fixture(*, mock_grid=True):
    rt = Mock(stopped=False)
    rt.controller.resolution = (2560, 1440)
    rt.viewport = REFERENCE_VIEWPORT
    run = FlowerPlacement(rt)
    run.vision = Mock(sx=1., sy=1.)
    run.vision.page_progress.return_value = None
    run.vision.card_boxes.return_value = []
    run.vision.stacks.return_value = [stack(7)]
    run.vision.flowers_open.return_value = False
    run.park = Mock(return_value=drop_frames()[0])
    run.check_bar = Mock()
    if mock_grid:
        run.locate_grid = Mock(return_value=CENTER_GRID)
    rt.cursor_position.side_effect = lambda: rt.move.call_args.args
    rt.capture.side_effect = lambda: preview_frame(rt.cursor_position())
    rt.drag_with_preview.side_effect = lambda start, check, **kwargs: check()
    return run


@pytest.mark.parametrize(("preferred", "expected"), [
    ({"白冰凌花", "橙冰凌花", "奶黄冰凌花"}, (591, 650)),
    ({"白冰凌花"}, (765, 650)),
    ({"奶黄冰凌花"}, (678, 650)),
])
def test_site_preview_prefers_a_visible_recipe_stack_without_paging(preferred, expected):
    run = preview_fixture()
    run.vision.stacks.return_value = [
        Stack("橙冰凌花", False, 11, (591, 650)),
        Stack("红冰凌花", False, 13, (678, 650)),
        Stack("白冰凌花", False, 47, (765, 650)),
        Stack("奶黄冰凌花", True, None, (620, 650)),
    ]
    run.find_site(3, 3, [], preferred_names=preferred)
    assert run.rt.drag_with_preview.call_args.args[0] == expected
    assert run.rt.drag_with_preview.call_args.kwargs["cancel_key"] == "stow_tool"
    run.rt.swipe.assert_not_called()
    assert run.placed == 0


def test_drag_precedes_grid_read_and_only_the_four_corners_are_probed():
    run = preview_fixture(mock_grid=False)
    held = False

    def drag(start, check, *, cancel_key, confirm_cancel):
        nonlocal held
        held = True
        assert check() is False
        held = False
        return False

    def grid(frame, cursor):
        assert held and cursor == SCREEN_CENTER
        return Grid((649, 361), (52.529, -.007), (.026, 52.515))

    run.grid = Mock(side_effect=grid)
    run.rt.drag_with_preview.side_effect = drag
    run.preview_tile = Mock(side_effect=TilePreview)
    site = run.find_site(13, 13, [])
    assert len(set(site)) == 169
    assert [c.args[0] for c in run.preview_tile.call_args_list] == [
        (281, 46), (911, 46), (912, 676), (281, 676),
    ]
    assert drag_point(site[12]) == (895, 50)
    assert all(action.can_preview(p, run.preview_grid) for p in site)
    run.rt.drag_with_preview.assert_called_once()


@pytest.mark.parametrize(("width", "height"), [(1920, 1080), (2560, 1440), (1920, 1200), (2560, 1600)])
def test_full_width_zoomed_out_placement_stays_in_bounds(monkeypatch, width, height):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    run = preview_fixture()
    rt = run.rt
    rt.controller.resolution = (width, height)
    viewport = GameViewport((width, height), 0, height)
    rt.viewport = viewport
    run.vision.names = ["白百合"]
    monkeypatch.setattr(action, "vision_for", lambda *_: run.vision)
    run.open_flowers = Mock()
    run.read_inventory = Mock()
    # Full zoom-out at 1080p. Native 16:10 compresses the y axis relative to x.
    grid = Grid((636, 352), (41.7 / viewport.vertical_scale, -.05), (.06, 41.7))
    run.hover_grid = Mock(return_value=grid)
    run.locate_grid.return_value = grid
    top = action.drag_top_limit(height, viewport)
    bottom = 720 - action.drag_margin(height, viewport)
    points = layout_points(grid, 15, 15, top, bottom)
    if (width, height) == (1920, 1080):
        # Keep the rightmost column clear of the load meter on the 1080p map.
        assert points[14][0] < 900
    assert len(set(points)) == 225
    corners = [points[i] for i in corner_indices(15, 15)]

    def green(p):
        x, y = p
        frame = np.full((720, 1280, 3), (48, 151, 71), np.uint8)
        w = round(grid.right[0]/2) - 1
        cv2.rectangle(frame, (x-w, y-19), (x+w, y+19), (50, 218, 109), 2)
        return frame

    rt.capture.side_effect = [green(SCREEN_CENTER), *(green(p) for p in corners)]
    run.place = Mock(return_value=True)
    run.run(dict(mode="place", rows=15, cols=15, cells=["白百合"] + [None]*223 + ["白百合"]))
    assert [call.args[1] for call in run.place.call_args_list] == [points[0], points[-1]]
    assert run.drag_bottom == {1080: 653, 1200: 660, 1440: 670, 1600: 670}[height]
    assert [c.args for c in rt.move.call_args_list[-4:]] == [
        drag_point(p, run.drag_top, run.drag_bottom) for p in corners
    ]
    for point in points:
        cursor = drag_point(point, run.drag_top, run.drag_bottom)
        assert cursor[1] * height / 720 >= 100
        assert (720-cursor[1]) * height / 720 >= 100
        assert action.reachable(point, viewport.to_reference(*viewport.to_capture(*cursor)), grid)


def test_grid_is_not_read_with_inventory_still_visible():
    run = preview_fixture(mock_grid=False)
    run.vision.flowers_open.return_value = True
    run.grid = Mock()
    with pytest.raises(PlacementError, match="拖动预览已中断"):
        run.find_site(13, 13, [])
    run.grid.assert_not_called()


def test_top_edge_is_probed_inward_but_must_confirm_the_same_tile():
    run = preview_fixture()
    run.preview_grid = Grid((614, 342), (52.664, -.065), (.059, 52.423))
    site = layout_points(run.preview_grid, 13, 13)
    assert site[0] == (245, 28) and site[12] == (877, 27)
    run.rt.capture.side_effect = lambda: preview_frame((874, 31))
    assert run.preview_tile(site[12]) == TilePreview((874, 31))
    run.rt.move.assert_called_once_with(877, 50)
    run.rt.capture.side_effect = lambda: preview_frame((874, 83))
    assert run.preview_tile(site[12]) is None


def test_full_layout_fits_below_name_and_right_of_shortcuts():
    # Measured drag view. The last row needs an inward pointer near the bottom edge.
    run = preview_fixture()
    run.locate_grid.return_value = Grid((642, 369), (53.96, -1.37), (-.30, 50.62))
    corners = [(212, 76), (860, 60), (856, 667), (209, 684)]
    run.rt.capture.side_effect = [preview_frame(point) for point in corners]
    site = run.find_site(13, 13, [])
    assert len(set(site)) == 169
    assert [site[i] for i in corner_indices(13, 13)] == corners
    assert [c.args for c in run.rt.move.call_args_list[-4:]] == [*corners[:3], (209, 670)]
    run.rt.drag_with_preview.assert_called_once()


@pytest.mark.parametrize("point", [(205, 44), (90, 79), (90, 108), (917, 45), (996, 45)])
def test_drag_never_moves_onto_name_shortcuts_or_load_meter(point):
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    assert run.preview_tile(point) is None
    run.rt.move.assert_not_called()
    run.rt.capture.assert_not_called()


def test_drag_can_use_space_below_load_meter():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    assert run.preview_tile((930, 76)) == TilePreview((930, 76))


@pytest.mark.parametrize(("rows", "cols", "start", "end"), [
    (9, 9, (456, 154), (854, 552)),
    (10, 9, (456, 154), (854, 602)),
    (9, 10, (406, 154), (854, 552)),
    (13, 13, (256, 54), (853, 652)),  # Shift left of the persistent load indicator.
])
def test_only_four_corners_are_previewed_in_one_drag(rows, cols, start, end):
    run = preview_fixture()
    run.preview_tile = Mock(wraps=run.preview_tile)
    site = run.find_site(rows, cols, [])
    run.locate_grid.assert_called_once_with()
    run.vision.button.assert_not_called()
    assert site[0] == start and site[-1] == end
    assert len(set(site)) == rows*cols
    assert [c.args[0] for c in run.preview_tile.call_args_list] == [
        start, site[cols-1], end, site[-cols],
    ]
    run.rt.drag_with_preview.assert_called_once()
    assert run.rt.drag_with_preview.call_args.kwargs == {
        "cancel_key": "stow_tool", "confirm_cancel": run.confirm_cancel,
    }
    assert run.vision.stacks.call_count == 2
    assert run.placed == 0
    run.rt.swipe.assert_not_called()


@pytest.mark.parametrize(("rows", "cols", "corners"), [
    (9, 9, [0, 8, 80, 72]), (3, 4, [0, 3, 11, 8]), (1, 4, [0, 3]),
    (4, 1, [0, 3]), (1, 1, [0]), (10, 9, [0, 8, 89, 81]),
])
def test_only_distinct_corners_are_checked(rows, cols, corners):
    run = preview_fixture()
    run.preview_tile = Mock(side_effect=TilePreview)
    site = run.find_site(rows, cols, [])
    run.locate_grid.assert_called_once_with()
    assert corner_indices(rows, cols) == corners
    assert [c.args[0] for c in run.preview_tile.call_args_list] == [site[i] for i in corners]


def test_user_marked_obstacle_is_never_probed_or_planted():
    run = preview_fixture()
    run.preview_tile = Mock(side_effect=TilePreview)
    obstacles = [True, False, False, False, True, False, False, False, False]
    site = run.find_site(3, 3, obstacles)
    assert [c.args[0] for c in run.preview_tile.call_args_list] == [site[2], site[8], site[6]]
    params = dict(rows=3, cols=3, obstacles=obstacles, cells=["白百合"]*9)
    targets = parse_targets(params, ["白百合"])
    assert len(targets) == 7 and all(not obstacles[t.row*3+t.col] for t in targets)


def zoomed_preview(center, width=40, height=40):
    frame = np.full((720, 1280, 3), (48, 151, 71), np.uint8)
    x, y = center
    cv2.rectangle(frame, (x-width//2, y-height//2), (x+width//2, y+height//2), (50, 218, 109), -1)
    return frame


def test_clipped_corners_cannot_move_a_narrow_layout_onto_the_next_row():
    run = preview_fixture()
    run.drag_top, run.drag_bottom = 67, 653
    grid = Grid((646, 345), (41.4, 0.), (0., 40.8), .0055)
    run.locate_grid.return_value = grid
    # Clipping changes the apparent width of this 3-column layout from
    # 80/86 to 86/76 px. The ground still recedes towards the top.
    run.rt.capture.side_effect = [
        zoomed_preview((603, 70), 34, 38), zoomed_preview((689, 70), 34, 38),
        zoomed_preview((684, 642), 34, 44), zoomed_preview((608, 642), 34, 44),
    ]
    site = run.find_site(15, 3, [])
    middle = site[7*3+1]
    assert middle == grid.center
    assert all(action.same_tile(grid.point(i % 3 - 1, i // 3 - 7), p, grid)
               for i, p in enumerate(site))
    # A green preview on row 9 must never release the flower intended for row 8.
    run.rt.capture.side_effect = lambda: zoomed_preview(grid.point(0, 1))
    assert run.preview_tile(middle) is None
    run.rt.capture.side_effect = lambda: zoomed_preview(grid.center)
    assert run.preview_tile(middle) == TilePreview(grid.center)


@pytest.mark.parametrize("missing", [(0,), (0, 14, 210, 224)])
def test_masked_corners_keep_the_projected_middle_rows(missing):
    run = preview_fixture()
    run.drag_top, run.drag_bottom = 67, 653
    grid = Grid((636, 351), (41.35, 0.), (0., 40.), .00725)
    run.locate_grid.return_value = grid
    points = layout_points(grid, 15, 15, 67, 653)
    run.rt.capture.side_effect = [
        zoomed_preview(points[i]) for i in corner_indices(15, 15) if i not in missing
    ]
    site = run.find_site(15, 15, [i in missing for i in range(225)])
    assert run.rt.capture.call_count == 4 - len(missing)
    for row in range(5, 10):
        center = grid.point(0, row-7)
        run.rt.capture.side_effect = [zoomed_preview(center)] * 2
        assert run.preview_tile(site[row*15+7]) == TilePreview(center)


def test_calibrated_corner_can_still_be_planted_below_load_meter():
    run = preview_fixture()
    run.drag_top, run.drag_bottom = 67, 653
    grid = Grid((646, 345), (41.4, 0.), (0., 40.8), .0055)
    run.locate_grid.return_value = grid
    # The right corner projects to y=70. The real preview sits one pixel higher.
    points = layout_points(grid, 15, 15, 67, 653)
    assert points[14] == (925, 70)
    run.rt.capture.side_effect = [
        zoomed_preview((points[i][0], points[i][1]-1)) for i in corner_indices(15, 15)
    ]
    site = run.find_site(15, 15, [])
    assert site[14] == (925, 69)
    run.rt.capture.side_effect = lambda: zoomed_preview(site[14])
    run.find_stack = Mock(return_value=stack(7))
    run.vision.stacks.return_value = [stack(6)]
    assert run.place_next({Target("白百合", 14, 0): site[14]})
    run.rt.move.assert_called_with(925, 71)
    assert run.occupied == (925, 71)


def test_unreachable_calibrated_target_stops_before_first_plant(monkeypatch):
    run = layout_with_inventory(monkeypatch, [[stack(3)]])
    run.find_site.return_value = [(640, 360), (690, 360), (996, 45)]
    with pytest.raises(PlacementError, match="第 1 行第 3 列.*尚未摆放"):
        run.run(dict(mode="place", rows=1, cols=3, cells=["白百合", None, "白百合"]))
    run.place.assert_not_called()


def test_calibration_check_ignores_empty_and_obstructed_cells(monkeypatch):
    run = layout_with_inventory(monkeypatch, [[stack(3)]])
    run.find_site.return_value = [(640, 360), (996, 45), (996, 45), None]
    run.run(dict(mode="place", rows=1, cols=4, cells=["白百合", None, "白百合", "白百合"],
                 obstacles=[False, False, True, False]))
    run.place.assert_called_once_with(Target("白百合", 0, 0), (640, 360), stack(1))
    assert run.skipped == [Target("白百合", 3, 0)]


def test_actual_corner_positions_correct_accumulated_pitch_error():
    points = [(400+50*c, 38+50*r) for r in range(3) for c in range(3)]
    measured = {0: (400, 38), 2: (500, 36), 8: (504, 140), 6: (400, 142)}
    calibrated = align_to_corners(points, 3, 3, measured)
    assert calibrated[4] == (451, 89)
    assert all(calibrated[i] == p for i, p in measured.items())


def test_1080p_corner_calibration_preserves_center_under_perspective():
    # 15 x 13, zoomed out. Linear interpolation puts the middle row 11 px too low.
    grid = Grid((646, 345), (41.4, 0.), (0., 40.8), .0055)
    points = layout_points(grid, 15, 13, 67, 653)
    measured = {0: (406, 70), 12: (885, 70), 194: (905, 641), 182: (386, 641)}
    calibrated = align_to_corners(points, 15, 13, measured)
    assert calibrated[7*13+6] == pytest.approx((646, 345), abs=2)
    assert len(set(calibrated)) == 15*13
    assert all(calibrated[i] == p for i, p in measured.items())


@pytest.mark.parametrize("point, pointer, local", [
    ((397, 59), (397, 67), (405, 70)),
    ((895, 630), (895, 629), (904, 641)),
])
def test_1080p_corner_drift_needs_two_consistent_local_readings(point, pointer, local):
    run = preview_fixture()
    run.drag_top = 67
    run.preview_grid = Grid((646, 345), (41.4, 0.), (0., 40.8))
    run.held_frame = Mock(return_value=(None, pointer))
    run.grid = Mock(return_value=Grid(local, (40., 0.), (0., 38.)))
    assert run.measure_covered_corner(point) == local
    assert run.held_frame.call_count == 2
    run.grid.return_value = Grid((point[0]+21, point[1]), (40., 0.), (0., 38.))
    assert run.measure_covered_corner(point) is None
    run.rt.drag_with_preview.assert_not_called()


def test_failed_corner_stops_without_trying_another_area():
    run = preview_fixture()
    site = layout_points(CENTER_GRID, 10, 9)
    blank = np.zeros((720, 1280, 3), np.uint8)
    run.rt.capture.side_effect = lambda: (
        preview_frame(site[0]) if run.rt.cursor_position() == site[0] else blank
    )
    run.preview_tile = Mock(wraps=run.preview_tile)
    with pytest.raises(PlacementError, match="第 1 行第 9 列.*尚未摆放"):
        run.find_site(10, 9, [])
    assert run.preview_tile.call_count == 2
    run.rt.drag_with_preview.assert_called_once()
    assert not run.placed


def corner_grid_only(point):
    x, y = point
    return cv2.warpAffine(lattice(50, 0, 1.), np.float64([[1, 0, x-640], [0, 1, y-360]]), (1280, 720))


@pytest.mark.parametrize(("rows", "cols", "index"), [
    (13, 13, 168), (13, 13, 156), (7, 8, 0), (7, 8, 7), (7, 8, 55), (7, 8, 48),
])
def test_any_corner_can_use_two_local_grids_only_for_alignment(rows, cols, index):
    run = preview_fixture()
    if rows == 7:
        run.drag_top = action.drag_top_limit(1080)
    points = layout_points(CENTER_GRID, rows, cols, run.drag_top)
    x, y = points[index]
    measured = (x+3, y+2)
    faint = corner_grid_only(measured)
    run.rt.capture.side_effect = lambda: (
        faint if run.rt.cursor_position() == (x, y) else preview_frame(run.rt.cursor_position())
    )
    aligned = run.find_site(rows, cols, [])
    assert aligned[index] == measured and len(set(aligned)) == rows * cols
    assert [m.args for m in run.rt.move.call_args_list[-4:]] == [points[i] for i in corner_indices(rows, cols)]
    run.rt.drag_with_preview.assert_called_once()
    assert not run.placed

    # A stable grid alone still cannot release the flower during actual placement.
    run.rt.capture.side_effect = lambda: faint
    run.find_stack = Mock(return_value=stack(7))
    decisions = []

    def drag(start, confirm, **kwargs):
        decisions.append(confirm())
        return decisions[-1]

    run.rt.drag_with_preview.side_effect = drag
    with pytest.raises(PlacementError, match="无法确认红框或绿框"):
        run.place_next({Target("白百合", index % cols, index // cols): measured})
    assert decisions == [False, False, False] and run.placed == 0
    run.rt.diagnostic.assert_called_once()
    assert run.rt.diagnostic.call_args.kwargs["image"] is faint
    assert run.rt.diagnostic.call_args.kwargs["details"]["target"] == measured


@pytest.mark.parametrize("blocked", [False, True])
def test_bottom_corner_uses_late_color_before_any_grid_fallback(blocked):
    run = preview_fixture()
    points = layout_points(CENTER_GRID, 13, 13)
    br = points[-1]
    faint = corner_grid_only(br)
    late = blocked_frame(br) if blocked else preview_frame(br)
    run.rt.capture.side_effect = [
        preview_frame(points[0]), preview_frame(points[12]), faint, faint, late, preview_frame(points[156]),
    ]
    run.measure_covered_corner = Mock()
    aligned = run.find_site(13, 13, [])
    assert aligned[-1] == (None if blocked else br)
    run.measure_covered_corner.assert_not_called()
    run.rt.drag_with_preview.assert_called_once()


@pytest.mark.parametrize("second", [
    None,  # Missing grid.
    Grid((803, 652), (50., 0.), (0., 50.)),  # Adjacent column.
    Grid((857, 652), (50., 0.), (0., 50.)),  # Unstable center.
    Grid((853, 652), (62., 0.), (0., 62.)),  # Wrong pitch.
])
def test_grid_fallback_rejects_unconfirmed_bottom_right(second):
    run = preview_fixture()
    points = layout_points(CENTER_GRID, 13, 13)
    x, y = points[-1]
    local = Grid((x, y), (50., 0.), (0., 50.))
    run.preview_tile = Mock(side_effect=[TilePreview(points[0]), TilePreview(points[12]), None])
    run.held_frame = Mock(return_value=(None, (x, y)))
    run.grid = Mock(side_effect=[local, second])
    with pytest.raises(PlacementError, match="第 13 行第 13 列.*尚未摆放"):
        run.find_site(13, 13, [])
    assert run.held_frame.call_count == 2 and not run.placed
    run.rt.drag_with_preview.assert_called_once()


def test_bottom_corner_out_of_reach_does_not_move_closer_to_scroll_zone():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.grid = Mock(return_value=Grid((875, 692), (50., 0.), (0., 50.)))
    run.rt.cursor_position.side_effect = lambda: (875, 670)
    assert run.measure_covered_corner((875, 685)) is None
    run.rt.move.assert_not_called()


@pytest.mark.parametrize("blocked", [False, True])
def test_small_projection_error_needs_agreement_with_the_local_grid(blocked):
    run = preview_fixture()
    point = (910, 360)
    center = (927, 360)
    run.preview_grid = Grid((610, 360), (50., 0.), (0., 50.))
    local = Grid(center, (50., 0.), (0., 50.))
    frame = blocked_frame(center) if blocked else preview_frame(center)
    assert preview_center(frame, point, local, blocked=blocked) is None
    run.rt.capture.side_effect = lambda: frame
    run.grid = Mock(return_value=local)
    assert run.preview_tile(point) == TilePreview(center, blocked)
    run.rt.move.assert_called_once_with(*point)
    for unreliable in (None, Grid((920, 360), local.right, local.down),
                       Grid(center, (40., 0.), (0., 40.))):
        run.grid.return_value = unreliable
        assert run.preview_tile(point) is None
    run.grid.return_value = local
    assert run.preview_tile((907, 360)) is None  # Outside the original tile tolerance.


def test_late_green_after_recall_retries_the_same_tile_with_the_current_card():
    run = preview_fixture()
    run.placed = 58
    run.preview_grid = CENTER_GRID
    target = Target("浅蓝冰凌花", 13, 7)
    pos = (940, 360)
    before = drop_frames()[0]
    after = before.copy()
    after[353:367, 933:947] = (45, 160, 112)
    run.park.side_effect = [before, before, after]
    run.find_stack = Mock(return_value=stack(7, name=target.name))
    recalled = Stack(target.name, True, 7, (400, 650))
    run.vision.stacks.side_effect = [[recalled], [stack(6, name=target.name)]]
    # The outline arrives on the third frame of the second drag.
    run.rt.capture.side_effect = [before]*4 + [preview_frame(pos), after]
    assert run.place_next({target: pos})
    assert run.placed == 59 and not run.skipped
    assert [c.args[0] for c in run.rt.drag_with_preview.call_args_list] == [(69, 650), recalled.center]
    assert [c.args for c in run.rt.move.call_args_list].count(pos) == 2
    assert "第 8 行第 14 列" in run.rt.log.call_args_list[0].args[0]
    run.find_stack.assert_called_once()
    run.rt.diagnostic.assert_not_called()


def test_red_on_retry_recalls_and_skips_without_another_drag():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.find_stack = Mock(return_value=stack(7))
    run.rt.capture.side_effect = [drop_frames()[0]]*2 + [blocked_frame(CENTER_GRID.center)]
    assert not run.place_next({Target("白百合", 0, 0): CENTER_GRID.center})
    assert run.rt.drag_with_preview.call_count == 2
    assert run.vision.stacks.call_count == 2
    assert run.placed == 0


def unreadable_preview():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.find_stack = lambda pending, frame: stack(7)
    run.preview_tile = lambda point, **kwargs: None
    return run


@pytest.mark.parametrize("recalled", [stack(6), stack(None), stack(7, False), stack(7, name="黄百合")])
def test_unreadable_preview_needs_the_same_stack_back_before_retry(recalled):
    run = unreadable_preview()
    run.vision.stacks.return_value = [recalled]
    with pytest.raises(PlacementError, match="未确认预览花卉已收回"):
        run.place_next({Target("白百合", 0, 0): CENTER_GRID.center})
    run.rt.drag_with_preview.assert_called_once()


def test_camera_change_during_recall_stops_before_retry():
    run = unreadable_preview()
    run.check_camera = Mock(side_effect=[None, PlacementError("镜头移动")])
    with pytest.raises(PlacementError, match="镜头移动"):
        run.place_next({Target("白百合", 0, 0): CENTER_GRID.center})
    run.rt.drag_with_preview.assert_called_once()


def test_stop_between_recall_and_retry_is_respected():
    run = unreadable_preview()

    def recall(frame):
        run.rt.stopped = True
        return [stack(7)]

    run.vision.stacks.side_effect = recall
    with pytest.raises(TaskStopped):
        run.place_next({Target("白百合", 0, 0): CENTER_GRID.center})
    run.rt.drag_with_preview.assert_called_once()


def test_unreadable_interior_tile_stops_after_two_retries(monkeypatch):
    run = preview_fixture()
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(action, "vision_for", lambda *_: run.vision)
    run.vision.names = ["白百合"]
    run.prepare_camera = Mock()
    run.open_flowers = Mock()
    run.read_inventory = Mock()
    run.find_stack = Mock(side_effect=[stack(7), stack(6)])
    grid = Grid((640, 360), (50., 0.), (0., 50.))
    run.locate_grid.return_value = grid
    site = layout_points(grid, 3, 3)
    before = drop_frames()[0]
    after = before.copy()
    after[303:317, 583:597] = (45, 160, 112)
    run.rt.capture.side_effect = [before, after]
    run.park.side_effect = [before]*3 + [after]*5
    run.vision.stacks.side_effect = [[stack(7)]]*2 + [[stack(6)]]*4
    run.preview_tile = Mock(side_effect=lambda p, **kwargs: None if p == site[4] else TilePreview(p))
    commits = []

    def drag(start, confirm, *, cancel_key, confirm_cancel):
        assert cancel_key == "stow_tool"
        commits.append(confirm())
        return commits[-1]

    run.rt.drag_with_preview.side_effect = drag
    cells = ["白百合" if i in (0, 4, 8) else None for i in range(9)]
    with pytest.raises(PlacementError, match="第 2 行第 2 列重试 2 次后仍无法确认.*白百合"):
        run.run(dict(mode="place", rows=3, cols=3, cells=cells))
    assert commits == [False, True, False, False, False]
    assert [c.args[0] for c in run.preview_tile.call_args_list] == [
        site[0], site[2], site[8], site[6], site[0], site[4], site[4], site[4],
    ]
    assert run.placed == 1
    assert run.find_stack.call_count == 2
    run.rt.swipe.assert_not_called()


def test_blocked_corner_and_consecutive_obstacles_skip_only_those_targets(monkeypatch):
    run = preview_fixture()
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(action, "vision_for", lambda *_: run.vision)
    run.vision.names = ["白百合"]
    run.prepare_camera = Mock()
    run.open_flowers = Mock()
    run.read_inventory = Mock()
    grid = Grid((640, 360), (50., 0.), (0., 50.))
    run.locate_grid.return_value = grid
    site = layout_points(grid, 3, 3)
    board = drop_frames()[0]
    count = 7
    decisions = []
    visited = []

    def preview(point, **kwargs):
        visited.append(site.index(point))
        frame = blocked_frame(point) if visited[-1] in (0, 3, 4) else preview_frame(point)
        run.rt.capture.side_effect = lambda: frame
        return FlowerPlacement.preview_tile(run, point, **kwargs)

    def drag(start, confirm, *, cancel_key, confirm_cancel):
        nonlocal count
        assert cancel_key == "stow_tool"
        commit = confirm()
        decisions.append(commit)
        if commit:
            count -= 1
            x, y = site[visited[-1]]
            board[y-7:y+7, x-7:x+7] = (45, 160, 112)
        run.rt.capture.side_effect = lambda: board.copy()
        return commit

    run.park.side_effect = lambda **kwargs: board.copy()
    run.vision.stacks.side_effect = lambda frame: [stack(count)]
    run.find_stack = Mock(side_effect=lambda *_: stack(count))
    run.preview_tile = Mock(side_effect=preview)
    run.rt.capture.side_effect = lambda: board.copy()
    run.rt.drag_with_preview.side_effect = drag
    cells = ["白百合" if i in (0, 2, 3, 4, 8) else None for i in range(9)]
    run.run(dict(mode="place", rows=3, cols=3, cells=cells))
    assert visited == [0, 2, 8, 6, 2, 3, 4, 8]
    assert decisions == [False, True, False, False, True]
    assert run.placed == 2 and count == 5
    assert [(t.row, t.col) for t in run.skipped] == [(0, 0), (1, 0), (1, 1)]
    message = run.rt.log.call_args.args[0]
    assert "完成，已摆放 2 株，跳过 3 个障碍格" in message
    assert all(t.label in message for t in run.skipped)
    run.rt.swipe.assert_not_called()


def test_red_tile_with_failed_recall_is_not_counted_as_skipped():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.find_stack = Mock(return_value=stack(7))
    run.vision.stacks.return_value = [stack(6)]
    run.rt.capture.side_effect = lambda: blocked_frame(CENTER_GRID.center)
    with pytest.raises(PlacementError, match="收回"):
        run.place_next({Target("白百合", 0, 0): CENTER_GRID.center})
    assert not run.placed and not run.skipped


def test_all_corners_blocked_keeps_inner_targets_and_never_retries_corners():
    run = preview_fixture()
    run.preview_tile = Mock(side_effect=lambda p: TilePreview(p, blocked=True))
    site = run.find_site(3, 3, [])
    assert [i for i, p in enumerate(site) if p is None] == [0, 2, 6, 8]
    assert site[4] == CENTER_GRID.center
    assert run.preview_tile.call_count == 4
    run.rt.drag_with_preview.assert_called_once()


def test_missing_space_or_failed_recall_never_starts_placement():
    run = preview_fixture()
    run.rt.capture.side_effect = lambda: np.zeros((720, 1280, 3), np.uint8)
    with pytest.raises(PlacementError, match="尚未摆放"):
        run.find_site(10, 10, [])
    run.rt.drag_with_preview.assert_called_once()
    run.rt.swipe.assert_not_called()
    run = preview_fixture()
    run.preview_tile = Mock()
    with pytest.raises(PlacementError, match="拖花后.*尚未摆放"):
        run.find_site(15, 13, [])
    run.rt.drag_with_preview.assert_called_once()
    run.preview_tile.assert_not_called()
    assert run.vision.stacks.call_count == 2
    run.vision.stacks.side_effect = [[stack(7)], [stack(6)]]
    run.preview_tile = Mock(side_effect=TilePreview)
    with pytest.raises(PlacementError, match="收回"):
        run.find_site(13, 13, [])
    assert run.placed == 0


@pytest.mark.parametrize(("green", "count", "ok"), [(True, 6, True), (True, 7, False), (False, 6, False)])
def test_covered_tile_needs_both_live_preview_and_count_decrease(green, count, ok):
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.find_stack = Mock(return_value=stack(7))
    run.vision.stacks.return_value = [stack(count)]
    pos = layout_points(CENTER_GRID, 13, 13)[-1]
    if not green:
        run.rt.capture.side_effect = lambda: preview_frame(pos, color=(40, 55, 235))
    target = Target("白百合", 12, 12)
    if ok:
        run.place_next({target: pos})
        assert run.placed == 1
    else:
        with pytest.raises(PlacementError, match="未重试" if green else "未确认预览花卉已收回"):
            run.place_next({target: pos})
        assert run.placed == 0
    run.rt.drag_with_preview.assert_called_once()


@pytest.mark.parametrize("states", [
    [True], [False, True], [False, False, True], [False, False, False, True], [False]*4,
])
def test_confirm_recall_before_releasing_left_button(states):
    run = preview_fixture()
    rt = run.rt
    rt.cursor_position.side_effect = None
    rt.cursor_position.return_value = (630, 650)
    rt.game_keys.get.return_value.code = 82
    events = []
    rt.controller.post_click_key.side_effect = lambda key: events.append(key) or Mock()
    rt._foreground_input.return_value.release_mouse.side_effect = lambda _: events.append("up")
    rt.hold_key.side_effect = lambda key, seconds: events.append(key)
    frames = iter(states)
    run.vision.flowers_open.side_effect = lambda _: events.append("check") or next(frames)

    def recall():
        return Runtime.drag_with_preview(rt, (630, 650), lambda: False,
                                         cancel_key="stow_tool", confirm_cancel=run.confirm_cancel)

    if states[-1]:
        assert not recall()
    else:
        with pytest.raises(PlacementError, match="可能已落位"):
            recall()
    retry = ["check"] + ["stow_tool", "check"] * (len(states)-2) if len(states) > 1 else []
    assert events == [82, "check", *retry, "up"]
    if len(states) > 1:
        rt.move.assert_called_with(*SCREEN_CENTER)


def test_missed_recall_returns_to_a_confirmed_red_tile_before_retrying():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    red = CENTER_GRID.point(-2, -1)
    run.rt.capture.side_effect = [blocked_frame(red), preview_frame(CENTER_GRID.center)]
    assert run.preview_tile(red) == TilePreview(red, True)
    assert run.preview_tile(CENTER_GRID.center) == TilePreview(CENTER_GRID.center)
    run.rt.capture.side_effect = None
    run.vision.flowers_open.side_effect = [False, False, True]
    run.rt.hold_key.side_effect = lambda *_: run.rt.move.assert_called_with(*red)
    run.confirm_cancel()
    run.rt.hold_key.assert_called_once_with("stow_tool", .16)


@pytest.mark.parametrize("error", [PlacementError, NavigationError, RuntimeError, TaskStopped])
def test_placement_action_reports_failures_with_progress_but_propagates_stop(monkeypatch, error):
    rt = Mock(stopped=False)
    monkeypatch.setattr(action, "Runtime", lambda context: rt)

    def fail(placement, params):
        placement.placed = 1
        raise error("无法继续。")

    monkeypatch.setattr(FlowerPlacement, "run", fail)
    run = unwrap(action.FlowerPlacementAction.run)
    argv = SimpleNamespace(custom_action_param="{}")
    if error is TaskStopped:
        with pytest.raises(TaskStopped):
            run(None, None, argv)
        rt.log.assert_not_called()
    else:
        assert run(None, None, argv) is False
        rt.log.assert_called_once_with("【自动摆阵】已停止。无法继续。 已摆放 1 株。")


def test_swipe_without_end_hold_preserves_contact():
    controller = Mock()
    assert swipe_controller(controller, (20, 60), (30, 120), contact=1)
    controller.post_swipe.assert_called_once_with(20, 60, 30, 120, 160, contact=1)


@pytest.mark.parametrize("result", ["drop", "recall", "stop"])
def test_drag_recall_precedes_mouse_release_even_on_stop(result):
    rt = Mock(stopped=False)
    rt.game_keys.get.return_value.code = 82
    rt.cursor_position.return_value = (630, 650)
    events = []
    adapter = rt._foreground_input.return_value

    def press(button, *, verify_position):
        verify_position()
        events.append("down")

    adapter.mouse_down.side_effect = press
    adapter.release_mouse.side_effect = lambda _: events.append("up")
    rt.controller.post_click_key.side_effect = lambda key: events.append(key) or Mock()

    def inspect():
        events.append("preview")
        if result == "stop":
            rt.stopped = True
            raise TaskStopped("stop")
        return result == "drop"

    if result == "stop":
        with pytest.raises(TaskStopped):
            Runtime.drag_with_preview(rt, (630, 650), inspect, cancel_key="stow_tool")
    else:
        assert Runtime.drag_with_preview(rt, (630, 650), inspect, cancel_key="stow_tool") == (result == "drop")
    assert events == (["down", "preview", "up"] if result == "drop" else ["down", "preview", 82, "up"])


@pytest.mark.parametrize("pointer", [None, (620, 650)])
def test_drag_checks_pointer_after_regaining_focus_before_pressing(pointer, monkeypatch):
    rt = Mock(stopped=False)
    rt.cursor_position.return_value = (630, 650)
    adapter = rt._foreground_input.return_value
    adapter.buttons = set()
    adapter.check.side_effect = lambda: setattr(rt.cursor_position, "return_value", pointer)
    adapter.mouse_down.side_effect = Win32ForegroundInput.mouse_down.__get__(adapter)
    send = Mock()
    monkeypatch.setattr("obsyc.agent.navigation.controller.send_mouse", send)
    with pytest.raises(RuntimeError, match="起点"):
        Runtime.drag_with_preview(rt, (630, 650), Mock(), cancel_key="stow_tool")
    adapter.check.assert_called_once()
    assert not adapter.buttons
    send.assert_not_called()


@pytest.mark.parametrize("center", [(408, 38), (53, 341), (1232, 315), (408, 683)])
def test_inward_pointer_keeps_the_original_preview_center(center):
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    run.rt.capture.side_effect = lambda: preview_frame(center)
    assert run.preview_tile(center) == TilePreview(center)
    cursor = drag_point(center)
    assert cursor != center
    run.rt.move.assert_called_once_with(*cursor)
    assert 60 <= cursor[0] <= 1220 and 50 <= cursor[1] <= 670


def test_too_little_room_to_move_inward_never_probes_an_adjacent_square():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    assert run.preview_tile((640, 25)) is None
    run.rt.move.assert_not_called()
    run.rt.capture.assert_not_called()


@pytest.mark.parametrize(("width", "height", "center"), [
    (1280, 720, (69, 650)), (1280, 720, (1211, 650)),  # First and last cards.
    (1280, 720, (40, 650)), (1280, 720, (1240, 650)),  # Flush after scrolling.
    (1366, 768, (39, 650)), (1600, 900, (1240, 650)), (1920, 1080, (39, 650)),
    (1280, 800, (1240, 657)),
    (1280, 800, (69, 657)), (1920, 1080, (69, 650)), (1280, 720, (156, 650)),
])
def test_edge_card_pickup_stays_on_card_then_clears_edges_in_both_drags(
        monkeypatch, width, height, center):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    run = preview_fixture()
    rt = run.rt
    rt.capture.side_effect = None
    rt.controller.resolution = (width, height)
    rt.viewport = GameViewport((width, height), 0, height)
    size = (79, round(80*rt.viewport.vertical_scale))
    source = Stack("白百合", True, 7, center, size)
    run.vision.names = [source.name]
    run.vision.stacks.return_value = [source]
    monkeypatch.setattr(action, "vision_for", lambda *_: run.vision)
    run.open_flowers = Mock()
    run.read_inventory = Mock()
    run.prepare_camera = Mock()
    run.find_stack = Mock(return_value=source)
    run.preview_tile = Mock(side_effect=[TilePreview(SCREEN_CENTER), TilePreview(SCREEN_CENTER, True)])
    run.run(dict(mode="place", rows=1, cols=1, cells=[source.name]))

    # The same card is used for site preview and for the actual drop.
    assert rt.drag_with_preview.call_count == 2
    assert rt.move.call_count == 4
    for index, drag in enumerate(rt.drag_with_preview.call_args_list):
        x, y = drag.args[0]
        assert abs(x-center[0]) <= size[0]*.4 and abs(y-center[1]) <= size[1]*.4
        first, lifted = [call.args for call in rt.move.call_args_list[2*index:2*index+2]]
        assert lifted[1] < first[1] < y
        # Both waits must be clear of the pan zone, including the first 60 ms.
        for px, py in (first, lifted):
            assert min(px, 1280-px) * width / 1280 >= 100
            assert (720-py) * height / 720 >= 100
        assert (y-first[1]) * height / 720 > abs(first[0]-x) * width / 1280
        if min(x, 1280-x) * width / 1280 >= 100:
            assert first[0] == x
        if min(center[0], 1280-center[0])*width/1280 < 100:
            assert abs(x-640) < abs(center[0]-640)
            assert abs(lifted[0]-640) < abs(x-640)
        else:
            assert x == lifted[0] == center[0]
    rt.swipe.assert_not_called()


def test_pickup_uses_content_width_and_measured_card_bounds(monkeypatch):
    viewport = GameViewport((1600, 720), 0, 720, left=160, width=1280)
    assert action.pickup_side_margin(1600, viewport) == 100
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[610:690, :56] = (75, 83, 90)
    vision = FlowerVision(horizontal_scale=.7)
    monkeypatch.setattr(vision, "_identify", lambda _: 0)
    monkeypatch.setattr(vision, "_count", lambda _: 1)
    source, = vision.stacks(frame)
    assert source.card_size == (56, 80)
    run = preview_fixture()
    run.pickup_side = action.pickup_side_margin(1828)
    run.drag_flower(source, lambda: False)
    x, y = run.rt.drag_with_preview.call_args.args[0]
    assert 28 < x < 56
    first, lifted = [call.args for call in run.rt.move.call_args_list]
    assert run.pickup_side <= first[0] < lifted[0]
    assert y-first[1] > (first[0]-x) * 1828 / 1280


def test_small_layout_drag_stays_inside_both_card_and_target():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    before, after = drop_frames()
    after[31:45, 400:414] = (45, 160, 112)
    run.park = Mock(side_effect=[before, after])
    run.find_stack = Mock(return_value=Stack("白百合", True, 7, (1240, 650)))
    run.vision.stacks.return_value = [stack(6)]
    run.rt.capture.side_effect = lambda: preview_frame((407, 38))
    run.place_next({Target("白百合", 0, 0): (407, 38)})
    assert run.rt.drag_with_preview.call_args.args[0] == (1220, 650)
    run.rt.move.assert_called_with(407, 50)
    assert run.placed == 1


@pytest.mark.parametrize("color", [(16, 150, 82), (41, 221, 190), (31, 192, 110), (19, 108, 49)])
def test_green_preview_on_shaded_and_yellow_ground(color):
    point = (509, 645)
    frame = preview_frame(point, color=color)
    cv2.rectangle(frame, (487, 623), (531, 667), color, -1)
    assert preview_center(frame, (505, 636), CENTER_GRID) == point


def test_full_cell_pan_cancels_despite_matching_green_box():
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    point = (560, 337)
    ground = np.random.default_rng(42).integers(40, 120, (720, 1280, 3), dtype=np.uint8)
    run.map_frame = ground
    shifted = np.roll(ground, 50, axis=1)
    cv2.rectangle(shifted, (536, 313), (584, 361), (50, 218, 109), 2)
    assert preview_center(shifted, point, CENTER_GRID) == point
    assert camera_moved(ground, shifted)
    run.rt.capture.side_effect = lambda: shifted
    with pytest.raises(PlacementError, match="镜头移动"):
        run.preview_tile(point)
    stationary = ground.copy()
    stationary[270:400, 500:630] = shifted[270:400, 500:630]
    stationary[500:] = 0
    assert not camera_moved(ground, stationary)


def test_resume_skips_confirmed_only_after_explicit_request(tmp_path, monkeypatch):
    monkeypatch.setattr("obsyc.agent.runtime_paths.data_directory", lambda _: tmp_path)
    params = dict(rows=1, cols=2, cells=["白百合", "白百合"], obstacles=[False, False])
    targets = parse_targets(params, ["白百合"])
    run = FlowerPlacement(Mock())
    with pytest.raises(PlacementError, match="未找到"):
        run.prepare_resume(dict(params, resume=True, track=True), targets)
    assert run.prepare_resume(params, targets) == targets
    run.confirmed.append(1)
    run.save_progress()
    with pytest.raises(PlacementError, match="已确认 1 株"):
        FlowerPlacement(Mock()).prepare_resume(params, targets)
    with pytest.raises(PlacementError, match="不符"):
        FlowerPlacement(Mock()).prepare_resume(dict(params, resume=True, track=True, cols=3), targets)
    resumed = FlowerPlacement(Mock())
    assert resumed.prepare_resume(dict(params, resume=True, track=True), targets) == targets[:1]
    resumed.save_progress(targets[0])
    with pytest.raises(PlacementError, match="第 1 行第 1 列白百合落位结果未知"):
        FlowerPlacement(Mock()).prepare_resume(dict(params, resume=True, track=True), targets)
    assert FlowerPlacement(Mock()).prepare_resume(dict(params, restart=True, track=True), targets) == targets
    saved = json.loads((tmp_path / "config" / "flower_progress.json").read_text(encoding="utf-8"))
    assert saved["confirmed"] == [] and saved["pending"] is None


def test_unknown_pending_cell_is_reported_before_resume_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("obsyc.agent.runtime_paths.data_directory", lambda _: tmp_path)
    params = dict(rows=1, cols=2, cells=["白百合", "白百合"], obstacles=[False, False])
    targets = parse_targets(params, ["白百合"])
    run = FlowerPlacement(Mock())
    run.checkpoint = tmp_path / "config" / "flower_progress.json", {
        key: params.get(key) for key in ("rows", "cols", "cells", "obstacles")}
    run.save_progress(targets[0])
    with pytest.raises(PlacementError, match="第 1 行第 1 列白百合落位结果未知"):
        FlowerPlacement(Mock()).prepare_resume(dict(params, track=True), targets)


@pytest.mark.parametrize("highlighted", [False, True], ids=["visible", "fading"])
def test_multi_stack_drop_rechecks_only_highlighted_cards(highlighted):
    run = drop_fixture(stack(5))
    before, after = drop_frames()
    fading = after.copy()
    run.park = Mock(side_effect=[before, fading if highlighted else after])
    if highlighted:
        run.rt.capture.side_effect = [after, fading, after]
        run.vision.card_boxes.side_effect = [[(29, 610, 80, 80)], [(29, 610, 80, 80)], []]
        run.vision.stacks.side_effect = [[], [stack(4)]]
    else:
        run.vision.stacks.return_value = [stack(4)]
    assert run.place_next({Target("白百合", 1, 0): (500, 140)})
    assert run.placed == 1
    run.rt.drag_with_preview.assert_called_once()
    if highlighted:
        assert run.vision.stacks.call_count == 2
        assert run.vision.card_boxes.called
        assert all(call.kwargs == {"highlighted": True} for call in run.vision.card_boxes.call_args_list)
    else:
        run.vision.card_boxes.assert_not_called()


@pytest.mark.parametrize(("outcome", "error"), [
    ("unchanged", "已确认绿色可放框，花苞库存 1 → 1。未重试"),
    ("highlighted", "花卡仍在高亮"),
    ("consumed", None),
])
def test_covered_last_flower_requires_confirmed_consumption(outcome, error):
    run = preview_fixture()
    run.preview_grid = CENTER_GRID
    pos = layout_points(CENTER_GRID, 13, 13)[-1]
    assert not action.clear_of_controls(pos, CENTER_GRID.pitch)
    base, after = drop_frames()
    highlighted = after.copy()
    run.park.side_effect = [base, highlighted]
    run.find_stack = Mock(return_value=stack(1))
    run.stack_positions = {("白百合", True): 200.0}
    run.rt.capture.side_effect = [preview_frame(pos), highlighted] + [after] * (1 if not error else 4)
    if outcome == "highlighted":
        run.vision.stacks.return_value = []
        run.vision.card_boxes.return_value = [(29, 610, 80, 80)]
    elif outcome == "unchanged":
        run.vision.stacks.side_effect = [[], [stack(1)], [stack(1)]]
        run.vision.card_boxes.side_effect = [[(29, 610, 80, 80)], []]
    else:
        run.vision.stacks.side_effect = [[], []]
        run.vision.card_boxes.side_effect = [[(116, 610, 80, 80)], []]

    targets = {Target("白百合", 12, 12): pos}
    if error:
        with pytest.raises(PlacementError, match=error):
            run.place_next(targets)
        assert run.placed == 0
        assert ("白百合", True) in run.stack_positions
    else:
        assert run.place_next(targets)
        assert run.placed == 1
        assert ("白百合", True) not in run.stack_positions
    run.rt.drag_with_preview.assert_called_once()


def test_check_recall_waits_for_highlighted_card_to_fade():
    run = preview_fixture()
    base, clean = drop_frames()
    highlighted = base.copy()
    run.park = Mock(return_value=highlighted)
    run.rt.capture.side_effect = [clean]
    run.vision.stacks.side_effect = [[], [stack(7)]]
    run.vision.card_boxes.side_effect = [[(29, 610, 80, 80)], []]
    assert run.check_recall(stack(7)) == stack(7)
    assert run.vision.stacks.call_count == 2


def test_real_flower_vision_waits_for_highlighted_card_instead_of_faking_zero():
    run = drop_fixture()
    run.vision = FlowerVision()
    run.check_camera = Mock()
    before = inventory_page(35, icons=[0])
    hover_after = inventory_page(35, icons=[0], hover=0)
    clean_after = inventory_page(35, icons=[0])
    # Draw count=1 on card 0 in both after frames so the drop actually failed (stock still 1).
    digit_one = run.vision.ui["digits"][np.where(run.vision.ui["labels"] == 1)[0][0]]
    for page in (hover_after, clean_after):
        tile = page[610:690, 29:109]
        tile[56:75, 49:73] = tile[0, 0]
        tile[58:70, 59:67] = np.stack([digit_one-8, digit_one, digit_one+7], axis=2)
    name = run.vision.names[0]
    assert run.vision.stacks(hover_after) == []
    assert run.vision.card_boxes(hover_after, highlighted=True) == [(29, 610, 80, 80)]
    assert [(s.name, s.bud, s.count) for s in run.vision.stacks(clean_after)] == [(name, True, 1)]
    pos = layout_points(CENTER_GRID, 13, 13)[-1]  # HUD-covered cell.
    run.preview_grid = CENTER_GRID
    run.park = Mock(side_effect=[before, hover_after])
    run.find_stack = Mock(return_value=Stack(name, True, 1, (69, 650)))
    run.rt.capture.side_effect = [hover_after, clean_after, clean_after]
    with pytest.raises(PlacementError, match="已确认绿色可放框，花苞库存 1 → 1。未重试"):
        run.place_next({Target(name, 12, 12): pos})
    assert run.placed == 0


def _draw_selector(frame, vision: FlowerVision, sy: float, sx: float):
    sel = (1280 - round(50*sx), round(131*sy))
    glyph = cv2.resize(vision.ui["selector"], None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
    h, w = glyph.shape
    x, y = sel[0] - w//2, sel[1] - h//2
    frame[y-4:y+h+4, x-4:x+w+4] = (63, 69, 71)
    frame[y:y+h, x:x+w][glyph > 127] = (217, 250, 255)
    return sel


def _draw_level_glyph(frame, glyph, center, *, ink=(215, 248, 254), halo_factor=.78, blur=False):
    h, w = glyph.shape
    x, y = center[0] - w//2, center[1] - h//2
    patch = frame[y:y+h, x:x+w].astype(np.float32)
    fg = (glyph > 127).astype(np.uint8)
    halo = (cv2.dilate(fg, np.ones((3, 3), np.uint8)) > 0) & (fg == 0)
    patch[halo] *= halo_factor
    patch[fg > 0] = ink
    out = np.clip(patch, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (3, 3), .45)
    frame[y:y+h, x:x+w] = out


def _single_digit_level_glyph(vision: FlowerVision, digit: int, sy: float, sx: float):
    raw = np.zeros_like(vision.ui["ten"])
    raw[:, 25:] = vision.ui["ten"][:, 25:]
    d = vision.ui["digits"][vision.ui["labels"] == digit][0]
    raw[4:18, 13:23] = cv2.resize((d > 140).astype(np.uint8) * 255, (10, 14), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(raw, None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("confirm_frame", [2, 3, 4])
def test_prepare_camera_retries_level_ten_confirmation_without_reswiping(confirm_frame):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.selector_open.return_value = True
    run.vision.last_ten_scores = {"mask": 0.31, "highlights": 0.42, "bright_bg": 0.50}
    run.park = Mock(side_effect=["initial", "fading_1"])
    retries = [f"fading_{i}" for i in range(2, confirm_frame)] + ["level_ten"]
    run.rt.capture.side_effect = ["selector_open", *retries]
    run.vision.button.side_effect = lambda frame, name: (
        (1170, 131) if name == "ten" and frame == "level_ten"
        else None if name == "ten"
        else (1230, 131)
    )
    run.prepare_camera(9, 9)
    assert run.rt.click.call_count == 1
    # One level swipe + two tilt swipes; confirmation retries never re-swipe.
    assert run.rt.swipe.call_count == 3
    assert run.rt.swipe.call_args_list[0].kwargs.get("contact", 0) == 0
    assert [c.args for c in run.rt.sleep.call_args_list[:confirm_frame - 1]] == [(.2,)] * (confirm_frame - 1)
    run.rt.scroll_in_place.assert_called_once()
    run.rt.diagnostic.assert_not_called()


def test_prepare_camera_records_diagnostic_when_level_ten_never_confirms():
    run = FlowerPlacement(Mock(stopped=False))
    vision = FlowerVision()
    run.vision = vision
    blank_snow = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(blank_snow, vision, 1., 1.)
    # Draw plant button only on the initial frame via spy so selector & plant pass.
    initial = blank_snow.copy()
    real_button = vision.button

    def button_side_effect(frame, name):
        if name == "plant" and frame is initial:
            return (797, 517)
        return real_button(frame, name)

    vision.button = button_side_effect
    vision.selector_open = Mock(return_value=True)
    run.park = Mock(side_effect=[initial, blank_snow])
    run.rt.capture.side_effect = ["dropdown"] + [blank_snow] * 5
    with pytest.raises(PlacementError, match="未确认已切到 10 层"):
        run.prepare_camera(9, 9)
    assert run.rt.swipe.call_count == 1
    run.rt.scroll_in_place.assert_not_called()
    run.rt.diagnostic.assert_called_once()
    category, reason = run.rt.diagnostic.call_args.args
    assert category == "flower_camera_level" and "10 层" in reason
    assert run.rt.diagnostic.call_args.kwargs["image"] is blank_snow
    details = run.rt.diagnostic.call_args.kwargs["details"]
    assert details["attempts"] == action.MAX_LEVEL_CONFIRM_ATTEMPTS
    assert details["selector"] == (1230, 131)
    assert isinstance(details["best_score"], float)
    assert set(details["scores"]) >= {"mask", "highlights", "bright_bg"}


def test_prepare_camera_respects_stop_during_level_ten_confirmation():
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.selector_open.return_value = True
    run.vision.button.side_effect = lambda frame, name: None if name == "ten" else (1230, 131)
    run.park = Mock(side_effect=["initial", "fading_1"])
    run.rt.capture.side_effect = ["dropdown", TaskStopped("stop")]
    with pytest.raises(TaskStopped):
        run.prepare_camera(9, 9)
    assert run.rt.swipe.call_count == 1
    run.rt.diagnostic.assert_not_called()


@pytest.mark.parametrize(("sy", "sx"), [(1., 1.), (.9, 1.), (1., .744)])
@pytest.mark.parametrize("background", ["light_yellow", "yellow_gradient", "half_canopy"])
def test_ten_button_matches_on_bright_yellow_snow_and_half_canopy_backgrounds(sy, sx, background):
    vision = FlowerVision(sy, sx)
    ten_pt = (1280 - round(110*sx), round(131*sy))
    target = cv2.resize(vision.ui["ten"], None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
    if background == "light_yellow":
        frame = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
        ink = (215, 248, 254)
    elif background == "yellow_gradient":
        frame = np.zeros((720, 1280, 3), np.uint8)
        grad = np.linspace(195, 248, 1280, dtype=np.uint8)[None, :]
        frame[:, :, 0] = np.clip(grad - 30, 0, 255)
        frame[:, :, 1] = np.clip(grad - 5, 0, 255)
        frame[:, :, 2] = grad
        ink = (215, 248, 254)
    else:
        frame = np.full((720, 1280, 3), (230, 235, 242), np.uint8)
        frame[:, :ten_pt[0]] = (55, 65, 45)
        ink = (212, 242, 247)
    _draw_selector(frame, vision, sy, sx)
    _draw_level_glyph(frame, target, ten_pt, ink=ink, halo_factor=.78, blur=True)
    matched = vision.button(frame, "ten")
    assert matched == pytest.approx(ten_pt, abs=1)
    assert vision.last_ten_scores is not None
    assert vision.last_ten_scores.get("mask", 0) < .74
    assert vision.last_ten_scores.get("highlights", 0) < .74
    assert vision.last_ten_scores.get("bright_bg", 0) >= .74


@pytest.mark.parametrize(("sy", "sx"), [(1., 1.), (.9, 1.), (1., .744)])
@pytest.mark.parametrize("digit", [1, 2, 5, 8, 9])
def test_ten_button_rejects_single_digit_levels_on_bright_backgrounds(sy, sx, digit):
    vision = FlowerVision(sy, sx)
    ten_pt = (1280 - round(110*sx), round(131*sy))
    frame = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(frame, vision, sy, sx)
    glyph = _single_digit_level_glyph(vision, digit, sy, sx)
    _draw_level_glyph(frame, glyph, ten_pt, ink=(215, 248, 254), halo_factor=.78)
    assert vision.button(frame, "ten") is None


def test_ten_button_rejects_blank_snow_bright_patches_shifted_text_and_noisy_blobs():
    vision = FlowerVision()
    ten_pt = (1170, 131)

    # Blank snow, bright light-yellow-white, and near-pure white patches.
    for color in ((225, 230, 235), (195, 232, 245), (245, 248, 252)):
        frame = np.full((720, 1280, 3), color, np.uint8)
        _draw_selector(frame, vision, 1., 1.)
        assert vision.button(frame, "ten") is None

    # Bright random foliage/cloud blobs inside the ten ROI.
    rng = np.random.default_rng(1636)
    noisy = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(noisy, vision, 1., 1.)
    for _ in range(25):
        cx = int(rng.integers(1070, 1210))
        cy = int(rng.integers(75, 200))
        col = tuple(int(c) for c in rng.integers(140, 255, 3))
        cv2.ellipse(noisy, (cx, cy), (int(rng.integers(2, 10)), int(rng.integers(2, 8))), 0, 0, 360, col, -1)
    assert vision.button(noisy, "ten") is None

    # Shifted "10层" outside the selector-anchored band must not match on bright backgrounds.
    shifted = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(shifted, vision, 1., 1.)
    _draw_level_glyph(shifted, vision.ui["ten"], (1105, 175), ink=(215, 248, 254), halo_factor=.78)
    assert vision.button(shifted, "ten") is None

    # Bright-background fallback requires the selector anchor.
    no_selector = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_level_glyph(no_selector, vision.ui["ten"], ten_pt, ink=(215, 248, 254), halo_factor=.78)
    assert vision.button(no_selector, "ten") is None

    # Adversarial "9层" with an extra bright bar in the "1" column must still be rejected.
    adversarial = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(adversarial, vision, 1., 1.)
    glyph = _single_digit_level_glyph(vision, 9, 1., 1.)
    glyph[5:16, 4:9] = 255
    _draw_level_glyph(adversarial, glyph, ten_pt, ink=(215, 248, 254), halo_factor=.78)
    assert vision.button(adversarial, "ten") is None
    assert vision.last_ten_scores is not None
    assert vision.last_ten_scores.get("bright_bg_digits_rejected", 0) >= .74
    assert vision.last_ten_scores.get("bright_bg", 0) < .74


def test_missed_ten_probe_preserves_video_annotations_and_never_reenters_button(monkeypatch):
    import mmap
    from obsyc.agent import video_annotations

    vision = FlowerVision()
    frame = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    _draw_selector(frame, vision, 1., 1.)
    _draw_level_glyph(frame, _single_digit_level_glyph(vision, 2, 1., 1.), (1170, 131),
                      ink=(215, 248, 254), halo_factor=.78)
    clock = Mock(return_value=7.0)
    monkeypatch.setattr(video_annotations, "time", SimpleNamespace(monotonic=clock))
    with mmap.mmap(-1, 2048) as shared:
        monkeypatch.setattr(video_annotations, "_channel", lambda: shared)
        assert video_annotations.snapshot() == {}
        prior_box = (775, 505, 45, 24)
        video_annotations.publish_frame_boxes(
            frame, (prior_box,), label=video_annotations.Label.BUTTON, scores=(0.95,),
        )
        before = video_annotations.snapshot()
        assert before == {"boxes": [prior_box], "labels": [(video_annotations.Label.BUTTON, 950)]}

        calls: list[str] = []
        orig_button = FlowerVision.button

        def spy_button(self, img, name):
            calls.append(name)
            return orig_button(self, img, name)

        monkeypatch.setattr(FlowerVision, "button", spy_button)
        assert vision.button(frame, "ten") is None
        assert calls == ["ten"]
        assert video_annotations.snapshot() == before


def test_confirm_level_ten_diagnostic_does_not_inflate_best_score_with_digit_rejected_match():
    run = FlowerPlacement(Mock(stopped=False))
    vision = FlowerVision()
    run.vision = vision
    adversarial = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
    sel = _draw_selector(adversarial, vision, 1., 1.)
    glyph = _single_digit_level_glyph(vision, 9, 1., 1.)
    glyph[5:16, 4:9] = 255
    _draw_level_glyph(adversarial, glyph, (1170, 131), ink=(215, 248, 254), halo_factor=.78)
    run.park = Mock(return_value=adversarial)
    run.rt.capture.return_value = adversarial
    with pytest.raises(PlacementError, match="未确认已切到 10 层"):
        run._confirm_level_ten(sel)
    details = run.rt.diagnostic.call_args.kwargs["details"]
    assert details["best_score"] < .74
    assert details["scores"]["bright_bg_digits_rejected"] >= .74


@pytest.mark.parametrize("already_ten", [True, False])
def test_prepare_camera_initial_bright_yellow_check_skips_only_on_ten(already_ten):
    run = FlowerPlacement(Mock(stopped=False))
    vision = FlowerVision()
    run.vision = vision

    def make_bright_frame(is_ten: bool):
        frame = np.full((720, 1280, 3), (195, 232, 245), np.uint8)
        _draw_selector(frame, vision, 1., 1.)
        _draw_level_glyph(frame, vision.ui["plant"], (797, 517), ink=(217, 250, 255), halo_factor=1.0)
        glyph = vision.ui["ten"] if is_ten else _single_digit_level_glyph(vision, 9, 1., 1.)
        _draw_level_glyph(frame, glyph, (1170, 131), ink=(215, 248, 254), halo_factor=.78, blur=is_ten)
        return frame

    initial = make_bright_frame(already_ten)
    after_ten = make_bright_frame(True)
    dropdown = initial.copy()
    # Yellow open selector dropdown strip to the left of selector (1230, 131).
    dropdown[121:141, 1140:1220] = (95, 231, 255)
    run.park = Mock(side_effect=[initial, after_ten])
    run.rt.capture.return_value = dropdown
    run.prepare_camera(9, 9)
    if already_ten:
        run.rt.click.assert_not_called()
        assert run.rt.swipe.call_count == 2
        assert all(call.kwargs.get("contact") == 1 for call in run.rt.swipe.call_args_list)
    else:
        run.rt.click.assert_called_once_with(1230, 131, post_delay=.55)
        assert run.rt.swipe.call_count == 3
        assert run.rt.swipe.call_args_list[0].kwargs.get("contact", 0) == 0
    run.rt.scroll_in_place.assert_called_once()
    run.rt.diagnostic.assert_not_called()
