from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from obsyc.agent.action.glenn_food import selection
from obsyc.agent.glenn_food import Cell, Dish, Unreadable, read_price_row, servings
from obsyc.agent.glenn_food_view import ShopView


def test_picker_anchors_partial_last_page_by_quantity():
    # Two identical complete pages followed by a bottom-clamped overlap.
    row = [Cell(i, 295, 31) for i in range(7)]
    last = [Cell(0, 435, 29)]
    with (
        patch(
            "obsyc.agent.glenn_food.price_rows",
            side_effect=[
                [row, row],
                [row, row],
                [last],
            ],
        ),
        patch("obsyc.agent.glenn_food.picker_open", return_value=True),
        patch("obsyc.agent.glenn_food.next_picker_page", return_value=MagicMock()),
    ):
        view = ShopView(
            Mock(capture_horizontal_scale=0.75, capture_vertical_scale=1),
            panel="picker",
        )
        assert servings(view, MagicMock(), 29, 897) == [31] * 28 + [29]


def test_picker_rejects_wrong_sum_and_changed_order():
    cells = [Cell(365, 294, 53), Cell(456, 294, 31)]
    with patch("obsyc.agent.glenn_food.price_rows", return_value=[cells]):
        with pytest.raises(Unreadable):
            servings(Mock(), Mock(), 2, 106)
        with pytest.raises(Unreadable):
            servings(Mock(), Mock(), 2, 84, expected=[31, 53])


def test_keep_indices_are_per_physical_stack():
    dish = Dish(14, "果香鱼壶", 70, True, False, [53] * 9 + [31])
    assert selection([dish], {"14": list(range(9))}) == {14: (dish, {9})}
    for invalid in ({"14": [0, 0]}, {"14": [10]}, {"13": [0]}, {"14": [False]}):
        with pytest.raises(ValueError):
            selection([dish], invalid)


@pytest.mark.parametrize(
    ("text", "stamina"),
    [
        ("荤素菜·炖菜 增加 70 力气 生效时长 25秒", 70),
        ("Strength +80", 80),
        ("增加90力氣", 90),
    ],
)
def test_shop_stamina_order(text, stamina):
    from obsyc.agent.glenn_food import read_stamina

    assert read_stamina(text) == stamina


def test_failed_price_read_cancels_picker_before_retrying_grid():
    from obsyc.agent.glenn_food import pick_servings

    view = Mock(stopped=False, panel="shop")
    popup = MagicMock()
    popup.__getitem__.return_value = 228
    with (
        patch("obsyc.agent.glenn_food.wait_frame", side_effect=[popup, "closed"]),
        patch("obsyc.agent.glenn_food.price_coins", return_value=[(301, 350)] * 3),
        patch("obsyc.agent.glenn_food.selected", return_value=True),
        patch("obsyc.agent.glenn_food.picker_open", side_effect=[True, True, False]),
        patch("obsyc.agent.glenn_food.servings", side_effect=Unreadable("price")),
        pytest.raises(Unreadable, match="price"),
    ):
        pick_servings(view, Mock(), 3, 10, {0}, [3, 3, 4])
    assert view.panel == "shop"
    assert view.click.call_args.args == (521, 544)


def test_shop_switch_account_stops_before_any_game_input(tmp_path):
    from obsyc.agent.action import glenn_food as action

    with (
        patch.object(action, "app_root", return_value=tmp_path),
        patch.object(action, "shop_uid", return_value="100000002"),
        patch.object(
            action,
            "read_json",
            side_effect=[
                [{"name": "料理", "id": "料理"}],
                {"scan": "s", "uid": "100000001"},
            ],
        ),
        patch.object(action, "filter_food") as start,
    ):
        with pytest.raises(Unreadable, match="账号"):
            action.run_shop(Mock(), {"scan": "s", "sell": {"0": [0]}})
        start.assert_not_called()


def test_stale_picker_page_cannot_pass_with_matching_count_and_total():
    from obsyc.agent import glenn_food as food

    # The real second page contains fourteen 32s. Reading the first page
    # twice also totals 896, but gives the wrong keep/sell split.
    cells = [[Cell(i, y, price) for i in range(7)] for y, price in [(294, 31), (399, 33)]]
    stale = [(cell.y, cell.x) for row in cells for cell in row]
    with (
        patch.object(food, "price_rows", return_value=cells),
        patch.object(food, "picker_open", return_value=True),
        patch.object(food, "price_coins", return_value=stale),
        patch.object(food.task_time, "monotonic", side_effect=[0, 0.1, 1]),
        pytest.raises(Unreadable, match="翻页"),
    ):
        servings(MagicMock(stopped=False), MagicMock(), 28, 896)


@pytest.mark.parametrize(("remaining", "before", "after"), [(15, 294, 296), (14, 294, 330), (1, 308, 330)])
def test_picker_uses_row_motion_even_when_prices_are_identical(remaining, before, after):
    from obsyc.agent import glenn_food as food

    frames = iter([before, after])
    view = Mock(stopped=False, capture=lambda: next(frames))
    with (
        patch.object(food, "picker_open", return_value=True),
        patch.object(
            food,
            "price_coins",
            side_effect=lambda y: [(y, 350)] * 7 + [(y + 105, 350)] * 7,
        ),
    ):
        assert food.next_picker_page(view, (before, before + 105), remaining) == after


def test_stationary_inventory_with_duplicate_boundary_icons_is_not_a_new_page():
    from types import SimpleNamespace

    import numpy as np

    from obsyc.agent.glenn_food import overlap

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rows = []
    for row in range(6):
        slots = [SimpleNamespace(cx=920 + 68 * col, cy=100 + 68 * row) for col in range(4)]
        for slot in slots:
            frame[slot.cy - 18 : slot.cy + 18, slot.cx - 18 : slot.cx + 18] = 40 * (row % 5)
        rows.append(slots)
    assert overlap(frame, frame, rows, rows) == 6
    with pytest.raises(Unreadable):
        overlap(frame, frame, rows, [*rows[:-1], rows[-1][:-1]])


def test_short_final_row_requires_an_edge_probe():
    from obsyc.agent import glenn_food as food

    rt = Mock()
    frame = rt.capture.return_value
    rows = [[Mock() for _ in range(4)], [Mock()]]
    with (
        patch.object(food, "grid_rows", return_value=rows),
        patch.object(food, "scroll_grid", return_value=frame) as scroll,
        patch.object(food, "same_grid", return_value=True),
    ):
        assert len(list(food.grid(rt))) == 5
        scroll.assert_called_once_with(rt, frame, -5)
    with patch.object(food, "grid_rows", return_value=[]), pytest.raises(Unreadable):
        list(food.grid(rt))


def test_reserve_checks_only_the_required_retained_stacks():
    mixed = Dish(0, "a", 70, False, False, [31, 53])
    small = Dish(1, "b", 30, True, False, [30])
    large = Dish(2, "c", 50, True, False, [22, 24, 26])
    dishes = [mixed, small, large]
    assert selection(dishes, {"0": [1]}, 70) == {0: (mixed, {0})}
    assert selection(dishes, {"0": [1]}, 220) == {
        0: (mixed, {0}),
        2: (large, {0, 1, 2}),
    }
    with pytest.raises(Unreadable):
        selection(dishes, {"0": [1]}, 251)


def test_scan_wont_scroll_away_from_residual_selection():
    from obsyc.agent import glenn_food as food

    rt = Mock(stopped=False)
    rt.ocr.return_value = [Mock(text="Sell (1)")]
    with (
        patch.object(food, "grid_rows", return_value=[[Mock()]]),
        patch.object(food.task_time, "monotonic", side_effect=[0, 0.1, 1]),
        patch.object(food, "scroll_grid") as scroll,
        pytest.raises(Unreadable, match="残留"),
    ):
        list(food.grid(rt, food.ScanCursor()))
    scroll.assert_not_called()


def test_prices_keep_order_and_duplicates_in_one_ocr_call():
    crops = [np.zeros((22, w, 3), np.uint8) for w in (38, 27, 27)]
    with (
        patch("obsyc.agent.glenn_food.recognize_line", return_value=[("200 56 56", 0.99)]) as line,
        patch("obsyc.agent.glenn_food.read_number") as single,
    ):
        assert read_price_row(Mock(), crops) == [200, 56, 56]
        assert line.call_args.args[1].shape == (22, 92, 3)
        single.assert_not_called()


@pytest.mark.parametrize("hit", [("5658", 1), ("56 58", 0.8), ("56 5B", 1), ("56 0", 1)])
def test_uncertain_row_reads_each_price_from_its_own_crop(hit):
    crops = [np.zeros((22, 27, 3), np.uint8)] * 2
    with (
        patch("obsyc.agent.glenn_food.recognize_line", return_value=[hit]),
        patch("obsyc.agent.glenn_food.read_number", side_effect=[(56, 1), (None, 0), (58, 1)]),
    ):
        assert read_price_row(Mock(), crops) == [56, 58]


def test_stop_during_frame_wait_is_not_a_timeout():
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.glenn_food import wait_frame
    from obsyc.agent.task_control import TaskStopped

    context = Mock()
    context.get_node_data.return_value = {}
    context.tasker.stopping = False
    view = ShopView(Runtime(context))

    def stop(_):
        context.tasker.stopping = True
        return False

    with patch.object(view, "capture") as capture, pytest.raises(TaskStopped):
        wait_frame(view, stop)
    capture.assert_called_once()


def test_stopped_scan_does_not_retry_or_publish_a_partial_scan(tmp_path):
    from obsyc.agent.action import glenn_food as action
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.task_control import TaskStopped

    context = Mock()
    context.get_node_data.return_value = {}
    context.tasker.stopping = True
    with (
        patch.object(action, "app_root", return_value=tmp_path),
        patch.object(action, "shop_uid", return_value="100000002"),
        patch.object(action, "read_json", return_value=[{"name": "料理", "id": "料理"}]),
        patch.object(action, "filter_food"),
        patch.object(action, "report"),
        patch.object(action, "grid", return_value=[(0, Mock())]),
        patch.object(action, "inspect", side_effect=Unreadable("滚动失败")) as inspect,
        patch.object(action, "write_json") as write_scan,
        pytest.raises(TaskStopped),
    ):
        action.run_shop(Runtime(context), {"scan": "s"})
    inspect.assert_called_once()
    write_scan.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_detail_read_overlaps_release_but_never_outlives_it(fail):
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.glenn_food import ScanCursor

    events = []
    context = Mock()
    context.get_node_data.return_value = {}
    context.tasker.stopping = False
    runtime = Runtime(context)
    job = Mock()
    job.wait.side_effect = lambda: events.append("join") or Mock(succeeded=True)
    runtime.controller = Mock()
    runtime.controller.post_touch_down.side_effect = lambda *pt: events.append(pt) or Mock()
    runtime.controller.post_touch_up.side_effect = lambda: events.append("release") or job
    previous = Mock(cancel_btn_xy=(965, 180))
    current = Mock()
    cursor = ScanCursor(previous)
    view = ShopView(runtime)

    def read():
        with cursor.focus(view, current):
            events.append("read")
            if fail:
                raise Unreadable("bad OCR")

    with patch("obsyc.agent.glenn_food.verify_released", side_effect=lambda rt, slot: events.append(slot)):
        if fail:
            with pytest.raises(Unreadable, match="bad OCR"):
                read()
        else:
            read()
    assert events == [(965, 180), "release", "read", "join", previous]
    assert cursor.previous is current


def test_failed_press_still_releases_before_aborting():
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.navigation.models import NavigationError

    context = Mock()
    context.get_node_data.return_value = {}
    context.tasker.stopping = False
    runtime = Runtime(context)
    runtime.controller = Mock()
    runtime.controller.post_touch_down.return_value.wait.return_value.succeeded = False
    with pytest.raises(NavigationError), runtime.foreground_click(800, 300):
        pytest.fail("must not proceed after a failed press")
    runtime.controller.post_touch_up.return_value.wait.assert_called_once()


def test_overlapping_final_page_only_recognizes_the_new_row():
    from obsyc.agent import glenn_food as food

    image = np.full((720, 1280, 3), 240, dtype=np.uint8)
    for y in [329, 435]:
        image[y - 6:y + 6, 359:375] = 40
    with (
        patch.object(food, "price_coins", return_value=[(329, 357), (435, 357)]),
        patch.object(food, "picker_open", return_value=True),
        patch.object(food, "read_price_row", return_value=[29]) as read,
    ):
        assert food.price_rows(Mock(), image, 1) == [[Cell(357, 435, 29)]]
        read.assert_called_once()


def test_picker_ignores_one_pixel_jitter_until_both_rows_advance():
    from obsyc.agent import glenn_food as food

    view = Mock(stopped=False)
    view.capture.side_effect = [(296, 402), (298, 404)]
    with (
        patch.object(food, "picker_open", return_value=True),
        patch.object(food, "price_coins", side_effect=lambda ys: [(y, 350) for y in ys for _ in range(7)]),
    ):
        assert food.next_picker_page(view, (295, 402), 60) == (298, 404)


def test_picker_needs_full_row_spacing_before_the_first_wheel():
    from obsyc.agent.glenn_food import picker_aligned

    assert not picker_aligned([(295, 350)] * 7 + [(399, 350)] * 7)
    assert picker_aligned([(293, 350)] * 7 + [(399, 350)] * 7)
