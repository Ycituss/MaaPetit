"""What tells one screen of the game from the others (``agent/shared``), on what each of them says and where, or drawn."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from obsyc.agent import network_recovery
from obsyc.agent.action import start_game
from obsyc.agent.navigation import map_session
from obsyc.agent.shared import dialogue, phone, world_hud
from obsyc.agent.shared.backpack_tabs import BACKPACK_TABS, backpack_tab, panel_tab
from obsyc.agent.shared.dialogue import shows_dialogue
from obsyc.agent.shared.phone import phone_apps, shows_phone
from obsyc.agent.shared.reward_page import shows_reward
from obsyc.agent.shared.world_hud import shows_world, world_buttons
from obsyc.agent.template_detector import read_template
from obsyc.agent.video_annotations import Label

from tests._reads import Says

PICTURE = np.zeros((720, 1280, 3), np.uint8)
PLAIN, TALL, WIDE = (1.0, 1.0), (1.0, 0.9), (1280 / 1720, 1.0)
SHAPES = [PLAIN, TALL, WIDE]


def window(panel: np.ndarray, scales: tuple[float, float], *, above: float = 1.0) -> np.ndarray:
    """A panel that is drawn on 1280x720 as another window shows it: as large and in the middle, with ``above`` of what a higher
    one has to spare above it: at the foot unless that is said."""
    width, height = round(1280 / scales[0]), round(720 / scales[1])
    left, top = (width - 1280) // 2, round((height - 720) * above)
    whole = cv2.copyMakeBorder(panel, top, height - 720 - top, left, width - 1280 - left, cv2.BORDER_REPLICATE)
    return cv2.resize(whole, (1280, 720), interpolation=cv2.INTER_AREA)


# ── 获得物品 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("scales", SHAPES)
@pytest.mark.parametrize("line", [
    ("点击屏幕继续", 640, 658), ("點擊畫面繼續", 640, 658), ("点击 空白处 继续", 640, 625), ("画面をタップして続行", 640, 658),
    ("获得物品", 640, 172), ("恭喜獲得", 640, 172), ("獲得アイテム", 640, 172),
])
def test_the_items_page_is_known_by_its_foot_or_its_top(line, scales):
    assert shows_reward(PICTURE, scales, Says(line).read)


def test_the_cards_of_the_footprints_say_the_same_as_its_top():
    footprints = Says(("足迹手册", 100, 45), ("获得物品", 640, 180), ("领取", 940, 260))
    assert not shows_reward(PICTURE, PLAIN, footprints.read, title=False)
    assert shows_reward(PICTURE, PLAIN, Says(*footprints.lines, ("点击屏幕继续", 640, 658)).read, title=False)


@pytest.mark.parametrize("line", [("点击屏幕继续", 640, 360), ("获得物品", 200, 172), ("获得物品", 640, 400), ("继续制作", 700, 640), ("获得", 640, 172)])
def test_the_same_words_elsewhere_are_not_the_items_page(line):
    assert not shows_reward(PICTURE, PLAIN, Says(line).read)


# ── the world ───────────────────────────────────────────────────────────
BUTTONS = (("活动中心", 865, 71), ("星海唤舟", 943, 71), ("星湾", 1012, 71), ("络米足迹", 1088, 71), ("星球建设", 1163, 71), ("背包", 1236, 71))
PHONE = (("奇物商城", 160, 285), ("星海唤舟", 250, 285), ("活动中心", 340, 285), ("络米足迹", 430, 285), ("万象收藏", 160, 385), ("友呼", 250, 385),
         ("星湾", 340, 385), ("问田", 430, 385), ("星订单", 160, 485), ("备忘录", 250, 485), ("小街角", 340, 485), ("小栖地", 430, 485))


def top_right(lines, scales):
    """Where they stand in another window: as far from its corner, on the picture that is squeezed to 1280x720."""
    return [(text, round(1280 - (1280 - x) * scales[0]), round(y * scales[1])) for text, x, y in lines]


@pytest.mark.parametrize("scales", SHAPES)
@pytest.mark.parametrize("button", [button for button in BUTTONS if button[0] in world_hud.NAMES])
def test_one_button_is_enough_to_know_the_world(button, scales):
    text, x, y = top_right([button], scales)[0]
    assert world_buttons(PICTURE, scales, Says((text, x, y)).read) == {text: (x, y)}


@pytest.mark.parametrize("name", ["星灣", "絡米足跡", "ルミートレイル", "バッグ", "Footprints", "BACKPACK"])
def test_the_world_is_known_in_other_languages(name):
    assert shows_world(PICTURE, PLAIN, Says((name, 1090, 71)).read)


@pytest.mark.parametrize("scales", SHAPES)
def test_the_world_is_known_on_snow(scales):
    """White on white: on 22 recorded pictures OCR read none of the names most tasks looked for, and four or more once they were enlarged."""
    on_snow = Says(*top_right(BUTTONS, scales), faint=[name for name, *_ in BUTTONS])
    assert not on_snow.read(PICTURE, (0, 0, 1280, 720)) and shows_world(PICTURE, scales, on_snow.read)


def test_nobody_knows_where_a_button_is_whose_name_was_read_with_the_next():
    assert world_buttons(PICTURE, PLAIN, Says(("星湾络米足迹", 1050, 71), ("背包", 1236, 71)).read) == {"星湾": None, "络米足迹": None, "背包": (1236, 71)}


def behind_a_dialog() -> np.ndarray:
    """The tools of the world, which can still be made out; the names cannot be read any more."""
    tab = read_template("fishing/tool_tab", cv2.IMREAD_COLOR)
    assert tab is not None
    picture = np.full((720, 1280, 3), 90, np.uint8)
    picture[590:590 + tab.shape[0], 1190:1190 + tab.shape[1]] = tab
    return picture


@pytest.mark.parametrize("picture, says", [
    (PICTURE, PHONE),
    (PICTURE, [("藏宝地图", 300, 180), ("星订单纪念挂画", 690, 80), ("万象收藏", 90, 45)]),
    (PICTURE, [("显示鼠标", 75, 660), ("跳过", 1215, 40)]),
    (PICTURE, [("默认顺序", 1030, 680), ("消耗品", 940, 35), ("背包", 640, 360)]),
    (PICTURE, [("备忘所需", 674, 96), ("杂货小物", 836, 96), ("缤纷园艺", 998, 96), ("星球建设", 1160, 96)]),
    (behind_a_dialog(), [("网络异常", 640, 330)]),
], ids=["the phone", "names in the album", "a cutscene", "the open backpack", "the shelves of the shop", "the world behind a dialog"])
def test_what_is_not_the_world(picture, says):
    assert not shows_world(picture, PLAIN, Says(*says).read)


@pytest.mark.parametrize("ready", [network_recovery._is_main_world_ready, start_game._is_in_game_ready])
def test_a_cutscene_is_not_waited_for_as_the_world(ready):
    """It shows the hint that the world has at its lower left as well."""
    def shows(*lines):
        return ready(SimpleNamespace(capture_vertical_scale=1.0, find_text=lambda *_, **__: None,
                                     ocr=lambda *, roi, frame, **_: Says(*lines).read(frame, roi)), PICTURE)

    hint, skip = ("显示鼠标", 75, 660), ("跳过", 1215, 40)
    assert shows(*BUTTONS, hint) and not shows(hint, skip)


def test_the_task_video_marks_the_buttons(monkeypatch):
    marks = []
    monkeypatch.setattr(world_hud.video_annotations, "publish_frame_boxes", lambda _, boxes, label, scores: marks.append((label, len(list(boxes)))))
    assert len(world_buttons(PICTURE, PLAIN, Says(*BUTTONS).read)) == 5
    assert marks == [(Label.HUD, 5)]


# ── the phone ───────────────────────────────────────────────────────────
def in_the_middle(lines, scales):
    return [(text, round(640 + (x - 640) * scales[0]), round(360 + (y - 360) * scales[1])) for text, x, y in lines]


def card(*dock: str) -> np.ndarray:
    """The card of the phone with these pictures at its foot, as large as the game shows them."""
    picture = np.full((720, 1280, 3), (90, 140, 120), np.uint8)
    picture[100:690, 80:510] = (235, 238, 240)
    for name in dock:
        icon = read_template(name, cv2.IMREAD_COLOR)
        assert icon is not None
        x, y = {phone.MAIL: 368, phone.SETTINGS: 163}[name] - icon.shape[1] // 2, 615 - icon.shape[0] // 2
        picture[y:y + icon.shape[0], x:x + icon.shape[1]] = icon
    return picture


@pytest.mark.parametrize("scales", SHAPES)
def test_the_phone_is_known_by_two_of_its_apps(scales):
    first, second = in_the_middle(PHONE[4:6], scales)
    assert phone_apps(PICTURE, scales, Says(first, second).read) == {first[0]: first[1:], second[0]: second[1:]}
    assert shows_phone(PICTURE, scales, Says(first, second).read)


@pytest.mark.parametrize("above", [0, 0.5, 1])
@pytest.mark.parametrize("scales", SHAPES)
def test_the_phone_is_known_by_its_dock_when_its_language_is_not(scales, above):
    assert shows_phone(window(card(phone.MAIL, phone.SETTINGS), scales, above=above), scales, Says(("Почта", 160, 285)).read)


@pytest.mark.parametrize("picture, says", [
    (PICTURE, BUTTONS),
    (card(), []),
    (card(phone.SETTINGS), [("制作完成", 640, 120), ("点击屏幕继续", 640, 658)]),
    (PICTURE, [("络米足迹", 430, 285)]),
    (PICTURE, [("万象收藏", 90, 45), ("星订单纪念挂画", 300, 300), ("星湾的贝壳", 400, 400)]),
], ids=["the world", "the card before anything is on it", "crafted, with something like the gear", "a single name", "names in the album"])
def test_what_is_not_the_phone(picture, says):
    assert not shows_phone(picture, PLAIN, Says(*says).read) and phone_apps(picture, PLAIN, Says(*says).read) == {}


def test_nobody_knows_which_app_to_open_when_its_name_is_there_twice():
    assert phone_apps(PICTURE, PLAIN, Says(*PHONE[:3], ("友呼", 250, 385), ("友呼", 430, 385)).read)["友呼"] is None


# ── the backpack ────────────────────────────────────────────────────────
def test_the_backpack_is_known_by_the_name_of_its_open_tab():
    for scales in SHAPES:
        for tab in BACKPACK_TABS:
            shown = Says(*top_right([(f"·{tab.title}", 950, 25), ("苏", 1050, 25), ("1445", 1120, 27), ("稀有度/", 1030, 680)], scales))
            assert backpack_tab(PICTURE, scales, shown.read) is tab


@pytest.mark.parametrize("says", [
    [("沐雪季生物", 1050, 33), ("新", 900, 25), ("默认顺序/", 1030, 660), ("万象收藏", 90, 45)],
    [("新", 960, 25), ("默认顺序/", 1030, 660), ("温室壁挂1号", 865, 247), ("家具", 400, 300)],
    list(BUTTONS),
], ids=["an album page of creatures", "an album page of furniture", "the world"])
def test_what_is_not_the_backpack(says):
    assert panel_tab(PICTURE, PLAIN, Says(*says).read) is None


@pytest.mark.parametrize("title", ["格连商店", "赠礼：热贝尔"])
def test_two_pages_have_the_panel_and_are_not_the_backpack(title):
    """A click on a cell sells there, or chooses the gift."""
    page = Says((title, 130, 33), ("·消耗品", 950, 25), ("1445", 1120, 27))
    tab = panel_tab(PICTURE, PLAIN, page.read)
    assert tab is not None and tab.key == "consumables" and backpack_tab(PICTURE, PLAIN, page.read) is None


# ── a dialogue ──────────────────────────────────────────────────────────
CREAM = (212, 234, 236)


def paste(picture: np.ndarray, template: tuple[str, np.ndarray, np.ndarray] | None, x: int, y: int) -> None:
    assert template is not None
    _, colours, shape = template
    height, width = shape.shape[:2]
    part = picture[y:y + height, x:x + width]
    covers = shape[:, :, None] / 255.0
    part[:] = np.clip(colours * covers + part * (1 - covers), 0, 255)


def bubble(*waits_for: str) -> np.ndarray:
    """Somebody says something, over grass."""
    picture = np.full((720, 1280, 3), (60, 90, 70), np.uint8)
    picture[520:685, 350:938] = CREAM
    picture[570:595, 420:760] = (55, 65, 80)
    looks = dialogue.DialogueDetector()
    paste(picture, looks._quote_template, dialogue.QUOTE_ROI[0] + 16, dialogue.QUOTE_ROI[1] + 10)
    if "a key" in waits_for:
        paste(picture, looks._arrow_templates[0], dialogue.ARROW_ROI[0] + 14, dialogue.ARROW_ROI[1] + 11)
    if "its end" in waits_for:
        for x in (616, 636, 656):
            picture[672:682, x:x + 10] = (90, 190, 235)
    if "an answer" in waits_for:
        picture[320:356, 920:1120] = (42, 46, 53)
        picture[330:344, 950:1030] = (235, 235, 235)
    if "nothing, it closes" in waits_for:  # the prompt of the world is back before the bubble has gone
        prompt = looks._interact_f_template
        assert prompt is not None
        x, y = dialogue.DIALOGUE_INTERACT_F_ROI[0] + 10, dialogue.DIALOGUE_INTERACT_F_ROI[1] + 20
        picture[y:y + prompt.shape[0], x:x + prompt.shape[1]] = prompt
    return picture


def ground(colour: tuple[int, int, int], *, text: bool = False) -> np.ndarray:
    picture = np.full((720, 1280, 3), colour, np.uint8)
    if text:
        picture[570:595, 420:760] = (55, 65, 80)
    return picture


NO_DIALOGUE = {
    "snow": ground((255, 255, 255)), "bright sand": ground((185, 228, 242)), "a cream page": ground(CREAM),
    "a cream page with text": ground(CREAM, text=True), "one that closes": bubble("nothing, it closes"),
}


@pytest.mark.parametrize("scales", SHAPES)
@pytest.mark.parametrize("waits_for", ["nothing yet", "a key", "its end", "an answer"])
def test_a_dialogue_is_open_whatever_it_waits_for(waits_for, scales):
    assert shows_dialogue(window(bubble(waits_for), scales), scales)


@pytest.mark.parametrize("scales", SHAPES)
@pytest.mark.parametrize("shown", NO_DIALOGUE)
def test_a_bright_ground_is_no_dialogue(shown, scales):
    assert not shows_dialogue(window(NO_DIALOGUE[shown], scales), scales)


class World:
    """A game that shows one picture and opens its map for M."""

    stopped = False

    def __init__(self, picture: np.ndarray):
        self.picture, self.keys = picture, []

    def capture(self) -> np.ndarray:
        return self.picture

    def press_key(self, key, **_) -> None:
        self.keys.append(key)

    def open_map(self) -> bool:
        return map_session.open_map(self, is_map_open_fn=lambda *_: map_session.VK_M in self.keys)


@pytest.mark.parametrize("shown", ["snow", "bright sand"])
def test_the_map_opens_on_a_bright_ground(shown):
    assert World(NO_DIALOGUE[shown]).open_map()


def test_the_map_stays_shut_while_somebody_talks():
    game = World(bubble("an answer"))
    assert not game.open_map() and game.keys == []
