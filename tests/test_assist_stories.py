"""What the resident assist does today, as the player sees it: what is on the screen, and what is pressed when.

Each story is played to the whole assist, from its task on. Only what is outside of it is made up (``tests/assist_stories``),
so nothing here has to change with how the assist is written, only with what it does. In a story nothing takes any time but a
reel, a song and a claim, so the times are those of its looks at the screen: ten a second for a jump, five for a dialogue.

Whoever changes the assist without wanting to change what it does plays some thousand stories by chance to both versions:

    uv run --frozen python -m tests.assist_stories --against upstream/main
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from tests.assist_stories import WORLD, Claim, Reel, Screen, Song, Takes, asks, closing, play, says, stand_ins
from tests.assist_stories.chance import BLINKS, story
from tests.assist_stories.game import play_story
from tests.assist_stories.screens import Talk


@pytest.fixture(scope="module", autouse=True)
def made_up_game():
    with stand_ins():
        yield


def times(sent: list[str]) -> list[float]:
    return [float(line.split()[0]) for line in sent]


def gaps(at: list[float]) -> list[float]:
    return [round(later - time, 2) for time, later in zip(at, at[1:])]


def fading(much: int) -> Screen:
    return Screen(talk=Talk("typing", faded=much))


# ── dialogues ───────────────────────────────────────────────────────────
def test_every_line_is_cut_short_and_gone_on_from_and_nothing_is_pressed_into_the_closing_bubble():
    """An F too many, while the bubble fades away, would talk to the same neighbor again."""
    played = play("Dialogue", {
        0: WORLD,
        0.1: says("typing", 1), 0.8: says("teardrop", 1),
        1: says("typing", 2), 1.6: says("teardrop", 2),
        1.8: closing(2), 3: WORLD,
    })
    assert played.sent == ["0.20 F", "0.80 F", "1.00 F", "1.60 F"]


@pytest.mark.parametrize("screen", [says("teardrop"), asks("好的")], ids=["a line", "an answer"])
def test_what_does_not_go_away_is_tried_again_twice_a_second(screen):
    sent = play("Dialogue", screen, until=1.9).sent
    assert len(sent) == 4 and all(0.4 < gap < 0.6 for gap in gaps(times(sent)))


def test_a_line_that_is_cut_short_is_left_alone_until_there_is_more_of_it():
    assert play("Dialogue", {0: says("typing", 1), 1.5: fading(1), 1.8: Screen()}).sent == ["0.00 F"]
    assert play("Dialogue", {0: says("typing", 1), 0.2: says("typing", 2), 0.5: Screen()}).sent == ["0.00 F", "0.20 F"]


def test_a_dialogue_that_goes_on_by_itself_is_left_alone_and_its_next_line_not_missed():
    assert play("Dialogue", says("waiting"), until=3).sent == []
    shows = {0: says("typing", 1), 0.1: says("waiting", 1), 0.4: says("teardrop", 2)}
    assert play("Dialogue", shows, until=0.6).sent == ["0.00 F", "0.40 F"]


def test_a_farewell_may_take_its_time_to_fade_away_and_flicker():
    """Longer than any wait before a line is tried again. An F into it would open the next dialogue."""
    shows = {0: says("typing"), 0.2: says("teardrop"), 0.4: closing(), 1.6: fading(1), 1.7: fading(2), 1.8: Screen(), 1.85: fading(2), 1.9: Screen()}
    assert play("Dialogue", shows).sent == ["0.00 F", "0.20 F"]


def test_it_looks_twenty_times_a_second_while_a_dialogue_goes_on():
    shows = {0: WORLD, 1: says("teardrop"), 1.2: says("typing", 2), 1.5: closing(2), 2: WORLD}
    looked = play("Dialogue", shows, until=4).looked
    assert set(gaps([time for time in looked if time <= 1])) == {0.2}
    assert max(gaps([time for time in looked if 1 <= time <= 2.4])) <= 0.15
    assert set(gaps([time for time in looked if time >= 2.6])) == {0.2}


@pytest.mark.parametrize("shows, more", [
    ({0.28: Screen(song="LISTEN"), 0.45: WORLD}, {"song": Song(lasts=1)}),
    ({0.28: Screen(bite=True), 0.45: WORLD}, {"reel": Reel(lasts=1)}),
    ({0.28: WORLD}, {"minimized": {0: False, 0.28: True, 1: False}}),
], ids=["a song", "a reel", "minimized"])
def test_after_a_long_interruption_no_dialogue_goes_on(shows, more):
    looked = play("Dialogue Rhythm Fishing", {0: says("teardrop"), **shows}, until=3, **more).looked
    afterwards = gaps([time for time in looked if time >= 1])[1:]
    assert min(afterwards) >= 0.08, "it looks as often as for a song or a fish, and no more"


def test_the_first_answer_is_chosen_once_the_answers_stand_still():
    """They slide in from the right. A click before that would hit whatever comes to stand there."""
    sliding_in = {0.1 + 0.01 * step: asks("好的", "再等等", sliding=60 - 6 * step) for step in range(11)}
    played = play("Dialogue", {0: says("teardrop"), **sliding_in, 0.35: says("typing", 2)}, until=0.45)
    assert played.sent == ["0.00 F", "0.25 click 947,419", "0.41 F"]


def test_an_answer_that_fades_away_is_not_clicked_twice_nor_the_question_gone_on_with():
    shows = {0: asks("好的"), 0.28: closing(), 0.38: says("typing", 3)}
    assert play("Dialogue", shows, until=0.55).sent == ["0.05 click 947,419", "0.40 F"]


def test_the_menu_of_a_neighbor_or_a_shop_is_left_to_the_player():
    played = play("Dialogue", asks("我想买点什么", "再见"), until=2)
    assert played.sent == []
    assert played.said[1:] == ["检测到友邻/受保护对话选项（命中「买点什么」），已暂停自动选择等待手动操作。"]
    assert played.asked["ocr"] == 1, "read once, however long the menu stays open"
    assert gaps(played.looked)[1:] == [0.15, *[0.2] * 8], "and no longer looked at as often as a dialogue"


@pytest.mark.parametrize("mode, answers, sent", [
    ("first", ("好的", "再等等"), ["0.05 click 947,419"]),
    ("single", ("好的",), ["0.05 click 947,419"]),
    ("single", ("好的", "再等等"), []),
    ("pause", ("好的",), []),
])
def test_the_player_says_which_answers_may_be_chosen(mode, answers, sent):
    settings = {"DialogueChoice": {"mode": mode}}
    assert play("Dialogue", asks(*answers), until=0.5, settings=settings).sent == sent


def test_after_the_player_has_answered_himself_the_question_is_no_new_line():
    """It still stands in the bubble while that closes."""
    shows = {0: asks("好的"), 1: says("teardrop"), 1.4: says("typing", 2)}
    assert play("Dialogue", shows, until=1.6, settings={"DialogueChoice": {"mode": "pause"}}).sent == ["1.40 F"]


def test_answers_with_a_word_that_the_player_excluded_are_left_to_him():
    settings = {"DialogueChoice": {"blacklist": "星海 告别"}}
    assert play("Dialogue", asks("出发去星海"), until=0.5, settings=settings).sent == []


def test_a_bubble_that_lingers_when_the_player_is_back_in_the_world_is_no_new_line():
    """`[F]` or the `Tab` badge is back while the bubble still fades, and then blinks away once more."""
    fading = closing(1)
    played = play("Dialogue", {
        0: says("typing", 1),
        0.3: fading.but(other_prompt=True), 0.5: closing(2),
        0.8: fading.but(tab=True), 1: WORLD,
        1.5: says("typing", 3),
    }, until=1.9)
    assert played.sent == ["0.00 F", "1.60 F"]


def test_a_player_who_leaves_while_his_line_is_read_gets_one_key_more():
    """Whether the game is in front was asked before that, and nobody asks again."""
    played = play("Dialogue HarvestStats", says("teardrop"), until=0.2, in_front={0: True, 0.02: False}, takes=Takes(ledger=0.06))
    assert played.sent == ["0.06 F"]


def test_behind_other_windows_it_takes_the_cursor_only_when_the_game_ignores_the_key():
    """And not for longer than this dialogue."""
    shows = {0: says("teardrop", 1), 0.4: says("teardrop", 2), 2: WORLD, 3: says("teardrop", 3)}
    played = play("Dialogue", shows, until=3.2, in_front={0: False})
    assert played.sent == [
        "0.00 F to the window", "0.40 F to the window", "0.90 F to the window",
        "1.40 click 640,620 to the window", "1.90 click 640,620 to the window",
        "3.00 F to the window",
    ]


def test_behind_other_windows_it_looks_ten_times_a_second_while_a_dialogue_goes_on():
    """And a line that follows soon is no key that was ignored."""
    played = play("Dialogue", {0: WORLD, 0.9: says("teardrop", 1), 1.35: says("teardrop", 2), 1.55: WORLD}, until=4, in_front={0: False})
    assert played.sent == ["1.00 F to the window", "1.40 F to the window"]
    assert max(gaps([time for time in played.looked if 1 <= time <= 1.8])) <= 0.15 and gaps(played.looked)[-3:] == [0.5] * 3


# ── what is kept out of a dialogue ──────────────────────────────────────
PRESSES = {
    "Pickup": ({"prompt": "拾取"}, "F"),
    "AutoJump": ({"jump": True}, "Space"),
    "AutoSprint": ({"running": False}, "Shift"),
    "AutoCatch": ({"yellow": "tongs"}, "left button"),
    "AutoBug": ({"yellow": "net"}, "left button"),
}


@pytest.mark.parametrize("kind", PRESSES)
def test_nothing_is_pressed_while_somebody_talks_nor_for_half_a_second_after(kind):
    facts, key = PRESSES[kind]
    played = play(f"{kind} Dialogue", {0: says("waiting").but(**facts), 1.1: Screen(**facts)}, until=3, holds="W")
    time, _, pressed = played.sent[0].partition(" ")
    assert pressed == key and 1.55 <= float(time) <= 2.2


@pytest.mark.parametrize("kind, sent", [
    ("Pickup", "1.20 F"), ("AutoJump", "1.20 Space"), ("AutoSprint", "1.40 Shift"),
    ("AutoCatch", "0.00 left button"), ("AutoBug", "0.00 left button"),
])
def test_without_auto_dialogue_three_of_them_look_for_an_open_dialogue_themselves(kind, sent):
    """Tongs and net do not: nobody has thought of it."""
    facts, _ = PRESSES[kind]
    assert play(kind, {0: says("waiting").but(**facts), 1: Screen(**facts)}, until=1.5, holds="W").sent[0] == sent


def test_shift_is_not_pressed_into_a_dialogue_that_has_just_opened():
    shows = {0: WORLD.but(running=False), 0.35: says("waiting").but(running=False)}
    assert play("AutoSprint Dialogue", shows, until=1, holds="W").sent == []


def test_a_fish_that_bites_on_the_picture_of_a_dialogue_is_reeled_in_on_the_next():
    """The reel asks only whether auto-dialogue has seen one on this very picture."""
    shows = {0: Screen(), 0.35: says("waiting").but(bite=True)}
    assert play("Fishing Dialogue", shows, until=1).sent == ["0.50 reels in (5 s)"]


@pytest.mark.parametrize("kinds, sent", [("AutoEat Dialogue", "1.80 Z"), ("AutoEat", "1.20 Z")])
def test_the_player_eats_only_when_the_dialogue_is_over_for_good(kinds, sent):
    assert play(kinds, {0: says("waiting").but(hungry=True), 1: WORLD.but(hungry=True)}, until=2).sent == [sent]


@pytest.mark.parametrize("kind, page", [("Cooking", "stove"), ("Crafting", "bench")])
def test_a_dialogue_over_a_scene_goes_on_first(kind, page):
    shows = {0: Screen(**{page: "menu"}), 0.35: says("teardrop").but(**{page: "skip"})}
    assert play(f"{kind} Dialogue", shows, until=0.45).sent == ["0.40 F"]


# ── eating ──────────────────────────────────────────────────────────────
HUNGRY, WEAK = WORLD.but(hungry=True), WORLD.but(too_weak=True)


def test_without_strength_the_player_eats_and_not_again_before_he_is_hungry_again():
    assert play("AutoEat", HUNGRY, until=9).sent == ["0.00 Z", "7.20 Z"]
    assert play("AutoEat", HUNGRY, until=8, meal="eats too little").sent == ["0.00 Z", "4.20 Z"]


@pytest.mark.parametrize("screen", [
    HUNGRY.but(food=False), HUNGRY.but(covered="map"), HUNGRY.but(covered="call"), HUNGRY.but(covered="popup"), HUNGRY.but(tab=False),
    HUNGRY.but(line_out=True),
], ids=["nothing to eat", "map", "call", "popup", "a tool in use", "the line is in the water"])
def test_nobody_eats_when_the_key_would_do_something_else(screen):
    """And he eats soon after it is over."""
    assert play("AutoEat Fishing", {0: screen, 2.6: HUNGRY}).sent == ["3.00 Z"]


@pytest.mark.parametrize("tool, yellow", [("AutoCatch", "tongs"), ("AutoBug", "net")])
def test_before_a_tool_is_used_without_strength_the_player_eats(tool, yellow):
    """Also when it was not yet the turn of eating to look. The tool waits until the meal is over."""
    played = play(f"{tool} AutoEat", {0: WORLD, 0.25: HUNGRY.but(yellow=yellow)}, until=3)
    assert played.sent == ["0.30 Z", "2.70 left button"]


def test_a_fish_on_the_line_is_reeled_in_before_anybody_eats():
    """Z does nothing with the line in the water, and the bite would be lost."""
    played = play("Fishing AutoEat", {0: WORLD, 0.25: Screen(hungry=True, bite=True, line_out=True), 3: HUNGRY}, until=6)
    assert played.sent == ["0.30 reels in (5 s)", "5.40 Z"]


def test_a_fish_waits_for_the_end_of_a_meal():
    played = play("Fishing AutoEat", {0: HUNGRY, 0.3: Screen(bite=True)}, until=3)
    assert played.sent == ["0.00 Z", "2.50 reels in (5 s)"]


def test_a_food_bag_that_opened_by_mistake_is_closed_but_not_one_that_the_player_opened():
    assert play("AutoEat", HUNGRY, until=2, meal="bag").sent == ["0.00 Z", "0.96 Esc"]
    assert play("AutoEat", {0: HUNGRY.but(bag=True), 1: HUNGRY}, until=1.5, meal="bag").sent == ["1.20 Z"]


def test_after_three_food_bags_it_stops_until_the_player_has_been_strong_for_a_while():
    sent = play("AutoEat", {0: HUNGRY, 19: WORLD, 24: HUNGRY}, until=24.5, meal="bag").sent
    assert [line for line in sent if "Z" in line] == ["0.00 Z", "2.40 Z", "7.80 Z", "24.00 Z"]


def test_a_meal_that_the_game_does_not_take_is_tried_again_and_again_with_longer_waits():
    assert play("AutoEat", HUNGRY, until=17, meal="nothing").sent == ["0.00 Z", "1.20 Z", "2.40 Z", "3.60 Z", "8.40 Z", "16.80 Z"]
    hidden_meanwhile = {0: HUNGRY, 0.3: HUNGRY.but(tab=False), 1.5: HUNGRY}
    assert play("AutoEat", hidden_meanwhile, until=2, meal="nothing").sent == ["0.00 Z", "1.80 Z"], "that was no meal either"


@pytest.mark.parametrize("before, after, sent", [
    (HUNGRY, {"not_now": True}, ["0.00 Z", "0.22 Z"]), (WEAK, {"not_now": True}, ["0.00 Z", "0.22 Z"]),
    (HUNGRY.but(not_now=True), {}, ["0.00 Z"]), (WORLD.but(not_now=True), {}, []),
    (HUNGRY, {"not_now": True, "tab": False}, ["0.00 Z"]), (HUNGRY, {"not_now": True, "food": False}, ["0.00 Z"]),
], ids=["without strength", "after a tool", "it said so before", "nobody wanted to eat", "a tool in use by now", "nothing left to eat"])
def test_when_the_game_says_not_now_the_key_is_pressed_once_more_at_once(before, after, sent):
    assert play("AutoEat", {0: before, 0.2: before.but(**after)}, until=1.1, meal="nothing").sent == sent


@pytest.mark.parametrize("shows, meal, sent", [
    ({0: WEAK, 3.2: WORLD}, "eats", ["0.00 Z"]), ({0: WEAK, 7: WORLD}, "eats", ["0.00 Z"]),
    ({0: WEAK, 0.3: WORLD, 1.1: WEAK}, "nothing", ["0.00 Z", "1.20 Z"]), ({0: WEAK, 2: HUNGRY}, "nothing", ["0.00 Z", "2.40 Z"]),
], ids=["for a while", "for long", "twice", "and then there is no strength left"])
def test_when_the_game_says_that_a_tool_takes_too_much_the_player_eats_once_for_each_time(shows, meal, sent):
    assert play("AutoEat", shows, until=8 if meal == "eats" else 2.5, meal=meal).sent == sent


# ── jumping ─────────────────────────────────────────────────────────────
JUMP = WORLD.but(jump=True)


def test_one_jump_for_each_prompt_however_long_it_stays():
    """With the chat open every further Space would be written into it."""
    assert play("AutoJump", {0: JUMP, 5: WORLD, 6: JUMP}, until=9).sent == ["0.00 Space", "6.00 Space"]


def test_a_prompt_that_flickers_is_still_the_same():
    assert play("AutoJump", {0: JUMP, 0.95: WORLD, 1.05: JUMP}, until=2).sent == ["0.00 Space"]
    gone_for_two_pictures = {0: JUMP, 0.95: WORLD, 1.15: JUMP}
    assert play("AutoJump", gone_for_two_pictures, until=2).sent == ["0.00 Space", "1.20 Space"]


@pytest.mark.parametrize("kinds, shows, more", [
    ("", {0: JUMP, 0.95: WORLD, 2.05: JUMP}, {"in_front": {0: True, 1.05: False, 1.3: True}}),
    ("", {0: JUMP, 0.95: WORLD, 1.37: JUMP}, {"minimized": {0: False, 1.05: True, 1.2: False}}),
    ("", {0: JUMP, 0.95: WORLD, 1.25: JUMP}, {"camera": {0: "ok", 1.05: "failed", 1.15: "ok"}}),
    ("Dialogue", {0: JUMP, 1.05: WORLD, 1.15: says("waiting"), 1.25: WORLD, 1.85: JUMP}, {}),
    ("Rhythm", {0: JUMP, 0.95: WORLD, 1.05: Screen(song="LISTEN"), 1.15: WORLD, 2.25: JUMP}, {"song": Song(lasts=1)}),
    ("Fishing", {0: JUMP, 0.95: WORLD, 1.05: Screen(bite=True), 1.15: WORLD, 2.25: JUMP}, {"reel": Reel(lasts=1)}),
    ("Footprints", {0: JUMP, 1.15: Screen(gifts="footprints", title="足迹手册"), 1.25: WORLD, 2.35: JUMP}, {"claim": Claim(lasts=1)}),
    ("Cooking", {0: Screen(jump=True, stove="menu"), 0.3: Screen(jump=True, stove="skip"), 0.45: Screen(jump=True, stove="title"),
                 0.95: Screen(stove="title"), 1.15: Screen(jump=True, stove="title")}, {"in_front": {0: True, 1.03: False, 1.08: True}}),
], ids=["another window", "minimized", "a picture that failed", "a dialogue", "a song", "a reel", "a claim", "another window for a blink"])
def test_what_was_seen_before_an_interruption_is_not_added_to_what_comes_after(kinds, shows, more):
    """One picture without the prompt before it and one after it are not two in a row."""
    sent = play(f"AutoJump {kinds}", shows, until=3, **more).sent
    assert [line for line in sent if "Space" in line] == ["0.00 Space"]


def test_a_jump_that_did_not_reach_the_game_is_tried_again():
    played = play("AutoJump", JUMP, until=1, goes_out={0: False, 0.15: True})
    assert played.sent == ["0.00 Space (refused)", "0.10 Space (refused)", "0.20 Space"]
    assert played.counts["jumps"] == 1 and played.said[1:] == ["自动跳跃已触发 1 次（检测到右侧黄色跳跃提示）。"]


def test_it_looks_for_a_dialogue_only_before_it_jumps():
    """With auto-dialogue off that look is an extra one, ten times a second."""
    assert play("AutoJump", WORLD, until=2).asked["talk"] == 0 < play("AutoJump", JUMP, until=2).asked["talk"]


# ── running ─────────────────────────────────────────────────────────────
WALKING, RUNNING = WORLD.but(running=False), WORLD.but(running=True)


def test_shift_after_three_pictures_in_a_row_on_which_the_player_walks():
    """Shift would also stop a player who runs already, so a button that only blinks is not enough."""
    assert play("AutoSprint", WALKING, until=2, holds="W").sent == ["0.40 Shift"]
    blinks = {0: RUNNING, 0.5: WALKING, 0.9: RUNNING, 1.5: WALKING, 1.9: RUNNING}
    assert play("AutoSprint", blinks, holds="W").sent == []


def test_nobody_looks_for_running_while_the_player_stands_still():
    assert play("AutoSprint", WALKING, until=2).looked == []
    assert play("AutoSprint", WALKING, until=2, holds="W Alt").sent == [], "a key with Alt is no step"
    stops = {0: "W", 0.3: "", 0.7: "W"}
    assert play("AutoSprint", WALKING, until=2, holds=stops).sent == ["1.20 Shift"], "then he has to walk three pictures again"


@pytest.mark.parametrize("more", [
    {"minimized": {0: False, 0.5: True, 0.7: False}}, {"camera": {0: "ok", 0.35: "failed", 0.45: "ok"}},
], ids=["minimized", "a picture that failed"])
def test_the_player_has_to_walk_three_pictures_again_after(more):
    sent = play("AutoSprint", WALKING, until=1.5, holds={0: "", 0.15: "W"}, **more).sent
    assert len(sent) == 1 and times(sent)[0] >= 1


# ── picking up ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("prompt, chosen, sent", [
    ("拾取", {}, ["0.00 F"]),
    ("采摘", {}, []), ("采摘", {"allow_harvest": True}, ["0.00 F"]),
    ("拾取雪球", {}, []), ("拾取雪球", {"allow_snowball": True}, ["0.00 F"]),
    ("打开", {}, []), ("打开", {"allow_open": True}, ["0.00 F"]),
    ("宝箱", {}, []), ("宝箱", {"whitelist": "宝箱"}, ["0.00 F"]),
    ("拾取", {"allow_pick": False, "allow_open": True}, []), ("拾取", {"blacklist": "拾取"}, []),
])
def test_only_what_the_player_chose_is_picked_up(prompt, chosen, sent):
    assert play("Pickup", WORLD.but(prompt=prompt), until=0.1, settings={"PickupFilter": chosen}).sent == sent


@pytest.mark.parametrize("mode, holds, until, sent", [
    ("tap", "", 0.6, ["0.00 F", "0.24 F", "0.48 F"]),
    ("hold", "", 0.8, ["0.00 F down", "0.65 F up"]),
    ("step_forward", "", 1.59, ["0.00 F down", "0.65 F up", "0.65 W down", "0.87 W up", "0.93 F down", "1.58 F up"]),
    ("step_forward", "W", 1.59, ["0.00 F down", "0.65 F up", "0.71 F down", "1.36 F up"]),
], ids=["tap", "hold", "step", "the player walks already"])
def test_the_player_says_how_things_are_picked_up(mode, holds, until, sent):
    played = play("Pickup", WORLD.but(prompt="拾取"), until=until, settings={"PickupFilter": {"mode": mode}}, holds=holds)
    assert played.sent == sent


def test_a_key_that_is_held_comes_up_when_the_player_leaves_the_game():
    settings = {"PickupFilter": {"mode": "step_forward"}}
    played = play("Pickup", WORLD.but(prompt="拾取"), until=2, settings=settings, in_front={0: True, 0.3: False})
    assert played.sent == ["0.00 F down", "0.30 F up"]


def test_the_keys_are_those_of_the_player():
    keys = {"interact": "MouseLeft", "jump": "MouseRight", "skip": "Space"}
    shows = {0: JUMP.but(prompt="拾取"), 0.1: says("teardrop")}
    sent = play("Pickup AutoJump Dialogue", shows, until=0.3, keys=keys).sent
    assert sent == ["0.00 left button", "0.00 right button", "0.20 Space"]


# ── tongs and net ───────────────────────────────────────────────────────
@pytest.mark.parametrize("tool, yellow, other, scene", [("AutoCatch", "tongs", "net", "shore"), ("AutoBug", "net", "tongs", "insect")])
def test_a_click_for_the_yellow_prompt_and_the_ledger_knows_where_the_player_is(tool, yellow, other, scene):
    played = play(tool, WORLD.but(yellow=yellow), until=1)
    assert played.sent == ["0.00 left button", "0.75 left button"]
    assert played.ledger == [f"0.00 now: {scene}", f"0.75 now: {scene}"]
    assert play(tool, {0: WORLD.but(yellow=other), 1: WORLD.but(yellow="neither")}).sent == []


def test_with_all_prompts_on_one_picture_each_presses_its_own_and_the_mouse_clicks_once():
    """Two clicks on one picture nobody wants. The order of the three nobody chose: they were written in it."""
    everything = JUMP.but(prompt="拾取", yellow="both", gain=True)
    played = play("Fishing HarvestStats Pickup AutoJump AutoCatch AutoBug", {0: everything, 0.05: WORLD})
    assert played.sent == ["0.00 F", "0.00 Space", "0.00 left button"]
    assert played.ledger[:2] == ["0.00 a gain, picture of 0.00", "0.00 now: shore"]


# ── fishing ─────────────────────────────────────────────────────────────
def test_while_a_fish_is_reeled_in_nobody_else_acts_and_after_it_only_on_a_new_picture():
    everything = JUMP.but(prompt="拾取", yellow="tongs", gain=True)
    shows = {0: everything.but(tab=False, bite=True), 1: Screen(), 5.02: everything}
    played = play("Fishing Pickup AutoJump AutoCatch HarvestStats", shows, until=5.55)
    assert played.sent == ["0.00 reels in (5 s)", "5.10 Space", "5.10 left button", "5.20 F", "5.44 F"]
    assert played.ledger == [
        "5.00 a reel", "5.00 caught 红鲑, purple, radiant: False, new: False, red: 1, picture of 0.00",
        "5.10 now: shore", "5.25 a gain, picture of 5.25", "5.50 a gain, picture of 5.50",
    ]


@pytest.mark.parametrize("reel, noted, said", [
    (Reel(), "caught 红鲑, purple, radiant: False, new: False, red: 1", "红鲑，状态：caught，红线控线 1 次"),
    (Reel(outcome="new_catch", dialogue=True),
     "caught 红鲑, purple, radiant: False, new: True, red: 1", "红鲑，状态：new_catch，红线控线 1 次"),
    (Reel(outcome="new_catch", dialogue=True, radiant=True),
     "caught 红鲑, purple, radiant: True, new: False, red: 1", "红鲑【焕彩】，状态：new_catch，红线控线 1 次"),
    (Reel(outcome="new_catch", radiant=True, new=True),
     "caught 红鲑, purple, radiant: True, new: True, red: 1", "红鲑【焕彩】，状态：new_catch，红线控线 1 次"),
    (Reel(unreadable=True), "caught None, purple, radiant: False, new: False, red: 1", "状态：caught，红线控线 1 次"),
    (Reel(outcome="line_snapped", red=3), "caught nothing, too long: False", "状态：line_snapped，红线控线 3 次"),
    (Reel(outcome="timeout"), "caught nothing, too long: True", "状态：timeout，红线控线 1 次"),
], ids=["a fish", "a new one", "a radiant one", "a new radiant one", "no name to read", "the line broke", "too long"])
def test_what_was_caught_is_written_down(reel, noted, said):
    """A radiant one of a kind that the player has already is no new kind, though the game shows the same dialogue."""
    played = play("Fishing", {0: Screen(bite=True), 1: Screen()}, until=6, reel=reel)
    assert played.ledger == ["5.00 a reel", f"5.00 {noted}, picture of 0.00"]
    assert played.said[-1] == f"自动提竿第 1 次完成（{said}）。"


def test_a_fish_is_reeled_in_behind_other_windows_too():
    played = play("Fishing", {0: Screen(bite=True), 1: Screen()}, until=6, in_front={0: False})
    assert played.sent == ["0.00 reels in (5 s)"] and played.ledger[0] == "5.00 a reel behind other windows"
    assert "支持后台收线" in played.said[0]
    assert play("Fishing", Screen(bite=True), until=3, in_front={0: False}, seen_behind=False).sent == []


@pytest.mark.parametrize("before, catch, until, sent", [
    ({0: closing(1).but(other_prompt=True), 0.05: closing(1).but(other_prompt=True, bite=True)}, says("typing", 2), 5.5,
     ["0.10 reels in (5 s)", "5.20 F"]),
    ({0: says("teardrop", 1), 0.25: Screen(bite=True)}, closing(1), 5.9, ["0.00 F", "0.30 reels in (5 s)", "5.40 F"]),
], ids=["after a bubble that faded in the world", "with the same words as the last line"])
def test_the_dialogue_of_a_new_catch_is_gone_on_with_whatever_was_before_the_reel(before, catch, until, sent):
    assert play("Fishing Dialogue", {**before, 1: catch}, until=until, reel=Reel(outcome="new_catch")).sent == sent


# ── cooking and crafting ────────────────────────────────────────────────
MEAL = {
    0: Screen(stove="menu"), 0.5: Screen(), 1: Screen(stove="skip"), 1.15: Screen(stove="show"),
    1.35: Screen(stove="title"), 1.7: Screen(stove="reward"), 2.05: Screen(stove="menu"),
}
CRAFT = {0: Screen(bench="menu"), 0.5: Screen(), 1: Screen(bench="skip"), 1.15: Screen(), 1.5: Screen(bench="complete"), 1.8: Screen()}


def test_the_scenes_after_cooking_are_skipped_down_to_the_menu():
    """Esc for the scene itself. From then on a click beside everything, since Esc would leave the stove, and the player gets
    his cursor back."""
    assert play("Cooking", MEAL).sent == [
        "1.00 Esc",
        "1.18 click 590,660", "1.18 gives the cursor back", "1.28 click 590,660", "1.28 gives the cursor back",
        "1.70 click 590,660", "1.70 gives the cursor back",
    ]


def test_the_scenes_after_cooking_are_skipped_behind_other_windows_too():
    assert play("Cooking", MEAL, in_front={0: False}).sent == [
        "1.00 Esc to the window", "1.18 click 590,660 to the window", "2.00 click 590,660 to the window",
    ]


def test_the_scene_after_crafting_is_skipped_and_the_list_opened_again():
    assert play("Crafting", CRAFT).sent == ["1.00 Esc", "1.52 click 800,640"]


BOTH_MENUS, BOTH_SCENES = Screen(stove="menu", bench="menu"), Screen(stove="skip", bench="skip")


@pytest.mark.parametrize("shows, more", [
    ({0: BOTH_SCENES}, {}),
    ({0: BOTH_MENUS, 0.5: Screen(), 11: BOTH_SCENES}, {}),
    ({0: BOTH_MENUS, 0.5: WORLD, 1: BOTH_SCENES}, {}),
    ({0: BOTH_MENUS, 0.5: Screen(), 1: BOTH_SCENES}, {"minimized": {0: False, 0.4: True, 0.6: False}}),
], ids=["of the story", "long after", "after a walk", "after the game was minimized"])
@pytest.mark.parametrize("kind", ["Cooking", "Crafting"])
def test_other_scenes_are_left_to_the_player(kind, shows, more):
    """All scenes have the same badge. Only one that follows on the stove or the workbench within seconds is theirs."""
    assert play(kind, shows, **more).sent == []


# ── rewards ─────────────────────────────────────────────────────────────
FOOTPRINTS, ALBUM = Screen(gifts="footprints", title="足迹手册"), Screen(gifts="album", title="万象收藏", head=1)


@pytest.mark.parametrize("kind, page, claimed, said", [
    ("Footprints", FOOTPRINTS, "the footprints", "常驻足迹手册自动领取完成：本次领取 2 项（累计 2 项）。"),
    ("Encyclopedia", ALBUM, "the album", "常驻万象收藏自动领取完成：本次领取 2 项收藏奖励（累计 2 项）。"),
    ("Encyclopedia", ALBUM.but(title="收藏值"), "the album's value", "常驻万象收藏自动领取完成：本次领取 2 项收藏奖励（累计 2 项）。"),
    ("Encyclopedia", ALBUM.but(title="植物"), "a page of the album", "常驻万象收藏自动领取完成：本次领取 2 项收藏奖励（累计 2 项）。"),
])
def test_the_rewards_are_claimed_when_the_player_opens_the_page(kind, page, claimed, said):
    played = play(kind, {0: WORLD, 0.5: page, 3.55: page.but(gifts=None)}, until=5)
    assert played.sent == [f"0.60 claims {claimed} (3 s)"] and played.said[-1] == said


def test_a_page_with_nothing_to_claim_is_left_alone_until_it_looks_different_or_the_player_comes_back():
    shows = {0: FOOTPRINTS, 6: FOOTPRINTS.but(page=1), 11: WORLD, 12: FOOTPRINTS.but(page=1)}
    played = play("Footprints", shows, until=16, claim=Claim(got=0))
    assert played.sent == [f"{time} claims the footprints (3 s)" for time in ("0.00", "6.00", "12.00")]


def test_a_page_of_another_name_is_read_once():
    other = FOOTPRINTS.but(title="背包")
    played = play("Footprints", {0: other, 3: other.but(head=1), 5: WORLD, 6: other.but(head=1)}, until=8)
    assert played.sent == [] and [note.time for note in played.notes if note.kind == "read"] == pytest.approx([0, 3, 6])


def test_rewards_are_not_looked_for_in_the_world_nor_in_a_dialogue():
    assert play("Footprints Encyclopedia", FOOTPRINTS.but(tab=True, gifts="both"), until=2).sent == []
    shows = {0: FOOTPRINTS.but(talk=says("waiting").talk), 1: FOOTPRINTS}
    assert play("Footprints Dialogue", shows, until=1.5).sent == ["1.20 claims the footprints (3 s)"]


def test_after_the_footprints_the_album_waits_for_a_new_picture():
    played = play("Footprints Encyclopedia", {0: FOOTPRINTS.but(gifts="both"), 2: ALBUM}, until=4)
    assert played.sent == ["0.00 claims the footprints (3 s)", "3.60 claims the album (3 s)"]


def test_claiming_stops_when_the_player_leaves_and_begins_again_when_he_is_back():
    claim = Claim(got=0, does=("click", "wheel", "drag"))
    played = play("Footprints", FOOTPRINTS, until=9, in_front={0: True, 1: False, 5: True}, claim=claim)
    assert played.sent == ["0.00 claims the footprints (3 s)", "5.00 claims the footprints (3 s)"]


# ── the rhythm challenge ────────────────────────────────────────────────
def song_notes(played) -> list[str]:
    return [note.what for note in played.notes if note.what.startswith("song: ")]


def test_a_song_is_played_from_the_very_picture_of_its_first_bar_and_nobody_else_gets_that_picture():
    shows = {0: says("teardrop").but(song="LISTEN", prompt="拾取"), 1: WORLD}
    played = play("Rhythm Dialogue Pickup", shows, until=11)
    assert played.sent == ["0.00 plays the song (10 s)"]
    assert song_notes(played) == ["song: LISTEN, timed by its picture, by ear: True, None, charts"]
    assert played.said[-1] == "自动节奏挑战第 1 场结束（状态：completed，完成 4 轮，按键 20 次，平均小节 1.90s）。"


def test_the_card_before_a_song_says_which_one_it_is():
    shows = {0: Screen(song_card=True), 1: Screen(), 5: Screen(song="PLAY"), 5.5: Screen()}
    played = play("Rhythm", shows, until=16)
    assert "节奏挑战：读到本场曲目「a song」。" in played.said
    assert song_notes(played) == ["song: PLAY, timed by its picture, by ear: True, card of 5.0000 s ago, charts"]


@pytest.mark.parametrize("more, said, song", [
    ({"settings": {"Rhythm_Audio": {"value": False}}}, "", "by ear: False, None, charts"),
    ({"missing": frozenset({"audio"})}, "节奏挑战：音频采集不可用（no sound），本次使用视觉识别。", "by ear: False, None, charts"),
    ({"missing": frozenset({"charts"})}, "节奏挑战：谱面库读取失败（no charts），视觉识别按识别到的动作回放。", "by ear: True, None, None"),
    ({"missing": frozenset({"card"})}, "缺少节奏挑战曲目模板（resource/image/rhythm/song_card_header.png），将按全部谱面识别。",
     "by ear: True, None, charts"),
], ids=["by eye", "no sound", "no charts", "no picture of the card"])
def test_a_song_is_played_with_what_there_is(more, said, song):
    played = play("Rhythm", {0: Screen(song="PLAY"), 1: Screen()}, until=11, **more)
    assert played.sent == ["0.00 plays the song (10 s)"] and song_notes(played)[0].endswith(song)
    assert not said or said in played.said


@pytest.mark.parametrize("song, reports, counts", [
    (Song(), 0, {"rhythm_runs": 1, "rhythm_rounds": 4, "rhythm_notes": 20, "rhythm_failures": 0, "rhythm_avg_bar_sec": 1.9}),
    (Song(went_wrong=True, outcome="window_lost", bar=0.0), 1, {"rhythm_runs": 1, "rhythm_failures": 1}),
], ids=["as it should", "wrong"])
def test_only_a_song_that_went_wrong_is_reported(song, reports, counts):
    played = play("Rhythm", {0: Screen(song="PLAY"), 1: Screen()}, until=11, song=song)
    reported = [note.what for note in played.notes if note.what.startswith("rhythm_session")]
    assert len(reported) == reports and all("'capture_ms_p50': 12" in what and "'duration_s': 10.0" in what for what in reported)
    assert counts.items() <= played.counts.items() and ("rhythm_avg_bar_sec" in played.counts) == (song.bar > 0)


@pytest.mark.parametrize("gets_out, reports", [(True, 5), (False, 9)])
def test_songs_that_go_wrong_one_after_the_other_leave_room_for_the_reports_of_others(gets_out, reports):
    """Nine songs. One that did not get out does not count."""
    played = play("Rhythm", Screen(song="PLAY"), until=19, song=Song(lasts=0.2, went_wrong=True), event_sent=gets_out)
    assert len(played.sent) == 9 and sum(note.what.startswith("rhythm_session") for note in played.notes) == reports


def test_the_keys_come_up_also_when_the_sound_cannot_be_closed(monkeypatch):
    monkeypatch.setattr("obsyc.agent.rhythm_audio_runtime.RhythmAudioRuntime.stop", Mock(side_effect=RuntimeError("gone")))
    assert [note.what for note in play("Rhythm", WORLD, until=1).notes[-2:]] == ["lets go of all keys", "True"]


# ── what is only watched ────────────────────────────────────────────────
def test_every_gain_is_written_down():
    played = play("HarvestStats", {0: WORLD, 0.6: WORLD.but(gain=True), 0.9: WORLD})
    assert played.ledger == ["0.76 a gain, picture of 0.76"] and played.sent == []


def test_behind_other_windows_gains_are_seen_on_the_pictures_of_others():
    """None is taken for them alone."""
    gain = WORLD.but(gain=True)
    assert play("HarvestStats", gain, until=3, in_front={0: False}).ledger == []
    played = play("HarvestStats Fishing", gain, until=3, in_front={0: False})
    assert played.ledger == ["0.00 a gain, picture of 0.00", "2.00 a gain, picture of 2.00"]


def test_a_catch_that_only_a_dialogue_names_is_read_from_its_line():
    talk = {0: says("typing", 1), 0.5: says("teardrop", 1), 1.6: says("teardrop", 2), 2: WORLD}
    alone, helped = play("HarvestStats", talk), play("HarvestStats Dialogue", talk)
    assert alone.sent == []
    assert alone.ledger == ["0.50 reads a line, picture of 0.50", "1.76 reads a line, picture of 1.76"]
    assert helped.ledger[0] == "0.50 reads a line, picture of 0.50" and helped.sent[:2] == ["0.00 F", "0.50 F"]


def test_with_the_statistics_off_no_line_is_read():
    assert play("Dialogue", {0: says("teardrop"), 1: WORLD}).ledger == []


def test_after_a_reel_the_same_line_is_read_again():
    line = says("teardrop", 1)
    played = play("Fishing HarvestStats", {0: line, 0.05: line.but(bite=True), 0.3: line}, until=6)
    assert [entry for entry in played.ledger if "line" in entry] == [
        "0.00 reads a line, picture of 0.00", "5.10 the line is gone", "5.25 reads a line, picture of 5.25",
    ]


def test_while_the_fertilizer_page_is_open_every_picture_counts_whoever_took_it():
    """The batch that counts is the one that stood there when the player clicked."""
    played = play("FertilizerReminder Pickup", {0: WORLD, 0.5: Screen(fertilizer=True), 1.5: WORLD}, until=2)
    seen = [note for note in played.notes if note.what.startswith("looks at the page")]
    assert [round(note.time, 2) for note in seen] == [time for time in played.looked if 0.7 <= time < 1.5]
    assert max(gaps([note.time for note in seen])) <= 0.1 and not any("another time" in note.what for note in seen)
    assert [note.what for note in played.notes if note.kind == "fertilizer"][-1] == "lets go of the page"


@pytest.mark.parametrize("more", [
    {"in_front": {0: True, 1: False}}, {"minimized": {0: False, 1: True}}, {"camera": {0: "ok", 1: "failed"}}, {"closed": 1.0}, {"until": 1.0},
], ids=["another window", "minimized", "a picture that failed", "the game was closed", "the assist was stopped"])
def test_the_mouse_is_no_longer_watched_when_the_fertilizer_page_is_out_of_sight(more):
    played = play("FertilizerReminder", Screen(fertilizer=True), **{"until": 1.5, **more})
    let_go = [note.time for note in played.notes if note.what == "lets go of the page"]
    assert len(let_go) == 1 and let_go[0] < 1.15


# ── how often it looks ──────────────────────────────────────────────────
# Seconds from one look to the next when nothing is up: in front, and behind other windows. None: no picture is taken for it there.
PACE = {
    "ItemLabels": (0.2, None), "FlowerPairs": (0.2, None),
    "FertilizerReminder": (0.35, None), "Rhythm": (0.1, 0.4), "Dialogue": (0.2, 0.5), "AutoSprint": (0.2, None),
    "AutoEat": (0.6, None), "Fishing": (0.1, 0.4), "HarvestStats": (0.25, None), "Pickup": (0.2, None), "PlanetGift": (0.25, None),
    "AutoJump": (0.1, None), "AutoCatch": (0.1, None), "AutoBug": (0.1, None), "Cooking": (0.2, 0.5),
    "Crafting": (0.2, 0.5), "Footprints": (0.6, None), "Encyclopedia": (0.6, None),
}


@pytest.mark.parametrize("kind", PACE)
def test_how_often_each_looks_when_nothing_is_up(kind):
    front, behind = PACE[kind]

    def looked(**more):
        return play(kind, RUNNING, until=6, holds="W", **more).looked

    def every(seconds):
        return pytest.approx([seconds * time for time in range(round(6 / seconds + 0.4999))], abs=0.021)

    assert looked() == every(front)
    assert looked(in_front={0: False}) == ([] if behind is None else every(behind))
    assert looked(in_front={0: False}, seen_behind=False) == [], "none at all when it would only show the other window"


SCENE, WORKBENCH = {0: Screen(stove="menu"), 0.15: Screen(stove="skip")}, {0: Screen(bench="menu"), 0.15: Screen(bench="skip")}


@pytest.mark.parametrize("kind, shows, acts, waits", [
    ("Dialogue", says("typing"), 0, 0.12), ("Dialogue", says("teardrop"), 0, 0.14), ("Dialogue", asks("好的"), 0.05, 0.16),
    ("AutoSprint", WALKING, 0.4, 1.8), ("AutoEat", HUNGRY, 0, 0.22), ("HarvestStats", WORLD.but(gain=True), 0, 0.25),
    ("Pickup", WORLD.but(prompt="拾取"), 0, 0.24), ("AutoJump", JUMP, 0, 0.55),
    ("AutoCatch", WORLD.but(yellow="tongs"), 0, 0.75), ("AutoBug", WORLD.but(yellow="net"), 0, 0.75),
    ("Fishing", Screen(bite=True), 5, 0.8), ("Rhythm", Screen(song="PLAY"), 10, 2),
    ("Footprints", FOOTPRINTS, 3, 1.6), ("Encyclopedia", ALBUM, 3, 1.6),
    ("Cooking", SCENE, 0.2, 0.18), ("Cooking", {**SCENE, 0.25: Screen(stove="reward")}, 0.38, 0.4),
    ("Crafting", WORKBENCH, 0.2, 0.18), ("Crafting", {**WORKBENCH, 0.15: Screen(bench="complete")}, 0.2, 0.4),
])
def test_how_long_each_waits_after_it_did_something(kind, shows, acts, waits):
    looked = play(kind, shows, until=acts + waits + 0.1, holds="W").looked
    assert min(time for time in looked if time > acts + 0.01) == pytest.approx(acts + waits, abs=0.021)


@pytest.mark.parametrize("kind, menu, scene, after, closely", [
    ("Cooking", Screen(stove="menu"), Screen(stove="skip"), Screen(stove="title"), 0.05),
    ("Crafting", Screen(bench="menu"), Screen(bench="skip"), Screen(), 0.08),
])
def test_it_looks_more_closely_once_the_player_is_at_the_stove_or_the_workbench(kind, menu, scene, after, closely):
    looked = play(kind, {0: menu, 0.45: scene, 0.55: after}, until=1.2).looked
    assert gaps([time for time in looked if 0.2 <= time <= 0.5]) == [0.1, 0.1, 0.1]
    later = gaps([time for time in looked if time >= 0.7])
    assert len(later) > 4 and all(abs(gap - closely) <= 0.021 for gap in later)


def test_those_that_are_due_at_about_the_same_time_share_a_picture():
    """Taking one costs more than looking at it."""
    assert play("Dialogue", says("typing"), until=0.14).looked == [0, 0.12]
    assert play("Dialogue AutoJump", says("typing"), until=0.14).looked == [0, 0.1]


# ── the window, the start and the end ───────────────────────────────────
@pytest.mark.parametrize("back", [0.3, 1.4])
def test_nothing_is_done_while_the_game_is_minimized_and_it_goes_on_right_after(back):
    first, second, *_ = play("Pickup", WORLD, until=2, minimized={0: False, 0.1: True, back: False}).looked
    assert first == 0 and back <= second <= back + 0.26


def test_back_from_another_window_it_helps_again_within_a_second():
    played = play("Pickup", WORLD.but(prompt="拾取"), until=3.1, in_front={0: True, 0.1: False, 2.3: True})
    assert played.sent == ["0.00 F", "3.00 F"]


SAID = {
    "ItemLabels": "物品名浮窗", "FlowerPairs": "花卉杂交助手",
    "Dialogue": "自动对话（推进键 F，选项：自动选第一项，避开友邻/功能菜单）",
    "PlanetGift": "自动赠礼（友情惊喜礼盒）",
    "Pickup": "自动拾取（点按拾取，[F] 拾取）",
    "Fishing": "自动提竿（咬钩自动收线 + 红线点按防断线，支持后台收线）",
    "AutoEat": "自动吃食物（力气为 0 且已配置食物时按 Z）",
    "AutoJump": "自动跳跃（右侧黄色跳跃提示出现时自动按空格）",
    "AutoSprint": "自动疾跑（前台移动时识别右下角跑步图标并按 Shift）",
    "AutoCatch": "自动赶海（出现黄色赶海捕捉提示时自动按左键）",
    "AutoBug": "自动捕虫（出现黄色蝴蝶捕捉提示时自动按左键）",
    "Rhythm": "自动节奏挑战（阿莱舞台对局中音频识别动作（不可用时改用视觉）并按节拍按键）",
    "Cooking": "辅助做菜（过场按 Esc 跳过，展示与获得物品页点击安全空白处并自动归位鼠标，防误按 Esc 退界面）",
    "Crafting": "辅助制作（识别手工制作页后按 Esc 跳过制作动画并点击「继续制作」回到列表，不误伤其他过场）",
    "Footprints": "足迹手册自动领取（打开足迹手册时自动领取常驻与每日绕圈奖励）",
    "Encyclopedia": "万象收藏自动领取（打开万象收藏或子页时自动领取橙色礼物角标奖励）",
    "HarvestStats": "常驻收获统计（被动记录钓鱼 / 赶海 / 捕虫与焕彩）",
    "FertilizerReminder": "配肥提醒",
}


def test_the_player_is_told_what_is_on():
    line = play(" ".join(SAID), Screen(), until=0.1).said[0]
    assert sorted(line.removeprefix("常驻辅助已启动：").removesuffix("。").split("、")) == sorted(SAID.values())


FOUR_WORDS = {"blacklist": "一 二 三 四"}


@pytest.mark.parametrize("on, settings, said", [
    ("Dialogue", {"DialogueChoice": {"mode": "pause"}}, "自动对话（推进键 F，选项：遇到选项暂停）"),
    ("Dialogue", {"DialogueChoice": {"mode": "single", "skip_npc_menu": False, **FOUR_WORDS}},
     "自动对话（推进键 F，选项：仅自动选唯一选项，自定义排除：一/二/三…）"),
    ("Pickup", {"PickupFilter": {"mode": "hold", "allow_harvest": True, "allow_snowball": True, "allow_open": True, "whitelist": "甲 乙 丙 丁",
                                 **FOUR_WORDS}},
     "自动拾取（长按拾取，[F] 拾取/采摘/拾取雪球/打开，排除：一/二/三…，补充：甲/乙/丙…）"),
    ("Pickup", {"PickupFilter": {"mode": "step_forward", "allow_pick": False, "whitelist": "甲"}},
     "自动拾取（向前一步拾取，仅自定义白名单，补充：甲）"),
    ("Rhythm", {"Rhythm_Audio": {"value": False}}, "自动节奏挑战（阿莱舞台对局中视觉识别动作并按节拍按键）"),
])
def test_and_how_it_is_set(on, settings, said):
    assert play(on, Screen(), until=0.1, settings=settings).said[0] == f"常驻辅助已启动：{said}。"


def test_with_nothing_on_it_says_so_and_ends():
    played = play("", WORLD, until=5)
    assert played.said == ["未开启任何辅助功能，常驻助手已退出。"] and played.looked == []
    assert played.notes[-1].what == "True"


@pytest.mark.parametrize("kind, file, said", [
    ("Dialogue", "dialogue", "缺少自动对话识别模板（resource/image/dialogue/），自动对话将跳过。"),
    ("Pickup", "pickup", "缺少自动拾取识别模板（resource/image/exploration/），自动拾取将跳过。"),
    ("Fishing", "bite", "缺少咬钩图标模板（resource/image/fishing/bite_icon.png），自动提竿将跳过。"),
    ("AutoEat", "food", "缺少食物状态识别模板（resource/image/exploration/food_*.png），自动吃食物将跳过。"),
    ("AutoCatch", "tongs", "缺少赶海识别模板（resource/image/exploration/tongs_catch_icon.png），自动赶海将跳过。"),
    ("AutoBug", "net", "缺少捕虫识别模板（resource/image/exploration/bug_catch_icon.png），自动捕虫将跳过。"),
    ("Rhythm", "rhythm", "缺少节奏挑战识别模板（resource/image/rhythm/），自动节奏挑战将跳过。"),
    ("Cooking", "cooking", "缺少辅助做菜识别模板（resource/image/cooking/cook_*.png），辅助做菜将跳过。"),
    ("Crafting", "crafting", "缺少辅助制作识别模板（resource/image/exploration/craft_*.png），辅助制作将跳过。"),
    ("Footprints Encyclopedia", "badge", "缺少橙色礼物角标模板（resource/image/ui/gift_badge.png），足迹手册/万象收藏自动领取将跳过。"),
])
def test_what_lacks_its_pictures_says_so_and_the_others_help_all_the_same(kind, file, said):
    alone = play(kind, JUMP, until=0.1, missing=frozenset({file}))
    assert alone.said == [said] and alone.looked == [] and alone.notes[-1].what == "False"
    assert play(f"{kind} AutoJump", JUMP, until=0.1, missing=frozenset({file})).sent == ["0.00 Space"]


def test_pickup_with_nothing_to_pick_up_says_so():
    played = play("Pickup", WORLD, until=0.1, settings={"PickupFilter": {"allow_pick": False}})
    assert played.said == ["自动拾取未启用任何子开关或自定义白名单，将跳过。"]


def test_when_the_player_stops_it_all_keys_come_up_and_the_books_are_closed():
    played = play("Rhythm HarvestStats Pickup", WORLD.but(prompt="拾取"), until=12)
    assert {note.what for note in played.notes if note.kind == "closed"} == {
        "no longer listens", "no longer goes on behind other windows", "the ledgers", "lets go of all keys",
    }
    summary = next(note.what for note in played.notes if note.what.startswith("assist_summary"))
    assert "'enabled': ['harvest_stats', 'pickup', 'rhythm']" in summary and "'duration_s': 12.0" in summary
    assert played.notes[-1].what == "True"


def test_the_statistics_name_every_kind_of_help_also_those_that_are_off():
    counts = play("AutoJump", JUMP, until=0.5).counts
    assert counts.pop("jumps") == 1 and set(counts.values()) == {0} and sorted(counts) == [
        "advances", "bugs", "catches", "choice_blocks", "cooking_clicks", "crafting_clicks", "eats", "encyclopedia_claims",
        "footprints_claims", "insect_catches", "pickups", "reels", "rhythm_failures", "rhythm_notes", "rhythm_rounds", "rhythm_runs",
        "shore_catches",
    ]


def test_nothing_is_counted_that_was_not_done():
    assert set(play(" ".join(SAID), Screen(), until=1).counts.values()) == {0}


def test_the_log_has_a_line_for_the_first_time_and_for_every_twentieth():
    played = play("Pickup", WORLD.but(prompt="拾取"), until=5)
    assert len(played.sent) == 21 and [line[:10] for line in played.said[1:]] == ["自动拾取已触发 1 ", "自动拾取已触发 20"]


@pytest.mark.parametrize("on, mode", [
    ("ItemLabels", "labels"), ("FlowerPairs", "pairs"), ("ItemLabels FlowerPairs", "pairs"),
])
def test_labels_share_one_window_and_wait_for_reconnect(on, mode):
    played = play(on, WORLD, until=3, closed=1.0)
    assert [note.what for note in played.notes if note.kind == "overlay"] == [mode, "closed"]
    assert len([note for note in played.notes if note.kind == "label frame"]) == len(played.looked) > 0
    assert not played.sent
    assert "等待重连" in played.said[-1]
    assert played.notes[-1].what == "True"


def test_labels_notice_a_close_just_after_the_window_check(monkeypatch):
    from obsyc.agent.action.assist.kinds import labels
    from obsyc.agent.navigation.models import GameWindowClosed

    labels_window = Mock(interval=0.20)
    labels_window.check.side_effect = GameWindowClosed("closed")
    monkeypatch.setattr(labels, "make_labels", lambda *_: labels_window)
    played = play("ItemLabels", WORLD, until=3)
    assert "等待重连" in played.said[-1] and played.notes[-1].what == "True"
    labels_window.close.assert_called_once()


def test_when_the_game_is_closed_it_says_so_and_ends():
    played = play("Pickup", WORLD, until=5, closed=1.0)
    assert played.said[-1] == "游戏窗口已关闭，自动对话已暂停等待重连。"
    assert played.notes[-1].what == "True" and played.notes[-1].time < 1.2


def test_a_window_of_a_shape_that_nobody_knows_is_said_once():
    played = play("Pickup", WORLD.but(prompt="拾取"), until=2, camera={0: "size", 1: "ok"})
    assert len(played.said) == 3 and "游戏" in played.said[1] and times(played.sent)[0] == 1


@pytest.mark.parametrize("size", [(1280, 800), (1720, 720)], ids=["16:10", "21:9"])
def test_every_recogniser_is_told_the_shape_of_the_window(size):
    """One that is not recognises nothing."""
    for kind, (facts, key) in PRESSES.items():
        assert play(kind, WORLD.but(**facts), until=0.5, holds="W", size=size).sent[0].endswith(key), kind
    song = play("Rhythm", Screen(song="PLAY", song_card=True), until=0.1, size=size)
    assert song.sent == ["0.00 plays the song (10 s)"] and "节奏挑战：读到本场曲目「a song」。" in song.said
    assert play("Dialogue", says("teardrop"), until=0.1, size=size).sent == ["0.00 F"]
    assert play("Fishing", Screen(bite=True), until=0.1, size=size).sent == ["0.00 reels in (5 s)"]
    assert play("Footprints", FOOTPRINTS, until=0.1, size=size).sent == ["0.00 claims the footprints (3 s)"]
    assert play("Cooking", MEAL, size=size).sent[0] == play("Cooking Crafting", CRAFT, size=size).sent[0] == "1.00 Esc"


# ── and whatever else comes ─────────────────────────────────────────────
@pytest.mark.parametrize("number", [*range(0, 36, 3), *range(BLINKS, BLINKS + 3)])
def test_whatever_happens(number):
    """Stories by chance, with any kinds of help on. What holds in all of them holds for the next kind, too."""
    told = story(number)
    played = play_story(told)
    for before, note in zip(played.notes, played.notes[1:]):
        if note.kind not in ("sent", "meanwhile") or not note.what or note.what.endswith((" up", "let go", "back")):
            continue
        # A line is read before it is gone on from, and nobody asks again whether the player has left meanwhile.
        time = before.time if before.kind in ("read", "ledger") and "Dialogue" in told.on else note.time
        assert time <= told.until, "nothing is pressed after the player has stopped it"
        to_the_game = note.kind == "meanwhile" or "to the window" in note.what or note.what.endswith(" s)")
        assert to_the_game or told.in_front(time) and not told.minimized(time), "nothing is pressed into another program"
    pressed = [note.what for note in played.notes if note.kind == "sent"]
    assert sum(" down" in what for what in pressed) == sum(what.endswith(" up") for what in pressed), "every key comes up again"
    assert not any(note.kind == "waits" for note in played.notes), "it never waits for the player to come back"
    lets_go, ended = (note.what for note in played.notes[-2:])
    assert (lets_go, ended) == ("lets go of all keys", "True") or ended == "False" and not pressed, "or it had nothing to help with"


def test_the_same_story_is_always_the_same():
    """Or two versions of the assist could not be held against each other."""
    assert play_story(story(9)) == play_story(story(9))
