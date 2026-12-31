"""自动做菜（重构版）: where a cook at the stove waits, looks again or ends, one step at a time.

The replays (``test_cooking_stove_replay``) and the kitchen (``test_cooking_auto_cook``) cook whole
rounds. Here the vision is a list of pictures, each given as what is read on it, so that a case can put
one odd picture at one step."""

from copy import copy
from dataclasses import fields
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from obsyc.agent.cooking.slots.l2.picker import SlotIcon
from obsyc.agent.cooking.vision.batch import Batch
from obsyc.agent.cooking.stove.l2.stove import Quantity
from obsyc.agent.cooking.stove.l3.cook import CookRun, StoveTimings
from obsyc.agent.cooking.slots.l3.slots import SlotMacros, SlotShown
from obsyc.agent.cooking.stove.l3.stove import StoveMacros
from obsyc.agent.cooking.vision import CookStartButton, HighQualityWarningHit
from obsyc.agent.layers.l1 import STALE, Command, Observation, Sent
from obsyc.agent.layers.l3.failure import MacroFailed
from obsyc.agent.shared.cutscene import CutsceneStep
from obsyc.agent.task_control import TaskStopped
from tests.cooking_stock_parts import slot_choice, survey
from tests.cooking_stove_screens import cook_with

FRAME = np.zeros((1, 1, 3), np.uint8)
SENT = Command(Sent.SENT)
QUALITY = HighQualityWarningHit((530, 590), (750, 590), 0.9, 0.9, True)
BUTTONS = {
    "on": CookStartButton((1154, 668), (1052, 647, 204, 42), 0.9, 0.9, True),
    "dim": CookStartButton((1154, 668), (1052, 647, 204, 42), 0.9, 0.0, False, "start", 0.9),
    "short": CookStartButton((1154, 668), (1052, 647, 204, 42), 0.9, 0.0, False, "insufficient"),
    "dark": CookStartButton((1154, 668), (1052, 647, 204, 42), 0.9, 0.0, False),
}


def picture(menu="on", **read):
    """What is read on one picture. ``menu``: 开始烹饪 as ``BUTTONS`` names it, None off the cooking screen.
    Left out, ``modal``, ``slot`` (why the slots do not pass), ``batch``, ``daily_full``, ``page`` (the
    skipper's word for it) and ``title`` are as on the settled cooking screen."""
    return {"menu": menu, **read}


MENU, AWAY, MODAL = picture(), picture(None), picture(None, modal=True)
SKIP, SHOWCASE, REWARD = (picture(None, page=page) for page in ("skip", "stage2", "reward"))


class ScriptedStove:
    """``CookingStoveVision`` over a list of pictures, the last of which stays. ``did`` keeps every input
    and wait in order; ``answers`` gives what the next calls of an input return (then all are sent)."""

    task = property(lambda self: self)

    ready = True
    stopped = False

    def __init__(self, *pictures, **answers):
        self.pictures = list(pictures)
        self.answers = {name: list(results) for name, results in answers.items()}
        self.clock = 0.0
        self.did, self.logs = [], []

    def _answer(self, name, default=None):
        results = self.answers.get(name)
        return results.pop(0) if results else default

    def observe(self):
        observation = Observation(FRAME)
        observation.read = self.pictures.pop(0) if len(self.pictures) > 1 else self.pictures[0]  # type: ignore[attr-defined]
        return observation

    def now(self):
        self.clock += 0.1
        return self.clock

    def wait(self, seconds):
        self.clock += seconds
        self.did.append(("wait", seconds))

    def log(self, text):
        self.logs.append(text)

    def diagnostic(self, reason, observation, details):
        pass

    def warning(self, observation, *, structural=False):
        return QUALITY if observation.read.get("modal") else None

    def button(self, observation):
        return BUTTONS.get(observation.read["menu"])

    def slots(self, observation, max_quality):
        reason = observation.read.get("slot", "")
        return SimpleNamespace(slots=[SimpleNamespace(center=(1206, 322), rarity="normal")], allowed=not reason,
                               blocked_reason=reason)

    def batch(self, observation, button):
        return observation.read.get("batch", Batch("read", 5))

    def dish_status(self, observation, button):
        return "daily_full" if observation.read.get("daily_full") else "cookable"

    def backpack_full(self, observation):
        return False

    def result_title(self, observation):
        return observation.read.get("title")

    def set_quantity(self, observation, button, target):
        self.did.append(("quantity", target))
        button, warning, count, state = self._answer("set_quantity", (button, None, target, "read"))
        return Quantity(observation, button, 0, warning, count, state)

    def current(self, observation):
        return self._answer("current", True)

    def start(self, observation, button):
        self.did.append(("confirm" if button is QUALITY else "start",))
        return self._answer("start", SENT)

    def dismiss_warning(self, observation, warning):
        self.did.append(("cancel",))

    def skipper(self, *, screenshots):
        def on_acted(decision, now):
            skipper.phase = {"skip": "stage2", "reward": "reward_closing"}.get(decision.kind, skipper.phase)

        skipper = SimpleNamespace(phase="idle", on_acted=on_acted)
        return skipper

    def skip_step(self, skipper, observation, now):
        kind = observation.read.get("page", "idle")
        return CutsceneStep("esc" if kind in ("skip", "stage2", "reward") else "none", kind)

    def skip(self, observation, decision):
        self.did.append((decision.kind,))
        return self._answer("skip", SENT)

    def save_screenshot(self, observation, path, *, mask_uid):
        self.did.append(("save", path.parent.name, mask_uid))
        error = self._answer("save_screenshot")
        if error is not None:
            raise error


class ScriptedSlots(SlotMacros):
    """The slot macros by what they answer: ``prepare`` puts ``placed`` units in, ``confirmed`` is what
    ``confirmed_slots`` finds, ``shown_as`` the ingredient in the one slot."""

    def __init__(self, *, placed=5, confirmed=None, shown_as="鲑鱼"):
        self.placed, self.confirmed, self.shown_as = placed, confirmed, shown_as

    def prepare(self, plan, want, *args, **kwargs):
        plan.stock = 20
        return self.placed, None

    def confirmed_slots(self, *args):
        if self.confirmed is None:
            raise MacroFailed("点开食材槽后没有出现食材列表")
        return self.confirmed

    def shown(self, observation, names=None):
        return [SlotShown(0, SlotIcon(self.shown_as, 0.95, 0.5), 0)]


class StoveStepsTest(unittest.TestCase):
    CHOICE = slot_choice(0, "鲑鱼", ("鲑鱼", "青鱼"))

    def cook(self, stove, *, slots=None, wait_for_menu=False, auto_max=False, **keywords):
        macros = StoveMacros(stove, StoveTimings(settle=0), slots=slots)
        return cook_with(macros, wait_for_menu=wait_for_menu, auto_max=auto_max, **keywords)

    def ends(self, stove, reason, did, says, **keywords):
        """The cook ends for ``reason``, after the inputs ``did`` (waits left out), and says ``says`` last."""
        run = self.cook(stove, **keywords)
        inputs = [step[0] for step in stove.did if step[0] != "wait"]
        self.assertEqual((run.stop_reason, " ".join(inputs)), (reason, did), stove.logs)
        self.assertIn(says, stove.logs[-1] if stove.logs else "")
        return run

    # ── before the first round ──────────────────────────────────────────
    def test_missing_templates_end_it_before_anything_is_looked_at(self):
        stove = ScriptedStove(MENU)
        stove.ready = False
        self.ends(stove, "missing_templates", "", "缺少自动做菜识别模板", wait_for_menu=True)

    def test_a_quality_modal_already_open_is_cancelled(self):
        run = self.ends(ScriptedStove(MODAL), "hq_warning_modal", "cancel", "当前已弹出高品质食材确认提醒", wait_for_menu=True)
        self.assertEqual(run.hq_cancels, 1)

    def test_a_cook_started_by_hand_is_skipped_to_the_menu(self):
        """An Esc refused unsent is decided again on the next picture; the reward's fade is polled faster."""
        stove = ScriptedStove(SKIP, SKIP, picture(None, page="reward_fade"), picture(None, page="reward_closing"),
                              picture(modal=True), skip=[STALE])
        run = self.ends(stove, "hq_warning_modal", "skip skip cancel", "当前已弹出", wait_for_menu=True)
        self.assertEqual((run.esc_presses, stove.did[2:5]), (1, [("wait", 0.05), ("wait", 0.05), ("wait", 0.10)]))

    # ── the picture of a 奇迹盛宴 ────────────────────────────────────────
    def test_the_showcase_is_held_until_its_banner_shows_and_its_picture_is_kept(self):
        feast = picture(None, page="stage2", title="miracle_feast")
        for wait_for_menu, before in ((True, []), (False, [MENU, MENU])):
            with self.subTest(wait_for_menu=wait_for_menu):
                stove = ScriptedStove(*before, SKIP, SHOWCASE, feast, SHOWCASE, MODAL)
                run = self.cook(stove, wait_for_menu=wait_for_menu, screenshots=Path("feasts"), mask_uid=False)
                self.assertEqual(run.stop_reason, "hq_warning_modal")
                held = stove.did.index(("skip",))
                self.assertEqual(stove.did[held:], [
                    ("skip",), ("wait", 0.05), ("wait", 0.05), ("wait", 1.5), ("save", "feasts", False),
                    ("stage2",), ("wait", 0.05), ("cancel",)])

    def test_a_showcase_without_a_banner_goes_on_after_a_second(self):
        stove = ScriptedStove(MENU, MENU, SKIP, *[SHOWCASE] * 9, MENU)
        run = self.cook(stove, screenshots=Path("feasts"), max_rounds=1)
        self.assertEqual((run.stop_reason, stove.did.count(("stage2",))), ("max_rounds_reached", 6))

    def test_a_picture_that_cannot_be_saved_does_not_end_the_cook_and_a_stop_does(self):
        feast = picture(None, page="stage2", title="miracle_feast")
        stove = ScriptedStove(MENU, MENU, feast, MENU, save_screenshot=[OSError("disk full")])
        self.assertEqual(self.cook(stove, screenshots=Path("feasts"), max_rounds=1).rounds, 1)
        self.assertIn("奇迹盛宴截图保存失败，继续烹饪（OSError）。", stove.logs)
        stove = ScriptedStove(MENU, MENU, feast, MENU, save_screenshot=[TaskStopped("任务已停止")])
        with self.assertRaises(TaskStopped):
            self.cook(stove, screenshots=Path("feasts"), max_rounds=1)

    # ── getting a round ready ───────────────────────────────────────────
    def test_a_menu_hidden_and_then_dim_for_a_picture_is_waited_for(self):
        stove = ScriptedStove(AWAY, picture("dim"), MENU, MODAL)
        self.ends(stove, "hq_warning_modal", "cancel", "检测到高品质食材确认弹窗")
        self.assertEqual(stove.did[:3], [("wait", 0.14)] * 3)

    def test_the_menu_gone_or_the_modal_open_ends_it_before_the_slots_are_looked_at(self):
        self.ends(ScriptedStove(AWAY), "cooking_ui_closed", "", "烹饪界面已关闭或离开（已完成 0 轮）")
        self.ends(ScriptedStove(MODAL), "hq_warning_modal", "cancel", "检测到高品质食材确认弹窗")

    def test_what_setting_the_batch_brings_up_ends_it(self):
        for after, reason, did, says in (
                ((None, QUALITY, None, None), "hq_warning_modal", "quantity cancel", "调整数量时检测到高品质食材确认弹窗"),
                ((None, None, None, "unread"), "cooking_ui_closed", "quantity", "调整数量后烹饪按钮不可用或界面关闭"),
                ((BUTTONS["short"], None, None, "unread"), "ingredients_exhausted", "quantity", "调整数量后")):
            with self.subTest(reason=reason):
                self.ends(ScriptedStove(MENU, set_quantity=[after]), reason, did, says, max_portions=3)

    def test_a_bar_that_shows_after_an_unread_slot_is_set_after_all(self):
        """The picture the batch was to be set on showed no bar, the next one not every slot: the bar on
        the one after is set, and only once."""
        none = picture(batch=Batch("none", 1))
        three = picture(batch=Batch("read", 3))
        stove = ScriptedStove(none, picture(slot="unknown_slot"), three, three, SKIP, MENU,
                              set_quantity=[(BUTTONS["on"], None, 1, "none")])
        run = self.ends(stove, "portions_reached", "quantity quantity start skip", "已完成第 1 轮烹饪", max_portions=3)
        self.assertEqual(run.portions, 3)

    # ── the last picture before the click ───────────────────────────────
    def test_the_day_full_on_the_last_picture_ends_it(self):
        self.ends(ScriptedStove(MENU, picture(daily_full=True)), "daily_proficiency_full", "", "今日熟练度已满（共完成 0 轮）",
                  stop_when_daily_full=True)

    def test_a_batch_above_the_cap_on_the_last_picture_ends_it(self):
        self.ends(ScriptedStove(MENU), "quantity_not_set", "quantity", "数量条显示 5 份，不在本轮可做的 1～2 份之内",
                  max_portions=2)

    def test_a_picture_that_keeps_going_stale_before_the_click_ends_it(self):
        self.ends(ScriptedStove(MENU, start=[STALE] * 3), "start_stale", "start start start", "开火前画面一直在变")

    # ── after the click ─────────────────────────────────────────────────
    def test_the_modal_is_confirmed_again_only_after_a_while(self):
        """A confirmation refused unsent is decided again at once; one that went out gets time to work."""
        stove = ScriptedStove(MENU, MENU, MODAL, MODAL, MODAL, SKIP, MENU, start=[SENT, STALE])
        run = self.ends(stove, "max_rounds_reached", "start confirm confirm skip", "已完成第 1 轮烹饪", max_quality="purple",
                        max_rounds=1)
        self.assertEqual((run.hq_confirms, stove.did[-3:-1]), (1, [("wait", 0.1), ("skip",)]))

    def test_an_esc_refused_unsent_is_decided_again(self):
        stove = ScriptedStove(MENU, MENU, SKIP, SKIP, MENU, skip=[STALE])
        run = self.ends(stove, "max_rounds_reached", "start skip skip", "已完成第 1 轮烹饪", max_rounds=1)
        self.assertEqual(run.esc_presses, 1)

    def test_a_retry_whose_picture_went_stale_ends_it(self):
        self.ends(ScriptedStove(MENU, start=[SENT, STALE]), "start_stale", "start start", "重试前画面刚刚过期")

    def test_a_menu_that_stays_dim_is_unknown_when_something_else_was_recorded(self):
        for current, reason in ((True, "cook_start_no_response"), (False, "cook_start_unknown")):
            with self.subTest(current=current):
                self.ends(ScriptedStove(MENU, MENU, picture("dim"), current=[current]), reason, "start", "已完成 0 轮")

    def test_a_button_gone_dark_ends_it_only_once_it_stays_dark(self):
        """食材不足 is believed on its second picture, a button that is only dark after 0.8 s of them. A
        picture with it bright or merely dimmed in between starts that over."""
        for dark, looks in (("short", 2), ("dark", 5)):
            for between in (MENU, picture("dim")):
                with self.subTest(dark=dark, between=between["menu"]):
                    nearly = [picture(dark)] * (looks - 1)
                    stove = ScriptedStove(MENU, MENU, *nearly, between, picture(dark))
                    self.ends(stove, "ingredients_exhausted", "start", "「开始烹饪」按钮变为不可用（已完成 0 轮）")
                    self.assertEqual(stove.did.count(("wait", 0.1)), 2 * len(nearly) + 1)

    def test_a_question_in_between_starts_the_dark_button_over(self):
        short = picture("short")
        self.ends(ScriptedStove(MENU, MENU, short, MODAL, short, SKIP, MENU), "max_rounds_reached", "start confirm skip", "已完成第 1 轮烹饪",
                  max_quality="purple", max_rounds=1)

    # ── what a round used ───────────────────────────────────────────────
    def test_the_use_of_a_batch_not_limited_is_read_off_the_picture_before_the_click(self):
        rounds = (MENU, MENU, SKIP, MENU) * 2
        run = self.cook(ScriptedStove(*rounds), slots=ScriptedSlots(), max_rounds=2)
        self.assertEqual(([(use.name, use.units) for use in run.used], run.portions), ([("鲑鱼", 5)] * 2, 0))

    def test_a_batch_that_does_not_read_is_not_noted_and_said_once(self):
        unread = picture(batch=Batch("unread"))
        stove = ScriptedStove(*(unread, unread, SKIP, unread) * 2)
        run = self.cook(stove, slots=ScriptedSlots(), max_rounds=2)
        self.assertEqual((run.rounds, run.used), (2, []))
        self.assertEqual(stove.logs.count("这一轮的份数没读出来，用掉的食材没有记进库存记录。"), 1)

    def test_without_the_ingredient_pictures_nothing_is_noted(self):
        run = self.cook(ScriptedStove(MENU, MENU, SKIP, MENU), max_rounds=1)
        self.assertEqual((run.rounds, run.used), (1, []))

    # ── the chosen ingredients ──────────────────────────────────────────
    def test_chosen_ingredients_need_the_ingredient_pictures(self):
        run = self.ends(ScriptedStove(MENU), "ingredient_choice_failed", "", "指定食材没有完成：缺少食材图标",
                        choices=[self.CHOICE])
        self.assertEqual(run.note, "缺少食材图标，无法指定食材")

    def test_a_list_that_does_not_open_to_check_the_full_slots_ends_it(self):
        selected = {"鲑鱼": survey("鲑鱼", (1, 0, 20), tab=0)}
        run = self.ends(ScriptedStove(MENU), "ingredient_picker_failed", "", "点开食材槽后没有出现食材列表",
                        slots=ScriptedSlots(), choices=[self.CHOICE], selected=selected)
        self.assertEqual(run.note, "点开食材槽后没有出现食材列表")

    def test_a_slot_that_took_nothing_ends_it_without_a_click(self):
        self.ends(ScriptedStove(MENU), "ingredients_exhausted", "", "", slots=ScriptedSlots(placed=0),
                  choices=[self.CHOICE])


class CookRunTest(unittest.TestCase):
    """What came of a dish that was cooked in several goes, each slot going on with another ingredient."""

    # Of one go, of the next, and of both.
    GOES = {int: (2, 3, 5), bool: (True, False, True), str: ("甲", "乙", "乙"), tuple: ((1,), (2,), (2,)),
            list: (["甲"], ["乙"], ["甲", "乙"]), dict: ({"甲": 1}, {"乙": 2}, {"甲": 1, "乙": 2})}

    def test_no_part_of_a_go_is_lost(self):
        for part in fields(CookRun):
            with self.subTest(part.name):
                kind = type(getattr(CookRun(), part.name))
                self.assertIn(kind, self.GOES, "CookRun.go_on has to say what two of them make")
                first, second, both = self.GOES[kind]
                run = CookRun(**{part.name: copy(first)})
                for later in (second, copy(getattr(CookRun(), part.name))):
                    run.go_on(CookRun(**{part.name: later}))
                    # Why it ended is for the last go to say, also when it has nothing to say of that
                    self.assertEqual(getattr(run, part.name), later if part.name == "note" else both)


if __name__ == "__main__":
    unittest.main()
