"""How a dish ends: what each stop reason means, the words for it, and whether a run goes on after it.

It is decided here for the selected dish and a plan alike, and wherever the dish was made (``ENDINGS``): done, skipped by the
rules, failed, or unknown (a click whose effect cannot be known). Failed and unknown end the task as
not completed; what was cooked is still reported and recorded, and nothing is cooked again on its
own after an unknown.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

# What a plan does after a dish that ended so. The quality cap may stop two dishes in a row; the third ends the plan.
ENDS, GOES_ON, ENDS_AT_THIRD = "ends", "goes on", "ends at third"
ANOTHER_ACCOUNT = "another_account"
NO_PAIR = "no_pair"


class Ending(NamedTuple):
    means: Literal["done", "skipped", "failed", "unknown", "stopped"]  # for the task
    text: str  # for the user
    then: str = ENDS


ENDINGS = {
    # Done: the run did what was asked or stopped where it is meant to (out of ingredients or of
    # those not kept, the day's proficiency, a full backpack).
    "portions_reached": Ending("done", "已做够份数", GOES_ON),
    "max_rounds_reached": Ending("done", "已完成设定轮数", GOES_ON),
    "ingredients_exhausted": Ending("done", "食材用完", GOES_ON),
    "reserve_held": Ending("done", "再做可能用到设了保留数量的食材", GOES_ON),
    NO_PAIR: Ending("done", "没有划算的搭配了", GOES_ON),
    "daily_proficiency_full": Ending("done", "今日熟练度已满", GOES_ON),
    "backpack_full": Ending("done", "背包已满"),
    # Skipped: the rules kept a dish from being cooked (the quality range, a chosen ingredient's stock).
    "hq_warning_modal": Ending("skipped", "出现高品质食材确认框，已取消", ENDS_AT_THIRD),
    "blue_slot": Ending("skipped", "槽位里有蓝色食材，超出品质范围", ENDS_AT_THIRD),
    "purple_slot": Ending("skipped", "槽位里有紫色食材，超出品质范围", ENDS_AT_THIRD),
    "gold_slot": Ending("skipped", "槽位里有金色食材，超出品质范围", ENDS_AT_THIRD),
    "no_slots": Ending("skipped", "没有识别到食材槽位", ENDS_AT_THIRD),
    "unknown_slot": Ending("skipped", "食材槽位的品质没能确认", ENDS_AT_THIRD),
    "ingredient_choice_failed": Ending("skipped", "指定食材没有完成", GOES_ON),
    "free_cook_skipped": Ending("skipped", "这次没有做", GOES_ON),
    # Failed: the task could not do its job.
    "missing_templates": Ending("failed", "缺少识别模板"),
    "cooking_ui_not_found": Ending("failed", "没有找到烹饪界面"),
    "cooking_ui_closed": Ending("failed", "烹饪界面已关闭"),
    "quantity_not_set": Ending("failed", "数量没能调到要做的份数"),
    "quantity_unknown": Ending("failed", "数量条上的份数读不出来"),
    "batch_bar_missing": Ending("failed", "料理记录说这道菜已到「掌握」，画面上却没有数量条"),
    "daily_unconfirmed": Ending("failed", "补做 5 份仍未识别到今日熟练度已满", GOES_ON),
    "batch_unsafe": Ending("failed", "无法确认本轮份数，已停止这道菜", GOES_ON),
    "cook_start_no_response": Ending("failed", "点击开始烹饪后没有进入烹饪"),
    "hq_confirm_no_response": Ending("failed", "确认高品质食材后没有开始烹饪", ENDS_AT_THIRD),
    "round_timeout": Ending("failed", "等待结算超时"),
    "start_stale": Ending("failed", "开火前画面一直在变，没有点击"),
    "cook_other_dish": Ending("failed", "做出了别的菜"),
    "ingredient_picker_failed": Ending("failed", "食材列表操作失败"),
    ANOTHER_ACCOUNT: Ending("failed", "没有做，游戏里登录的账号和开始时认的不一样"),
    # Unknown: whether the last click cooked cannot be known.
    "cook_start_unknown": Ending("unknown", "点击开始烹饪后结果不明，请到背包核对食材"),
    "cook_unverified": Ending("unknown", "做完没认出做出的是哪道菜，请到背包核对"),
    # A stop raises ``TaskStopped`` and is no ending of a run.
    "manual_stop": Ending("stopped", "已手动停止"),
}


def stop_text(reason: str) -> str:
    """The words for a stop reason; one without any is shown as it is."""
    return ENDINGS[reason].text if reason in ENDINGS else reason


def outcome(reason: str) -> str:
    """What a stop reason means for the task (``Ending.means``); one not listed counts as failed."""
    return ENDINGS[reason].means if reason in ENDINGS else "failed"


def then(reason: str) -> str:
    """What a plan does after a dish that ended so; a reason not listed ends it."""
    return ENDINGS[reason].then if reason in ENDINGS else ENDS
