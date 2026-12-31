"""Workbench-only shop scans and verified preselection. Never submit a sale."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.file_io import read_json, write_json
from obsyc.agent.glenn_food import (
    Dish,
    ScanCursor,
    Unreadable,
    filter_food,
    grid,
    inspect,
    normalize,
    picker_open,
    require,
    selected,
)
from obsyc.agent.glenn_food_view import ShopView
from obsyc.agent.glenn_sell_vision import is_glenn_sell_screen
from obsyc.agent.img_types import Frame
from obsyc.agent.registration import agent_action
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.stats_accounts import UID_OCR_MIN_SCORE, extract_uid_from_texts, uncovered_frame
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root


def selection(
    dishes: list[Dish],
    plan: dict[str, list[int]],
    reserve: int = 0,
) -> dict[int, tuple[Dish, set[int]]]:
    if not isinstance(plan, dict) or not plan:
        raise ValueError("请先选择待售料理")
    targets = {}
    for dish in dishes:
        if str(dish.slot) not in plan:
            continue
        indices = plan[str(dish.slot)]
        available = set(range(len(dish.prices)))
        require(
            isinstance(indices, list)
            and indices
            and all(type(i) is int and i in available for i in indices)
            and len(set(indices)) == len(indices),
            "逐份选择无效",
        )
        targets[dish.slot] = (dish, available.difference(indices))
    require(len(targets) == len(plan), "方案与扫描记录不符")
    # Partly sold stacks are checked anyway. Verify only enough other stacks
    # to prove the reserve, preferring larger contributions to minimize clicks.
    require(type(reserve) is int and reserve >= 0, "储备力气无效")
    missing = reserve - sum(dish.stamina * len(keep) for dish, keep in targets.values())
    if missing > 0:
        retained = [dish for dish in dishes if dish.slot not in targets]
        for dish in sorted(retained, key=lambda d: d.stamina * len(d.prices), reverse=True):
            targets[dish.slot] = (dish, set(range(len(dish.prices))))
            missing -= dish.stamina * len(dish.prices)
            if missing <= 0:
                break
    require(missing <= 0, "力气储备不足")
    return targets


def report(params: dict[str, Any], **details: object) -> None:
    path = data_directory(app_root()) / "config" / "glenn-food-progress.json"
    write_json(path, {"request": params.get("request"), **details})


def _strip_uid(rt: ShopView, frame: Frame) -> str | None:
    hits = rt.ocr(frame=frame, roi=(1120, frame.shape[0] - 25, 160, 25))
    return extract_uid_from_texts(
        h.text for h in sorted(hits, key=lambda h: h.box[0]) if h.score >= UID_OCR_MIN_SCORE
    )


def shop_uid(rt: ShopView) -> str:
    # The larger HUD ROI also catches the sort selector here. Read only the
    # labelled bottom strip, without repairing partial digits from local accounts.
    previous = None
    for _ in range(3):
        frame = rt.capture()
        uid = _strip_uid(rt, frame)
        if uid is None and (uncovered := uncovered_frame(rt.runtime)) is not None:
            uid = _strip_uid(rt, rt.arrange(uncovered))
        if uid and uid == previous:
            return uid
        previous = uid
    raise Unreadable("未能确认当前游戏账号，请检查右下角 UID 是否可见")


def run_shop(runtime: Runtime, params: dict[str, Any]) -> None:
    rt = ShopView(runtime)
    root = app_root()
    path = data_directory(root) / "config" / "glenn-food.json"
    token = params.get("scan")
    require(isinstance(token, str) and token, "缺少扫描编号")
    aliases = params.get("names", {})
    recipes = read_json(root / "resource/data/cuisine_recipes.json", [])
    names = {
        normalize(label): item["id"]
        for item in recipes
        for label in [item["name"], *aliases.get(item["id"], [])]
        if isinstance(label, str) and label
    }
    require(names, "未加载菜谱")
    uid = shop_uid(rt)
    targets = {}
    selecting = "sell" in params
    if selecting:
        previous = read_json(path, {})
        require(previous.get("scan") == token, "扫描已过期")
        require(previous.get("uid") == uid, "游戏账号已变化，请重新扫描")
        targets = selection(
            [Dish(**row) for row in previous["dishes"]],
            params["sell"],
            params.get("reserve", 0),
        )

    filter_food(rt)
    dishes = []
    skipped = 0
    cursor = None if selecting else ScanCursor()
    for index, slot in grid(rt, cursor):
        if selecting and index not in targets:
            continue
        report(params, slot=index + 1, checked=len(dishes))
        for attempt in range(2):
            try:
                dish = inspect(rt, index, slot, names, targets.get(index), cursor)
                if dish is None:
                    require(not selecting, "料理名称已变化")
                    skipped += 1
                else:
                    dishes.append(asdict(dish))
                break
            except Unreadable as error:
                runtime.check_stopped()
                frame = rt.capture()
                if selecting or rt.panel != "shop" or picker_open(frame) or not is_glenn_sell_screen(rt, frame):
                    raise
                if cursor:
                    cursor.clear(rt)
                if selected(rt.capture(), slot):
                    raise
                if attempt:
                    skipped += 1
                    runtime.log(f"第 {index + 1} 格未计入，{error}")
        if selecting and len(dishes) == len(targets):
            break
    runtime.check_stopped()
    if selecting:
        require(len(dishes) == len(targets), "未找到全部待售料理")
        runtime.log(f"已勾选 {len(params['sell'])} 格料理，请在游戏中核对后自行出售")
    else:
        write_json(
            path,
            {
                "scan": token,
                "uid": uid,
                "time": datetime.now(UTC).isoformat(),
                "dishes": dishes,
                "skipped": skipped,
            },
        )
        runtime.log(f"已核对 {len(dishes)} 格料理，跳过 {skipped} 格")


@agent_action("obsyc.glenn_food")
class GlennFoodAction(CustomAction):
    def run(self, context, argv):
        runtime = Runtime(context, allow_background=False)
        params = parse_custom_param(argv.custom_action_param)
        try:
            run_shop(runtime, params)
            return True
        except TaskStopped:
            raise
        except (ValueError, OSError) as error:
            runtime.check_stopped()
            message = f"料理扫描已中止，{error}。请检查待售列表。"
            runtime.log(message, kind="failure")
            report(params, error=message)
            return False
