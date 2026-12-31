"""Modular T0/T1 daily routines and unified module registry for 《星布谷地》."""
from __future__ import annotations

from typing import Any, Callable

from obsyc.agent.zh_text import normalize_zh_ocr
from .catalog import (
    ACTIVITY_DAILY_TABS,
    ModuleResult,
    STAR_ANCHOR_DAILY_LIMIT,
    classify_daily_mission,
    stopped_module_result,
)
from .runtime import Runtime
from .ui import ensure_main_hud_on_exit


def run_vip_card(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Claim daily 种星月卡 reward popup or clear startup modals."""
    del config
    runtime.log("【种星月卡】检查每日月卡福利弹窗……")
    if runtime.stopped:
        return stopped_module_result("种星月卡")
    actions = 0
    frame = runtime.capture()
    hits = runtime.ocr(frame=frame)
    from obsyc.agent.ui_overlays import try_dismiss_daily_reward_popup

    reward_status = try_dismiss_daily_reward_popup(runtime, frame, hits)
    if runtime.stopped:
        return stopped_module_result("种星月卡")
    if reward_status == "cleared":
        return ModuleResult("种星月卡", "done", "已处理月卡/季卡及物品奖励弹窗")
    if reward_status == "blocked":
        return ModuleResult("种星月卡", "not_found", "未确认月卡/季卡奖励弹窗关闭，已停止点击")
    vip_visible = any(
        any(kw in normalize_zh_ocr(hit.text) for kw in ("种星月卡", "月卡", "露芽", "每日福利"))
        for hit in hits
    )
    if vip_visible:
        actions += runtime.ui.claim_visible_rewards(
            keywords=("领取", "立即领取", "确定", "确认"),
            max_clicks=3,
        )
        if runtime.stopped:
            return stopped_module_result("种星月卡")
        runtime.ui.dismiss_popups(max_attempts=3)
        if runtime.stopped:
            return stopped_module_result("种星月卡")
        return ModuleResult("种星月卡", "done", f"已处理登录月卡领取（操作 {actions} 次）")

    dismissed = runtime.ui.dismiss_popups(max_attempts=3)
    if runtime.stopped:
        return stopped_module_result("种星月卡")
    if dismissed > 0:
        return ModuleResult("种星月卡", "done", f"已清理启动弹窗 {dismissed} 次，当前无待领月卡弹窗")
    return ModuleResult("种星月卡", "done", "未检测到待领取月卡弹窗（可能今日已领或未开通）")


def run_activity_center(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Open 活动中心 and claim daily sign-in / milestone rewards (never spends 络米 on 补签)."""
    allow_makeup = bool(config.get("allow_makeup_signin", False))
    runtime.log("【活动中心】打开活动中心并扫描每日签到与进度奖励……")
    if runtime.stopped:
        return stopped_module_result("活动中心签到")
    if not runtime.ui.open_phone_app("activity_center", extra_aliases=("活动中心", "活动")):
        if runtime.stopped:
            return stopped_module_result("活动中心签到")
        runtime.diagnostic("activity_center_entry", "未能通过手机或 HUD 打开活动中心")
        return ModuleResult("活动中心签到", "not_found", "未识别到「活动中心」入口，请确认手机键位或界面语言")

    forbid = ("已领取", "已签到", "购买", "前往", "充值") if allow_makeup else ("补签", "已领取", "已签到", "购买", "前往", "充值")
    total_claimed = 0
    visited_tabs: list[str] = []

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        total_claimed += runtime.ui.claim_visible_rewards(max_clicks=4, forbid_keywords=forbid)
        left_roi = (0, 60, 420, 620)
        for _scroll in range(2):
            if runtime.stopped:
                break
            tab_hits = runtime.ocr(roi=left_roi)
            for tab_name in ACTIVITY_DAILY_TABS:
                if runtime.stopped:
                    break
                if tab_name in visited_tabs:
                    continue
                match = next(
                    (
                        h
                        for h in tab_hits
                        if tab_name[:4] in normalize_zh_ocr(h.text) or normalize_zh_ocr(h.text) in tab_name
                    ),
                    None,
                )
                if match is None:
                    continue
                visited_tabs.append(tab_name)
                runtime.click_box(match.box, post_delay=0.75)
                if runtime.stopped:
                    break
                claimed_here = runtime.ui.claim_visible_rewards(
                    keywords=("一键领取", "全部领取", "签到", "领取", "立即领取", "免费领取", "刮奖"),
                    max_clicks=5,
                    forbid_keywords=forbid,
                )
                total_claimed += claimed_here
            if runtime.stopped:
                break
            runtime.swipe(180, 560, 180, 220, duration_ms=350, post_delay=0.5)

    if runtime.stopped:
        return stopped_module_result("活动中心签到")
    summary = f"扫描活动页签 {len(visited_tabs)} 个，领取奖励 {total_claimed} 次"
    return ModuleResult("活动中心签到", "done", summary)


def run_lemi_footprints(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Open 络米足迹, inspect today's rotating daily missions, and claim completed rewards."""
    del config
    runtime.log("【络米足迹】打开络米足迹并领取已完成足迹、每日任务与成就奖励……")
    if runtime.stopped:
        return stopped_module_result("络米足迹领奖")
    if not runtime.ui.open_phone_app("lemi_footprints", extra_aliases=("络米足迹", "足迹", "每日足迹")):
        if runtime.stopped:
            return stopped_module_result("络米足迹领奖")
        runtime.diagnostic("lemi_footprints_entry", "未能打开络米足迹界面")
        return ModuleResult("络米足迹领奖", "not_found", "未识别到「络米足迹」入口")

    claimed = 0
    detected_missions: list[str] = []

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        hits = runtime.ocr()
        for hit in hits:
            tier = classify_daily_mission(hit.text)
            if tier is not None:
                tag = f"{hit.text}[{tier}级]"
                if tag not in detected_missions:
                    detected_missions.append(tag)
        if detected_missions:
            runtime.log("【络米足迹】今日识别到的轮替任务：" + "、".join(detected_missions), detail=True)

        if not runtime.stopped:
            claimed += runtime.ui.claim_visible_rewards(max_clicks=6)

        for tab_label in ("每日足迹", "限时", "奇季", "成就", "络米成就"):
            if runtime.stopped:
                break
            tab_hit = runtime.click_text((tab_label,), roi=(0, 0, 1280, 200), post_delay=0.7)
            if tab_hit is not None and not runtime.stopped:
                claimed += runtime.ui.claim_visible_rewards(max_clicks=6)

    if runtime.stopped:
        return stopped_module_result("络米足迹领奖")
    mission_note = f"，识别今日任务 {len(detected_missions)} 项" if detected_missions else ""
    return ModuleResult("络米足迹领奖", "done", f"已领取足迹/成就奖励 {claimed} 次{mission_note}")


def run_little_corner(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Open 小街角, browse/like posts toward daily cap, and claim participation rewards."""
    browse_count = max(1, min(12, int(config.get("little_corner_browse_count", 5))))
    runtime.log(f"【小街角】打开小街角，自动浏览 {browse_count} 屏并领取每日奖励……")
    if runtime.stopped:
        return stopped_module_result("小街角浏览点赞")
    if not runtime.ui.open_phone_app("little_corner", extra_aliases=("小街角",)):
        if runtime.stopped:
            return stopped_module_result("小街角浏览点赞")
        runtime.diagnostic("little_corner_entry", "未能打开小街角界面")
        return ModuleResult("小街角浏览点赞", "not_found", "未识别到「小街角」入口")

    browsed = 0
    liked = 0
    claimed = 0

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        for _ in range(browse_count):
            if runtime.stopped:
                break
            like_hit = runtime.click_text(("点赞", "赞", "收藏"), roi=(120, 120, 1040, 540), post_delay=0.45)
            if like_hit is not None:
                liked += 1
            if runtime.stopped:
                break
            runtime.swipe(640, 560, 640, 200, duration_ms=380, post_delay=0.6)
            browsed += 1

        if not runtime.stopped:
            if runtime.click_text(("奖励", "等级", "任务"), roi=(0, 0, 1280, 180), post_delay=0.7) is not None:
                if not runtime.stopped:
                    claimed += runtime.ui.claim_visible_rewards(max_clicks=5)
            elif not runtime.stopped:
                claimed += runtime.ui.claim_visible_rewards(max_clicks=3)

    if runtime.stopped:
        return stopped_module_result("小街角浏览点赞")
    summary = f"浏览 {browsed} 次、互动 {liked} 次、领取奖励 {claimed} 次"
    return ModuleResult("小街角浏览点赞", "done", summary)


def run_daily_shop_freebies(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Claim daily 0-cost freebies (store_id=8101 wheel ticket) and optional daily Star Anchors (store_id=2)."""
    buy_anchors = max(0, min(STAR_ANCHOR_DAILY_LIMIT, int(config.get("buy_star_anchors", 0))))
    anchor_note = f" + 购入星锚上限 {buy_anchors} 个" if buy_anchors > 0 else "（仅领取 0 消耗免费项）"
    runtime.log(f"【奇物商城】检查每日免费转盘券{anchor_note}……")
    if runtime.stopped:
        return stopped_module_result("每日免费项与星锚")

    if not runtime.ui.open_phone_app("curio_shop", extra_aliases=("奇物商城", "商城")):
        if runtime.stopped:
            return stopped_module_result("每日免费项与星锚")
        runtime.diagnostic("curio_shop_entry", "未能打开奇物商城")
        return ModuleResult("每日免费项与星锚", "not_found", "未识别到「奇物商城」入口")

    claimed = 0
    anchors_bought = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        for tab in ("每日", "推荐", "礼包", "特惠", "兑换"):
            if runtime.stopped:
                break
            runtime.click_text((tab,), roi=(0, 0, 1280, 220), post_delay=0.6)
            if runtime.stopped:
                break
            claimed += runtime.ui.claim_visible_rewards(
                keywords=("免费领取", "免费", "0元", "礼帽魔术大转盘券"),
                max_clicks=4,
                forbid_keywords=("已领取", "已售罄", "已购买", "充值", "¥", "￥"),
            )

        if buy_anchors > 0 and not runtime.stopped:
            if runtime.click_text(("星锚", "流光电池"), post_delay=0.7) is not None:
                for _ in range(buy_anchors):
                    if runtime.stopped:
                        break
                    if runtime.find_text(("今日购买次数已用完", "已售罄", "已达上限")) is not None:
                        break
                    if runtime.stopped:
                        break
                    if runtime.click_text(("兑换", "购买", "确认", "确定"), post_delay=0.7) is None:
                        break
                    if runtime.stopped:
                        break
                    runtime.click_text(("确认", "确定"), post_delay=0.6)
                    if runtime.stopped:
                        break
                    runtime.ui.dismiss_popups(max_attempts=2)
                    anchors_bought += 1

    if runtime.stopped:
        return stopped_module_result("每日免费项与星锚")
    anchor_summary = f"，购入星锚 {anchors_bought} 次" if buy_anchors > 0 else ""
    return ModuleResult("每日免费项与星锚", "done", f"领取免费项 {claimed} 次{anchor_summary}")


def run_letter_box(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Claim all attachments in 飞件箱 (【一键领取】) and optionally 【删除已读】."""
    delete_read = bool(config.get("delete_read_mail", False))
    runtime.log("【飞件箱】检查飞件箱入口并执行一键领取……")
    if runtime.stopped:
        return stopped_module_result("飞件箱一键领取")

    opened = False
    if runtime.click_text(("飞件箱", "飞件", "邮箱"), post_delay=0.8) is not None:
        opened = True
    elif not runtime.stopped and runtime.find_text(("查看飞件箱", "打开飞件箱", "飞件箱")) is not None:
        runtime.press_key("interact", post_delay=0.9)
        opened = True

    if runtime.stopped:
        return stopped_module_result("飞件箱一键领取")
    if not opened:
        return ModuleResult(
            "飞件箱一键领取",
            "skipped",
            "当前画面未检测到飞件箱入口（请靠近家门口飞件箱或后续补充快捷入口模板）",
        )

    actions = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        if runtime.click_text(("一键领取", "全部领取"), post_delay=0.9) is not None:
            actions += 1
            if not runtime.stopped:
                runtime.ui.dismiss_popups(max_attempts=3)
        if delete_read and not runtime.stopped:
            if runtime.click_text(("删除已读",), post_delay=0.7) is not None:
                actions += 1
                if not runtime.stopped:
                    runtime.click_text(("确认", "确定"), post_delay=0.6)

    if runtime.stopped:
        return stopped_module_result("飞件箱一键领取")
    note = "并删除已读" if delete_read else ""
    return ModuleResult("飞件箱一键领取", "done", f"飞件箱处理完成{note}（操作 {actions} 次）")


def _load_t1_runners() -> dict[str, tuple[str, Callable[[Runtime, dict[str, Any]], ModuleResult]]]:
    from .t1_modules import (
        run_crop_market,
        run_footprint_router,
        run_galactic_bazaar,
        run_luca_tree_check,
        run_npc_daily_social,
        run_rebel_open_stone,
        run_scarecrow_delegation,
        run_star_express,
    )
    return {
        "star_express": ("星订单接单", run_star_express),
        "crop_market": ("今日菜市查价/出货", run_crop_market),
        "scarecrow_farm": ("守耕稻草人委托浇水", run_scarecrow_delegation),
        "galactic_bazaar": ("星空街市每日交游", run_galactic_bazaar),
        "footprint_router": ("每日足迹智能路由", run_footprint_router),
        "rebel_stone": ("热贝尔每日开石", run_rebel_open_stone),
        "npc_social": ("友邻日常互动", run_npc_daily_social),
        "luca_tree": ("露卡树浇灌检查", run_luca_tree_check),
    }


# Optimal execution order:
#   1) Clear login/VIP & sign-in + grab free wheel ticket/star anchors FIRST
#   2) Run T1 gameplay actions (scarecrow, StarExpress, Crop Market, Bazaar wheel/jelly, footprint router)
#   3) Optional T2 short interactions (Rebel open-stone, NPC chat/gift, Luca Tree irrigation)
#   4) Finish with MiniCorner + Letter Box + final Loomix Footprints reward sweep
DEFAULT_MODULE_ORDER: tuple[str, ...] = (
    "vip_card",
    "activity_center",
    "daily_shop",
    "scarecrow_farm",
    "star_express",
    "crop_market",
    "galactic_bazaar",
    "footprint_router",
    "rebel_stone",
    "npc_social",
    "luca_tree",
    "little_corner",
    "letter_box",
    "lemi_footprints",
)

MODULE_REGISTRY: dict[str, tuple[str, Callable[[Runtime, dict[str, Any]], ModuleResult]]] = {
    "vip_card": ("种星月卡", run_vip_card),
    "activity_center": ("活动中心签到", run_activity_center),
    "daily_shop": ("每日免费项与星锚", run_daily_shop_freebies),
    "little_corner": ("小街角浏览点赞", run_little_corner),
    "letter_box": ("飞件箱一键领取", run_letter_box),
    "lemi_footprints": ("络米足迹领奖", run_lemi_footprints),
    **_load_t1_runners(),
}
