"""T1 high-value effort-saving daily modules for 《星布谷地》(Petit Planet).

Focuses on daily must-dos identified from beta feedback + ed.obb ground truth:
  1. StarDash (星订单) — local order acceptance & rating claim
  2. Today's Greenmarket (今日菜市) — 14-crop price inspection & threshold selling
  3. Scarecrow Delegation (守耕稻草人) — one-click YunGuo auto-watering & garden check
  4. Galactic Bazaar (星空街市每日交游) — arrival, solo daily tasks & free Fortune Wheel
  5. Footprints Mission Router (络米足迹智能路由) — classify today's 4 tasks (A/B/C/D) & auto-dispatch
"""
from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from obsyc.agent.zh_text import normalize_zh_ocr, normalize_zh_recipe_name
from .catalog import (
    CROP_MARKET_CROPS,
    CROP_MARKET_DAILY_LIMIT,
    CROP_MARKET_PRICE_RESET_HOURS,
    ModuleResult,
    NPC_GIFT_PREFERENCES,
    REBEL_OPEN_STONE_DAILY_LIMIT,
    STAR_EXPRESS_DAILY_LOCAL_LIMIT,
    STAR_EXPRESS_NPCS,
    classify_daily_mission,
    route_for_daily_mission,
    stopped_module_result,
)
from .clock import DAILY_RESET_HOUR, server_now
from .runtime import OCRHit, Runtime
from .ui import ensure_main_hud_on_exit

_PERCENT_RE = re.compile(r"([+-]?\d{2,3})\s*%")


def _extract_ratio_near_crop(hits: Sequence[OCRHit], crop_name: str) -> int | None:
    """Find percentage price ratio (e.g., '180%' or '+60%' -> 160%) near a crop label."""
    crop_hit = next((h for h in hits if crop_name in normalize_zh_recipe_name(h.text)), None)
    if crop_hit is None:
        return None
    # First check inline percentage inside the same OCR line.
    inline = _PERCENT_RE.search(crop_hit.text)
    if inline:
        val = int(inline.group(1))
        return 100 + val if crop_hit.text[inline.start()] in "+-" else val
    # Otherwise look for the closest percentage hit on the same horizontal band.
    cx, cy = crop_hit.center
    best_dist = 999999
    best_pct: int | None = None
    for h in hits:
        if h is crop_hit:
            continue
        m = _PERCENT_RE.search(h.text)
        if not m:
            continue
        hx, hy = h.center
        if abs(hy - cy) > 75:
            continue
        dist = abs(hx - cx) + abs(hy - cy) * 2
        if dist < best_dist:
            best_dist = dist
            raw = int(m.group(1))
            best_pct = 100 + raw if h.text[m.start()] in "+-" else raw
    return best_pct


def _try_map_teleport(runtime: Runtime, targets: tuple[str, ...]) -> bool:
    """Open map and attempt to teleport to one of the named landmarks."""
    if runtime.stopped:
        return False
    if not runtime.ui.open_phone_app("map", extra_aliases=("地图",)):
        if runtime.stopped:
            return False
        runtime.press_key("map", post_delay=0.9)
    if runtime.stopped:
        return False
    hit = runtime.click_text(targets, post_delay=0.8)
    if hit is None:
        if not runtime.stopped:
            runtime.ui.close_page(1)
        return False
    if runtime.stopped:
        return False
    confirm = runtime.click_text(("传送", "前往", "出发", "确认", "确定"), post_delay=2.5)
    if confirm is not None:
        if not runtime.stopped:
            runtime.ui.dismiss_popups(max_attempts=2)
        return not runtime.stopped
    if not runtime.stopped:
        runtime.ui.close_page(1)
    return False


def run_star_express(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Open 星订单, claim previous delivery ratings, and accept eligible local orders."""
    max_orders = max(1, min(STAR_EXPRESS_DAILY_LOCAL_LIMIT, int(config.get("star_express_max_orders", 3))))
    include_universe = bool(config.get("star_express_include_universe", False))
    runtime.log(f"【星订单】打开星订单，检查配送评价与本星可接订单（上限 {max_orders} 单）……")
    if runtime.stopped:
        return stopped_module_result("星订单接单")

    if not runtime.ui.open_phone_app("star_express", extra_aliases=("星订单",)):
        if runtime.stopped:
            return stopped_module_result("星订单接单")
        runtime.diagnostic("star_express_entry", "未能打开星订单 App")
        return ModuleResult("星订单接单", "not_found", "未识别到「星订单」入口")

    accepted = 0
    claimed = 0
    detected_npcs: list[str] = []

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        # Claim any pending daily rating or rider level-up rewards first.
        claimed += runtime.ui.claim_visible_rewards(
            keywords=("领取", "一键领取", "查看评价", "确认"),
            max_clicks=3,
            forbid_keywords=("刷新", "放弃", "取消", "购买"),
        )
        if runtime.stopped:
            return stopped_module_result("星订单接单")

        # Ensure we are on 本星订单 tab by default (safer & zero StarSea travel required).
        if not include_universe:
            runtime.click_text(("本星订单", "本星"), roi=(0, 0, 1280, 200), post_delay=0.6)
            if runtime.stopped:
                return stopped_module_result("星订单接单")

        frame = runtime.capture()
        hits = runtime.ocr(frame=frame)
        if runtime.stopped:
            return stopped_module_result("星订单接单")
        norm_texts = [normalize_zh_ocr(h.text) for h in hits]
        if any("今日接单次数已达上限" in t or "已全部送达" in t for t in norm_texts):
            return ModuleResult("星订单接单", "done", "今日星订单已达接单上限或全部送达")

        for npc in STAR_EXPRESS_NPCS:
            if any(npc in t for t in norm_texts):
                detected_npcs.append(npc)

        # Accept deliverable / available orders up to configured cap.
        for _ in range(max_orders):
            if runtime.stopped:
                break
            hit = runtime.click_text(
                ("立即配送", "开始配送", "接单", "接取订单", "接取"),
                roi=(120, 140, 1080, 540),
                post_delay=0.8,
            )
            if hit is None:
                break
            accepted += 1
            if runtime.stopped:
                break
            runtime.ui.dismiss_popups(max_attempts=2)
            if runtime.stopped:
                break
            # Re-check whether daily limit is reached.
            if runtime.find_text(("今日接单次数已达上限", "已达上限")) is not None:
                break

    if runtime.stopped:
        return stopped_module_result("星订单接单")
    npc_note = f"，涉及友邻：{'、'.join(detected_npcs[:4])}" if detected_npcs else ""
    summary = f"领取评价/奖励 {claimed} 次，接取星订单 {accepted} 单{npc_note}"
    return ModuleResult("星订单接单", "done", summary)


def run_crop_market(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Inspect Today's Greenmarket prices (14 official crops) and sell only if ratio >= threshold."""
    min_ratio = int(config.get("crop_market_min_ratio", 0))
    now_hour = server_now().hour
    window_label = (
        "晚市(20:00后)" if now_hour < DAILY_RESET_HOUR or now_hour >= CROP_MARKET_PRICE_RESET_HOURS[1]
        else "午市(12:00后)" if now_hour >= CROP_MARKET_PRICE_RESET_HOURS[0]
        else "早市(06:00后)"
    )
    mode_text = "仅查价不卖出" if min_ratio <= 0 else f"涨价 ≥ {min_ratio}% 时出货"
    runtime.log(f"【今日菜市】当前时段 {window_label}，策略：{mode_text}（每日上限 {CROP_MARKET_DAILY_LIMIT}）……")
    if runtime.stopped:
        return stopped_module_result("今日菜市查价/出货")

    # Try opening Today's Greenmarket directly if already nearby, otherwise teleport via Map.
    market_labels = ("今日菜市", "菜市")
    opened = runtime.click_text(market_labels, post_delay=0.8) is not None
    if not opened and not runtime.stopped:
        if _try_map_teleport(runtime, ("格连商店", "今日菜市", "格连")):
            if not runtime.stopped and runtime.find_text(("格连", "菜市", "交谈", "对话")) is not None:
                runtime.press_key("interact", post_delay=0.9)
            if not runtime.stopped:
                opened = runtime.click_text(market_labels, post_delay=0.8) is not None

    if runtime.stopped:
        return stopped_module_result("今日菜市查价/出货")
    if not opened:
        return ModuleResult(
            "今日菜市查价/出货",
            "skipped",
            "未能进入今日菜市界面（请先位于格连商店附近或开服后补充传送点模板）",
        )

    observed_prices: list[str] = []
    sold_count = 0

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        frame = runtime.capture()
        hits = runtime.ocr(frame=frame)
        if runtime.stopped:
            return stopped_module_result("今日菜市查价/出货")
        if any(
            "已达到今日售卖上限" in normalize_zh_ocr(h.text)
            or "收购次数已达上限" in normalize_zh_ocr(h.text)
            for h in hits
        ):
            return ModuleResult("今日菜市查价/出货", "done", "今日菜市收购次数已达上限")

        for crop_name in CROP_MARKET_CROPS:
            if runtime.stopped:
                break
            ratio = _extract_ratio_near_crop(hits, crop_name)
            if ratio is None:
                continue
            observed_prices.append(f"{crop_name}:{ratio}%")
            if min_ratio > 0 and ratio >= min_ratio:
                crop_hit = next(
                    (h for h in hits if crop_name in normalize_zh_recipe_name(h.text)),
                    None,
                )
                if crop_hit is not None:
                    runtime.click_box(crop_hit.box, post_delay=0.6)
                elif runtime.click_text((crop_name,), post_delay=0.6) is None:
                    continue
                if runtime.stopped:
                    break
                if runtime.click_text(("全部出售", "一键出售", "出售", "卖出"), post_delay=0.7) is not None:
                    if runtime.stopped:
                        break
                    runtime.click_text(("确认", "确定"), post_delay=0.6)
                    if runtime.stopped:
                        break
                    runtime.ui.dismiss_popups(max_attempts=2)
                    sold_count += 1

    if runtime.stopped:
        return stopped_module_result("今日菜市查价/出货")
    price_brief = "、".join(observed_prices[:6]) if observed_prices else "未识别到具体涨跌幅数字"
    runtime.log(f"【今日菜市】价格采样：{price_brief}", detail=True)
    summary = f"{window_label}识别 {len(observed_prices)} 种作物报价，阈值出货 {sold_count} 次"
    return ModuleResult("今日菜市查价/出货", "done", summary)


def run_scarecrow_delegation(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Use 守耕稻草人 / 作物园管理 to delegate YunGuo auto-watering and check harvest."""
    del config
    runtime.log("【守耕稻草人】检查稻草人田地管理面板与云果委托浇水……")
    if runtime.stopped:
        return stopped_module_result("守耕稻草人委托浇水")

    opened = False
    if runtime.find_text(("守耕稻草人", "田地管理", "作物园管理", "稻草人")) is not None:
        if runtime.stopped:
            return stopped_module_result("守耕稻草人委托浇水")
        if runtime.click_text(("田地管理", "作物园管理"), post_delay=0.8) is not None:
            opened = True
        elif not runtime.stopped:
            runtime.press_key("interact", post_delay=0.9)
            opened = True

    if runtime.stopped:
        return stopped_module_result("守耕稻草人委托浇水")
    if not opened:
        return ModuleResult(
            "守耕稻草人委托浇水",
            "skipped",
            "当前画面未检测到守耕稻草人交互提示（请站在田边稻草人附近或开服后补充家园定位）",
        )

    actions = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        # Delegate watering to YunGuo (云果) or claim harvest box.
        for target_kw in (
            ("邀请云果", "请云果帮忙", "委托浇水", "一键浇水", "协助浇水"),
            ("启用作物园",),
            ("一键收获", "收取", "领取"),
        ):
            if runtime.stopped:
                break
            if runtime.click_text(target_kw, post_delay=0.8) is not None:
                actions += 1
                if runtime.stopped:
                    break
                runtime.click_text(("确认", "确定"), post_delay=0.6)
                if runtime.stopped:
                    break
                runtime.ui.dismiss_popups(max_attempts=2)

    if runtime.stopped:
        return stopped_module_result("守耕稻草人委托浇水")
    return ModuleResult("守耕稻草人委托浇水", "done", f"稻草人面板处理完成（操作 {actions} 次）")


def run_galactic_bazaar(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Teleport to 星空街市 (completes id=1), claim 每日交游 rewards, and optionally spin free wheel."""
    auto_chat = bool(config.get("bazaar_auto_chat", False))
    runtime.log("【星空街市】前往星空街市，完成落地签到与每日交游检查……")
    if runtime.stopped:
        return stopped_module_result("星空街市每日交游")

    arrived = runtime.find_text(("星空街市", "每日交游", "街乐果冻")) is not None
    if not arrived and not runtime.stopped:
        arrived = _try_map_teleport(runtime, ("星空街市", "街市"))

    if runtime.stopped:
        return stopped_module_result("星空街市每日交游")
    if not arrived:
        return ModuleResult(
            "星空街市每日交游",
            "skipped",
            "未能通过地图传送至星空街市（请确认地图已解锁星空街市或检查地图键位）",
        )

    actions = 1  # Arrival itself satisfies BMarketTaskCfg id=1 (抵达星空街市).
    claimed = 0

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        runtime.ui.dismiss_popups(max_attempts=2)

        # Open 每日交游 bulletin if HUD button is visible & claim completed Jelly rewards.
        if not runtime.stopped and runtime.click_text(("每日交游", "公告栏"), post_delay=0.8) is not None:
            if not runtime.stopped:
                claimed += runtime.ui.claim_visible_rewards(
                    keywords=("一键领取", "全部领取", "领取"),
                    max_clicks=6,
                    forbid_keywords=("已领取", "前往", "购买"),
                )
            if not runtime.stopped:
                runtime.ui.close_page(1)

        # Check if XiWei's Fortune Wheel interaction is directly available.
        if not runtime.stopped and runtime.click_text(("礼帽魔术大转盘", "星空转转盘", "转转盘"), post_delay=0.9) is not None:
            if not runtime.stopped and runtime.click_text(("免费", "转一次", "开始", "抽奖"), post_delay=1.5) is not None:
                actions += 1
                if not runtime.stopped:
                    runtime.ui.dismiss_popups(max_attempts=3)
            if not runtime.stopped:
                runtime.ui.close_page(1)

        # Optional: send one quick emote/chat line for id=304/305 if explicitly enabled.
        if auto_chat and not runtime.stopped:
            runtime.press_key("chat", post_delay=0.6)
            if not runtime.stopped and runtime.click_text(("我在", "打招呼", "发送"), post_delay=0.6) is not None:
                actions += 1
            if not runtime.stopped:
                runtime.ui.close_page(1)

        # Final sweep of 每日交游 rewards after actions.
        if not runtime.stopped and runtime.click_text(("每日交游", "公告栏"), post_delay=0.8) is not None:
            if not runtime.stopped:
                claimed += runtime.ui.claim_visible_rewards(max_clicks=6)
            if not runtime.stopped:
                runtime.ui.close_page(1)

    if runtime.stopped:
        return stopped_module_result("星空街市每日交游")
    summary = f"已抵达星空街市并执行交游检查（动作 {actions} 次，领取街乐果冻奖励 {claimed} 次）"
    return ModuleResult("星空街市每日交游", "done", summary)


def _perform_quick_photo(runtime: Runtime) -> bool:
    """Complete A-tier daily mission 摄影达人 (id=12073): open camera, take 1 photo, exit."""
    if runtime.stopped:
        return False
    if not runtime.ui.open_phone_app("camera", extra_aliases=("相机",)):
        if runtime.stopped:
            return False
        runtime.press_key("camera", post_delay=0.8)
    if runtime.stopped:
        return False
    runtime.sleep(0.5)
    if runtime.stopped:
        return False
    # Trigger shutter via OCR button or Space key.
    if runtime.click_text(("拍照", "拍摄", "快门"), post_delay=0.9) is None and not runtime.stopped:
        runtime.press_key("skip", post_delay=0.9)
    if runtime.stopped:
        return False
    runtime.ui.dismiss_popups(max_attempts=2)
    if runtime.stopped:
        return False
    runtime.ui.ensure_main_hud(max_escapes=4)
    return not runtime.stopped


def run_footprint_router(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Inspect today's 4 rotating daily footprint missions, dispatch auto-completable ones, and claim."""
    del config
    runtime.log("【络米足迹路由】扫描今日 4 个每日足迹轮替任务并自动分发可执行项……")
    if runtime.stopped:
        return stopped_module_result("每日足迹智能路由")
    if not runtime.ui.open_phone_app("lemi_footprints", extra_aliases=("络米足迹", "每日足迹")):
        if runtime.stopped:
            return stopped_module_result("每日足迹智能路由")
        return ModuleResult("每日足迹智能路由", "not_found", "未识别到「络米足迹」入口")

    detected: list[tuple[str, str, str | None]] = []
    dispatched: list[str] = []
    skipped_d: list[str] = []

    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        hits = runtime.ocr()
        seen_titles: set[str] = set()
        for hit in hits:
            tier = classify_daily_mission(hit.text)
            if tier is None or hit.text in seen_titles:
                continue
            seen_titles.add(hit.text)
            route = route_for_daily_mission(hit.text)
            detected.append((hit.text, tier, route))
            if tier == "D":
                skipped_d.append(hit.text)

    if runtime.stopped:
        return stopped_module_result("每日足迹智能路由")
    if detected:
        brief = "、".join(f"{title}[{tier}]" for title, tier, _ in detected)
        runtime.log(f"【络米足迹路由】今日识别到任务：{brief}")
    if skipped_d:
        runtime.log(f"【络米足迹路由】D 级开放大世界随机任务已跳过（建议手动或后续 M4 处理）：{'、'.join(skipped_d)}", detail=True)

    # Execute immediate lightweight A-tier handlers discovered on today's board.
    for title, _tier, route in detected:
        if runtime.stopped:
            break
        if route == "quick_photo" and "quick_photo" not in dispatched:
            runtime.log(f"【络米足迹路由】自动执行 A 级任务「{title}」……")
            if _perform_quick_photo(runtime):
                dispatched.append("quick_photo")

    if runtime.stopped:
        return stopped_module_result("每日足迹智能路由")

    # Return to LeMiAchievePage to claim newly completed rewards & 1500/3500/5000 ring chests.
    claimed = 0
    if dispatched and runtime.ui.open_phone_app("lemi_footprints", extra_aliases=("络米足迹", "每日足迹")):
        with ensure_main_hud_on_exit(runtime, max_escapes=4):
            if not runtime.stopped:
                claimed += runtime.ui.claim_visible_rewards(max_clicks=6)

    if runtime.stopped:
        return stopped_module_result("每日足迹智能路由")
    summary = f"识别任务 {len(detected)} 项，自动分发 {len(dispatched)} 项，跳过 D 级 {len(skipped_d)} 项，补领奖励 {claimed} 次"
    return ModuleResult("每日足迹智能路由", "done", summary)


def run_rebel_open_stone(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Open up to 3 daily stones with 热贝尔 (requires friendship lv.4; skips unlimited guess-stone)."""
    del config
    runtime.log(f"【热贝尔开石】尝试前往热贝尔处执行每日开石（每日上限 {REBEL_OPEN_STONE_DAILY_LIMIT} 块）……")
    if runtime.stopped:
        return stopped_module_result("热贝尔每日开石")

    near_rebel = runtime.find_text(("热贝尔", "开石", "猜石")) is not None
    if not near_rebel and not runtime.stopped:
        if _try_map_teleport(runtime, ("热贝尔的家", "热贝尔家", "热贝尔")):
            if not runtime.stopped:
                runtime.press_key("interact", post_delay=0.9)
            if not runtime.stopped:
                near_rebel = runtime.find_text(("开石", "热贝尔", "聊一聊")) is not None

    if runtime.stopped:
        return stopped_module_result("热贝尔每日开石")
    if not near_rebel:
        return ModuleResult(
            "热贝尔每日开石",
            "skipped",
            "未检测到热贝尔交互界面（请靠近热贝尔或在地图解锁热贝尔家后再试）",
        )

    opened_count = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        for _ in range(REBEL_OPEN_STONE_DAILY_LIMIT):
            if runtime.stopped:
                break
            if runtime.find_text(("今日可开石次数", "已达上限", "明天再来")) is not None:
                if runtime.stopped:
                    break
                if runtime.find_text(("0/3", "已达上限", "明天再来")) is not None:
                    break
            if runtime.stopped:
                break
            if runtime.click_text(("开石", "开始开石"), post_delay=0.9) is None:
                break
            if runtime.stopped:
                break
            # Confirm stone selection if a confirmation dialog appears.
            runtime.click_text(("确认", "确定", "打开"), post_delay=1.0)
            if runtime.stopped:
                break
            runtime.ui.dismiss_popups(max_attempts=3)
            opened_count += 1

    if runtime.stopped:
        return stopped_module_result("热贝尔每日开石")
    return ModuleResult("热贝尔每日开石", "done", f"完成热贝尔开石 {opened_count} 次")


def run_npc_daily_social(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Chat with nearby resident and optionally send a safe gift avoiding disliked tags."""
    allow_gift = bool(config.get("npc_gift_enabled", False))
    runtime.log("【友邻日常】检查附近友邻闲聊与避雷送礼……")
    if runtime.stopped:
        return stopped_module_result("友邻日常互动")

    frame = runtime.capture()
    hits = runtime.ocr(frame=frame)
    norm_texts = [normalize_zh_ocr(h.text) for h in hits]
    current_npc = next((name for name in NPC_GIFT_PREFERENCES if any(name in t for t in norm_texts)), None)
    chat_available = any(any(kw in t for kw in ("聊一聊", "闲聊", "交谈", "送礼", "赠礼")) for t in norm_texts)

    if runtime.stopped:
        return stopped_module_result("友邻日常互动")
    if not chat_available and current_npc is None:
        return ModuleResult(
            "友邻日常互动",
            "skipped",
            "当前画面未处于友邻交互界面（可靠近友邻后运行或开服后补充友邻巡游路线）",
        )

    actions = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        if runtime.click_text(("聊一聊", "闲聊"), post_delay=0.9) is not None:
            actions += 1
            if not runtime.stopped:
                runtime.ui.dismiss_popups(max_attempts=5)

        if allow_gift and not runtime.stopped:
            if runtime.click_text(("送礼", "赠礼", "赠送礼物"), post_delay=0.8) is not None:
                if not runtime.stopped and runtime.find_text(("今日送礼次数已达上限", "已达上限")) is None:
                    prefs = NPC_GIFT_PREFERENCES.get(current_npc or "", {"like": (), "dislike": ()})
                    liked = prefs.get("like", ())
                    disliked = prefs.get("dislike", ())
                    chosen = runtime.click_text(liked, post_delay=0.6) if (liked and not runtime.stopped) else None
                    if (
                        not runtime.stopped
                        and chosen is not None
                        and not any(bad in normalize_zh_ocr(chosen.text) for bad in disliked)
                    ):
                        if runtime.click_text(("赠送", "送出", "确认", "确定"), post_delay=0.8) is not None:
                            actions += 1
                            if not runtime.stopped:
                                runtime.ui.dismiss_popups(max_attempts=3)

    if runtime.stopped:
        return stopped_module_result("友邻日常互动")
    who = current_npc or "当前友邻"
    return ModuleResult("友邻日常互动", "done", f"已完成与「{who}」的日常互动（操作 {actions} 次）")


def run_luca_tree_check(runtime: Runtime, config: dict[str, Any]) -> ModuleResult:
    """Check if 露卡树 watering prompt is available and irrigate once."""
    del config
    runtime.log("【露卡树】检查露卡瓶与露卡树浇灌提示……")
    if runtime.stopped:
        return stopped_module_result("露卡树浇灌检查")

    if runtime.find_text(("浇灌露卡树", "露卡树", "浇灌")) is None:
        if runtime.stopped:
            return stopped_module_result("露卡树浇灌检查")
        return ModuleResult(
            "露卡树浇灌检查",
            "skipped",
            "当前画面未检测到露卡树浇灌提示（可站在星球中心露卡树附近或开服后补充定点传送）",
        )

    actions = 0
    with ensure_main_hud_on_exit(runtime, max_escapes=4):
        if runtime.click_text(("浇灌露卡树", "浇灌"), post_delay=1.2) is None and not runtime.stopped:
            runtime.press_key("interact", post_delay=1.2)
        if runtime.stopped:
            return stopped_module_result("露卡树浇灌检查")
        if runtime.find_text(("无法升级露卡树", "不足", "没有露卡")) is not None:
            if not runtime.stopped:
                runtime.ui.dismiss_popups(max_attempts=2)
            if runtime.stopped:
                return stopped_module_result("露卡树浇灌检查")
            return ModuleResult("露卡树浇灌检查", "done", "露卡瓶尚未攒满，本次无需浇灌")
        actions += 1
        if not runtime.stopped:
            runtime.ui.dismiss_popups(max_attempts=4)

    if runtime.stopped:
        return stopped_module_result("露卡树浇灌检查")
    return ModuleResult("露卡树浇灌检查", "done", f"已尝试浇灌露卡树（操作 {actions} 次）")

