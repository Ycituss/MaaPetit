"""Find neighbors on the map, independently of their daily visit plan."""

import base64

import cv2
import numpy as np

from obsyc.agent.daily.catalog import KNOWN_RESIDENT_NAMES, resident_name_candidates
from obsyc.agent.game_view import click_natural, horizontal_scale_of
from obsyc.agent.navigation import map_session as maps
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action.visit_map_status import read_card, sync_card
from obsyc.agent.action import visit_matrix as matrix


def _scan_neighbors(runtime, ledger=None, *, verified=None):
    aliases = {}
    for name in KNOWN_RESIDENT_NAMES:
        candidates = resident_name_candidates(name)
        if not matrix.EXCLUDED.isdisjoint(candidates):
            continue
        for spelling in candidates:
            aliases.setdefault(chat._compact_text(spelling), matrix.canonical(name))
    targets = []
    portraits = {}
    if not maps.open_map(runtime):
        return []
    try:
        scale = horizontal_scale_of(runtime)
        tab = maps.switch_map_category_tab(runtime, "友邻", horizontal_scale=scale)
        if not tab.clicked or tab.detected_category not in (None, "友邻"):
            return []
        frame = runtime.capture()
        seen_pages = set()
        for page in range(maps.MAP_PORTRAIT_MAX_PAGES):
            occupied = [x for x in maps.portrait_centers(frame, scale)
                        if maps.slot_has_portrait(frame, x, horizontal_scale=scale)]
            page_names = []
            for x in occupied:
                if runtime.stopped or (verified is not None and ledger is not None and not ledger.valid()):
                    return []
                if not click_natural(runtime, x, maps.MAP_PORTRAIT_Y, post_delay=0.55):
                    continue
                frame = runtime.capture()
                card = read_card(runtime, frame, ledger.roster) if isinstance(ledger, matrix.Ledger) else None
                if verified is not None and ledger is not None and (not card or len(card[1]) < 2):
                    runtime.sleep(0.25)
                    frame = runtime.capture()
                    card = read_card(runtime, frame, ledger.roster) or card
                if card:
                    name, states = card
                    sync_card(runtime, ledger, card)
                    if verified is not None and len(states) == 2:
                        verified.add(name)
                else:
                    hits = runtime.ocr(frame=frame, roi=maps.MAP_SELECTED_NAME_ROI)
                    names = {name for h in hits if (name := aliases.get(chat._compact_text(h.text)))}
                    if len(names) != 1:
                        continue
                    name = names.pop()
                page_names.append(name)
                if name not in targets:
                    targets.append(name)
                    if ledger and 80 <= x and x * scale <= 1280 - 60 * scale:
                        avatar = ledger.portrait(frame, x, maps.MAP_PORTRAIT_Y, scale, chat._runtime_scales(runtime)[0])
                        if avatar:
                            portraits[name] = {"avatar": avatar}
            runtime.log(f"【友邻任务】第 {page+1} 页，累计识别 {len(targets)} 位")
            if ledger is not None and verified is not None and verified.issuperset(ledger.roster):
                break
            signature = tuple(page_names)
            if (runtime.stopped or page+1 == maps.MAP_PORTRAIT_MAX_PAGES
                    or not maps.portrait_bar_full(occupied, scale)
                    or (signature and signature in seen_pages)):
                break
            seen_pages.add(signature)
            frame, moved = maps._swipe_portrait_bar_next_page(runtime, frame, horizontal_scale=scale)
            if frame is None or not moved:
                break
    finally:
        if not runtime.stopped:
            maps.close_map_safe(runtime)
    if portraits and ledger and not runtime.stopped and ledger.valid():
        ledger.profiles(portraits)
    return targets


def _portrait_matcher(image, vs, hs):
    # Use the face center so transparent margins and selection rings do not
    # influence the score. Map portraits and handbook art differ in scale.
    refs = []
    for size in range(64, 117, 6):
        w, h = round(size * hs), round(size * vs)
        art = cv2.resize(image[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)
        refs.append(art[h//4:h-h//4, w//4:w-w//4])

    def match(frame, template, roi, *, threshold):
        best = None
        for ref in refs:
            hit = maps._default_match_template(frame, ref, roi, threshold=threshold)
            if hit and (best is None or hit[2] > best[2]):
                best = hit
        return best

    return match


def track_neighbor(runtime, config, ledger, handbook_image, tasks=()):
    """Match map portraits, with the selected card as the final identity check."""
    target = matrix.canonical(config.target_name)
    people = ledger.data.get("people", {})
    encoded = people.get(target, {}).get("avatar")
    vs, hs = chat._runtime_scales(runtime)
    template = None
    if encoded:
        try:
            img = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
            if img is not None and img.shape[:2] == (68, 68):
                # Exclude the selection ring. map_session applies horizontal scaling.
                template = cv2.resize(img[8:60, 8:60], (52, round(52 * vs)))
        except (ValueError, TypeError, cv2.error):
            runtime.log(f"【{target}】头像缓存不可用，重新识别地图名牌")

    def attempts(cached):
        if cached is not None:
            yield cached, None, "匹配已核验的地图头像"
        if target in ledger.roster:
            image = handbook_image(target)
            if image is not None:
                yield image[:, :, :3], _portrait_matcher(image, vs, hs), "匹配图鉴头像"
        yield None, None, "回退地图名牌识别"

    unnecessary = False
    open_failed = False

    def open_once(rt):
        # The shared opener already handles loading, dialogue and map-key retries.
        nonlocal open_failed
        open_failed = not maps.open_map(rt)
        return not open_failed

    def check_daily(frame):
        nonlocal unnecessary
        if isinstance(ledger, matrix.Ledger):
            card = read_card(runtime, frame, ledger.roster)
            if card and card[0] == target:
                sync_card(runtime, ledger, card)
                unnecessary = bool(tasks) and all(
                    ledger.result(target, task).get("status") in matrix.BLOCKED for task in tasks
                )
        return not unnecessary

    learned = {}
    def remember(frame, x, display):
        name = matrix.canonical(display)
        if name not in ledger.roster or name in learned:
            return
        avatar = ledger.portrait(frame, x, maps.MAP_PORTRAIT_Y, hs, vs)
        if avatar:
            learned[name] = {"avatar": avatar}

    try:
        for template, matcher, message in attempts(template):
            if runtime.stopped or not ledger.valid():
                return False
            runtime.log(f"【{target}】{message}")
            chat._clear_tracker_failure_reason(maps.start_map_tracking)
            tracked = maps.start_map_tracking(
                runtime, config.target_name, aliases=tuple(config.target_candidates), category="友邻",
                open_map_fn=open_once,
                npc_templates={config.target_name: target} if template is not None else None,
                load_bgr_fn=(lambda _: template) if template is not None else None,
                before_tracking=check_daily, on_portrait=remember, portrait_only=template is not None, match_template_fn=matcher,
            )
            if tracked or unnecessary or open_failed or template is None or runtime.stopped:
                break
            if chat._read_tracker_failure_reason(maps.start_map_tracking) in chat.MAP_OPEN_FAILED_REASONS:
                break
            runtime.sleep(0.6)
    except (TaskStopped, chat.GameWindowClosed):
        raise
    except chat.NavigationError as err:
        runtime.log(f"【{target}】地图追踪失败 · {err}")
        return False
    if learned and not runtime.stopped and ledger.valid():
        try:
            ledger.profiles(learned)
        except OSError as err:
            runtime.log(f"【{target}】头像缓存写入失败 · {err}")
    return tracked
