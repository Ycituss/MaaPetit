"""Cooking exploration: recipe result."""
from obsyc.agent.cooking.text import CookingText
from .action.recipe_hint import JA_DISPLAY_NAMES, JA_RECIPE_OCR_ALIASES, recipe_key


def skip_cutscene(rt, vision, frame):
    if rt.stopped or not vision.detect_skip(frame) or vision.detect_cook_button(frame):
        return False
    # Another cooking helper can dismiss the cutscene between frames.
    current = rt.capture()
    return bool(not rt.stopped and vision.detect_skip(current) and not vision.detect_cook_button(current)
                and rt.press_key(0x1B, post_delay=.2))


def result_page(vision, frame, texts, name):
    """Recognize only screens shown after a confirmed cooking click."""
    reward = vision.detect_reward(frame)
    if reward:
        return "获得物品", reward.click_point, False
    # The skill-up notice overlays the catalog and may leave the old cook
    # button detectable behind it. Require its exact title and footer first.
    if (recipe_key("料理スキルアップ") in texts(frame, (530, 246, 220, 42))
            and recipe_key("空白部分を押して続ける") in texts(frame, (530, 654, 220, 44))):
        return "料理スキルアップ", (640, 676), False
    if vision.detect_cook_button(frame) or vision.detect_explore_button(frame):
        return None
    heading = texts(frame, (28, 26, 190, 65))
    if "探索成功" in heading:
        title = "".join(texts(frame, (129, 156, 309, 47)))
        return "探索成功", (970, 420), recipe_key(name) == title
    if "料理成功" in heading and "料理探求" in texts(frame, (129, 135, 105, 25)):
        # Japanese result shows the same dedicated exploration banner, then
        # the localized title. Require the expected recipe, never only success.
        title = recipe_key("".join(texts(frame, (129, 157, 325, 45))))
        return "料理成功", (970, 420), recipe_key(name) == title
    message = recipe_key("".join(texts(frame, (352, 539, 575, 50))))
    # The game places 了 either before or after the dish name.
    if message.startswith("第一次做出"):
        dish = recipe_key(name)
        if dish and message in (f"第一次做出了{dish}", f"第一次做出{dish}了"):
            return "首次制作", (640, 610), True
        return "非预期料理", (640, 610), False
    # OCR may include the next description line in a taller crop. Match only
    # a complete, exact first-craft sentence, optionally split into spans.
    # Evaluate both proven crops rather than concatenating description text.
    dish = JA_DISPLAY_NAMES.get(name)
    variants = ([dish] + [alias for alias, canonical in JA_RECIPE_OCR_ALIASES.items()
                         if canonical == name]) if dish else []
    expected = {text for variant in variants for text in (
        recipe_key(f"初めて{variant}を作った"),
        recipe_key("初めて") + recipe_key(variant) + recipe_key("を作った"),
    )}
    saw_first = False
    for roi in ((350, 527, 580, 45), (320, 504, 640, 57)):
        lines = texts(frame, roi)
        if not lines or not lines[0].startswith(recipe_key("初めて")):
            continue
        saw_first = True
        sentence = ""
        for line in lines:
            sentence += line
            if sentence in expected:
                return "初回制作", (640, 610), True
            # Do not extend a mismatched sentence into the description.
            if not any(target.startswith(sentence) for target in expected):
                break
    if saw_first:
        return "初回制作", (640, 610), False
    # Both the title and the continue prompt must appear together. This fallback
    # is only used while settling a confirmed cooking submission.
    if (recipe_key("アイテムゲット") in texts(frame, (510, 146, 260, 48))
            and recipe_key("画面を押して続ける") in texts(frame, (530, 630, 220, 48))):
        return "アイテムゲット", (640, 658), False
    return None


class RejectedIngredient(Exception):
    """The game explicitly declined the submission without cooking."""


def rejected_ingredient(message, appliance, plan):
    item, separator, tail = message.partition("无法放入")
    if separator and tail.startswith(appliance) and item in {name for _, name in plan}:
        return item
    return None


def finish_cooking(rt, vision, name, texts, show, returned, free, *, allow_rare=False,
                   check_rejection=None, t=CookingText()):
    sent_escape = verified = confirmed_rare = False
    clicks = {}
    last = -10
    mismatches = 0
    mismatch_page = None
    for step in range(70):
        if rt.stopped:
            return False
        frame = rt.capture()
        warning = vision.detect_high_quality_warning(frame)
        if warning:
            if not allow_rare or confirmed_rare or clicks:
                rt.log("未授权自动确认高品质消耗或提示异常，已停止。")
                return False
            fresh = vision.detect_high_quality_warning(rt.capture())
            if not fresh:
                continue
            if rt.stopped or fresh.confirm_point != warning.confirm_point or not rt.click(*fresh.confirm_point):
                return False
            confirmed_rare = True
            rt.log("已核实槽位符合食材品质上限，确认高品质制作。")
            continue
        if check_rejection and not clicks and not sent_escape and vision.detect_cook_button(frame):
            rejected = check_rejection(frame)
            if rejected:
                raise RejectedIngredient(rejected)
        if not clicks and not sent_escape and skip_cutscene(rt, vision, frame):
            sent_escape = True
            rt.log("已按 Esc 跳过制作动画。")
            continue
        page = result_page(vision, frame, texts, name)
        if page:
            label, point, matched = page
            is_reward = label in ("获得物品", "アイテムゲット")
            is_verified_level_up = (label == "料理スキルアップ" and verified
                                    and any(reward_label in clicks for reward_label in ("获得物品", "アイテムゲット")))
            if not matched and not is_verified_level_up and (not is_reward or (label == "アイテムゲット" and not verified)):
                # The success heading can precede the dish title after skipping.
                # Wait for fresh frames without clicking or submitting again.
                mismatches = mismatches + 1 if mismatch_page == label else 1
                mismatch_page = label
                if mismatches >= 5:
                    rt.log(f"结算页面「{label}」复核仍未确认「{name}」，停止制作。")
                    return False
                if mismatches == 1:
                    show(f"{t(name)} · {t('正在复核结算菜名')}")
                    rt.log("结算菜名尚未匹配，等待画面稳定后复核。")
                rt.sleep(.3)
                continue
            mismatches = 0
            if clicks.get(label, 0) < 3 and (label not in clicks or step - last >= 4):
                # Recheck before clicking in case the resident cooking helper advanced it.
                fresh = rt.capture()
                if (not rt.stopped and not vision.detect_high_quality_warning(fresh)
                        and result_page(vision, fresh, texts, name) == page):
                    verified |= matched
                    show(f"{t(name)} · {t(label)}\n{t('正在自动继续')}")
                    if rt.click(*point):
                        rt.log(f"已点击「{label}」继续。")
                        clicks[label] = clicks.get(label, 0) + 1
                        last = step
        elif returned(frame) and (not free or verified or clicks or sent_escape):
            if free and not verified:
                if not any(label in clicks for label in ("获得物品", "アイテムゲット")):
                    rt.sleep(.3)
                    continue
                rt.log("已领取产物，未确认新解锁。")
                return "unverified"
            rt.log(f"已验证制作结果：{name}")
            return True
        rt.sleep(.3)
    rt.log("本次已发出一次制作指令，未确认结算完成。")
    return False
