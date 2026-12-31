"""Handle the optional request branch of a neighbor visit, never the quest itself."""

from __future__ import annotations

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_menu
from obsyc.agent.action.visit_controls import click_verified

# These actions can appear when a quest is already active or the normal menu
# has returned. They are not replies to the offer, even in the top position.
_HAND_IN = ("交付", "上交", "提交", "递交", "交任务", "完成委托", "完成任务", "领取奖励", "交给你", "带来了")
_OTHER_MENU = ("聚餐", "推荐穿搭", "好运猜猜石", "兑换玩偶", "买帽子", "星海交通问答")


def _first_reply(state):
    """Never promote a lower reply when OCR missed the first button."""
    if not state.pills:
        return None
    first = min(state.pills, key=lambda box: (box[1], box[0]))
    return next((item for item in state.choices if item.is_pill and item.box == first), None)


def _normal_menu(text):
    return (chat._is_submenu_text(text) or chat._is_chat_text(text)
            or chat._matches_any(text, _OTHER_MENU)
            or visit_menu._entry_matches(text, visit_menu.GIFT_KEYWORDS)
            or any(visit_menu._entry_matches(text, words) for words in visit_menu.ABILITY_KEYWORDS.values()))


def accept_request(runtime, detector, config, clock, reserve, valid, *, expected="", call_name="", enter_affinity=False):
    """Return dialogue status, detail and whether the ordinary menu can be reused."""
    deadline = clock() + 40
    entered = False
    replies = 0
    last_choices = ()
    name = config.target_name

    def interrupted(reason):
        return ("待核实" if entered else "失败", reason, False)

    def ended(in_menu):
        if not replies:
            return "待核实", "接取对话结束，未识别到接取回复", in_menu
        return "已接受", f"接取对话结束，已选择 {replies} 次首项，未核实任务列表", in_menu

    while not runtime.stopped and clock() < deadline:
        frame = runtime.capture()
        # Once the request itself has begun, the first reply is the configured acceptance step.
        frame, state, waited = chat._visit_frame(
            runtime, detector, frame, None if entered else config, clock, reply_names=(expected, call_name),
        )
        deadline += waited
        if not state.in_dialogue:
            if chat._is_main_hud_safe(runtime, frame):
                # A greeting can end before the friendship menu ever appears.
                return ended(False) if entered else (None, "开场对话结束，未看到好感入口", False)
            runtime.sleep(chat.POLL_INTERVAL_S)
            continue

        if runtime.stopped or not valid():
            return interrupted("访问已停止或账号、游戏日已变化")
        if visit_menu._stale_frame(runtime):
            continue
        if state.waiting_dots:
            runtime.sleep(chat.WAITING_DOTS_SLEEP_S)
            continue
        if not state.choices:
            if chat._plain_dialogue(state):
                last_choices = ()
                chat._advance_bubble(runtime, state)
            else:
                runtime.sleep(chat.POLL_INTERVAL_S)
            continue

        speaker, _ = chat._check_dialogue_speaker(runtime, frame, config.target_candidates)
        if speaker == "other":
            return interrupted("对话对象不匹配")
        if runtime.stopped or visit_menu._stale_frame(runtime):
            continue
        keys = tuple(chat._reply_key(item.text) for item in state.choices)
        if not entered:
            # Only the parent menu can prove a request is available or absent.
            # A greeting, a chat reply and the inner activity menu cannot.
            parents = [item for item in state.choices
                       if chat.visit_dialogue.label(item.text) in visit_menu._VISIT_SUBMENU]
            if not parents:
                if len(keys) < len(state.pills) or chat.REQUEST_OFFER in keys:
                    runtime.sleep(chat.POLL_INTERVAL_S)
                    continue
                # A story can also contain a chat-like reply. Keep the configured
                # reply policy unless other actions identify the activity menu.
                inside = visit_menu._affinity_menu(state)
                if visit_menu._visit_menu(state, allow_chat=inside or visit_menu._visit_exit_choice(state) is not None):
                    if keys == last_choices and inside:
                        return None, "已在互动菜单内，未核对委托", True
                    last_choices = keys
                    runtime.sleep(chat.POLL_INTERVAL_S)
                    continue
                # The opening bubble may finish animating after the visit runner
                # hands off to the request step. A naming prompt is not the menu.
                if speaker != "match":
                    raise chat.visit_dialogue.NeedsUser("无法核实开场对话的友邻")
                if keys == last_choices:
                    runtime.sleep(chat.POLL_INTERVAL_S)
                    continue
                reply, reason = state.reply or chat.visit_dialogue.choose_reply(
                    runtime, frame, config, state.choices, expected, call_name=call_name,
                )
                if runtime.stopped or not valid():
                    return interrupted("未能确认开场对话操作")
                clicked = click_verified(runtime, reply.box, post_delay=chat.CHOICE_CLICK_DELAY_S)
                if clicked is None:
                    continue
                if not clicked:
                    return interrupted("未能确认开场对话操作")
                runtime.log(f"【{name}】{reason}")
                last_choices = keys
                continue
            if speaker != "match" or len(parents) != 1:
                return interrupted("未能确认委托对象或唯一好感入口")
            # Compare positions on this frame, independent of OCR result order.
            top = parents[0].box[1]
            above = [item for item in state.choices if chat._box_center(item.box)[1] < top]
            read_boxes = {item.box for item in above if item.is_pill}
            if any(chat._box_center(box)[1] < top and box not in read_boxes for box in state.pills):
                # An unread button above the anchor might be the offer.
                runtime.sleep(chat.POLL_INTERVAL_S)
                continue
            offers = [item for item in above if chat._reply_key(item.text) == chat.REQUEST_OFFER]
            if not offers:
                if enter_affinity and valid() and not runtime.stopped:
                    clicked = click_verified(runtime, parents[0].box, post_delay=chat.CHOICE_CLICK_DELAY_S)
                    if clicked is None:
                        continue
                    if not clicked:
                        return "未刷新", "未确认好感入口点击，下一项重新核对菜单", False
                    runtime.log(f"【{name}】今日委托未刷新，直接进入好感菜单")
                    return "未刷新", "好感入口上方没有委托入口", True
                return "未刷新", "好感入口上方没有委托入口", not enter_affinity
            if len(offers) != 1:
                return interrupted("未能确认唯一委托入口")
            choice = offers[0]
            if not reserve():
                return interrupted("已有接取记录或访问已停止")
        else:
            # Do not double click a fading menu or start a second request.
            if replies and chat.REQUEST_OFFER in keys:
                return ended(True)
            if keys == last_choices or chat.REQUEST_OFFER in keys:
                runtime.sleep(chat.POLL_INTERVAL_S)
                continue
            if any(_normal_menu(text) for text in keys):
                return ended(True)
            chat.visit_dialogue.check_minigame(state.choices)
            choice = _first_reply(state)
            if choice is None:
                runtime.sleep(chat.POLL_INTERVAL_S)
                continue
            text = chat._reply_key(choice.text)
            if (not text or chat._is_exit_text(text) or chat._is_input_trigger_reply(text)
                    or chat._matches_any(text, _HAND_IN)
                    or chat._is_skip_text(text.replace("委托", "").replace("帮忙", ""))):
                return interrupted("首项为退出、交付或其他功能，已停止接取")
        if runtime.stopped:
            return interrupted("未确认点击，已停止接取")
        clicked = click_verified(runtime, choice.box, post_delay=chat.CHOICE_CLICK_DELAY_S)
        if clicked is None:
            continue
        if not clicked:
            return interrupted("未确认点击，已停止接取")
        if entered:
            replies += 1
        else:
            entered = True
            runtime.log(f"【{name}】选择「{chat.REQUEST_OFFER}？」")
        last_choices = keys

    return interrupted("接取已停止或超时")
