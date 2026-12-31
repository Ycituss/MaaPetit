"""Translate task options into ordered visits and filter daily results."""

from __future__ import annotations

from dataclasses import dataclass, replace

from obsyc.agent.action import visit_abilities as abilities
from obsyc.agent.action import visit_gifts as gifts
from obsyc.agent.action.visit_navigation import _scan_neighbors
from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_matrix as matrix

BATCH_TARGETS = ("all", "matrix", "inline")


@dataclass(frozen=True)
class Visit:
    config: chat.NpcChatConfig
    tasks: tuple[str, ...]
    strategy: str
    candidates: tuple[str, ...]
    expected_nickname: str = ""  # How the resident addresses the player.
    call_name: str = ""  # How the player addresses the resident.


def _enabled_tasks(params):
    invite = params.get("visit_invite") is True and params.get("target_mode") not in BATCH_TARGETS
    if not any("visit_" + key in params for key in matrix.TASKS):
        if invite and "visit_mode" not in params:
            return ()
        if "visit_mode" not in params and params.get("visit_accept_requests") is True:
            return ()
        legacy = params.get("visit_mode", "chat")
        if legacy not in ("chat", "gift", "both"):
            raise ValueError("未知友邻任务")
        return ("chat", "gift") if legacy == "both" else (legacy,)
    selected = tuple(k for k in matrix.TASKS if params.get("visit_" + k) is True)
    if not selected and not invite and params.get("visit_accept_requests") is not True:
        raise ValueError("请至少勾选一项友邻任务")
    return selected


def _visit_config(params):
    if params.get("nav_mode") == "manual":
        base = chat.parse_npc_chat_params(dict(params, nav_mode="auto"))
        return replace(base, nav_mode="manual")
    return chat.parse_npc_chat_params(params)


def _prepare_visits(runtime, ledger, params):
    """Freeze the current plan and gift choices before interacting with any neighbor."""
    target = params.get("target_mode")
    batch = target in BATCH_TARGETS
    base = _visit_config(params)
    if base.target_name in matrix.REMOVED:
        raise ValueError("该友邻已从访问名单移除")
    if target == "all" and base.nav_mode == "nearby_only":
        raise ValueError("扫描全部友邻需要打开地图，请选择自动定位或手动寻路")
    row_gifts = {}
    if target == "inline":
        plan, row_gifts = ledger.inline_plan(params)
    elif target == "matrix":
        # Compatibility for plans from the standalone editor only.
        plan = ledger.data["plan"]
        row_gifts = ledger.data.get("gifts", {})
        if not any(plan.values()):
            raise ValueError("友邻表格中没有勾选的任务")
    else:
        selected = _enabled_tasks(params)
        names = _scan_neighbors(runtime, ledger) if batch else [base.target_name]
        plan = dict.fromkeys(names, selected)

    nicknames = params.get("visit_nicknames") or {}
    call_names = params.get("visit_call_names") or {}
    for preferences in (nicknames, call_names):
        if not isinstance(preferences, dict) or not all(isinstance(v, str) for v in preferences.values()):
            raise ValueError("友邻称呼配置无效")
    visits = []
    for name, selected in plan.items():
        if batch and name in matrix.EXCLUDED:
            continue
        tasks = tuple(k for k in matrix.TASKS if k in selected and (
            k != "special" or matrix.canonical(name) in abilities.SPECIAL_STEPS
        ))
        if params.get("visit_accept_requests") is True and (tasks or target not in ("matrix", "inline")):
            tasks = ("request", *tasks)
        if not batch and params.get("visit_invite") is True:
            tasks = (*tasks, "invite")
        if not tasks:
            continue
        config = _visit_config(dict(params, target_mode=name, custom_name="")) if batch else base
        settings = row_gifts.get(name, {}) if target in ("matrix", "inline") else params
        candidates = tuple(gifts.gift_candidates(config, settings)) if "gift" in tasks else ()
        resident = ledger.roster.get(matrix.canonical(name)) if nicknames or call_names else None
        nickname = nicknames.get(resident.key, "").strip() if resident else ""
        call_name = call_names.get(resident.key, "").strip() if resident else ""
        visits.append(Visit(config, tasks, settings.get("gift_strategy", "budget"), candidates,
                            expected_nickname=nickname, call_name=call_name))
    return visits


def pending(visit, ledger, tasks=None):
    """Recheck only the unvisited suffix. A new record may remove work, never reorder it."""
    if isinstance(ledger, matrix.Ledger):
        ledger.refresh()
    name = visit.config.target_name
    candidates = visit.tasks if tasks is None else tasks
    todo = [key for key in candidates if ledger.result(name, key).get("status") not in matrix.BLOCKED]
    if (todo == ["request"] and len(visit.tasks) > 1
            and ledger.result(name, "request").get("status") == "未刷新"):
        return []
    return todo
