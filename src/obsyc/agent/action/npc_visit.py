"""Single-pass neighbor visits. A gift submission is never retried."""

from __future__ import annotations

from dataclasses import dataclass

from obsyc.custom_action import CustomAction

from obsyc.agent.action import npc_chat as chat
from obsyc.agent.action import visit_abilities as abilities
from obsyc.agent.action import visit_matrix as matrix
from obsyc.agent.action import visit_gifts as gifts
from obsyc.agent.action.visit_requests import accept_request as accept_request
from obsyc.agent.action.visit_controls import VisitRuntime, resolve_interruption as _pause_visit
from obsyc.agent.action.visit_dialogue import NeedsUser
from obsyc.agent.action.visit_exit import return_to_hud as _recover
from obsyc.agent.action.visit_overlay import RUN_ACTIONS, SUBMITTED_ACTIONS, VisitOverlay
from obsyc.agent.action.visit_inventory import give_gift, handbook_image
from obsyc.agent.action.visit_actions import _result_status, execute
from obsyc.agent.action.visit_navigation import _scan_neighbors, track_neighbor
from obsyc.agent.action.visit_plan import BATCH_TARGETS, Visit, _enabled_tasks, _prepare_visits, _visit_config, pending
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.file_io import RecordError
from obsyc.agent.navigation import beacon_nav as nav
from obsyc.agent.navigation import map_session as maps
from obsyc.agent.registration import agent_action
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.task_control import TaskStopped, task_time

EXCLUDED = matrix.EXCLUDED
# The request switch is shared by all visits, never stored in individual rows.
VISIT_LABELS = {"request": "委托", **matrix.TASKS, "invite": "邀请友邻同行"}


@dataclass(frozen=True)
class ActivityResult:
    # None means a map check or a manual report edit already settled the activity.
    status: str | None
    reason: str = ""
    keep_menu: bool = False

    @property
    def settled(self):
        return self.status in (None, "完成", "已接受", "已达上限")


def _track_neighbor(runtime, config, ledger, tasks=()):
    return track_neighbor(runtime, config, ledger, handbook_image, tasks)


def _visit(runtime, detector, navigator, visit, ledger, tasks):
    """Return whether it is safe to continue. Individual outcomes live in the ledger."""
    config = visit.config
    name = config.target_name
    clock = task_time.monotonic

    def new_conversation():
        nonlocal affinity_open
        # A fresh interaction may start with a story reply that looks like daily chat.
        affinity_open = False

    def nearby(*, seeking_chat=False):
        status = chat._try_open_nearby_dialogue(
            runtime, navigator, detector, config.target_candidates,
            wait_s=config.reacquire_wait_s, clock=clock,
            visit_config=config, seeking_chat=seeking_chat, on_interact=new_conversation,
            expected_nickname=visit.expected_nickname, call_name=visit.call_name,
        )

        if config.nav_mode == "nearby_only" and status == "not_found" and not runtime.stopped:
            raise NeedsUser(f"未确认「{name}」的互动提示，请靠近后重做")
        return status

    def record(key, status, reason, *, submitted=False):
        if ledger.record(name, key, status, reason, submitted=submitted):
            if key not in ("gift", "special") or status not in ("失败", "待核实"):
                runtime.log(f"【{name}】{VISIT_LABELS[key]} · {status} · {reason}")
        else:
            runtime.log(f"【{name}】{VISIT_LABELS[key]} · 已有当日记录，保留原状态")

    navigated = False
    menu_open = False
    affinity_open = False
    overlay = runtime.overlay if isinstance(runtime, VisitRuntime) else None

    if isinstance(runtime, VisitRuntime):
        runtime.visit_ledger = ledger

    def before_submit():
        nonlocal submitted
        if runtime.stopped or not ledger.valid():
            return False
        if submitted:
            return ledger.owns_submission(name, key)
        submitted = ledger.reserve(name, key)
        if submitted and overlay and not runtime.stopped:
            overlay.show(title, "提交中 · 不可重做", SUBMITTED_ACTIONS)
        return submitted and not runtime.stopped

    def attempt(key, remaining):
        nonlocal navigated
        def done_on_map():
            return key in ("chat", "gift") and ledger.result(name, key).get("status") == "完成"

        status = nearby(seeking_chat=key == "chat")
        if status == "not_found" and config.nav_mode == "manual":
            if not navigated:
                if overlay:
                    overlay.show(title, "正在地图上追踪友邻", RUN_ACTIONS)
                tracked = _track_neighbor(runtime, config, ledger, [key, *remaining])
                if done_on_map():
                    navigated = tracked
                    return ActivityResult(None)
                if not tracked:
                    raise NeedsUser("地图追踪失败，请手动靠近友邻后重做")
                navigated = True
            runtime.log(f"【{name}】请手动跑到友邻身边，出现目标互动提示后自动接手")
            if overlay:
                overlay.show(title, f"请手动走到{name}身边", RUN_ACTIONS)
            while status == "not_found" and not runtime.stopped and ledger.valid():
                status = nearby(seeking_chat=key == "chat")
            if overlay and not runtime.stopped:
                overlay.show(title, "执行中", RUN_ACTIONS)
        if status == "not_found" and config.nav_mode == "auto" and not navigated:
            navigated = True
            def track(rt, target_name, **kwargs):
                return _track_neighbor(rt, config, ledger, [key, *remaining])

            arrived = chat._track_and_navigate(runtime, navigator, track, config,
                                               canceler=nav.cancel_map_tracking)
            if done_on_map():
                navigated = arrived
                return ActivityResult(None)
            if arrived:
                status = nearby(seeking_chat=key == "chat")
        if runtime.stopped or not ledger.valid():
            return None
        # The map or a manual edit can settle the current or following activity
        # while walking. Never enter a task based only on the original plan.
        live = pending(visit, ledger, [key, *remaining])
        if not live or live[0] != key:
            return ActivityResult(None)
        if status != "in_dialogue":
            return ActivityResult("失败", "未进入目标对话")
        remaining = live[1:]
        if overlay and remaining:
            overlay.show(title, f"执行中 · 下一项 {VISIT_LABELS[remaining[0]]}", RUN_ACTIONS)
        value, reason, reuse = execute(
            runtime, detector, visit, ledger, clock, key, remaining, nearby=nearby,
            before_submit=before_submit, give_gift=give_gift, affinity_open=affinity_open,
        )
        result = value if key == "request" else _result_status(key, value, reason, submitted)
        if name == "热贝尔" and key == "special" and value:
            count = ledger.result(name, key).get("stone_count")
            if count is not None:
                result = "完成" if count == 3 else "部分完成" if count else "跳过"
        return ActivityResult(result, reason, keep_menu=reuse)

    for index, key in enumerate(tasks):
        title = f"{name} · {VISIT_LABELS[key]}"
        while True:
            if runtime.stopped or not ledger.valid():
                return False
            todo = pending(visit, ledger, tasks[index:])
            if not todo or todo[0] != key:
                break
            if key == "gift" and not visit.candidates:
                record(key, "跳过", "无匹配礼物")
                break
            submitted = False
            outcome = None
            problem = None
            safe = False
            if overlay:
                overlay.show(title, "执行中", RUN_ACTIONS)
            try:
                outcome = attempt(key, todo[1:])
                if outcome and not runtime.stopped and ledger.valid():
                    menu_open = outcome.keep_menu and bool(pending(visit, ledger, todo[1:]))
                    affinity_open = menu_open and key == "request" and outcome.status == "未刷新"
                    safe = menu_open or _recover(
                        runtime, detector, config, ledger=ledger, overlay=overlay, title=title,
                    )
                    failed = key in ("gift", "special") and outcome.status in ("失败", "待核实")
                    if not safe and not failed and overlay and not runtime.stopped and ledger.valid():
                        problem = NeedsUser("未能安全退出当前互动")
            except NeedsUser as exc:
                problem = exc
            except TaskStopped:
                if not isinstance(runtime, VisitRuntime) or not runtime.has_command:
                    raise
            # Poll once before retiring this panel, then disarm the pause input.
            stopped = runtime.stopped
            if overlay:
                overlay.show(title, "正在处理…" if stopped else "正在核对本项结果…")
            requested = runtime.take_command() if isinstance(runtime, VisitRuntime) else None
            # A real stop has no user decision to apply. An existing reservation
            # must remain pending, and a cancelled interaction is not a failure.
            if not ledger.valid() or (stopped and not requested):
                return False
            if requested or problem:
                # A late F6 may land while closing an otherwise successful chat.
                # Only an unsubmitted activity can still be retried.
                retrying = requested == "retry" and not submitted
                finished = bool(outcome and outcome.settled and not retrying)
                decision = _pause_visit(runtime, detector, ledger, title, problem,
                                        protected=submitted, recovery=finished, requested=requested, config=config)
                menu_open = affinity_open = False
                if runtime.stopped or not ledger.valid():
                    return False
                if decision == "retry" and not submitted and not finished:
                    navigated = False
                    continue
                if decision == "done":
                    status = "已接受" if key == "request" else "完成"
                    record(key, status, f"用户手动标记{status}", submitted=submitted)
                elif outcome and outcome.settled:
                    if outcome.status is not None:
                        record(key, outcome.status, outcome.reason, submitted=submitted)
                elif submitted:
                    record(key, "待核实", "操作可能已提交，不重复执行", submitted=True)
                else:
                    record(key, "失败", f"{problem or '手动暂停'}，已停止")
                if not decision:
                    return False
                break
            if outcome and outcome.status is not None:
                record(key, outcome.status, outcome.reason, submitted=submitted)
            if not safe:
                return False
            break
    # The user may have marked the next item complete after we kept a menu
    # open. Close it exactly once before the next neighbor gains control.
    return not menu_open or _recover(runtime, detector, config, ledger=ledger)


def _run_visits(runtime, detector, navigator, ledger, visits, *, batch):
    ledger.invitations.clear()
    ledger.gift_positions.clear()
    summary = {key: [] for key in VISIT_LABELS}
    rows = []
    issues = []
    safe = True
    needs_hud = batch
    for visit in visits:
        if runtime.stopped or not ledger.valid():
            safe = False
            break
        name = visit.config.target_name
        todo = pending(visit, ledger)
        if "gift" in todo and "chat" in todo and visit.candidates:
            runtime.log(f"【{name}】闲聊和送礼分别执行。闲聊失败时，确认安全退出后仍会尝试送礼。")
        if todo:
            # Every completed visit already verified the HUD before returning.
            try:
                safe = not needs_hud or visit.config.nav_mode == "nearby_only" or _recover(runtime, detector, visit.config, ledger=ledger)
            except NeedsUser as exc:
                safe = bool(_pause_visit(runtime, detector, ledger, name, exc, recovery=True, config=visit.config))
            if safe:
                safe = _visit(runtime, detector, navigator, visit, ledger, todo)
            needs_hud = False
        labels = []
        row = {}
        for key in visit.tasks:
            entry = ledger.result(name, key)
            result = entry.get("status", "未执行")
            display = result
            if name == "热贝尔" and key == "special" and "stone_count" in entry:
                display = f"完成 {entry['stone_count']} 次"
                if result in ("失败", "待核实"):
                    display += f" · {result}"
            row[key] = display if key in todo else f"{display}(今日记录)"
            if result in ("失败", "待核实", "跳过") and entry.get("reason"):
                row[key] += f"({entry['reason']})"
            summary[key].append(result)
            suffix = "（今日记录）" if key not in todo else ""
            if key in todo and key in ("gift", "special") and result in ("失败", "待核实"):
                issues.append(f"{name} · {VISIT_LABELS[key]} · {row[key]}")
            else:
                labels.append(f"{VISIT_LABELS[key]} {display}{suffix}")
        rows.append((name, row))
        if labels:
            runtime.log(f"【友邻任务】{name} · " + "，".join(labels))
        if not safe:
            runtime.log("【友邻任务】停止后续访问，请查看上一条任务记录")
            break
    for unvisited in visits[len(rows):]:
        row = {}
        for key in unvisited.tasks:
            status = ledger.result(unvisited.config.target_name, key).get("status")
            if status in matrix.BLOCKED:
                row[key] = f"{status}(今日记录)"
            else:
                status = row[key] = "未执行"
            summary[key].append(status)
        rows.append((unvisited.config.target_name, row))
    columns = [key for key in ("chat", "gift", "special", "request", "invite") if summary[key]]
    if columns:
        runtime.log("【友邻汇总】友邻 | " + " | ".join(VISIT_LABELS[k] for k in columns))
        for name, row in rows:
            runtime.log(f"【友邻汇总】{name} | " + " | ".join(row.get(k, "—") for k in columns))
    for key, states in summary.items():
        if states:
            counts = [f"{state} {states.count(state)}" for state in ("部分完成", "已达上限", "待核实", "失败", "跳过", "未刷新", "未执行")
                      if state in states]
            success = "已接受" if key == "request" else "完成"
            label = "已接受" if key == "request" else "已完成"
            detail = " · ".join([f"{label} {states.count(success)}/{len(states)}", *counts])
            runtime.log(f"【友邻任务】{VISIT_LABELS[key]} {detail}")
    if not any(summary.values()):
        runtime.log("【友邻任务】没有匹配的友邻或友邻能力")
    requests_only = not any(summary[k] for k in (*matrix.TASKS, "invite"))
    succeeded = any(
        result in ("完成", "部分完成", "已接受", "已达上限", "跳过") or (result == "未刷新" and requests_only)
        for key, states in summary.items() for result in states
    )


    incomplete = any(value in ("失败", "待核实", "未执行") for states in summary.values() for value in states)
    if not safe or runtime.stopped:
        outcome = "已中止"
    elif not succeeded:
        outcome = "失败" if incomplete else "无可执行任务"
    elif incomplete:
        outcome = "部分完成"
    else:
        outcome = "执行完毕"
    if issues:
        runtime.log("【友邻异常汇总】待核实项可能已消耗物品，请勿重复提交。\n" + "\n".join(issues))
    runtime.log(f"【友邻任务】{outcome}")
    # Keep the existing scheduler contract so one failure cannot cancel later routines.
    return safe and not runtime.stopped and succeeded


def run_with_controls(runtime: VisitRuntime, ledger, visits, *, batch):
    """Scope the panel, hotkeys and detector to one interactive visit run."""
    from obsyc.agent.shared.dialogue import DialogueDetector

    if runtime.stopped or not ledger.valid():
        return False
    detector = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale,
                                horizontal_scale_fn=lambda: runtime.capture_horizontal_scale)
    navigator = nav.BeaconNavigator(runtime)
    info = runtime.controller.info
    overlay = VisitOverlay(info.get("hwnd") if isinstance(info, dict) else None)
    try:
        if overlay.start():
            runtime.overlay = overlay
        else:
            runtime.log(f"【友邻任务】悬浮窗不可用，快捷键已停用。{overlay.error}")
        return _run_visits(runtime, detector, navigator, ledger, visits, batch=batch)
    finally:
        runtime.overlay = None
        overlay.close()


@agent_action("obsyc.npc_visit")
class NpcVisitAction(CustomAction):
    def run(self, context, argv):
        runtime = VisitRuntime(context, allow_background=False)
        try:
            params = dict(parse_custom_param(argv.custom_action_param), max_rounds=1)
            target = params.get("target_mode")
            ledger = matrix.Ledger()
            if target == "editor":
                raise ValueError("请在客户端的友邻任务设置中编辑友邻表格")
            if target == "sync_daily":
                verified = set()
                _scan_neighbors(runtime, ledger, verified=verified)
                missing = sorted(set(ledger.roster) - verified)
                runtime.log(f"【友邻日报】已核对 {len(verified)} 位" +
                            ("，未完整识别：" + "、".join(missing) if missing else ""))
                return (bool(verified) and not missing and not runtime.stopped and ledger.valid()
                        and chat._is_main_hud_safe(runtime, runtime.capture()))
            if target == "scan":
                names = _scan_neighbors(runtime, ledger)
                runtime.log(f"【友邻任务】已扫描 {len(names)} 位友邻，不执行互动")
                return bool(names) and not runtime.stopped and chat._is_main_hud_safe(runtime, runtime.capture())
            visits = _prepare_visits(runtime, ledger, params)
        except (TaskStopped, GameWindowClosed):
            raise
        except (ValueError, OSError, RecordError) as err:
            runtime.log(f"【友邻任务】{err}")
            return False

        return run_with_controls(runtime, ledger, visits, batch=target in BATCH_TARGETS)
