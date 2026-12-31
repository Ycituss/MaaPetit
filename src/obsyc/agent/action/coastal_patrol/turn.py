from __future__ import annotations

import numpy as np

from obsyc.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    analyze_coastline,
    detect_ocean_side,
    extend_ocean_with_surf,
    segment_coastal_scene,
    segment_open_ocean,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_shared import pitch_to_top_down
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.smooth_turn import SmoothTurnConfig, SmoothTurnServo
from obsyc.agent.task_control import task_time

from .host import CoastalPatrolHost
from .steering import (
    _hs_kwargs,
    _SMOOTH_TURN_BACKOFF_S,
    _DEFAULT_SMOOTH_TURN_CONFIG,
    _next_quick_stall_streak,
    _safe_release_binding,
    _ahead_corridor_water_ratio,
)
from .state import _COASTAL_MODE_CONFIG


def _backoff_before_smooth_turn(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    duration_s: float = _SMOOTH_TURN_BACKOFF_S,
    tracker: CoastalAdaptiveTracker,
) -> str:
    """平滑掉头前的带运动/停止守护短暂物理后退（长于 ~0.25s 转身动画），异常失焦时兜底安全松键。"""
    if runtime.stopped or duration_s <= 0.0:
        return "stopped" if runtime.stopped else "done"
    back_b = adapter.bindings.get("backward")
    try:
        return self._walk_guarded(
            runtime,
            adapter,
            ("backward",),
            float(duration_s),
            ocean_side=ocean_side,
            tracker=tracker,
        )
    except BaseException:
        # _walk_guarded 内部 _up() 在失焦/停止时可能因 check() 抛错，此处走 release_key 防止卡键。
        _safe_release_binding(adapter, back_b)
        raise


def _smooth_turn_around(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    old_ocean_side: str,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    close_to_rock: bool = False,
    label: str = "海岸尽头岩石",
    config: SmoothTurnConfig = _DEFAULT_SMOOTH_TURN_CONFIG,
    step_sleep_s: float = 0.035,
) -> tuple[str, bool]:
    """基于 `SmoothTurnServo` 的 S-curve 平滑 180° 转镜掉头，返回 `(new_side, ok)`。

        - 观测与压俯角复核均接入 `extend_ocean_with_surf`，适配晴天宽白浪海滩；
        - 压俯角复核严格校验海面像素/占比、`has_ahead_coast`、`inland_ocean_ratio < cfg.max_inland_ocean_ratio`
          与 `ahead_water <= cfg.max_ahead_water`，任一不足时显式清空目标方向并判失败；
        - 任何失败路径在返回 `(old_ocean_side, False)` 前均先调 `_unwind_yaw(runtime, sent_yaw_dx)`
          回正已转出的累计水平视角（`_unwind_yaw` 内部自动取负 `rem = -int(yaw_dx)`），
          避免回退 `_do_turnaround` 时带着歪角继续倒退和再转 180°。
        """
    self._last_smooth_turn_net_yaw_dx = 0
    if old_ocean_side not in ("left", "right") or runtime.stopped:
        return (old_ocean_side, False)
    cfg = config
    servo = SmoothTurnServo(old_ocean_side, config=cfg, close_to_rock=bool(close_to_rock))
    t0 = task_time.monotonic()
    final_reason = ""
    locked = False
    final_side: str | None = None
    sent_yaw_dx = 0
    succeeded = False
    adapter.release()

    def _send_yaw(dx_val: int) -> None:
        nonlocal sent_yaw_dx
        if dx_val != 0:
            # SmoothTurnServo already paces its own S-curve steps against a 4.8s wall-clock
            # deadline (`cfg.max_duration_s`); stacking humanized sub-stepping on top would
            # blow that budget and desync the servo's timing-based convergence logic.
            _nav_ctrl.relative_camera(runtime.controller, int(dx_val), 0, humanize=False)
            sent_yaw_dx += int(dx_val)
            self._last_smooth_turn_net_yaw_dx = sent_yaw_dx

    try:
        for _ in range(64):
            if runtime.stopped:
                return (old_ocean_side, False)
            if servo.stage == "backoff":
                b_step = servo.step(now=task_time.monotonic())
                if b_step.backoff_s > 0.0:
                    back_res = self._backoff_before_smooth_turn(
                        runtime,
                        adapter,
                        old_ocean_side,
                        duration_s=b_step.backoff_s,
                        tracker=tracker,
                    )
                    if back_res == "stopped" or runtime.stopped:
                        return (old_ocean_side, False)
                continue

            if servo.stage == "rollback":
                rb = servo.step(now=task_time.monotonic())
                final_reason = rb.reason
                if rb.action == "rollback" and rb.yaw_dx != 0:
                    _send_yaw(int(rb.yaw_dx))
                    runtime.sleep(step_sleep_s)
                    continue
                if rb.action == "locked":
                    locked = True
                    final_side = rb.target_side or servo.new_side
                break

            obs_side: str | None = None
            oc_px = 0
            ahead_w = 0.0
            inland_r = 0.0
            has_ahead = False
            err_x: float | None = None
            any_ahead: bool | None = None
            any_err: float | None = None

            if servo.progress_yaw_dx >= min(cfg.converge_start_dx, cfg.min_turn_dx):
                cur_f = runtime.capture()
                if cur_f.ndim == 3 and cur_f.size > 0:
                    raw_oc, pier_m = segment_coastal_scene(
                        cur_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
                    )
                    oc = extend_ocean_with_surf(
                        cur_f, raw_oc, pier_mask=pier_m, **_hs_kwargs(horizontal_scale_of(runtime)),
                    )
                    oc_px = int(np.count_nonzero(oc))
                    ahead_w = _ahead_corridor_water_ratio(oc)
                    if oc_px >= cfg.min_ocean_px:
                        obs_side = detect_ocean_side(cur_f, ocean_mask=oc)
                    c_tgt = analyze_coastline(
                        cur_f, servo.new_side, desired_offset_px=desired_offset_px, ocean_mask=oc
                    )
                    has_ahead = bool(c_tgt.has_ahead_coast)
                    err_x = c_tgt.steer_err_x
                    inland_r = float(c_tgt.inland_ocean_ratio)
                    if obs_side in ("left", "right") and obs_side != servo.new_side:
                        c_any = analyze_coastline(
                            cur_f, obs_side, desired_offset_px=desired_offset_px, ocean_mask=oc
                        )
                        any_ahead = bool(c_any.has_ahead_coast)
                        any_err = c_any.steer_err_x

            st = servo.step(
                now=task_time.monotonic(),
                obs_side=obs_side,
                oc_px=oc_px,
                has_ahead_coast=has_ahead,
                steer_err_x=err_x,
                ahead_w=ahead_w,
                inland_ocean_ratio=inland_r,
                any_has_ahead_coast=any_ahead,
                any_steer_err_x=any_err,
            )
            final_reason = st.reason
            if st.action in ("yaw", "rollback"):
                if st.yaw_dx != 0:
                    _send_yaw(int(st.yaw_dx))
                runtime.sleep(step_sleep_s)
                continue
            if st.action == "locked":
                locked = True
                final_side = st.target_side or servo.new_side
            break

        if runtime.stopped or not locked or final_side != servo.new_side or final_side == old_ocean_side:
            if not runtime.stopped and sent_yaw_dx != 0:
                runtime.log(
                    f"平滑掉头未锁定目标侧海面（reason={final_reason or 'unfinished'}，净转 {sent_yaw_dx:+d} dx），"
                        "先回正视角再回退常规掉头。",
                    detail=True,
                )
            return (old_ocean_side, False)

        # 压回最俯视后严格复核海面像素/占比、前向岸线与前向走廊水比，防止面向深海或 90° 湾口误报成功。
        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=2, dy_step=150)
        if runtime.stopped:
            return (old_ocean_side, False)
        post_side: str | None = None
        obs_chk: str | None = None
        post_ocean_px = 0
        post_ocean_ratio = 0.0
        post_has_ahead = False
        post_inland_ratio = 1.0
        post_ahead_water = 1.0
        inland_trim_sign = 1 if servo.new_side == "left" else -1
        for trim_try in range(4):
            chk_f = runtime.capture()
            if chk_f.ndim != 3 or chk_f.size == 0:
                break
            chk_raw, chk_pier = segment_coastal_scene(
                chk_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            chk_oc = extend_ocean_with_surf(
                chk_f, chk_raw, pier_mask=chk_pier, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            post_ocean_px = int(np.count_nonzero(chk_oc))
            post_ocean_ratio = float(post_ocean_px) / float(max(1, chk_oc.size))
            post_ahead_water = _ahead_corridor_water_ratio(chk_oc)
            if (
                post_ocean_px >= cfg.min_ocean_px
                and post_ocean_ratio >= float(cfg.min_verify_ocean_ratio)
            ):
                obs_chk = detect_ocean_side(chk_f, ocean_mask=chk_oc)
                if obs_chk == servo.new_side:
                    c_post = analyze_coastline(
                        chk_f,
                        servo.new_side,
                        desired_offset_px=desired_offset_px,
                        ocean_mask=chk_oc,
                    )
                    post_has_ahead = bool(c_post.has_ahead_coast)
                    post_inland_ratio = float(c_post.inland_ocean_ratio)
                    post_steer_err = c_post.steer_err_x
                    post_patrol_ratio = c_post.ocean_ratio
                    if (
                        post_has_ahead
                        and post_steer_err is not None
                        and abs(float(post_steer_err)) <= 215.0
                        and post_patrol_ratio >= 0.06
                        and post_inland_ratio < float(cfg.max_inland_ocean_ratio)
                        and post_ahead_water <= float(cfg.max_ahead_water)
                    ):
                        post_side = obs_chk
                        break
                    # Curved shoreline after pitch-down: ocean is already on `new_side`, only slightly
                    # angled seaward (`post_ahead_water > max`) or slightly off-lane (`|steer_err| > 215`).
                    # Trim up to 3 small steps in the true corrective direction via `_send_yaw` instead of
                    # aborting into a double turnaround!
                    if (
                        trim_try < 3
                        and (not runtime.stopped)
                        and post_patrol_ratio >= 0.06
                        and (
                            post_ahead_water > float(cfg.max_ahead_water)
                            or post_inland_ratio >= float(cfg.max_inland_ocean_ratio)
                            or (post_steer_err is not None and abs(float(post_steer_err)) > 215.0)
                            or (not post_has_ahead)
                        )
                    ):
                        if (
                            post_ahead_water > float(cfg.max_ahead_water)
                            or post_inland_ratio >= float(cfg.max_inland_ocean_ratio)
                        ):
                            trim_dx = inland_trim_sign * 120
                        elif post_steer_err is not None and abs(float(post_steer_err)) > 215.0:
                            trim_dx = 120 if float(post_steer_err) > 0.0 else -120
                        elif post_steer_err is not None and abs(float(post_steer_err)) > 80.0:
                            trim_dx = 120 if float(post_steer_err) > 0.0 else -120
                        else:
                            trim_dx = inland_trim_sign * 120
                        _send_yaw(trim_dx)
                        runtime.sleep(0.06)
                        continue
            break
        if post_side is None or post_side == old_ocean_side or post_side != servo.new_side:
            servo.invalidate_lock("post_pitch_verify_failed")
            runtime.log(
                f"平滑掉头压俯角复核未通过（post_side={post_side}，obs={obs_chk}，期望={servo.new_side}，"
                    f"海面 {post_ocean_px}px / {post_ocean_ratio * 100:.1f}%，"
                    f"前岸={post_has_ahead}，内陆海比={post_inland_ratio:.2f}，前廊水比={post_ahead_water:.2f}，"
                    f"净转 {sent_yaw_dx:+d} dx），先回正视角再交由常规掉头兜底。",
                detail=True,
            )
            return (old_ocean_side, False)
        final_side = post_side
        succeeded = True
    finally:
        if (not succeeded) and (not runtime.stopped) and sent_yaw_dx != 0:
            self._unwind_yaw(runtime, sent_yaw_dx)
        adapter.release()

    elapsed_s = max(0.0, task_time.monotonic() - t0)
    side_cn = "右侧" if final_side == "right" else "左侧"
    mode_cn = "平滑回拉" if final_reason.startswith("rollback") else "闭环锁定"
    runtime.log(
        f"识别{label}，已平滑掉头沿反方向继续巡逻"
            f"（{mode_cn}:{final_reason}，海面位于{side_cn}，净转 {sent_yaw_dx:+d} dx / {servo.step_count} 步，耗时 {elapsed_s:.2f}s）。"
    )
    return (final_side, True)


def _try_smooth_turn_with_streak(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    ocean_side: str,
    *,
    desired_offset_px: float,
    walk_time: float,
    last_turnaround_walk: float,
    quick_stall_streak: int,
    tracker: CoastalAdaptiveTracker,
    backoff_s: float = _SMOOTH_TURN_BACKOFF_S,
    label: str = "海岸尽头障碍",
    config: SmoothTurnConfig = _DEFAULT_SMOOTH_TURN_CONFIG,
) -> tuple[str, str, int]:
    """按 9s 连续卡阻规则分流平滑掉头与常规升级脱困，返回 `(outcome, new_side, next_streak)`。

        当 `next_streak >= 1` 时直接返回 `"fallback"` 跳过平滑掉头，由调用方以已更新的连击阶数
        交回 `_do_turnaround`（避免二次递增）；首次卡阻（`next_streak == 0`）先执行带运动/停止守护
        的短暂物理后退，再执行平滑掉头（`close_to_rock=False` 防止重复后退）。
        """
    next_streak = _next_quick_stall_streak(walk_time, last_turnaround_walk, quick_stall_streak)
    if next_streak >= 1:
        runtime.log(
            f"9s 内连续卡阻（第 {next_streak} 阶），跳过平滑掉头并直接升级常规脱困。",
            detail=True,
        )
        return ("fallback", ocean_side, next_streak)
    if backoff_s > 0.0:
        back_res = self._backoff_before_smooth_turn(
            runtime,
            adapter,
            ocean_side,
            duration_s=backoff_s,
            tracker=tracker,
        )
        if back_res == "stopped" or runtime.stopped:
            return ("stopped", ocean_side, next_streak)
    new_side, smooth_ok = self._smooth_turn_around(
        runtime,
        adapter,
        ocean_side,
        desired_offset_px=desired_offset_px,
        tracker=tracker,
        close_to_rock=False,
        label=label,
        config=config,
    )
    if runtime.stopped:
        return ("stopped", ocean_side, next_streak)
    if smooth_ok:
        return ("smooth_turned", new_side, next_streak)
    return ("fallback", ocean_side, next_streak)


def _turn_around(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    old_ocean_side: str,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    recovery_level: int = 0,
) -> str:
    """Back away from pier/end-of-beach obstacles and rotate ~180 deg onto the opposite coastline.

        Uses three planet-agnostic geometric safeguards:
        1. Escalating inland clearance (`recovery_level` 0 -> 1 -> 2+) to pull cleanly out of
           45-deg diagonal boulder wedges, 90-deg wooden pier L-corners, and concave rock coves.
        2. Sensitivity-invariant reverse-coastline lock requiring both low front-center ocean
           and dry inland half (`inland_ocean_ratio < 0.14`) plus hold-to-verify confirmation,
           preventing premature 65-110 deg stops caused by open ocean visible through transparent
           AirWalls or past pier decks.
        3. Best-heading rewind fallback if a full sweep finishes without strict lock so the
           camera never spins 360 deg back into the same dead end.
        """
    adapter.release()
    new_side = "right" if old_ocean_side == "left" else "left"
    inland_key = "right" if old_ocean_side == "left" else "left"
    # Turn toward the old ocean side (left when old ocean was on left, right when on right):
    # sweeps across open water until the opposite dry-inland / ocean-side orientation aligns.
    turn_sign = -1 if old_ocean_side == "left" else 1
    step_dx = 175

    if recovery_level <= 0:
        # Back straight out along the proven-clear arrival sand path first, then take a brief
        # collision- & sea-guarded inland sidestep so we clear pier/rock edges without ever
        # wedging into an inland cliff/snow-bank boulder crack.
        self._walk_guarded(
            runtime,
            adapter,
            ("backward",),
            0.95,
            ocean_side=old_ocean_side,
            tracker=tracker,
        )
        if not runtime.stopped:
            self._walk_guarded(
                runtime,
                adapter,
                (inland_key,),
                0.30,
                ocean_side=old_ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
                min_ocean_ratio=0.12,
            )
        min_steps = 4
    elif recovery_level == 1:
        # Re-stalled shortly after a turnaround (concave boulder cove / snow-cliff wedge):
        # retreat straight further along open sand first, then apply a guarded diagonal/inland
        # clearance that aborts immediately on rock contact or if the ocean leaves view.
        self._walk_guarded(
            runtime,
            adapter,
            ("backward",),
            1.10,
            ocean_side=old_ocean_side,
            tracker=tracker,
        )
        if not runtime.stopped:
            self._walk_guarded(
                runtime,
                adapter,
                ("backward", inland_key),
                0.55,
                ocean_side=old_ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
            )
        if not runtime.stopped:
            self._walk_guarded(
                runtime,
                adapter,
                (inland_key,),
                0.35,
                ocean_side=old_ocean_side,
                tracker=tracker,
                stop_if_ocean_lost=True,
            )
        min_steps = 4
    else:
        # Persistent corner lock / player furniture pocket: guarded diagonal retreat, turn ~80 deg
        # inland, guarded walk out (stopping immediately on rock collision or lost ocean), then
        # rotate back toward the reverse coast.
        back_res = self._walk_guarded(
            runtime,
            adapter,
            ("backward", inland_key),
            0.95,
            ocean_side=old_ocean_side,
            tracker=tracker,
            stop_if_ocean_lost=True,
        )
        if back_res == "stalled" and not runtime.stopped:
            self._walk_guarded(
                runtime,
                adapter,
                ("backward",),
                0.75,
                ocean_side=old_ocean_side,
                tracker=tracker,
            )
        for _ in range(4):
            if runtime.stopped:
                return new_side
            _nav_ctrl.relative_camera(runtime.controller, -turn_sign * step_dx, 0)
            runtime.sleep(0.075)
        if not runtime.stopped:
            self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                1.05,
                ocean_side=None,
                tracker=tracker,
                stop_if_ocean_lost=True,
            )
        for _ in range(3):
            if runtime.stopped:
                return new_side
            _nav_ctrl.relative_camera(runtime.controller, -turn_sign * step_dx, 0)
            runtime.sleep(0.075)
        min_steps = 1

    best_step: int | None = None
    best_score = float("inf")
    total_steps = 0
    locked = False
    max_steps = 18

    for step in range(1, max_steps + 1):
        if runtime.stopped:
            return new_side
        _nav_ctrl.relative_camera(runtime.controller, turn_sign * step_dx, 0)
        total_steps = step
        runtime.sleep(0.085)
        if step >= min_steps:
            frame = runtime.capture()
            ocean = segment_open_ocean(frame, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
            steer_ocean = extend_ocean_with_surf(frame, ocean, **_hs_kwargs(horizontal_scale_of(runtime)))
            coast = analyze_coastline(
                frame,
                new_side,
                desired_offset_px=desired_offset_px,
                ocean_mask=steer_ocean,
            )
            if coast.has_ahead_coast and coast.steer_err_x is not None:
                score = (
                    abs(coast.steer_err_x)
                    + 320.0 * max(0.0, coast.inland_ocean_ratio - 0.10)
                    + 260.0 * max(0.0, coast.front_ocean_ratio - 0.50)
                )
                if score < best_score:
                    best_score = score
                    best_step = step
                if (
                    abs(coast.steer_err_x) <= 165.0
                    and coast.front_ocean_ratio < 0.55
                    and coast.inland_ocean_ratio < 0.14
                ):
                    # Hold-to-verify on a fresh frame without sending another blind turn step.
                    runtime.sleep(0.06)
                    if runtime.stopped:
                        return new_side
                    frame2 = runtime.capture()
                    ocean2 = segment_open_ocean(frame2, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
                    steer_ocean2 = extend_ocean_with_surf(frame2, ocean2, **_hs_kwargs(horizontal_scale_of(runtime)))
                    coast2 = analyze_coastline(
                        frame2,
                        new_side,
                        desired_offset_px=desired_offset_px,
                        ocean_mask=steer_ocean2,
                    )
                    if (
                        coast2.has_ahead_coast
                        and coast2.steer_err_x is not None
                        and abs(coast2.steer_err_x) <= 185.0
                        and coast2.front_ocean_ratio < 0.58
                        and coast2.inland_ocean_ratio < 0.18
                    ):
                        locked = True
                        break

    if not locked and best_step is not None and best_step < total_steps:
        for _ in range(total_steps - best_step):
            if runtime.stopped:
                return new_side
            _nav_ctrl.relative_camera(runtime.controller, -turn_sign * step_dx, 0)
            runtime.sleep(0.06)

    self._last_turnaround_found_coast = bool(locked or best_step is not None)
    pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=3, dy_step=160)
    side_cn = "右侧" if new_side == "right" else "左侧"
    if not self._last_turnaround_found_coast:
        runtime.log("掉头环顾暂未看到深海，准备启动绕障寻海恢复。", detail=True)
    elif recovery_level > 0:
        runtime.log(f"检测到死角反复受阻，已升级脱困并掉头沿反方向继续巡逻（海面位于{side_cn}）。")
    else:
        runtime.log(f"检测到海岸尽头或障碍，已掉头沿反方向继续巡逻（海面位于{side_cn}）。")
    return new_side
