from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from obsyc.agent.coastal_vision import (
    CoastalAdaptiveTracker,
    detect_ocean_side,
    extend_ocean_with_surf,
    segment_coastal_scene,
)
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.fishing_shared import _never_expired, pitch_to_top_down
from obsyc.agent.game_view import horizontal_scale_of
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation import controller as _nav_ctrl
from obsyc.agent.navigation.controller import ForegroundInput
from obsyc.agent.navigation.map_return import return_to_coast_via_map

from .host import CoastalPatrolHost
from .steering import _hs_kwargs, _tracker_px_per_deg_kwargs, _ocean_scan_ratio, _rewind_scan_steps
from .state import _COASTAL_MODE_CONFIG


def _scan_360_in_place(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    scan_sign: int,
    fallback_side: str,
    raised: bool = False,
    tracker: CoastalAdaptiveTracker,
    segment_fn: Callable[[Frame], tuple[Frame, Frame | None]] | None = None,
) -> tuple[str | None, bool, Frame | None]:
    """原地 360° 视觉找海（支持俯视弱海边锁定与多级递增抬头远望扫海，适配不同鼠标 DPI 并过滤顶部天空）。"""
    # 18 × 280 = 5040 px 水平总行程：即使在较低鼠标 DPI（~14 px/deg）下也能完整扫满 360°，
    # 避免低 DPI 电脑只转 2/3 圈留下盲区；高 DPI 电脑见海即早停，未早停时按精确像素步数原路回退。
    total_steps = 18
    step_dx = 280
    immediate_min = 0.08 if raised else 0.05
    sliver_min = 0.015
    total_up_dy = 0
    restored_pitch = False
    best_step = 0
    best_ratio = 0.0
    best_frame = None
    best_oc = None
    locked_early = False

    def _seg(frame: Frame) -> tuple[Frame, Frame | None]:
        if segment_fn is not None:
            return segment_fn(frame)
        return segment_coastal_scene(frame, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))

    def _eff_ocean(frame: Frame, oc: Frame, pr: Frame | None) -> Frame:
        if frame.ndim == 3 and oc.shape == frame.shape[:2]:
            return extend_ocean_with_surf(frame, oc, pier_mask=pr, **_hs_kwargs(horizontal_scale_of(runtime)))
        return oc

    def _align_side_on_ocean(frame: Frame, ocean_mask: Frame) -> tuple[str, Frame]:
        side = detect_ocean_side(frame, ocean_mask=ocean_mask)
        if side is not None:
            return (side, frame)
        # Ocean is centered directly ahead/behind: turn ~90 deg so deep water sits cleanly along our flank.
        for _ in range(3):
            if runtime.stopped:
                return (fallback_side, frame)
            _nav_ctrl.relative_camera(runtime.controller, -scan_sign * step_dx, 0)
            runtime.sleep(0.08)
        chk_f = runtime.capture()
        chk_oc, chk_pr = _seg(chk_f)
        chk_eff = _eff_ocean(chk_f, chk_oc, chk_pr)
        return (detect_ocean_side(chk_f, ocean_mask=chk_eff) or fallback_side, chk_f)

    def _restore_top_down_pitch() -> None:
        nonlocal restored_pitch
        if total_up_dy <= 0 or restored_pitch or runtime.stopped:
            return
        restore_steps = max(8, int(math.ceil((total_up_dy + 600) / 200.0)))
        pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=restore_steps, dy_step=200)
        restored_pitch = True

    try:
        # 俯视模式扫 1 级；抬头远望模式分 3 级递增抬头（-560 -> -1120 -> -1680 dy，并随已标定灵敏度自适应缩放），
        # 兼顾高 DPI（第 1 级即命中早停）与低 DPI（第 2/3 级抬到真正远望海平线视角），逐级提高顶部天空排除比例。
        if raised:
            px_per_deg = float(_tracker_px_per_deg_kwargs(tracker).get("px_per_deg", 8.0))
            pitch_scale = max(0.85, min(1.5, px_per_deg / 8.0))
            stage_up_dy = int(round(560.0 * pitch_scale))
            stage_specs = (
                (stage_up_dy, 0.32),
                (stage_up_dy, 0.40),
                (stage_up_dy, 0.45),
            )
        else:
            stage_specs = ((0, 0.0),)

        found_direction = False
        for up_dy, exclude_top in stage_specs:
            if runtime.stopped:
                return (None, False, None)
            rem_up = int(up_dy)
            while rem_up > 0:
                if runtime.stopped:
                    return (None, False, None)
                chunk = min(280, rem_up)
                _nav_ctrl.relative_camera(runtime.controller, 0, -chunk)
                total_up_dy += chunk
                rem_up -= chunk
                runtime.sleep(0.05)

            best_step = 0
            best_ratio = 0.0
            best_frame = None
            best_oc = None
            locked_early = False

            for step_idx in range(1, total_steps + 1):
                if runtime.stopped:
                    return (None, False, None)
                _nav_ctrl.relative_camera(runtime.controller, scan_sign * step_dx, 0)
                runtime.sleep(0.07)
                f = runtime.capture()
                oc, pr = _seg(f)
                eff_oc = _eff_ocean(f, oc, pr)
                oc_r = _ocean_scan_ratio(
                    f,
                    eff_oc,
                    exclude_top_frac=exclude_top,
                    filter_sky=raised,
                )
                if oc_r > best_ratio:
                    best_ratio = oc_r
                    best_step = step_idx
                    best_frame = f
                    best_oc = eff_oc
                if oc_r >= immediate_min:
                    locked_early = True
                    break

            if locked_early or (best_ratio >= sliver_min and best_frame is not None and best_oc is not None):
                found_direction = True
                break

        if not found_direction or best_frame is None or best_oc is None:
            return (None, False, None)

        if not locked_early:
            rewind_steps = _rewind_scan_steps(best_step, total_steps)
            for _ in range(rewind_steps):
                if runtime.stopped:
                    return (None, False, None)
                _nav_ctrl.relative_camera(runtime.controller, -scan_sign * step_dx, 0)
                runtime.sleep(0.04)

        if raised:
            if runtime.stopped:
                return (None, False, None)
            _restore_top_down_pitch()
            if runtime.stopped:
                return (None, False, None)
            self._walk_guarded(
                runtime,
                adapter,
                ("forward",),
                4.5,
                ocean_side=None,
                tracker=tracker,
                stop_on_ocean=True,
                stop_on_front_ocean=True,
            )
            if runtime.stopped:
                return (None, False, None)
            f2 = runtime.capture()
            oc2, pr2 = _seg(f2)
            eff2 = _eff_ocean(f2, oc2, pr2)
            if _ocean_scan_ratio(f2, eff2) >= 0.05:
                aligned_side, aligned_f = _align_side_on_ocean(f2, eff2)
                return (aligned_side, True, aligned_f)
            return (None, False, None)

        if locked_early and best_ratio >= 0.14:
            aligned_side, aligned_f = _align_side_on_ocean(best_frame, best_oc)
            return (aligned_side, True, aligned_f)

        # Distant ocean sliver (or 5%~14% edge strip): walk straight toward it before
        # resuming patrol so we don't resume marooned inland.
        self._walk_guarded(
            runtime,
            adapter,
            ("forward",),
            2.2 if locked_early else 2.8,
            ocean_side=None,
            tracker=tracker,
            stop_on_ocean=not locked_early,
            stop_on_front_ocean=True,
        )
        if runtime.stopped:
            return (None, False, None)
        f2 = runtime.capture()
        oc2, pr2 = _seg(f2)
        eff2 = _eff_ocean(f2, oc2, pr2)
        if _ocean_scan_ratio(f2, eff2) >= 0.05:
            aligned_side, aligned_f = _align_side_on_ocean(f2, eff2)
            return (aligned_side, True, aligned_f)
        if locked_early:
            aligned_side, aligned_f = _align_side_on_ocean(best_frame, best_oc)
            return (aligned_side, True, aligned_f)
        return (None, False, None)
    finally:
        _restore_top_down_pitch()


def _reacquire_lost_coast(
    self: CoastalPatrolHost,
    runtime: Runtime,
    adapter: ForegroundInput,
    last_ocean_side: str,
    *,
    desired_offset_px: float,
    tracker: CoastalAdaptiveTracker,
    allow_map_return: bool = True,
    pier_recovery: Callable[[], str | None] | None = None,
    stop_pending: Callable[[], bool] = _never_expired,
) -> tuple[str | None, bool]:
    """Recover when deep ocean completely leaves view (e.g., wide shoal or inland drift).

        1. First scans 360 deg in place (top-down peak-sliver + raised-horizon sweep with sky filter).
        2. If still not found, optionally queries M-map for direct outer-ocean bearing (no NPC tracking).
        3. After a failed map return, fishing can reset via the pier and recheck the coast.
           Without pier recovery, probes up to 4 bounded outward headings with motion-guarded walking and boulder
           sidestepping; returns `(None, False)` if all probes fail so patrol stops safely.
        """
    adapter.release()
    scan_sign = -1 if last_ocean_side == "left" else 1

    def _align_side_on_ocean(frame, ocean_mask) -> str:
        side = detect_ocean_side(frame, ocean_mask=ocean_mask)
        if side is not None:
            return side
        # Ocean is centered directly ahead/behind: turn ~90 deg away from last_ocean_side
        # so the deep water sits cleanly along our flank.
        for _ in range(3):
            if runtime.stopped:
                return last_ocean_side
            _nav_ctrl.relative_camera(runtime.controller, -scan_sign * 240, 0)
            runtime.sleep(0.08)
        chk_f = runtime.capture()
        chk_oc, _ = segment_coastal_scene(chk_f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)))
        return detect_ocean_side(chk_f, ocean_mask=chk_oc) or last_ocean_side

    # 1. Clean in-place 360-degree top-down camera scan first (with peak-sliver + surf lock).
    found_side, ok, _ = self._scan_360_in_place(
        runtime,
        adapter,
        scan_sign=scan_sign,
        fallback_side=last_ocean_side,
        raised=False,
        tracker=tracker,
    )
    if runtime.stopped or stop_pending():
        return (None, False)
    if ok:
        return (found_side, ok)

    # 1.2. If top-down view sees zero ocean (drifted inland), gently pitch up to a mid-horizon
    #      3rd-person view (filtering out top/sky) and sweep 360 deg to spot distant coastline.
    found_side, ok, _ = self._scan_360_in_place(
        runtime,
        adapter,
        scan_sign=scan_sign,
        fallback_side=last_ocean_side,
        raised=True,
        tracker=tracker,
    )
    if runtime.stopped or stop_pending():
        return (None, False)
    if ok:
        return (found_side, ok)

    # 1.5. 仅在巡逻中途确认过海岸（allow_map_return=True）且原地扫海无果时，复用大地图定位并追踪返海。
    if allow_map_return:
        map_side, map_ok, updated_name = return_to_coast_via_map(
            runtime,
            adapter,
            player_name=self._cached_player_name,
            segment_fn=lambda f: segment_coastal_scene(
                f, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )[0],
            label="海岸巡逻自动钓鱼",
            **_tracker_px_per_deg_kwargs(tracker),
        )
        if updated_name:
            self._cached_player_name = updated_name
        if runtime.stopped or stop_pending():
            return (None, False)
        if map_ok and map_side is not None:
            return (map_side, True)
        if pier_recovery is not None:
            side = pier_recovery()
            return (side, side is not None)

    # 2. Outward guarded escape probes (start toward last_ocean_side, then +90 deg each leg).
    for probe_idx in range(4):
        if runtime.stopped:
            return (None, False)
        # Rotate ~90 deg toward next candidate direction, watching for ocean on every yaw step.
        for _ in range(3):
            if runtime.stopped:
                return (None, False)
            _nav_ctrl.relative_camera(runtime.controller, scan_sign * 240, 0)
            runtime.sleep(0.08)
            f_turn = runtime.capture()
            oc_turn, _ = segment_coastal_scene(
                f_turn, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            if float(np.mean(oc_turn > 0)) >= 0.05:
                pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=220)
                return (_align_side_on_ocean(f_turn, oc_turn), True)

        walk_res = self._walk_guarded(
            runtime,
            adapter,
            ("forward",),
            2.2,
            ocean_side=None,
            tracker=tracker,
            stop_on_ocean=True,
        )
        if walk_res == "stopped" or runtime.stopped:
            return (None, False)
        if walk_res == "ocean":
            f_hit = runtime.capture()
            oc_hit, _ = segment_coastal_scene(
                f_hit, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
            )
            pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=220)
            return (_align_side_on_ocean(f_hit, oc_hit), True)
        if walk_res == "stalled":
            # Blocked by a boulder/tree/fence: immediately back off and sidestep around it.
            self._walk_guarded(
                runtime,
                adapter,
                ("backward",),
                0.55,
                ocean_side=None,
                tracker=tracker,
            )
            if runtime.stopped:
                return (None, False)
            strafe_key = "right" if probe_idx % 2 == 0 else "left"
            strafe_res = self._walk_guarded(
                runtime,
                adapter,
                (strafe_key,),
                0.85,
                ocean_side=None,
                tracker=tracker,
                stop_on_ocean=True,
            )
            if strafe_res == "stopped" or runtime.stopped:
                return (None, False)
            if strafe_res == "ocean":
                f_hit = runtime.capture()
                oc_hit, _ = segment_coastal_scene(
                    f_hit, tracker=tracker, **_hs_kwargs(horizontal_scale_of(runtime)),
                )
                pitch_to_top_down(runtime, adapter, _COASTAL_MODE_CONFIG, steps=6, dy_step=220)
                return (_align_side_on_ocean(f_hit, oc_hit), True)

    return (None, False)
