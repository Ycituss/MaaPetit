"""Cross-device, reference-free third-person camera pitch controller.

Combines Scheme 1 (visual optical-flow stillness, sensitivity scaling, lower-zone polarity verification,
and collision guard) with Scheme 2 (dual-limit fixed-step span normalization):

1. **Visual Limit Detection & Adaptive Fixed Step (Scheme 1)**:
   - Drives to physical pitch limits using unsigned frame-to-frame motion (`|dy_720|` from forward-backward
     Lucas-Kanade optical flow with dual-band `phaseCorrelate` & `pixel_mad` fallback).
   - Auto-scales a single machine-specific fixed `step_dy` so high-DPI and low-DPI devices both sweep the
     full pitch range in ~10–20 crisp steps while neutralizing Windows mouse acceleration nonlinearity.
   - Verifies Y-axis polarity using the **lower ground zone (`y in [0.52, 0.86]`)** across the full sweep,
     preventing upper-screen foreground tree canopies (whose orbital parallax moves *opposite* to distant
     background) from ever falsely triggering Y-axis inversion.
2. **Scene-Independent Dual-Limit Step Normalization (Scheme 2)**:
   - Parameterizes pitch as `u = step_pos / full_steps in [0.0, 1.0]` (`0.0` = max top-down, `1.0` = max
     look-up), with sub-step fractional interpolation on the final limit-contact step.
   - Because `full_steps` is measured live between the game engine's two hardware-invariant pitch limits
     using fixed `step_dy`, any target `u` lands on the **exact same camera pitch angle** across different
     devices, mouse sensitivities, and scenes (open meadow, dense forest canopy, night, day, or blank wall),
     for both re-anchored moves (`reanchor=True`) and direct relative hops (`reanchor=False`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Literal

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import ForegroundInput, relative_camera


@dataclass(frozen=True)
class PitchControlConfig:
    """Tuning parameters for hybrid visual-limit + fixed-step pitch control."""

    # Nominal vertical FOV (deg) used to report approximate angular span from 720p vertical flow.
    nominal_fov_y_deg: float = 50.0
    # Target 720p vertical background shift per fixed mouse step on mid-range motion.
    target_step_flow_px: float = 34.0
    min_step_dy: int = 16
    max_step_dy: int = 220
    default_step_dy: int = 120
    min_fine_dy: int = 6
    # Wait after each relative mouse move before capturing the next frame.
    step_settle_s: float = 0.055
    # Background shift threshold (720p px) below which the camera is considered at a physical limit.
    stop_flow_px: float = 2.0
    stop_confirm_steps: int = 2
    # Minimum 720p vertical shift to accept an active motion measurement.
    motion_detect_px: float = 2.5
    # Below this confidence, treat optical flow as unreliable and fall back to pixel_mad / Scheme 2.
    min_flow_confidence: float = 0.25
    # Safety cap on steps for any single limit drive or sweep.
    max_limit_steps: int = 60
    # Lower-zone net negative flow threshold (720p px) required to confirm inverted Y-axis.
    invert_y_min_neg_flow_px: float = 35.0
    # Minimum effective steps for a valid calibration.
    min_full_steps: float = 1.5
    # Below this step count AND low flow span, suspect camera-boom collision cut off the upper limit.
    boom_collision_min_steps: float = 3.5
    boom_collision_min_deg: float = 12.0


@dataclass(frozen=True)
class PitchFlowSample:
    """Frame-to-frame vertical background motion measurement (720p normalized pixels)."""

    dy_720: float  # > 0: background moved DOWN on screen (camera pitched UP toward u=1.0).
    dx_720: float
    confidence: float  # [0.0, 1.0]
    method: Literal["lk", "phase", "none"]
    inliers: int
    mad_720: float
    pixel_mad: float
    bg_std: float = 0.0


@dataclass(frozen=True)
class PitchSweepSample:
    """Single step recorded during the `u = 0.0 -> 1.0` calibration sweep."""

    step_index: int
    mouse_dy: int
    dy_720: float
    lower_dy_720: float
    cum_flow_px: float
    cum_angle_deg: float
    cum_steps: float
    confidence: float
    lower_confidence: float
    method: str
    at_limit: bool = False


@dataclass(frozen=True)
class PitchCalibration:
    """Per-session cross-device pitch calibration from Scheme 1 + Scheme 2 sweep."""

    mouse_down_sign: int  # +1: +dy pitches down toward u=0.0; -1: inverted Y-axis.
    step_dy: int
    full_steps: float
    full_flow_px: float
    full_angle_deg: float
    lower_net_flow_px: float
    flow_per_step_px: float
    profile_u: tuple[float, ...]
    profile_flow: tuple[float, ...]
    profile_steps: tuple[float, ...]
    bottom_drive_steps: int
    top_sweep_steps: int
    boom_collision_suspected: bool
    probe_dv_720: float
    sweep_samples: tuple[PitchSweepSample, ...] = ()

    def target_steps_for_u(self, u: float) -> float:
        """Convert normalized pitch `u in [0.0, 1.0]` to target fixed-step coordinate from `u = 0.0`."""
        clamped = max(0.0, min(1.0, float(u)))
        return clamped * self.full_steps

    def target_flow_for_u(self, u: float) -> float:
        """Interpolate expected 720p cumulative flow at step-normalized `u in [0.0, 1.0]`."""
        clamped = max(0.0, min(1.0, float(u)))
        if len(self.profile_u) >= 2 and len(self.profile_u) == len(self.profile_flow):
            return float(np.interp(clamped, self.profile_u, self.profile_flow))
        return clamped * self.full_flow_px

    def local_flow_per_step(self, flow_px: float) -> float:
        """Estimate local `d(flow)/d(step)` at `flow_px` from the recorded orbital sweep curve."""
        if len(self.profile_flow) < 2 or len(self.profile_flow) != len(self.profile_steps):
            return self.flow_per_step_px
        clamped = max(0.0, min(self.full_flow_px, float(flow_px)))
        idx = int(np.searchsorted(self.profile_flow, clamped, side="right")) - 1
        idx = max(0, min(len(self.profile_flow) - 2, idx))
        df = float(self.profile_flow[idx + 1] - self.profile_flow[idx])
        ds = float(self.profile_steps[idx + 1] - self.profile_steps[idx])
        if ds <= 1e-4 or df <= 1e-4:
            return self.flow_per_step_px
        slope = df / ds
        return max(0.2 * self.flow_per_step_px, min(3.5 * self.flow_per_step_px, slope))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mouse_down_sign": self.mouse_down_sign,
            "inverted_y": self.mouse_down_sign < 0,
            "step_dy": self.step_dy,
            "full_steps": round(self.full_steps, 3),
            "full_mouse_dy": round(self.full_steps * self.step_dy, 1),
            "full_flow_px": round(self.full_flow_px, 2),
            "full_angle_deg": round(self.full_angle_deg, 2),
            "lower_net_flow_px": round(self.lower_net_flow_px, 2),
            "flow_per_step_px": round(self.flow_per_step_px, 2),
            "bottom_drive_steps": self.bottom_drive_steps,
            "top_sweep_steps": self.top_sweep_steps,
            "boom_collision_suspected": self.boom_collision_suspected,
            "probe_dv_720": round(self.probe_dv_720, 2),
            "profile_points": len(self.profile_u),
        }


@dataclass(frozen=True)
class PitchStepTrace:
    """Telemetry record for one step inside `set_pitch`."""

    step_index: int
    mouse_dy: int
    dy_720: float
    used_dv: float
    acc_flow_px: float
    confidence: float
    method: str
    fallback: bool


@dataclass(frozen=True)
class PitchMoveResult:
    """Outcome and telemetry of a single `set_pitch` command."""

    succeeded: bool
    target_u: float
    achieved_u: float
    target_flow_px: float
    achieved_flow_px: float
    reanchored: bool
    steps_used: int
    total_abs_mouse_dy: int
    flow_fallback_steps: int
    hit_limit_early: bool
    elapsed_s: float
    reason: str
    trace: tuple[PitchStepTrace, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "succeeded": self.succeeded,
            "target_u": round(self.target_u, 4),
            "achieved_u": round(self.achieved_u, 4),
            "error_u": round(self.achieved_u - self.target_u, 4),
            "target_flow_px": round(self.target_flow_px, 2),
            "achieved_flow_px": round(self.achieved_flow_px, 2),
            "reanchored": self.reanchored,
            "steps_used": self.steps_used,
            "total_abs_mouse_dy": self.total_abs_mouse_dy,
            "flow_fallback_steps": self.flow_fallback_steps,
            "hit_limit_early": self.hit_limit_early,
            "elapsed_s": round(self.elapsed_s, 3),
            "reason": self.reason,
        }


def _focal_length_720(fov_y_deg: float) -> float:
    half_rad = math.radians(max(10.0, min(120.0, float(fov_y_deg))) * 0.5)
    return 720.0 / (2.0 * math.tan(half_rad))


def flow_px_to_angle_deg(dy_720: float, *, fov_y_deg: float = 50.0) -> float:
    """Approximate pitch angle delta (deg) corresponding to a 720p vertical background shift."""
    return math.degrees(math.atan2(float(dy_720), _focal_length_720(fov_y_deg)))


def _build_pitch_background_mask(
    h: int,
    w: int,
    *,
    zone: Literal["full", "lower"] = "full",
) -> Frame:
    """Mask out HUD margins and central player column across all pitch angles (16:9 & 16:10).

    - `zone="full"`: entire unobstructed left/right & upper-center background (best for stillness detection).
    - `zone="lower"`: lower-half ground band (`y in [0.52, 0.86]`) only — avoids overhanging upper-screen
      tree canopies whose near-lens orbital parallax flips sign relative to the ground.
    """
    mask = np.full((h, w), 255, dtype=np.uint8)
    top_cut = int(round(h * (0.52 if zone == "lower" else 0.14)))
    mask[:top_cut, :] = 0
    mask[int(round(h * 0.86)) :, :] = 0
    if zone == "full":
        mask[: int(round(h * 0.42)), : int(round(w * 0.24))] = 0
    mask[int(round(h * 0.68)) :, int(round(w * 0.80)) :] = 0
    # Central character column (covers sprite from top-down y~0.40..0.68 to eye-level y~0.30..0.86).
    mask[
        int(round(h * 0.26)) : int(round(h * 0.86)),
        int(round(w * 0.36)) : int(round(w * 0.64)),
    ] = 0
    return mask


def _resize_gray_for_flow(frame: Frame, target_w: int = 640) -> tuple[Frame, float]:
    """Convert frame to grayscale at width `target_w` preserving aspect ratio; return `(gray, scale_to_720)`."""
    h, w = frame.shape[:2]
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    if w != target_w:
        target_h = max(180, int(round(target_w * float(h) / float(max(1, w)))))
        gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        target_h = h
    return gray, 720.0 / float(max(1, target_h))


def _phase_correlate_dual_band(
    prev_gray: Frame,
    curr_gray: Frame,
    scale_to_720: float,
    pixel_mad: float,
    bg_std: float,
    *,
    zone: Literal["full", "lower"] = "full",
) -> PitchFlowSample:
    """Fallback vertical shift estimation using left & right background strips via phase correlation."""
    h, w = prev_gray.shape[:2]
    if zone == "lower":
        bands = (
            (int(h * 0.54), int(h * 0.84), int(w * 0.05), int(w * 0.34)),
            (int(h * 0.54), int(h * 0.78), int(w * 0.66), int(w * 0.90)),
        )
    else:
        bands = (
            (int(h * 0.43), int(h * 0.84), int(w * 0.05), int(w * 0.34)),
            (int(h * 0.20), int(h * 0.72), int(w * 0.66), int(w * 0.94)),
        )
    weighted_dy = 0.0
    weighted_dx = 0.0
    weight_sum = 0.0
    best_resp = 0.0
    for y0, y1, x0, x1 in bands:
        if y1 - y0 < 32 or x1 - x0 < 32:
            continue
        p_patch = prev_gray[y0:y1, x0:x1].astype(np.float32)
        c_patch = curr_gray[y0:y1, x0:x1].astype(np.float32)
        if float(np.std(p_patch)) < 3.0 or float(np.std(c_patch)) < 3.0:
            continue
        hann = cv2.createHanningWindow((p_patch.shape[1], p_patch.shape[0]), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(p_patch, c_patch, hann)
        # OpenCV `phaseCorrelate(src1, src2)` returns `(sx, sy)` with `sy > 0` when `src2` shifts DOWN
        # relative to `src1` (`curr_y > prev_y`), matching our `curr - prev` convention directly.
        dx_p, dy_p = float(sx), float(sy)
        if resp < 0.08:
            continue
        if abs(dx_p) > max(14.0, 0.85 * abs(dy_p) + 8.0):
            continue
        weighted_dy += dy_p * float(resp)
        weighted_dx += dx_p * float(resp)
        weight_sum += float(resp)
        best_resp = max(best_resp, float(resp))

    if weight_sum <= 0.0:
        return PitchFlowSample(
            dy_720=0.0,
            dx_720=0.0,
            confidence=0.0,
            method="none",
            inliers=0,
            mad_720=0.0,
            pixel_mad=pixel_mad,
            bg_std=bg_std,
        )
    dy_720 = (weighted_dy / weight_sum) * scale_to_720
    dx_720 = (weighted_dx / weight_sum) * scale_to_720
    conf = min(0.85, max(0.0, (best_resp - 0.06) / 0.35))
    return PitchFlowSample(
        dy_720=dy_720,
        dx_720=dx_720,
        confidence=conf,
        method="phase",
        inliers=0,
        mad_720=0.0,
        pixel_mad=pixel_mad,
        bg_std=bg_std,
    )


def measure_vertical_pitch_shift(
    prev_bgr: Frame | None,
    curr_bgr: Frame | None,
    *,
    expected_dir: int = 0,
    zone: Literal["full", "lower"] = "full",
) -> PitchFlowSample:
    """Measure vertical background shift (`curr_y - prev_y`) in 720p pixels between two frames.

    Sign convention:
    - `dy_720 > 0`: background moved DOWN on screen -> camera pitched UP (toward `u = 1.0`).
    - `dy_720 < 0`: background moved UP on screen -> camera pitched DOWN (toward `u = 0.0`).
    """
    if (
        prev_bgr is None
        or curr_bgr is None
        or prev_bgr.size == 0
        or curr_bgr.size == 0
        or prev_bgr.shape[:2] != curr_bgr.shape[:2]
    ):
        return PitchFlowSample(0.0, 0.0, 0.0, "none", 0, 0.0, 0.0)

    prev_gray, scale_to_720 = _resize_gray_for_flow(prev_bgr, target_w=640)
    curr_gray, _ = _resize_gray_for_flow(curr_bgr, target_w=640)
    h, w = prev_gray.shape[:2]
    bg_mask = _build_pitch_background_mask(h, w, zone=zone)
    bg_sel = bg_mask > 0
    pixel_mad = (
        float(np.mean(cv2.absdiff(prev_gray, curr_gray)[bg_sel]))
        if np.any(bg_sel)
        else 0.0
    )
    bg_std = float(np.std(prev_gray[bg_sel])) if np.any(bg_sel) else 0.0

    min_pts = 8 if zone == "lower" else 12
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=180,
        qualityLevel=0.015,
        minDistance=10 if zone == "lower" else 12,
        mask=bg_mask,
        blockSize=7,
    )
    if pts0 is not None and len(pts0) >= min_pts:
        lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.02)
        pts1_buf = np.empty_like(pts0)
        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts0,
            pts1_buf,
            winSize=(21, 21),
            maxLevel=4,
            criteria=lk_criteria,
        )
        if pts1 is not None and st_fwd is not None:
            pts0_back_buf = np.empty_like(pts1)
            pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray,
                prev_gray,
                pts1,
                pts0_back_buf,
                winSize=(21, 21),
                maxLevel=4,
                criteria=lk_criteria,
            )
            if pts0_back is not None and st_bwd is not None:
                p0 = pts0.reshape(-1, 2)
                p1 = pts1.reshape(-1, 2)
                pb = pts0_back.reshape(-1, 2)
                fb_err = np.hypot(p0[:, 0] - pb[:, 0], p0[:, 1] - pb[:, 1])
                valid = (
                    (st_fwd.ravel() == 1)
                    & (st_bwd.ravel() == 1)
                    & (fb_err <= 1.8)
                    & (p1[:, 0] >= 0.0)
                    & (p1[:, 0] < float(w))
                    & (p1[:, 1] >= 0.0)
                    & (p1[:, 1] < float(h))
                )
                dxy = p1[valid] - p0[valid]
                if len(dxy) >= min_pts:
                    vert_ok = np.abs(dxy[:, 0]) <= np.maximum(10.0, 0.75 * np.abs(dxy[:, 1]) + 6.0)
                    dxy = dxy[vert_ok]
                if len(dxy) >= 8 and expected_dir != 0:
                    dir_f = 1.0 if expected_dir > 0 else -1.0
                    same_dir = dxy[:, 1] * dir_f >= -1.8
                    n_same = int(np.count_nonzero(same_dir))
                    if n_same >= 6:
                        dxy = dxy[same_dir]
                    else:
                        return PitchFlowSample(
                            dy_720=0.0,
                            dx_720=0.0,
                            confidence=0.0,
                            method="none",
                            inliers=n_same,
                            mad_720=0.0,
                            pixel_mad=pixel_mad,
                            bg_std=bg_std,
                        )
                if len(dxy) >= 6:
                    med_y = float(np.median(dxy[:, 1]))
                    mad_y = float(np.median(np.abs(dxy[:, 1] - med_y)))
                    inlier_tol = max(3.0, 2.5 * mad_y)
                    inl = np.abs(dxy[:, 1] - med_y) <= inlier_tol
                    n_inl = int(np.count_nonzero(inl))
                    if n_inl >= 6:
                        in_dy = float(np.median(dxy[inl, 1]))
                        in_dx = float(np.median(dxy[inl, 0]))
                        in_mad = float(np.median(np.abs(dxy[inl, 1] - in_dy)))
                        count_score = min(1.0, float(n_inl) / (24.0 if zone == "lower" else 40.0))
                        spread_score = 1.0 / (1.0 + in_mad / max(3.5, abs(in_dy) * 0.35 + 3.5))
                        conf = max(0.0, min(1.0, count_score * spread_score))
                        return PitchFlowSample(
                            dy_720=in_dy * scale_to_720,
                            dx_720=in_dx * scale_to_720,
                            confidence=conf,
                            method="lk",
                            inliers=n_inl,
                            mad_720=in_mad * scale_to_720,
                            pixel_mad=pixel_mad,
                            bg_std=bg_std,
                        )

    fallback = _phase_correlate_dual_band(prev_gray, curr_gray, scale_to_720, pixel_mad, bg_std, zone=zone)
    if expected_dir != 0 and fallback.confidence > 0.0:
        dir_f = 1.0 if expected_dir > 0 else -1.0
        if fallback.dy_720 * dir_f < -4.0:
            return PitchFlowSample(0.0, 0.0, 0.0, "none", 0, 0.0, pixel_mad, bg_std)
    return fallback


class PitchController:
    """Cross-device hybrid camera pitch controller (Scheme 1 visual engine + Scheme 2 step-normalized span)."""

    def __init__(
        self,
        *,
        send_dy: Callable[[int], bool],
        capture: Callable[[], Frame | None],
        sleep: Callable[[float], None],
        is_stopped: Callable[[], bool] = lambda: False,
        log: Callable[..., None] | None = None,
        config: PitchControlConfig | None = None,
    ) -> None:
        self._send_dy = send_dy
        self._capture = capture
        self._sleep = sleep
        self._is_stopped = is_stopped
        self._log = log
        self.config: PitchControlConfig = PitchControlConfig() if config is None else config
        self.calibration: PitchCalibration | None = None
        self.current_u: float | None = None
        self.current_step_pos: float | None = None
        self.last_frame: Frame | None = None

    @classmethod
    def from_runtime(
        cls,
        runtime: Any,
        adapter: ForegroundInput,
        *,
        config: PitchControlConfig | None = None,
    ) -> PitchController:
        """Bind `PitchController` to a live Obsyc `Runtime` + `ForegroundInput`."""

        def _send(dy: int) -> bool:
            rem = int(dy)
            if rem == 0:
                return True
            adapter.check()
            ok = True
            while rem != 0 and not runtime.stopped:
                chunk = max(-260, min(260, rem))
                if not relative_camera(runtime.controller, 0, chunk, humanize=False):
                    ok = False
                    break
                rem -= chunk
                if rem != 0:
                    runtime.sleep(0.025)
            return ok

        return cls(
            send_dy=_send,
            capture=runtime.capture,
            sleep=runtime.sleep,
            is_stopped=lambda: bool(runtime.stopped),
            log=runtime.log,
            config=config,
        )

    def _emit_log(self, message: str, *, detail: bool = True) -> None:
        if self._log is None:
            return
        try:
            self._log(message, detail=detail)
        except TypeError:
            self._log(message)

    def _is_still(self, sample: PitchFlowSample) -> bool:
        cfg = self.config
        if sample.confidence >= cfg.min_flow_confidence:
            return abs(sample.dy_720) <= cfg.stop_flow_px
        return sample.bg_std >= 8.0 and sample.pixel_mad <= 1.5

    def _step_and_measure(
        self,
        mouse_dy: int,
        prev_frame: Frame,
        *,
        expected_dir: int = 0,
    ) -> tuple[Frame | None, PitchFlowSample]:
        if self._is_stopped():
            return (None, PitchFlowSample(0.0, 0.0, 0.0, "none", 0, 0.0, 0.0))
        self._send_dy(int(mouse_dy))
        self._sleep(self.config.step_settle_s)
        curr = self._capture()
        if curr is None:
            return (None, PitchFlowSample(0.0, 0.0, 0.0, "none", 0, 0.0, 0.0))
        self.last_frame = curr
        return (curr, measure_vertical_pitch_shift(prev_frame, curr, expected_dir=expected_dir))

    def _choose_step_dy(self, probe_dy: int, probe_abs_flow: float) -> int:
        cfg = self.config
        if probe_abs_flow <= 1e-3:
            return cfg.default_step_dy
        raw = int(round(float(probe_dy) * cfg.target_step_flow_px / float(probe_abs_flow)))
        return max(cfg.min_step_dy, min(cfg.max_step_dy, raw))

    def _drive_until_still(
        self,
        mouse_dy: int,
        *,
        start_frame: Frame,
    ) -> tuple[bool, int, float, Frame | None]:
        """Step in a fixed mouse direction until visual motion stops (unsigned stillness check)."""
        cfg = self.config
        curr = start_frame
        stop_streak = 0
        steps = 0
        peak_abs_flow = 0.0
        for _ in range(max(1, int(cfg.max_limit_steps))):
            if self._is_stopped():
                return (False, steps, peak_abs_flow, curr)
            nxt, sample = self._step_and_measure(mouse_dy, curr, expected_dir=0)
            if nxt is None:
                return (False, steps, peak_abs_flow, curr)
            curr = nxt
            steps += 1
            if sample.confidence >= cfg.min_flow_confidence:
                peak_abs_flow = max(peak_abs_flow, abs(sample.dy_720))
            if self._is_still(sample):
                stop_streak += 1
                if stop_streak >= cfg.stop_confirm_steps:
                    return (True, steps, peak_abs_flow, curr)
            else:
                stop_streak = 0
        return (False, steps, peak_abs_flow, curr)

    def drive_to_limit(
        self,
        direction: Literal["down", "up"],
        *,
        mouse_down_sign: int | None = None,
        step_dy: int | None = None,
        start_frame: Frame | None = None,
    ) -> tuple[bool, int, Frame | None]:
        """Drive camera to physical top-down (`down`, `u=0.0`) or look-up (`up`, `u=1.0`) limit."""
        cfg = self.config
        sign = mouse_down_sign if mouse_down_sign is not None else (
            self.calibration.mouse_down_sign if self.calibration is not None else 1
        )
        dy_mag = step_dy if step_dy is not None else (
            self.calibration.step_dy if self.calibration is not None else cfg.default_step_dy
        )
        mouse_dy = int(sign * dy_mag) if direction == "down" else int(-sign * dy_mag)

        curr = start_frame if start_frame is not None else self._capture()
        if curr is None:
            return (False, 0, None)
        self.last_frame = curr

        ok, steps, _, final = self._drive_until_still(mouse_dy, start_frame=curr)
        self.current_u = 0.0 if direction == "down" else 1.0
        if self.calibration is not None:
            self.current_step_pos = 0.0 if direction == "down" else self.calibration.full_steps
        return (ok, steps, final)

    def _run_sweep(
        self,
        mouse_dy: int,
        *,
        start_frame: Frame,
    ) -> tuple[list[PitchSweepSample], float, float, float, int, int, list[float], Frame | None]:
        """Sweep from one physical limit to the opposite limit using fixed `mouse_dy`.

        Measures BOTH full-frame stillness (`dy_720`) AND lower-zone ground flow (`lower_dy_720`) on
        every step so Y-axis polarity is determined from ground parallax (immune to upper tree canopies).
        """
        cfg = self.config
        curr = start_frame
        cum_flow = 0.0
        cum_angle = 0.0
        lower_net_flow = 0.0
        lower_pos_steps = 0
        lower_neg_steps = 0
        stop_streak = 0
        raw_samples: list[PitchSweepSample] = []
        active_flows: list[float] = []

        for step_idx in range(1, max(2, int(cfg.max_limit_steps)) + 1):
            if self._is_stopped():
                return (raw_samples, cum_flow, cum_angle, lower_net_flow, lower_pos_steps, lower_neg_steps, active_flows, None)
            prev = curr
            nxt, sample = self._step_and_measure(mouse_dy, prev, expected_dir=0)
            if nxt is None:
                return (raw_samples, cum_flow, cum_angle, lower_net_flow, lower_pos_steps, lower_neg_steps, active_flows, None)
            curr = nxt
            lower_sample = measure_vertical_pitch_shift(prev, curr, expected_dir=0, zone="lower")

            at_limit = self._is_still(sample)
            if at_limit:
                stop_streak += 1
            else:
                stop_streak = 0
                if sample.confidence >= cfg.min_flow_confidence:
                    step_mag = abs(sample.dy_720)
                    cum_flow += step_mag
                    cum_angle += max(0.0, flow_px_to_angle_deg(step_mag, fov_y_deg=cfg.nominal_fov_y_deg))
                    if step_mag > cfg.stop_flow_px * 1.5:
                        active_flows.append(step_mag)
                elif active_flows:
                    est = float(np.median(active_flows[-3:]))
                    cum_flow += est
                    cum_angle += max(0.0, flow_px_to_angle_deg(est, fov_y_deg=cfg.nominal_fov_y_deg))

                if lower_sample.confidence >= cfg.min_flow_confidence and abs(lower_sample.dy_720) > cfg.stop_flow_px:
                    lower_net_flow += lower_sample.dy_720
                    if lower_sample.dy_720 > 0.0:
                        lower_pos_steps += 1
                    else:
                        lower_neg_steps += 1

            raw_samples.append(
                PitchSweepSample(
                    step_index=step_idx,
                    mouse_dy=mouse_dy,
                    dy_720=sample.dy_720,
                    lower_dy_720=lower_sample.dy_720,
                    cum_flow_px=cum_flow,
                    cum_angle_deg=cum_angle,
                    cum_steps=float(step_idx),
                    confidence=sample.confidence,
                    lower_confidence=lower_sample.confidence,
                    method=sample.method,
                    at_limit=at_limit,
                )
            )
            if stop_streak >= cfg.stop_confirm_steps:
                break

        return (raw_samples, cum_flow, cum_angle, lower_net_flow, lower_pos_steps, lower_neg_steps, active_flows, curr)

    def calibrate(
        self,
        *,
        on_event: Callable[[str, Frame, dict[str, Any]], None] | None = None,
    ) -> PitchCalibration | None:
        """Run full Scheme 1 + Scheme 2 calibration, immune to dense-forest canopy parallax."""
        cfg = self.config
        frame0 = self._capture()
        if frame0 is None:
            return None
        self.last_frame = frame0

        step_dy = int(cfg.default_step_dy)
        # 1. Drive in +step_dy until visual motion stops (Limit A: top-down for normal Y, look-up for inverted Y).
        ok_a, bottom_steps, peak_a, limit_a_frame = self._drive_until_still(step_dy, start_frame=frame0)
        if limit_a_frame is None or self._is_stopped():
            return None

        # High-DPI auto-scaling if a single default step jumped too far (> 75 px).
        if peak_a > 75.0:
            step_dy = self._choose_step_dy(step_dy, peak_a)
            self._emit_log(
                f"俯仰标定检测到高灵敏度（单步峰值 {peak_a:.1f}px），自动缩小固定步幅为 step_dy={step_dy}。",
                detail=True,
            )

        probe_dv = -peak_a
        if peak_a < cfg.motion_detect_px:
            # Camera started already pinned at Limit A: probe one step away to sense very high DPI.
            p_frame, p_sample = self._step_and_measure(-step_dy, limit_a_frame, expected_dir=0)
            if p_frame is None or self._is_stopped():
                return None
            if p_sample.confidence >= cfg.min_flow_confidence:
                probe_dv = p_sample.dy_720
                if abs(probe_dv) > 75.0:
                    step_dy = self._choose_step_dy(step_dy, abs(probe_dv))
            ok_re, extra_st, _, limit_a_frame = self._drive_until_still(step_dy, start_frame=p_frame)
            bottom_steps += extra_st + 1
            ok_a = ok_a or ok_re
            if limit_a_frame is None or self._is_stopped():
                return None

        # 2. Full sweep in `-step_dy` from Limit A to Limit B.
        (
            raw_samples,
            cum_flow,
            cum_angle,
            lower_net_flow,
            lower_pos,
            lower_neg,
            active_flows,
            limit_b_frame,
        ) = self._run_sweep(-step_dy, start_frame=limit_a_frame)
        if limit_b_frame is None or self._is_stopped():
            return None

        # Determine Y-axis polarity strictly from lower-zone (ground) flow, never upper canopy foliage.
        is_inverted_y = (
            lower_net_flow <= -cfg.invert_y_min_neg_flow_px
            and lower_neg > lower_pos
        )

        if not is_inverted_y:
            mouse_down_sign = 1
            bottom_frame = limit_a_frame
            top_frame = limit_b_frame
            # If the sweep used an awkward step count (too coarse < 6 steps or too fine > 28 steps),
            # pick an optimal step_dy once and re-sweep cleanly.
            eff_count = sum(1 for s in raw_samples if not s.at_limit)
            med_active = float(np.median(active_flows)) if active_flows else 0.0
            if (eff_count < 6 and step_dy > cfg.min_step_dy) or (eff_count > 28 and step_dy < cfg.max_step_dy):
                target_steps = 14.0
                new_step_dy = max(
                    cfg.min_step_dy,
                    min(cfg.max_step_dy, int(round(step_dy * max(1.0, float(eff_count)) / target_steps))),
                )
                if new_step_dy != step_dy:
                    step_dy = new_step_dy
                    self._emit_log(
                        f"俯仰标定按首轮步数（{eff_count} 步）优化固定步幅为 step_dy={step_dy}。",
                        detail=True,
                    )
                    ok_a, bottom_steps, bottom_frame = self.drive_to_limit(
                        "down", mouse_down_sign=1, step_dy=step_dy, start_frame=top_frame
                    )
                    if bottom_frame is None or self._is_stopped():
                        return None
                    (
                        raw_samples,
                        cum_flow,
                        cum_angle,
                        lower_net_flow,
                        lower_pos,
                        lower_neg,
                        active_flows,
                        top_frame,
                    ) = self._run_sweep(-step_dy, start_frame=bottom_frame)
                    if top_frame is None or self._is_stopped():
                        return None
        else:
            mouse_down_sign = -1
            eff_count = sum(1 for s in raw_samples if not s.at_limit)
            if (eff_count < 6 and step_dy > cfg.min_step_dy) or (eff_count > 28 and step_dy < cfg.max_step_dy):
                step_dy = max(
                    cfg.min_step_dy,
                    min(cfg.max_step_dy, int(round(step_dy * max(1.0, float(eff_count)) / 14.0))),
                )
            bottom_frame = limit_b_frame
            bottom_steps = len(raw_samples)
            self._emit_log(
                f"俯仰标定确认 Y 轴反转（下视野净位移 {lower_net_flow:+.1f}px，负/正步 {lower_neg}/{lower_pos}），"
                f"以 step_dy={step_dy} 执行正向扫描。",
                detail=True,
            )
            (
                raw_samples,
                cum_flow,
                cum_angle,
                lower_net_flow,
                lower_pos,
                lower_neg,
                active_flows,
                top_frame,
            ) = self._run_sweep(step_dy, start_frame=bottom_frame)
            if top_frame is None or self._is_stopped():
                return None

        if on_event is not None:
            on_event(
                "cal_bottom",
                bottom_frame,
                {"ok": ok_a, "steps": bottom_steps, "step_dy": step_dy, "mouse_down_sign": mouse_down_sign},
            )
            on_event(
                "cal_top",
                top_frame,
                {"steps": len(raw_samples), "cum_flow_px": cum_flow, "cum_angle_deg": cum_angle},
            )

        # Trim trailing limit-confirmation steps.
        trimmed = list(raw_samples)
        while trimmed and trimmed[-1].at_limit:
            trimmed.pop()
        if len(trimmed) < cfg.min_full_steps:
            self._emit_log(
                f"俯仰全行程标定失败：有效步数过少（{len(trimmed)} 步，累计光流 {cum_flow:.1f}px）。",
                detail=False,
            )
            return None

        # Sub-step fractional interpolation on the final moving step using its immediate neighbor's flow
        # (same local orbital zoom) so Scheme 2 full_steps is continuous rather than quantized to integers.
        partial_last = 1.0
        if len(trimmed) >= 2:
            last_s = trimmed[-1]
            prev_s = trimmed[-2]
            if (
                last_s.confidence >= cfg.min_flow_confidence
                and prev_s.confidence >= cfg.min_flow_confidence
                and abs(prev_s.dy_720) > 6.0
                and abs(last_s.dy_720) < 0.90 * abs(prev_s.dy_720)
            ):
                partial_last = max(0.10, min(1.0, abs(last_s.dy_720) / abs(prev_s.dy_720)))
        full_steps = float(len(trimmed) - 1) + partial_last

        mid_flows = active_flows[:-1] if len(active_flows) >= 3 else active_flows
        flow_per_step = max(
            cfg.stop_flow_px + 1.0,
            float(np.median(mid_flows)) if mid_flows else (cum_flow / max(1.0, full_steps)),
        )

        # Build step-normalized profile `(profile_u, profile_flow, profile_steps)` where `u = step / full_steps`.
        p_u: list[float] = [0.0]
        p_flow: list[float] = [0.0]
        p_steps: list[float] = [0.0]
        for idx, s in enumerate(trimmed):
            step_pos = full_steps if idx == len(trimmed) - 1 else float(idx + 1)
            u_val = 1.0 if idx == len(trimmed) - 1 else min(0.999, step_pos / full_steps)
            p_u.append(u_val)
            p_flow.append(cum_flow if idx == len(trimmed) - 1 else s.cum_flow_px)
            p_steps.append(step_pos)

        boom_suspected = (
            full_steps < cfg.boom_collision_min_steps
            or (cum_angle < cfg.boom_collision_min_deg and abs(lower_net_flow) < 130.0)
        )
        cal = PitchCalibration(
            mouse_down_sign=mouse_down_sign,
            step_dy=step_dy,
            full_steps=full_steps,
            full_flow_px=cum_flow,
            full_angle_deg=cum_angle,
            lower_net_flow_px=lower_net_flow,
            flow_per_step_px=flow_per_step,
            profile_u=tuple(p_u),
            profile_flow=tuple(p_flow),
            profile_steps=tuple(p_steps),
            bottom_drive_steps=bottom_steps,
            top_sweep_steps=len(raw_samples),
            boom_collision_suspected=boom_suspected,
            probe_dv_720=probe_dv,
            sweep_samples=tuple(raw_samples),
        )
        self.calibration = cal
        self.current_u = 1.0
        self.current_step_pos = full_steps
        self._emit_log(
            f"俯仰标定完成：Y轴{'反转' if mouse_down_sign < 0 else '正常'}，行程 {cal.full_steps:.2f} 步"
            f"（step_dy={cal.step_dy}，等效 {cal.full_steps * cal.step_dy:.0f}px），"
            f"下视野净光流 {cal.lower_net_flow_px:+.0f}px，总光流 {cal.full_flow_px:.0f}px（约 {cal.full_angle_deg:.1f}°）"
            f"{'，疑似触发镜头碰撞截断' if boom_suspected else ''}。",
            detail=False,
        )
        return cal

    def set_pitch(
        self,
        target_u: float,
        *,
        reanchor: bool = True,
    ) -> PitchMoveResult:
        """Move camera to step-normalized pitch `target_u in [0.0, 1.0]` (`0.0`=top-down, `1.0`=look-up)."""
        t0 = time.perf_counter()
        cfg = self.config
        goal_u = max(0.0, min(1.0, float(target_u)))

        if self.calibration is None:
            if self.calibrate() is None:
                return PitchMoveResult(
                    succeeded=False,
                    target_u=goal_u,
                    achieved_u=self.current_u if self.current_u is not None else 0.0,
                    target_flow_px=0.0,
                    achieved_flow_px=0.0,
                    reanchored=False,
                    steps_used=0,
                    total_abs_mouse_dy=0,
                    flow_fallback_steps=0,
                    hit_limit_early=False,
                    elapsed_s=time.perf_counter() - t0,
                    reason="calibration_failed",
                )
        cal = self.calibration
        assert cal is not None

        # Fast-path physical endpoints.
        if goal_u <= 0.01:
            ok, steps, _ = self.drive_to_limit("down")
            return PitchMoveResult(
                succeeded=ok,
                target_u=goal_u,
                achieved_u=0.0,
                target_flow_px=0.0,
                achieved_flow_px=0.0,
                reanchored=True,
                steps_used=steps,
                total_abs_mouse_dy=steps * cal.step_dy,
                flow_fallback_steps=0,
                hit_limit_early=False,
                elapsed_s=time.perf_counter() - t0,
                reason="limit_down" if ok else "limit_down_timeout",
            )
        if goal_u >= 0.99:
            ok, steps, _ = self.drive_to_limit("up")
            return PitchMoveResult(
                succeeded=ok,
                target_u=goal_u,
                achieved_u=1.0,
                target_flow_px=cal.full_flow_px,
                achieved_flow_px=cal.full_flow_px,
                reanchored=True,
                steps_used=steps,
                total_abs_mouse_dy=steps * cal.step_dy,
                flow_fallback_steps=0,
                hit_limit_early=False,
                elapsed_s=time.perf_counter() - t0,
                reason="limit_up" if ok else "limit_up_timeout",
            )

        # Anchor at u = 0.0 (max top-down) unless direct relative hop was requested with known step position.
        did_reanchor = False
        anchor_steps = 0
        curr: Frame | None = None
        if reanchor or self.current_step_pos is None:
            ok_anchor, anchor_steps, curr = self.drive_to_limit("down")
            if curr is None or self._is_stopped():
                return PitchMoveResult(
                    succeeded=False,
                    target_u=goal_u,
                    achieved_u=0.0,
                    target_flow_px=cal.target_flow_for_u(goal_u),
                    achieved_flow_px=0.0,
                    reanchored=True,
                    steps_used=anchor_steps,
                    total_abs_mouse_dy=anchor_steps * cal.step_dy,
                    flow_fallback_steps=0,
                    hit_limit_early=False,
                    elapsed_s=time.perf_counter() - t0,
                    reason="reanchor_failed" if not ok_anchor else "stopped",
                )
            did_reanchor = True
            start_step_pos = 0.0
        else:
            curr = self._capture()
            if curr is None:
                return PitchMoveResult(
                    succeeded=False,
                    target_u=goal_u,
                    achieved_u=self.current_u if self.current_u is not None else 0.0,
                    target_flow_px=cal.target_flow_for_u(goal_u),
                    achieved_flow_px=cal.target_flow_for_u(self.current_u or 0.0),
                    reanchored=False,
                    steps_used=0,
                    total_abs_mouse_dy=0,
                    flow_fallback_steps=0,
                    hit_limit_early=False,
                    elapsed_s=time.perf_counter() - t0,
                    reason="empty_frame",
                )
            start_step_pos = float(self.current_step_pos)

        target_step_pos = cal.target_steps_for_u(goal_u)
        delta_steps = target_step_pos - start_step_pos
        move_dir = 1 if delta_steps >= 0.0 else -1
        abs_steps = abs(delta_steps)
        n_full = int(math.floor(abs_steps + 1e-6))
        rem_frac = max(0.0, abs_steps - float(n_full))
        rem_dy = int(round(rem_frac * float(cal.step_dy)))

        planned_dy: list[tuple[int, float]] = [(cal.step_dy, 1.0) for _ in range(n_full)]
        if rem_dy >= cfg.min_fine_dy:
            planned_dy.append((rem_dy, float(rem_dy) / float(cal.step_dy)))

        cur_step_pos = start_step_pos
        acc_flow = cal.target_flow_for_u(start_step_pos / max(1e-6, cal.full_steps))
        total_abs_dy = anchor_steps * cal.step_dy
        move_steps = 0
        fallback_steps = 0
        limit_streak = 0
        pending_still_fracs: list[float] = []
        hit_limit_early = False
        trace: list[PitchStepTrace] = []

        for dy_mag, step_frac in planned_dy:
            if self._is_stopped():
                break
            # move_dir > 0 means pitch UP (u increases) => mouse_dy = -mouse_down_sign * dy_mag.
            mouse_dy = int(-cal.mouse_down_sign * move_dir * dy_mag)
            nxt, sample = self._step_and_measure(mouse_dy, curr, expected_dir=0)
            if nxt is None:
                break
            curr = nxt
            move_steps += 1
            total_abs_dy += abs(mouse_dy)

            # Scheme 1 visual guardrail: detect confirmed early physical limit / boom collision.
            # Transient single-step stillness (e.g. a small fractional trim or canopy zero-crossing) still
            # advances `cur_step_pos`; only a confirmed multi-step stop rolls back the stalled tail.
            still = self._is_still(sample)
            if still:
                limit_streak += 1
                pending_still_fracs.append(step_frac)
            else:
                limit_streak = 0
                pending_still_fracs.clear()

            used_fallback = sample.confidence < cfg.min_flow_confidence
            if used_fallback:
                fallback_steps += 1
            used_dv = sample.dy_720 if not used_fallback else 0.0
            acc_flow += used_dv

            cur_step_pos = max(0.0, min(cal.full_steps, cur_step_pos + float(move_dir) * step_frac))

            trace.append(
                PitchStepTrace(
                    step_index=move_steps,
                    mouse_dy=mouse_dy,
                    dy_720=sample.dy_720,
                    used_dv=used_dv,
                    acc_flow_px=acc_flow,
                    confidence=sample.confidence,
                    method=sample.method,
                    fallback=used_fallback,
                )
            )
            if limit_streak >= cfg.stop_confirm_steps:
                # Roll back the confirmed no-motion tail steps.
                cur_step_pos = max(
                    0.0,
                    min(cal.full_steps, cur_step_pos - float(move_dir) * sum(pending_still_fracs)),
                )
                hit_limit_early = True
                break

        achieved_u = max(0.0, min(1.0, cur_step_pos / max(1e-6, cal.full_steps)))
        self.current_step_pos = cur_step_pos
        self.current_u = achieved_u

        if self._is_stopped():
            reason = "stopped"
            ok = False
        elif hit_limit_early:
            reason = "hit_limit_early"
            ok = abs(achieved_u - goal_u) <= 0.08
        else:
            reason = "converged"
            ok = True

        return PitchMoveResult(
            succeeded=ok,
            target_u=goal_u,
            achieved_u=achieved_u,
            target_flow_px=cal.target_flow_for_u(goal_u),
            achieved_flow_px=acc_flow,
            reanchored=did_reanchor,
            steps_used=anchor_steps + move_steps,
            total_abs_mouse_dy=total_abs_dy,
            flow_fallback_steps=fallback_steps,
            hit_limit_early=hit_limit_early,
            elapsed_s=time.perf_counter() - t0,
            reason=reason,
            trace=tuple(trace),
        )
