"""Six-pond navigation. Ground coordinates are right/down, in pixels at the player's feet."""

import math
from abc import ABC, abstractmethod
from datetime import datetime

import cv2
import numpy as np
from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.diagnostics import save_image
from obsyc.agent.game_view import GameFrameSizeError
from obsyc.agent.navigation.controller import relative_camera
from obsyc.agent.navigation.line_route import (
    pitch_to_top_down,
)
from obsyc.agent.registration import agent_action
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.start_game import focus_window
from obsyc.agent.task_control import TaskStopped
from obsyc.paths import app_root


def project(x, y):
    s = 1 / (1 - 0.00076 * 0.78 * y)
    return (640 + x * s, 450 + 0.78 * y * s)


def polar(im):
    a = np.deg2rad(np.arange(360, dtype=np.float32))
    r = np.arange(160, 461, 10, dtype=np.float32)[:, None]
    u, v = project(r * np.cos(a), r * np.sin(a))
    p = cv2.remap(im, u, v, cv2.INTER_LINEAR).astype(np.float32)
    valid = (v < 712) & (u > 125) & (u < 1155) & ((v > 310) | (abs(u - 640) > 60))
    # Per-ring contrast avoids counting the uniform colour of the pond.
    mean = (p * valid[:, :, None]).sum(1, keepdims=True) / valid.sum(1, keepdims=True)[
        :, :, None
    ]
    return np.clip((p - mean) / 45, -1.6, 1.6) * valid[:, :, None]


def shift(prev, now):
    a = np.fft.rfft(prev, axis=1)
    b = np.fft.rfft(now, axis=1)
    corr = np.fft.irfft((a * b.conj()).sum((0, 2)))
    return int(corr.argmax() + 180) % 360 - 180, float(
        corr.max() / max(1e-8, np.sqrt((prev**2).sum() * (now**2).sum()))
    )


# Signed change of view on departure, then on arrival, in clockwise degrees.
class Lost(RuntimeError):
    """A positioning failure that may be retried after releasing input."""


class PondAborted(Exception):
    """An engine stop or fatal condition that must not trigger navigation."""


def unwrap(before, after, measured, period=45):
    delta = before - after
    return delta + period * round((measured - delta) / period)


# Median from 55 full departures on this layout. Only used as an initial
# estimate during reeling. Normal turns measure the actual sensitivity.
BASE_PPD = 18.75
TURN_CHUNK = 260
TURN_GAP = 0.020


class PondRuntime(Runtime):
    """Only this action observes the frames already acquired by the stock reel loop."""

    reel_frame = None

    def move_camera(self, dx, dy):
        if self.stopped:
            raise TaskStopped("任务已停止。")
        self._foreground_input().check()
        return relative_camera(self.controller, dx, dy, humanize=False)

    def capture(self, *, stop_on_bad_frame=True):
        frame = super().capture(stop_on_bad_frame=stop_on_bad_frame)
        if self.reel_frame is not None:
            self.reel_frame(frame)
        return frame


class Patrol(ABC):
    @abstractmethod
    def read(self):
        """Return a fresh frame and its angle relative to the road."""
        ...

    grid_period = 45  # diagonal and straight bridges

    def __init__(self, rt, folder, params):
        self.rt = rt
        self.adapter = rt._foreground_input()
        self.folder = folder
        self.params = params
        self.ppd = None
        self.scale_samples = 0
        self.early_dx = 0
        self.food_watch = None
        self.last = None
        self.leg = 0

    def event(self, text, snapshot=None):
        # Keep recovery checkpoints and summaries even with detailed tracing off.
        if (
            not self.params.get("six_debug")
            and snapshot != "failed"
            and text.partition(" ")[0]
            not in {
                "start",
                "water_model",
                "ready",
                "next",
                "arrived",
                "pose_restored",
                "efficiency",
                "recovery",
                "recovery_confirm",
                "food_hud_recheck",
                "arrival_retry",
                "arrival_right_water",
                "recovery_right_water",
                "recovery_walk_end",
                "recovery_forward",
                "recovery_depart_stationary",
                "meal_resume",
                "meal_skipped",
                "side_full",
                "turn_settle",
                "finish_right",
                "cal_start",
                "cal_saved",
                "cal_arrived",
                "cal_transfer",
                "movement_release",
            }
        ):
            return
        with (self.folder / "route.log").open("a", encoding="utf8") as f:
            print(
                f"{datetime.now().isoformat(timespec='milliseconds')} {self.leg} {text}",
                file=f,
            )
        if snapshot and self.last is not None:
            save_image(self.folder / (snapshot + ".png"), self.last, full_frame=True)

    def check_viewport(self):
        # Normalized captures are always 1280×720. Inspect the actual game content.
        try:
            self.rt.capture(stop_on_bad_frame=False)
        except GameFrameSizeError as exc:
            raise Lost("无法识别游戏画面，请调整为 16:9 后重试") from exc
        viewport = self.rt.frame_viewport
        if viewport is None:
            raise Lost("未获取到游戏画面尺寸，请确认使用 16:9 游戏画面")
        width, height = viewport.content_size
        # Allow one pixel of rounding (e.g. 1366×768).
        if min(width, height) <= 0 or abs(9 * width - 16 * height) > 16:
            raise Lost(f"当前游戏画面为 {width}×{height}，六池仅支持 16:9，请调整后重试")

    def focus_on_start(self):
        """Activate only the controller-bound game at launch, then respect Obsyc's focus policy."""
        if self.rt.stopped:
            raise TaskStopped("任务已停止。")
        adapter = self.adapter
        if not adapter.window_alive():
            raise Lost("游戏窗口已经关闭")
        if not adapter.foreground() or adapter.minimized():
            activated = focus_window(adapter.hwnd, sleep=self.rt.sleep)
            if self.rt.stopped:
                raise TaskStopped("任务已停止。")
            self.event(
                f"startup_focus activated={activated} foreground={adapter.foreground()}"
            )
            if not activated or not adapter.foreground():
                # Keep the normal foreground gate in control on refusal by Windows.
                self.rt.log("游戏窗口未能置前，等待 Obsyc 前台检查。", detail=True)
        adapter.check()

    def capture(self):
        if self.rt.stopped:
            raise TaskStopped("任务已停止。")
        self.last = self.rt.capture()
        return self.last

    def top(self, initial=False):
        # Always clamp pitch upwards to the top-down limit, never lower it.
        pitch_to_top_down(self.rt, self.adapter, steps=7 if initial else 1, dy_step=200)
        if initial:
            self.rt.sleep(0.09)

    def burst(self, dx):
        """Send bounded deltas with short inter-frame gaps; never hold a movement key."""
        remaining = int(dx)
        while remaining:
            if self.rt.stopped:
                raise TaskStopped("任务已停止。")
            self.adapter.check()
            piece = max(-TURN_CHUNK, min(TURN_CHUNK, remaining))
            if not self.rt.move_camera(piece, 0):
                raise Lost("水平镜头移动失败")
            remaining -= piece
            if remaining:
                self.rt.sleep(TURN_GAP)

    def turn(self, deg):
        im, a = self.read()
        remaining = deg + a
        # The grid gives fine angle. Polar correlation resolves whole grid sectors.
        stalled = 0
        probe_x = probe_angle = 0
        no_motion = 0
        for _ in range(52):
            if abs(remaining) < 0.80:
                return im
            if self.ppd is None:
                dx = math.copysign(min(50, abs(remaining) * 6), remaining)
            else:
                cap = (
                    min(260, 18 * self.ppd)
                    if self.scale_samples < 2
                    else min(1560, 72 * self.ppd)
                )
                dx = np.clip(remaining * self.ppd, -cap, cap)
            dx = int(round(dx))
            prev = polar(im)
            self.burst(dx)
            self.rt.sleep(0.094 if abs(dx) > 260 else 0.072)
            im, b = self.read()
            change, quality = shift(prev, polar(im))
            predicted = dx / (self.ppd or 8)
            self.event(f"rotation estimate {change} quality={quality:.3f}")
            # Small apparent changes from shimmering water must not count as a camera response.
            no_motion = (
                no_motion + 1 if change == 0 and quality > 0.94 and abs(dx) >= 20 else 0
            )
            if no_motion >= 5 and abs(remaining) > 2:
                raise Lost("连续五次转向后场景未转动，请确认游戏在前台且已锁定鼠标")
            if quality < 0.27 or abs(change - predicted) > 22:
                change = predicted
            delta = unwrap(a, b, change, self.grid_period)
            self.event(
                f"yaw {a:.2f} -> {b:.2f} dx={dx} delta={delta:.2f} left={remaining - delta:.2f}"
            )
            probe_x += dx
            probe_angle += delta
            if abs(probe_angle) > 2 and 1.5 <= probe_x / probe_angle <= 60:
                measured = probe_x / probe_angle
                if self.ppd is None or abs(probe_angle) > 6:
                    self.scale_samples += 1
                    gain = 0.85 if self.scale_samples <= 2 else 0.40
                    ref = getattr(self, "calibrated_ppd", None)
                    if ref:
                        measured = min(1.05 * ref, max(0.95 * ref, measured))
                        gain = 0.08
                    self.ppd = (
                        measured
                        if self.ppd is None
                        else (1 - gain) * self.ppd + gain * measured
                    )
                probe_x = probe_angle = 0
            stalled = stalled + 1 if abs(delta) < 0.25 else 0
            if stalled >= 4:
                if abs(remaining) < 1.5:
                    return im
                raise Lost("水平镜头没有响应")
            remaining -= delta
            a = b
        if abs(remaining) > 1.6:
            raise Lost("镜头校准未收敛")
        return im


@agent_action("obsyc.pond_route")
class PondRouteAction(CustomAction):
    def run(self, context, argv):
        from obsyc.agent.action.pond_six import (
            ROUTE,
            SixFishing,
            SixPatrol,
            SixRuntime,
            seed_model,
            six_water_segmenter,
        )

        if argv.node_name not in ("Obsyc_SixFishing", "Obsyc_SixCalibration"):
            return False
        calibrating = argv.node_name == "Obsyc_SixCalibration"
        params = parse_custom_param(argv.custom_action_param)
        context.override_pipeline(
            {"Obsyc_Daily_Message": {"pre_delay": 0, "post_delay": 0}}
        )
        subdir = "six_calibration" if calibrating else "six_runs"
        folder = (
            data_directory(app_root())
            / "logs"
            / subdir
            / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        folder.mkdir(parents=True, exist_ok=True)
        rt = SixRuntime(context)
        patrol = SixPatrol(rt, folder, params)
        # Route logs are included in feedback. Keep names and local paths out.
        safe_params = {
            key: value
            for key, value in params.items()
            if key not in ("visit_whitelist", "radiant_screenshot_dir")
        }
        patrol.event(f"start {safe_params}")
        try:
            rt.log(
                "特定蓝图专用 / 实验性模式。仅支持 Windows 前台 16:9 游戏画面，"
                "需抬高池、瀑布水花地标、白色直角路面角点和对称双排六池，不适用于平地通用六池。"
            )
            patrol.focus_on_start()
            patrol.check_viewport()
            if calibrating:
                from obsyc.agent.action.pond_calibration import Calibrator

                return Calibrator(patrol, ROUTE, seed_model, six_water_segmenter).run()
            if params.get("route_only", False):
                return patrol.run()
            task_id = getattr(getattr(argv, "task_detail", None), "task_id", None)
            return SixFishing(patrol, task_id).run()
        except (Lost, PondAborted) as exc:
            if rt.stopped:
                raise TaskStopped("任务已停止。") from exc
            patrol.event(str(exc), "failed")
            rt.log(f"六池任务已停止，{exc}。请查看 logs/{subdir}/{folder.name}。")
            return False
