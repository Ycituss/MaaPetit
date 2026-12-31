"""按用户确认的树位逐棵巡收。留空选树码仅扫描地图。"""
from __future__ import annotations

import json
import sys
from obsyc.agent.client_events import report_tree_count
from obsyc.agent.task_control import task_time
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import cv2

from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.action.assist.pickup_prompt import PICKUP_LABEL_PICK, PickupDetector
from obsyc.agent.shared.dialogue import DialogueDetector
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.file_io import RecordError, write_json
from obsyc.agent.stats_accounts import (
    UID_OCR_MIN_SCORE,
    compute_uid_ocr_roi,
    extract_uid_from_texts,
    uncovered_frame,
)
from obsyc.agent.stamina import EatFailure, FoodVision
from obsyc.agent.game_view import (
    RATIO_TOLERANCE,
    scale_bottom_anchored_roi,
    scale_vertical_roi,
)
from obsyc.agent.img_types import Frame
from obsyc.agent.navigation.controller import (
    is_win32_controller_info,
    relative_camera,
)
from obsyc.agent.navigation.map_player_locator import (
    locate_map_player,
    plan_pan_direction,
)
from obsyc.agent.navigation.map_return import locate_player_on_map_4way
from obsyc.agent.navigation.map_session import MAP_HEADER_ROI, MAP_TABS_ROI
from obsyc.agent.navigation.orchard_view import (
    OrchardLocator,
    map_open,
    map_point,
    player,
    reference_view,
)
from obsyc.agent.orchard import (
    OrchardError,
    Point,
    Pulse,
    Tree,
    bottom_nameplate_hint,
)
from obsyc.agent.orchard.camera import SceneTrack, look_while_walking, visible_score
from obsyc.agent.orchard.harvest import (
    Attempt,
    HarvestLog,
    Receipts,
    read_receipt,
    wood_names,
)
from obsyc.agent.orchard.ledger import Ledger, orchard_dir
from obsyc.agent.orchard.map import (
    Atlas,
    NoStand,
    RouteBlocked,
    Selection,
    publish,
    terrain,
    version,
)
from obsyc.agent.orchard.navigation import Approach, Route, Travel
from obsyc.agent.progress_overlay import progress_overlay
from obsyc.agent.task_control import FocusLost, TaskStopped, active_session
from obsyc.agent.telemetry import record_task_metrics
from obsyc.agent.tree_chopping.vision import TreeChoppingVision, ensure_axe_equipped

from . import tree_chopping_controls as controls

UID_READ_ATTEMPTS = 3
UID_RETRY_INTERVAL = .08


@dataclass(frozen=True)
class Options:
    selection: Selection | None
    heading: int
    auto_eat: bool

    @classmethod
    def parse(cls, params: Mapping[str, object]) -> Options:
        if params.get("route_style") != "orchard_select":
            raise OrchardError("请在自动砍树中重新选择地图选树")
        direction = params.get("orchard_heading", "north")
        eat = params.get("auto_eat", False)
        if direction not in ("north", "south") or not isinstance(eat, bool):
            raise OrchardError("请核对镜头朝向和自动进食设置")
        code = str(params.get("orchard_code", "")).strip()
        return cls(Selection.parse(code) if code else None, 1 if direction == "north" else -1, eat)


class CanopyBlocked(OrchardError):
    """两侧视野都被遮挡，镜头已回正且还没有开始挥斧。"""


class OrchardDepleted(Exception):
    """A normal end of the route before the next swing."""


class Controller:
    display: Callable[[str], None] | None = None
    goal = 0
    language_checked = False

    def __init__(self, rt: Runtime, options: Options):
        self.rt = rt
        self.opts = options
        self.adapter = rt._foreground_input()
        self.generation = self.adapter.generation
        self.vision = TreeChoppingVision(profile=rt.display_profile)
        self.pickup = PickupDetector(exact_labels=(PICKUP_LABEL_PICK,))
        self.food = FoodVision(runtime=rt)
        self.dialogue = DialogueDetector(vertical_scale_fn=lambda: rt.capture_vertical_scale)
        self.folder = orchard_dir()
        self.book = HarvestLog()

    @property
    def selection(self) -> Selection:
        if self.opts.selection is None:
            raise OrchardError("请先选择树位")
        return self.opts.selection

    def status(self, phase: str) -> None:
        if self.display is None:
            return
        subtitle = "　".join(f"{name} × {count}" for name, count in self.book.total.items()) or "尚未拾取"
        try:
            pending = sum(1 for a in self.book.attempts if a.reserved and not a.confirmed)
            self.display(f"林区 · {phase}\n已到账 {len(self.book.confirmed)} / {self.goal or '—'}　待核实 {pending}　"
                         f"关联木材 {self.book.attributed.total()}　总计 {self.book.total.total()}\n{subtitle}")
        except (OSError, RuntimeError):
            self.display = None

    def save_progress(self) -> None:
        self.ledger.sync(self.selection.version, self.book)
        report_tree_count(len(self.book.confirmed), "confirmed")
        write_json(self.folder / "last_run.json", {
            "day": self.ledger.day,
            "map": self.selection.version,
            **self.book.snapshot(),
        })

    def guard(self) -> None:
        if self.rt.stopped:
            raise TaskStopped("已停止林区任务")
        if not self.adapter.foreground():
            raise FocusLost()
        self.adapter.check()
        if self.adapter.generation != self.generation:
            raise OrchardError("会话已变化，请重新定位")

    def pulse(self, pulse: Pulse) -> None:
        """WASD 和相对镜头位移共享短时钟。先释放到期轴，异常退出也释放其余输入。"""
        self.guard()
        with ExitStack() as stack:
            held = []
            for ms, positive, negative in ((pulse.right_ms, "right", "left"),
                                           (pulse.forward_ms, "forward", "backward")):
                if ms:
                    self.guard()
                    release = stack.enter_context(ExitStack())
                    release.enter_context(self.adapter.pressed(positive if ms > 0 else negative))
                    held.append((abs(ms), release))
            steps = max(1, pulse.duration_ms // 16) if pulse.dx or pulse.dy else 1
            boundaries = {round(pulse.duration_ms * i / steps) for i in range(1, steps + 1)}
            prev = 0
            for end in sorted(boundaries | {ms for ms, _ in held}):
                self.guard()
                dx, dy = (round(v * end / pulse.duration_ms) - round(v * prev / pulse.duration_ms)
                          for v in (pulse.dx, pulse.dy))
                if (dx or dy) and not relative_camera(self.rt.controller, dx, dy, humanize=False):
                    self.guard()
                    raise OrchardError("镜头输入未生效")
                self.adapter.wait((end - prev) / 1000, restore=False)
                for ms, release in held:
                    if ms == end:
                        release.close()
                prev = end

    def capture(self) -> Frame:
        frame = self.rt.capture()
        # 以实际游戏内容区域为准，允许去黑边后的 16:9。工具轮和拾取还未验证超宽屏。
        if self.rt.viewport.aspect_dev > 1 + RATIO_TOLERANCE:
            raise OrchardError("地图选树暂仅支持 16:9 或 16:10，请调整游戏窗口")
        return frame

    def _uid_strip(self, frame: Frame, roi: tuple[int, int, int, int]) -> str:
        hits = self.rt.ocr(roi=roi, frame=frame, anchor="world", unfiltered=True)
        # 快捷栏图标也会被高分识别成数字，只拼接穿过最下方文字中心的片段。
        line_y = max((h.box[1] + h.box[3] // 2 for h in hits if h.score >= UID_OCR_MIN_SCORE), default=-1)
        parts = []
        for hit in sorted(hits, key=lambda h: h.box[0]):
            if not hit.box[1] <= line_y < hit.box[1] + hit.box[3]:
                continue
            if hit.score >= UID_OCR_MIN_SCORE:
                parts.append(hit)
            elif parts and hit.text.isdecimal():
                # 不能把缺失末位的 UID 绑定到短号。
                x, _, w, h = parts[-1].box
                if hit.box[0] <= x + w + h:
                    return ""
        return "".join(hit.text for hit in parts)

    def read_uid(self, frame: Frame) -> str | None:
        uid = self._labelled_uid(frame)
        if uid is None and (uncovered := uncovered_frame(self.rt)) is not None:
            uid = self._labelled_uid(uncovered)
        return uid

    def _labelled_uid(self, frame: Frame) -> str | None:
        text = self._uid_strip(frame, compute_uid_ocr_roi(frame.shape))
        if text.isdecimal():
            # 夜间快捷栏会遮住标签。只在同一帧的小区域读到标签且数字一致时采信。
            strip = scale_bottom_anchored_roi((1120, 695, 160, 25), self.rt.capture_vertical_scale)
            labelled = self._uid_strip(frame, strip)
            uid = extract_uid_from_texts([labelled], require_full_label=True)
            return uid if uid == text else None
        return extract_uid_from_texts([text], require_full_label=True)

    def identify_account(self) -> str | None:
        previous = None
        for i in range(UID_READ_ATTEMPTS):
            if i:
                self.rt.sleep(UID_RETRY_INTERVAL)
            uid = self.read_uid(self.capture())
            if uid and previous:
                return uid if uid == previous else None
            previous = uid
        return None

    def hud(self) -> Frame:
        self.guard()
        frame = self.capture()
        if not self.vision.is_tool_visible(frame, runtime=self.rt) or self.dialogue.detect(frame) is not None:
            raise OrchardError("当前不在可操作的游戏画面")
        return frame

    def _wait_map(self, opening: bool) -> Frame:
        """切换期间可能全黑。等界面和名牌在两帧内稳定，不在过渡画面重复按 M。"""
        stable = 0
        last_mark = None
        for _ in range(32):
            self.guard()
            raw = self.capture()
            is_map = map_open(raw, self.rt.viewport)
            ready = is_map if opening else not is_map and self.vision.is_tool_visible(raw, runtime=self.rt)
            stable = stable + 1 if ready else 0
            frame = raw
            if ready and opening:
                frame = reference_view(raw, self.rt.viewport)
                try:
                    mark = player(frame)
                except OrchardError:
                    mark = None
                if ((last_mark is None) != (mark is None)
                        or (last_mark is not None and mark is not None and last_mark.distance(mark) > 1.5)):
                    stable = 1
                last_mark = mark
            if stable >= 2:
                if opening and not self.language_checked:
                    header = scale_vertical_roi(MAP_HEADER_ROI, self.rt.viewport.vertical_scale, anchor_y=0)
                    tabs = scale_bottom_anchored_roi(MAP_TABS_ROI, self.rt.viewport.vertical_scale)
                    if (self.rt.find_text(("区域负荷", "负荷显示"), roi=header, frame=raw) is None
                            and self.rt.find_text(("友邻", "设施"), roi=tabs, frame=raw) is None):
                        raise OrchardError("未确认简体中文地图，请检查游戏语言或遮挡。仅支持简体中文游戏界面")
                    self.language_checked = True
                return frame
            self.rt.sleep(.085)
        raise OrchardError("地图切换超时，停止输入")

    def close_map(self) -> None:
        self.guard()
        if not map_open(self.capture(), self.rt.viewport):
            raise OrchardError("未确认地图，拒绝切换")
        controls.hold_binding_timed(self.adapter, "map", .14)
        self.rt.sleep(.10)
        self._wait_map(False)
        self.hud()

    def drag(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        self.guard()
        if not map_open(self.capture(), self.rt.viewport):
            raise OrchardError("地图已关闭，停止拖动")
        view = self.rt.viewport
        if not self.rt.swipe(*map_point(view, *start), *map_point(view, *end),
                             duration_ms=275, end_hold_ms=135, post_delay=.52):
            self.guard()
            raise OrchardError("地图拖动失败")

    def _short_pan(self, frame: Frame) -> Frame | None:
        """下沿头像栏遮住名牌时只短拖两次，选树坐标仅用于引导拖图。"""
        hints = [p for p in self.selection.edge_hints if p.y >= 540] if self.opts.selection else []
        if not hints:
            return None
        hint = next((p for p in hints if bottom_nameplate_hint(frame, p)), None)
        if hint is None:
            direction, _, _ = plan_pan_direction(locate_map_player(frame))
            if direction != "south":
                return None
        dx = max(-88, min(88, round((hint.x - 640) / 5))) if hint else 0
        for _ in range(2):
            before = frame
            self.drag((640 + dx // 2, 400), (640 - dx // 2, 235))
            frame = self._wait_map(True)
            try:
                player(frame)
            except OrchardError:
                # 只有在第一次拖动未生效时才重试。
                if float(cv2.absdiff(before[100:470, 155:1125], frame[100:470, 155:1125]).mean()) >= 4:
                    break
                continue
            return frame
        return None

    @contextmanager
    def _on_exit(self, cleanup: Callable[[], None], *, requires_focus: bool = False) -> Generator[None, None, None]:
        """恢复操作独立失败时照常报错，已有根因时追加说明。停止后只做无输入的收尾。"""
        def finish() -> None:
            if requires_focus:
                self.guard()
            cleanup()

        try:
            yield
        except Exception as primary:
            if not requires_focus or not isinstance(primary, (TaskStopped, FocusLost)):
                try:
                    finish()
                except (TaskStopped, FocusLost) as stop:
                    raise stop from primary
                except Exception as error:
                    primary.add_note(f"收尾时另有错误，{error}")
                    raise primary from error
            raise
        else:
            finish()

    def _close_if_open(self) -> None:
        if map_open(self.capture(), self.rt.viewport):
            self.close_map()

    def _restore_view(self, undo: list[Pulse]) -> None:
        if undo:
            self.play(tuple(reversed(undo)))

    def map_frame(self, *, scan: bool = False) -> Frame:
        self.guard()
        if not map_open(self.capture(), self.rt.viewport):
            self.hud()
            controls.hold_binding_timed(self.adapter, "map", .14)
            self.rt.sleep(.12)
        with self._on_exit(self._close_if_open, requires_focus=True):
            frame = self._wait_map(True)
            for retry in range(2):
                try:
                    player(frame)
                    break
                except OrchardError:
                    if retry == 0:
                        self.rt.sleep(.23)
                        frame = self._wait_map(True)
            else:
                shifted = self._short_pan(frame)
                if shifted is not None:
                    frame = shifted
                else:
                    found = locate_player_on_map_4way(self.rt, max_swipes=8)
                    if not found["found"] or found["frame"] is None:
                        raise OrchardError("当前视野找不到角色，请打开地图重新定位")
                    frame = reference_view(found["frame"], self.rt.viewport)
                    player(frame)
            if scan:
                self.scan(frame)
        self.hud()
        return frame

    def scan(self, first: Frame) -> None:
        start = player(first)
        atlas = Atlas(first)
        # 向外拖两圈。各方向的步长保留足够多的重叠地标。
        directions = [(380, 0), (0, 220), (-380, 0), (0, -220)]
        offsets = [directions[i % 4] for i in range(9) for _ in range(min(4, i // 2 + 1))]
        for i, (dx, dy) in enumerate(offsets, 1):
            self.drag((640 - dx // 2, 320 - dy // 2), (640 + dx // 2, 320 + dy // 2))
            raw = self.capture()
            if not map_open(raw, self.rt.viewport):
                raise OrchardError("拖动后地图不可见")
            atlas.add(reference_view(raw, self.rt.viewport))
            self.status(f"扫描地图 {i}/{len(offsets)}")
            self.rt.log(f"地图扫描 {i}/{len(offsets)}，已拼接 {len(atlas.frames)} 个视野", detail=i % 4 != 0)
        publish(self.folder, atlas, start)
        token = version((self.folder / "base.png").read_bytes(), (self.folder / "atlas.png").read_bytes())
        uid = self.identify_account()
        if uid:
            Ledger(self.folder, uid, server_day_key).refresh_picker(token)
        else:
            self.rt.log("未确认账号，本次选树页不显示当日进度")
        self.rt.log(f"扫描完成，{len(atlas.frames)} 个视野，{len(atlas.points)} 个候选。"
                    "请打开林区目录的 picker.html，选树后将选树码粘贴回本任务。")

    def play(self, pulses: tuple[Pulse, ...]) -> None:
        for i, pulse in enumerate(pulses):
            if i:
                self.rt.sleep(.016)
            self.pulse(pulse)
        if pulses:
            self.rt.sleep(.20)

    def view_steps(self, steps: tuple[Pulse, ...]) -> tuple[Pulse, ...]:
        if len(steps) >= 3 and visible_score(reference_view(self.hud(), self.rt.viewport)) < .25:
            return look_while_walking(steps)
        return steps

    def prompt(self, frame: Frame) -> bool:
        hit = self.pickup.detect(frame, runtime=self.rt)
        return hit is not None and hit.label == PICKUP_LABEL_PICK

    def read_feed(self, frame: Frame) -> tuple[Counter[str], Frame]:
        roi = scale_vertical_roi((0, 352, 310, 192), self.rt.capture_vertical_scale, anchor_y=360)
        hits = self.rt.ocr(roi=roi, frame=frame)
        return read_receipt(frame, self.rt.capture_vertical_scale,
                            ((h.text, h.score, h.box) for h in hits))

    def feed(self, frame: Frame) -> Counter[str]:
        return self.read_feed(frame)[0]

    def energy(self, frame: Frame) -> int | None:
        status = self.food.inspect(frame)
        if not status.hud_visible:
            return None
        roi = scale_bottom_anchored_roi((1005, 557, 40, 32), self.rt.capture_vertical_scale, pad_y=2)
        readings = [int(h.text) for h in self.rt.ocr(roi=roi, frame=frame)
                    if h.text.isdecimal() and h.score >= .8 and 0 <= int(h.text) <= 100]
        # 橙色零值会闪烁。仅有提示横幅或读数冲突时不推定为零。
        if status.hunger_zero:
            return 0 if not readings or readings == [0] else None
        return readings[0] if len(readings) == 1 else None

    def collect(self, frame: Frame, attempt: Attempt | None = None, *, recovery: bool = False) -> int:
        if not self.prompt(frame):
            return 0
        tracker = Receipts(*self.read_feed(frame))
        received = 0
        self.status("拾取并核对到账提示")
        self.guard()
        start = task_time.monotonic()
        controls.hold_binding_timed(self.adapter, "interact", 1.05)
        for _ in range(32):
            self.rt.sleep(.11)
            current = self.hud()
            added = tracker.observe(*self.read_feed(current))
            if added:
                # 某一页到账之后即使切出，也不能丢失已核实的收获。
                self.book.receive(added, attempt, recovery=recovery)
                self.save_progress()
                received += added.total()
                self.status(f"本次拾取木材 {received} 份")
            elapsed = task_time.monotonic() - start
            if elapsed >= 6.2:
                break
            if tracker.settled(elapsed) and not self.prompt(current):
                break
        return received

    def probe_canopy(self, frame: Frame, attempt: Attempt | None = None) -> None:
        """仅在树旁调整镜头。小步观察两侧背景，检测到俯视限位时不再下压。"""
        self.status("检查树冠遮挡" if attempt is None else "检查树下掉落")
        undo: list[Pulse] = []
        anchor = SceneTrack(reference_view(frame, self.rt.viewport))
        amount = 60
        with self._on_exit(lambda: self._restore_view(undo), requires_focus=True):
            for _ in range(2):
                self.pulse(Pulse(dy=amount, duration_ms=100))
                undo.append(Pulse(dy=-amount, duration_ms=100))
                self.rt.sleep(.14)
                view = self.hud()
                track = SceneTrack(reference_view(view, self.rt.viewport))
                response = anchor.pitch_response(track)
                if response is not None and abs(response) < .8:
                    self.rt.sleep(.12)
                    view = self.hud()
                    track = SceneTrack(reference_view(view, self.rt.viewport))
                    response = anchor.pitch_response(track)
                limited = response is not None and abs(response) < .8 and anchor.unchanged(track)
                if limited:
                    # 到限位时该步没有生效，反向发等量输入反而会使视角漂移。
                    undo.pop()
                if self.prompt(view):
                    self.collect(view, attempt, recovery=attempt is not None)
                    return
                if limited or response is None:
                    return
                amount = round(min(90., max(30., 12. * amount / max(1., abs(response)))))
                anchor = track

    def ensure_stamina(self) -> None:
        """零值有闪烁动画。仅在可操作画面复核，复用原有补给开关和食物检查。"""
        previous = self.book.attempts[-1].levels if self.book.attempts else ()
        low = previous[-1:] in ((0,), (1,), (2,))
        low_sample = None
        unreadable = False
        for i in range(4):
            if i:
                self.rt.sleep(.12)
            frame = self.hud()
            status = self.food.inspect_resident(frame, hud_clear=True, now=task_time.monotonic())
            if not status.hud_visible:
                low_sample = None
                if not low and not unreadable:
                    return
                continue
            needs_food = status.hunger_zero or status.low_stamina_toast
            if not needs_food:
                level = self.energy(frame)
                if level is None:
                    unreadable = True
                    low_sample = None
                    continue
                if level >= 3:
                    return
                low = True
                if 0 < level == low_sample:
                    needs_food = True
                low_sample = level
            if needs_food:
                self._refill_for_swing(frame)
                return
        if low or unreadable:
            raise OrchardError("无法确认体力已恢复，未挥斧")

    def _refill_for_swing(self, frame: Frame) -> None:
        """The orchard needs three energy points to reserve a complete swing."""
        self.guard()
        ok, _, _ = controls.ensure_stamina(
            self.rt, self.adapter, self.vision, self.food, frame, auto_eat=self.opts.auto_eat,
            force_eat=True, dialogue_detector=self.dialogue,
        )
        if not ok:
            if self.food.metrics.blocked or self.rt.stopped:
                raise OrchardError("体力不足，无法补给")
            raise OrchardDepleted
        for _ in range(6):
            self.rt.sleep(.15)
            frame = self.hud()
            restored = self.energy(frame)
            if restored is not None and restored >= 3:
                return
        reason = "补给后未确认体力恢复，未挥斧"
        self.food.metrics.record_stop(EatFailure.RECOVERY)
        record_task_metrics(**self.food.metrics.summary())
        self.rt.diagnostic("eat_failed", reason, image=frame, details={"minimum_energy": 3})
        raise OrchardError(reason)

    def swing(self, attempt: Attempt, frame: Frame) -> Frame:
        """同一次长按完成连击。动画期间工具图标会消失，停止输入后再等待恢复。"""
        self.guard()
        for i in range(UID_READ_ATTEMPTS):
            if i:
                self.rt.sleep(UID_RETRY_INTERVAL)
                frame = self.hud()
            if not self.vision.is_axe_equipped(frame, runtime=self.rt):
                raise OrchardError("未识别到镐斧")
            uid = self.read_uid(frame)
            if uid:
                break
        else:
            raise OrchardError("无法确认当前账号，请检查右下角 UID 是否可见，未挥斧")
        self.guard()
        tree = attempt.tree
        available = self.ledger.reserve_remaining(tree, uid)
        attempt.reserved = available
        self.save_progress()
        self.status(f"{tree.name} · 挥斧，最多 {available} 次")
        samples = [frame]
        self.guard()
        duration = (.16, 1.34, 2.60)[available - 1]
        with self.adapter.pressed("primary_action"):
            start = task_time.monotonic()
            # 按实际经过时间调度。在松开鼠标之后才做数字 OCR 和写盘。
            checks = (.65, .92, 1.12, 1.28, 1.80, 1.94, 2.22, duration)
            for deadline in checks:
                if deadline > duration:
                    continue
                self.adapter.wait(max(0., start + deadline - task_time.monotonic()), restore=False)
                self.guard()
                if deadline == duration or task_time.monotonic() - start >= duration:
                    break
                sample = self.capture()
                status = self.food.inspect(sample)
                exhausted = status.hunger_zero or (
                    status.hud_visible and status.low_stamina_toast)
                if deadline in (.65, 1.28, 1.94) or exhausted:
                    samples.append(sample)
                if exhausted:
                    break
        self.rt.sleep(.28)
        for _ in range(16):
            self.guard()
            current = self.capture()
            if len(samples) < 6:
                samples.append(current)
            if self.vision.is_tool_visible(current, runtime=self.rt) and self.dialogue.detect(current) is None:
                break
            self.rt.sleep(.095)
        else:
            raise OrchardError("挥斧结束后操作界面未恢复")
        if samples[-1] is not current:
            samples.append(current)
        attempt.levels = tuple(v for f in samples if (v := self.energy(f)) is not None)
        self.rt.log(f"{tree.name} 挥斧期间体力读数 {attempt.levels}", detail=True)
        self.save_progress()
        return current

    def check_other_side(self, tree: Tree, at: Point, route: Route, travel: Travel,
                         *, immediate: Attempt | None = None) -> Point:
        """只拾取。仅在当前目标未切换、位置明确且已确认命中时允许补记当棵。"""
        self.status(f"{tree.name} · 绕到背面拾取")
        try:
            rear = route.approach(at, travel, back_of=tree)
        except RouteBlocked:
            # 贴树时地图可能把脚下格判成障碍，此时游戏已经允许原地拾取。
            # 只检查当前的拾取提示，不再移动或挥斧，也不把散落物归给目标树。
            self.guard()
            frame = self.hud()
            if self.prompt(frame):
                self.collect(frame, recovery=True)
            raise
        except NoStand as error:
            self.ledger.defer(tree)
            self.rt.log(f"{tree.name} 背面暂无安全站位，下次只复查掉落")
            return error.at
        frame = self.hud()
        if not self.prompt(frame):
            self.rt.sleep(.16)
            frame = self.hud()
        position = rear.at
        for step in range(2):
            if self.prompt(frame):
                linked = immediate if route.near_target(rear.tree, position) else None
                items = self.collect(frame, linked, recovery=True)
                frame = self.hud()
                if self.prompt(frame):
                    self.ledger.defer(tree)
                    self.rt.log(f"{tree.name} 仍有拾取提示，保留待捡记录")
                    return position
                if items:
                    break
            if step:
                break
            self.guard()
            front = route.front_pickup(rear.tree, position, travel)
            if front is None:
                break
            position = front
            frame = self.hud()
        self.ledger.checked(self.selection.version, tree)
        return position

    @contextmanager
    def swing_view(self, tree: Tree, frame: Frame) -> Generator[Frame, None, None]:
        """站定后才横转镜头。保留较清晰的角度挥斧，在下一次移动之前回正。"""
        reference = reference_view(frame, self.rt.viewport)
        initial = visible_score(reference)
        if initial >= .25:
            yield frame
            return
        self.status(f"{tree.name} · 侧看树干")
        direction = tree.side * self.opts.heading
        anchor = SceneTrack(reference)
        for sign in (direction, -direction):
            undo: list[Pulse] = []
            with self._on_exit(lambda undo=undo: self._restore_view(undo), requires_focus=True):
                for _ in range(2):
                    self.pulse(Pulse(dx=sign * 144, duration_ms=110))
                    undo.append(Pulse(dx=-sign * 144, duration_ms=110))
                self.rt.sleep(.14)
                view = self.hud()
                threshold = max(.25, initial + .08)
                if visible_score(reference_view(view, self.rt.viewport)) >= threshold:
                    self.rt.sleep(.08)
                    view = self.hud()
                    if visible_score(reference_view(view, self.rt.viewport)) >= threshold:
                        if self.prompt(view) or self.feed(view):
                            raise OrchardError("侧看时发现旧掉落或通知，未挥斧")
                        yield view
                        return
            self.guard()
            if not anchor.restored(SceneTrack(reference_view(self.hud(), self.rt.viewport))):
                self.rt.sleep(.12)
                if not anchor.restored(SceneTrack(reference_view(self.hud(), self.rt.viewport))):
                    raise OrchardError("未确认镜头回正，停止转向，未挥斧")
        raise CanopyBlocked("两侧仍有遮挡，请调整镜头后继续，未挥斧")

    def harvest(self, visit: Approach, route: Route, travel: Travel) -> Point | None:
        tree = visit.tree
        self.ensure_stamina()
        self.collect(self.hud())  # 原有掉落只加入整场总量。
        realigned = False
        while True:
            self.status(f"{tree.name} · 正对树干")
            self.play(visit.facing)
            frame = self.hud()
            if self.prompt(frame):
                self.collect(frame)
                frame = self.hud()
            if self.prompt(frame) or self.feed(frame):
                raise OrchardError("仍有旧掉落或通知，请先清理")
            try:
                with self.swing_view(tree, frame) as aimed:
                    attempt = self.book.begin(tree, visit.at)
                    after = self.swing(attempt, aimed)
                break
            except CanopyBlocked:
                if realigned or self.ledger.count(tree):
                    raise
                self.guard()
                self.status(f"{tree.name} · 退回通道重新对齐")
                visit = route.realign(visit, travel)
                realigned = True
        frame = after if aimed is frame else self.hud()
        if not self.prompt(frame):
            self.rt.sleep(.36)
            frame = self.hud()
        if attempt.hit and not self.prompt(frame) and visible_score(reference_view(frame, self.rt.viewport)) < .25:
            self.probe_canopy(frame, attempt)
            frame = self.hud()
        self.collect(frame, attempt)
        measured = None
        if attempt.hit:
            current = self.hud()
            if self.prompt(current):
                self.collect(current, attempt, recovery=True)
                current = self.hud()
            if not attempt.confirmed:
                at = travel((), tree.foot())
                measured = self.check_other_side(tree, at, route, travel, immediate=attempt)
            elif attempt.wood >= (attempt.observed_cost or 0) and not self.prompt(current):
                self.ledger.checked(self.selection.version, tree)
        self.save_progress()
        if not attempt.confirmed:
            reason = "未确认体力下降" if not attempt.hit else "未核实木材到账"
            self.rt.log(f"{tree.name} ({tree.center.x:g}, {tree.center.y:g}) {reason}，"
                        "未计入完成，不重复挥斧")
            if len(self.book.attempts) >= 3 and not any(a.hit for a in self.book.attempts[-3:]):
                raise OrchardError("连续三棵未确认命中，请检查朝向、地形与可用体力")
            return measured
        self.status(f"{tree.name} · 已确认到账")
        self.rt.log(f"{tree.name} 到账 {attempt.wood} 份，已确认 {len(self.book.confirmed)} 棵，本场木材 {self.book.total.total()} 份")
        return measured

    def run(self) -> bool:
        try:
            session = active_session()
            if session is None:
                raise OrchardError("缺少前台任务会话，无法安全执行地图选树")
            with (session.continuous_foreground(),
                  progress_overlay(self.rt, on_focus_loss=session.note_focus_loss) as display):
                self.display = display
                return self.execute()
        finally:
            self.adapter.release()
            if self.opts.selection is not None:
                confirmed = len(self.book.confirmed)
                record_task_metrics(orchard_mode="harvest", trees_chopped=confirmed)
                details = "、".join(f"{k}×{n}" for k, n in self.book.total.items()) or "无"
                self.rt.log(f"林区本次确认 {confirmed} 棵，全部木材通知 {details}", after_stop=True)
            else:
                record_task_metrics(orchard_mode="scan")

    def execute(self) -> bool:
        self.guard()
        if self.opts.selection is None:
            self.map_frame(scan=True)
            return True
        wood_names()
        uid = self.identify_account()
        if not uid:
            raise OrchardError("未能连续确认当前账号，请检查右下角 UID 是否可见")
        self.ledger = Ledger(self.folder, uid, server_day_key)
        selection = self.selection
        base, canvas = selection.load(self.folder)
        grid, floor = terrain(canvas, selection)
        trees = [Tree(f"T{i:02}", p, 1, 40.) for i, p in enumerate(selection.trees, 1)]
        attempted, credited = self.ledger.selection_status(selection.version, trees)
        navigator = Route(trees, attempted, heading=self.opts.heading, interval=160,
                          grid=grid, floor=floor, atlas=canvas)
        self.goal = len(navigator.remaining)
        pending = self.ledger.returns(selection.version, trees, navigator.remaining)
        self.status("核对路线")
        self.rt.log(f"已选 {len(trees)} 棵，已有木材凭证 {len(credited)} 棵，"
                    f"今日未尝试 {self.goal} 棵，待复查 {len(pending)} 棵")
        if not self.goal and not pending:
            self.ledger.refresh_picker(selection.version)
            if len(credited) < len(trees):
                self.rt.log("部分树位已尝试但没有可归属的木材凭证，今天不再挥斧")
            return len(credited) == len(trees)

        locator = OrchardLocator(base, canvas, selection.edge_hints)
        at = locator.position(self.map_frame())
        self.guard()
        if self.goal and not ensure_axe_equipped(self.rt, self.adapter, self.vision):
            raise OrchardError("请先装备镐斧")
        self.guard()
        controls.ensure_walk_mode(self.rt, self.adapter, self.hud())
        self.save_progress()

        def travel(pulses: tuple[Pulse, ...], goal: Point) -> Point:
            self.play(pulses)
            return locator.position(self.map_frame(), goal)

        with self._on_exit(lambda: self.ledger.refresh_picker(selection.version)):
            for i in range(self.goal):
                self.status(f"前往第 {i+1} 棵")
                visit = navigator.approach(at, travel, prepare=self.view_steps)
                measured = self.harvest(visit, navigator, travel)
                pending = self.ledger.returns(selection.version, trees, navigator.remaining)
                if i + 1 < self.goal or pending:
                    at = measured or travel((), visit.tree.foot())
            for tree in pending:
                self.guard()
                at = self.check_other_side(tree, at, navigator, travel)
            if pending:
                self.save_progress()
            return not self.ledger.has_deferred() and len(credited) + len(self.book.confirmed) == len(trees)


def run_orchard(rt: Runtime, params: Mapping[str, object]) -> bool:
    if sys.platform != "win32" or not is_win32_controller_info(rt.controller.info):
        rt.log("地图选树仅支持 Windows 前台游戏窗口，请切换控制器或选择已有路线。")
        return False
    try:
        return Controller(rt, Options.parse(params)).run()
    except OrchardDepleted:
        return not rt.stopped
    except (FocusLost, OrchardError, RecordError, OSError, json.JSONDecodeError, cv2.error) as error:
        if isinstance(error, FocusLost):
            record_task_metrics(orchard_pause_reason="focus_lost")
        if isinstance(error, PermissionError):
            rt.log("林区任务暂停，请检查配置目录的读取和写入权限，或关闭正在占用地图文件的程序。")
        else:
            rt.log(f"林区任务暂停，{error}")
        for note in getattr(error, "__notes__", ()):
            rt.log(note, detail=True)
        return False
