"""The ledgers of what the player catches while the resident assist is on: fish, shells and insects.

More than one kind of help writes into them: fishing its reels, tongs and net where the player is, the statistics what they see
on the pictures, dialogues what they say. They share one `ResidentAccountResolver`, which knows a UID that was cut off.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
import time
from typing import Any, Protocol

from obsyc.agent.client_events import CatchTiming, confirmed, trace_now
from obsyc.agent.debug_hud import emit_harvest, resend_harvest
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.file_io import RecordError
from obsyc.agent.fishing_stats import FishingSessionTracker
from obsyc.agent.stats_accounts import (
    ResidentAccountResolver,
    detect_account_key,
    is_multi_account_stats_enabled,
)
from obsyc.agent.harvest_stats import HarvestSessionTracker, amend_closed_catch
from .harvest_vision import CreatureCatchObservation, ResidentHarvestWatcher
from obsyc.agent.img_types import Frame, OCRHit
from obsyc.agent.stats_sessions import run_plan_id
from obsyc.agent.task_control import TaskStopped


_Tracker = FishingSessionTracker | HarvestSessionTracker


class _ResidentHarvestRuntime(Protocol):
    @property
    def capture_vertical_scale(self) -> float: ...

    def capture(self) -> Frame: ...

    def ocr(
        self,
        *,
        roi: Sequence[int] = ...,
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...


class ResidentHarvestCoordinator:
    """Manages resident fishing, shore, and insect session trackers and shared UID resolution."""

    def __init__(
        self,
        *,
        harvest_stats_on: bool,
        log_fn: Callable[[str], None] | None = None,
        root: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._log_fn = log_fn
        self._root = root
        self._run_id = run_plan_id()
        self.watcher: ResidentHarvestWatcher | None = None
        if harvest_stats_on:
            self.watch()
        self.account_resolver = ResidentAccountResolver(root=root)
        self.fishing_tracker: FishingSessionTracker | None = None
        self.shore_tracker: HarvestSessionTracker | None = None
        self.insect_tracker: HarvestSessionTracker | None = None
        self.session_reels: int = 0
        self.bg_reels: int = 0
        self.fishing_timeouts: int = 0
        self.shore_catches: int = 0
        self.insect_catches: int = 0
        self._scene = "idle"

        self._pending: dict[str, Any] | None = None
        self._retry_at = 0.0
        self._pending_upgrades: deque[CreatureCatchObservation] = deque(maxlen=32)
        self._upgrade_retry_at = 0.0
        self._pending_closes: deque[tuple[_Tracker, dict[str, Any]]] = deque(maxlen=16)
        self._close_retry_at = 0.0

    def watch(self) -> None:
        """Look for what is caught on the pictures as well, and in what a dialogue says."""
        self.watcher = ResidentHarvestWatcher()

    def _current_harvest(self, scene: str) -> HarvestSessionTracker | None:
        tracker = self.shore_tracker if scene == "shore" else self.insect_tracker
        if not tracker or not tracker.catches or tracker.day_key != server_day_key():
            return None
        key = self.account_resolver.account_for(enabled=is_multi_account_stats_enabled(self._root))
        return tracker if tracker.account_key == (key or "default") else None

    def activity(self, scene: str) -> None:
        self._scene = scene
        fields: dict[str, Any] = {}
        if scene in ("insect", "shore"):
            tracker = self._current_harvest(scene)
            snapshot = tracker.committed_activity() if tracker is not None else None
            fields = snapshot or {"caught": False, "sessionId": "empty"}
        if self._run_id:
            fields.update(runId=self._run_id, dayKey=server_day_key())
        packet = emit_harvest(scene, root=self._root, **fields)
        if scene == "idle":
            self._pending = None
            resend_harvest(packet, root=self._root)
        else:
            self._pending = packet
            # Allow one endpoint cache refresh before retrying on the assist loop.
            self._retry_at = self._clock() + 1.1

    def retry_activity(self, now: float) -> None:
        if self._pending_closes and now >= self._close_retry_at:
            self._retry_close(now)
        if self._pending_upgrades and now >= self._upgrade_retry_at:
            self._retry_upgrade(now)
        packet = self._pending
        if packet is None or now < self._retry_at:
            return
        self._pending = None
        if now - self._retry_at > 2.0:
            return
        if packet.get("caught"):
            tracker = self._current_harvest(self._scene)
            if tracker is None or not tracker.matches_activity(packet["sessionId"], packet["revision"]):
                return
        resend_harvest(packet, root=self._root)

    def _log(self, msg: str) -> None:
        if self._log_fn is not None:
            self._log_fn(msg)

    def resolve_account_key(
        self,
        runtime: _ResidentHarvestRuntime,
        probe_frame: Frame | None,
    ) -> str | None:
        if not is_multi_account_stats_enabled(self._root):
            self.account_resolver.reset()
            return None
        raw_key = None if probe_frame is None else detect_account_key(runtime, frame=probe_frame, root=self._root)
        return self.account_resolver.resolve(raw_key)

    def _ensure_fishing_tracker(
        self,
        detected_key: str | None,
        *,
        include_current_reel_in_next: bool = False,
        current_used_background: bool = False,
    ) -> FishingSessionTracker:
        multi_enabled = is_multi_account_stats_enabled(self._root)
        detected_key = self.account_resolver.account_for(detected_key, enabled=multi_enabled)
        eff_key = detected_key or "default"
        cur_day = server_day_key()
        if self.fishing_tracker is not None:
            current_key = self.fishing_tracker.account_key or "default"
            if multi_enabled and detected_key is not None and current_key == "default":
                if self.fishing_tracker.bind_account_key(detected_key):
                    current_key = detected_key
                    self._rebind_recent(self.fishing_tracker)
            switched_to_default = (not multi_enabled) and current_key != "default"
            account_changed = switched_to_default or (
                multi_enabled and current_key != eff_key
            )
            day_changed = self.fishing_tracker.day_key != cur_day
            if account_changed or day_changed:
                prev_casts = (
                    max(0, self.session_reels - 1)
                    if include_current_reel_in_next
                    else self.session_reels
                )
                prev_bg_reels = (
                    max(0, self.bg_reels - (1 if current_used_background else 0))
                    if include_current_reel_in_next
                    else self.bg_reels
                )
                if day_changed and not account_changed:
                    stop_reason = "跨日切换"
                elif switched_to_default:
                    stop_reason = "关闭多账号统计"
                else:
                    stop_reason = "识别到账号" if current_key == "default" else "切换账号"
                self._retire(self.fishing_tracker, stop_reason, casts=prev_casts, background=prev_bg_reels)
                if account_changed and current_key != "default" and multi_enabled:
                    self._log("检测到游戏账号切换，已自动拆分常驻渔获统计场次。")
                self.session_reels = 1 if include_current_reel_in_next else 0
                self.bg_reels = (
                    1 if (include_current_reel_in_next and current_used_background) else 0
                )
        if self.fishing_tracker is None:
            self.fishing_tracker = FishingSessionTracker(
                "assist",
                record_harvest=True,
                root=self._root,
                account_key=eff_key,
            )
        return self.fishing_tracker

    def _ensure_harvest_tracker(
        self,
        kind: str,
        detected_key: str | None,
    ) -> HarvestSessionTracker:
        multi_enabled = is_multi_account_stats_enabled(self._root)
        detected_key = self.account_resolver.account_for(detected_key, enabled=multi_enabled)
        eff_key = detected_key or "default"
        cur_day = server_day_key()
        tracker = self.shore_tracker if kind == "shore" else self.insect_tracker
        if tracker is not None:
            current_key = tracker.account_key or "default"
            if multi_enabled and detected_key is not None and current_key == "default":
                if tracker.bind_account_key(detected_key):
                    current_key = detected_key
                    self._rebind_recent(tracker)
            switched_to_default = (not multi_enabled) and current_key != "default"
            account_changed = switched_to_default or (
                multi_enabled and current_key != eff_key
            )
            day_changed = tracker.day_key != cur_day
            if account_changed or day_changed:
                if day_changed and not account_changed:
                    stop_reason = "跨日切换"
                elif switched_to_default:
                    stop_reason = "关闭多账号统计"
                else:
                    stop_reason = "识别到账号" if current_key == "default" else "切换账号"
                self._retire(tracker, stop_reason)
                tracker = None
        if tracker is None:
            tracker = HarvestSessionTracker(
                "shore" if kind == "shore" else "insect",
                root=self._root,
                account_key=eff_key,
            )
        if kind == "shore":
            self.shore_tracker = tracker
        else:
            self.insect_tracker = tracker
        return tracker

    def record_assist_fishing_reel(self, *, used_background: bool) -> None:
        self.activity("fish")
        self.session_reels += 1
        if used_background:
            self.bg_reels += 1

    def _flush_fishing_progress(self, *, force: bool = False) -> None:
        tracker = self.fishing_tracker
        if tracker is None:
            return
        tracker.sync(
            casts=self.session_reels,
            timeouts=self.fishing_timeouts,
            meta={"background_reels": self.bg_reels},
        )
        tracker.flush(force=force)

    def record_assist_fishing_catch(
        self,
        runtime: _ResidentHarvestRuntime,
        *,
        probe_frame: Frame | None,
        caught_name: str | None,
        rarity: str | None,
        is_radiant: bool,
        is_new: bool,
        red_events: int,
        used_background: bool,
        now: float,
        timing: CatchTiming | None = None,
    ) -> None:
        detected_key = self.resolve_account_key(runtime, probe_frame)
        tracker = self._ensure_fishing_tracker(
            detected_key,
            include_current_reel_in_next=True,
            current_used_background=used_background,
        )
        tracker.record_catch(
            caught_name,
            timing=timing,
            rarity=rarity,
            is_radiant=is_radiant,
            is_new=is_new,
            red_pauses=red_events,
            casts=self.session_reels,
            timeouts=self.fishing_timeouts,
            meta={"background_reels": self.bg_reels},
        )
        if self.watcher is not None:
            self.watcher.suppress_fish(caught_name, now)

    def record_assist_fishing_uncaught_reel(
        self,
        runtime: _ResidentHarvestRuntime,
        *,
        probe_frame: Frame | None,
        used_background: bool,
        timed_out: bool,
    ) -> None:
        detected_key = self.resolve_account_key(runtime, probe_frame)
        self._ensure_fishing_tracker(
            detected_key,
            include_current_reel_in_next=True,
            current_used_background=used_background,
        )
        if timed_out:
            self.fishing_timeouts += 1
        self._flush_fishing_progress(force=True)

    def _rebind_recent(self, tracker: _Tracker) -> None:
        # An initial failed default write can bind directly, without a disk migration.
        if self.watcher is not None:
            self.watcher.bind_session_account(tracker.session_id, tracker.account_key)
        for obs in self._pending_upgrades:
            if obs.origin is not None and obs.origin.session_id == tracker.session_id:
                obs.origin.account_key = tracker.account_key

    def _queue_close(self, tracker: _Tracker, kwargs: dict[str, Any]) -> None:
        if len(self._pending_closes) == self._pending_closes.maxlen:
            self._log("常驻收获统计结算队列已满，最早的场次未能关闭。")
        self._pending_closes.append((tracker, kwargs))

    def _retry_close(self, now: float) -> None:
        tracker, kwargs = self._pending_closes.popleft()
        if not self._finish_or_queue(tracker, kwargs):
            self._close_retry_at = now + 1.0

    def _finish_or_queue(self, tracker: _Tracker, kwargs: dict[str, Any]) -> bool:
        """Return False only when there is still work queued for this session."""
        try:
            if tracker.finish(**kwargs):
                return True
        except OSError:
            pass
        except (ValueError, TypeError, AttributeError):
            self._log("常驻收获统计结算失败，场次数据格式无效。")
            return True
        if not tracker.needs_close_retry():
            return True
        self._queue_close(tracker, kwargs)
        return False

    def _retire(
        self, tracker: _Tracker, reason: str = "", *,
        casts: int | None = None, background: int | None = None,
    ) -> None:
        # The retry queue becomes the sole owner of a failed close. A later
        # catch must never reuse a retired tracker or its fishing counters.
        kwargs: dict[str, Any] = {"status": "completed", "stop_reason": reason}
        if isinstance(tracker, FishingSessionTracker):
            kwargs.update(
                casts=self.session_reels if casts is None else casts,
                timeouts=self.fishing_timeouts,
                meta={"background_reels": self.bg_reels if background is None else background},
            )
            self.fishing_tracker = None
            self.session_reels = self.bg_reels = self.fishing_timeouts = 0
        elif tracker is self.shore_tracker:
            self.shore_tracker = None
        else:
            self.insect_tracker = None
        self._finish_or_queue(tracker, kwargs)

    def _retry_upgrade(self, now: float) -> None:
        # One observation per tick. A missing/cleared target is terminal, while
        # a transient I/O failure retains the observation independently of OCR.
        obs = self._pending_upgrades.popleft()
        origin = obs.origin
        if origin is None or not origin.session_id:
            return
        try:
            tracker = self._tracker_for(obs.kind)
            if tracker is not None and tracker.accepts_upgrade(origin.session_id):
                # The dialogue itself can be the first observation past reset.
                # Finish the original slice without opening a new one.
                reason = "跨日切换" if tracker.day_key != server_day_key() else "切换账号"
                self._retire(tracker, reason)
            # A queued close will replace the entire ledger entry. Do not patch
            # a running/interrupted row or discard the observation as missing.
            if any(pending.session_id == origin.session_id for pending, _ in self._pending_closes):
                self._pending_upgrades.append(obs)
                self._upgrade_retry_at = now + 1.0
                return
            amend_closed_catch(
                root=self._root, kind=obs.kind, account_key=origin.account_key,
                day_key=origin.day_key, session_id=origin.session_id, name=obs.name,
                is_new=obs.is_new, is_radiant=obs.is_radiant,
            )
        except RecordError:
            self._pending_upgrades.append(obs)
            self._upgrade_retry_at = now + 1.0
        except (ValueError, TypeError, AttributeError):
            self._log("常驻收获统计补录失败，原场次数据格式无效。")

    def _tracker_for(self, kind: str) -> FishingSessionTracker | HarvestSessionTracker | None:
        if kind == "fish":
            return self.fishing_tracker
        return self.shore_tracker if kind == "shore" else self.insect_tracker

    def _apply_upgrade(self, obs: CreatureCatchObservation, detected_key: str | None) -> None:
        tracker = self._tracker_for(obs.kind)
        origin = obs.origin
        account = self.account_resolver.account_for(
            detected_key, enabled=is_multi_account_stats_enabled(self._root),
        ) or "default"
        if (
            tracker is None or tracker.day_key != server_day_key() or tracker.account_key != account
            or not tracker.accepts_upgrade(origin.session_id if origin is not None else None)
        ):
            # Stale, unbound dialogues cannot create a session or select a new one.
            if origin is None or not origin.session_id:
                return
            if len(self._pending_upgrades) == self._pending_upgrades.maxlen:
                self._log("常驻收获统计补录队列已满，最早的补录未能写入。")
            self._pending_upgrades.append(obs)
            if len(self._pending_upgrades) == 1:
                self._retry_upgrade(self._clock())
            return
        if not tracker.upgrade_recent_catch(
            obs.name, is_radiant=obs.is_radiant, is_new=obs.is_new,
        ):
            return
        if self._scene == obs.kind and obs.kind != "fish":
            self.activity(obs.kind)
        tag = "【焕彩】" if obs.is_radiant else ("【新图鉴】" if obs.is_new else "")
        self._log(f"常驻收获统计补充记录：{obs.name}{tag}。")

    def _apply_observation(
        self,
        runtime: _ResidentHarvestRuntime,
        obs: CreatureCatchObservation,
        probe_frame: Frame | None,
        *,
        mode: str = "record",
        timing: CatchTiming | None = None,
    ) -> None:
        detected_key = self.resolve_account_key(runtime, probe_frame)
        if mode == "upgrade":
            self._apply_upgrade(obs, detected_key)
            return

        if obs.kind == "fish":
            self.activity("fish")
            tracker = self._ensure_fishing_tracker(detected_key)
            owner = tracker.record_catch(
                obs.name, rarity=obs.rarity, is_radiant=obs.is_radiant, is_new=obs.is_new,
                timing=timing, casts=self.session_reels, timeouts=self.fishing_timeouts,
                meta={"background_reels": self.bg_reels},
            )
            kind_label = "渔获"
        else:
            tracker = self._ensure_harvest_tracker(obs.kind, detected_key)
            owner = tracker.record_catch(
                obs.name, timing=timing, rarity=obs.rarity, is_radiant=obs.is_radiant, is_new=obs.is_new,
            )
            if obs.kind == "shore":
                self.shore_catches += 1
            else:
                self.insect_catches += 1
            self.activity(obs.kind)
            kind_label = "赶海" if obs.kind == "shore" else "捕虫"
        if obs.origin is not None:
            obs.origin.day_key, obs.origin.session_id = owner
            obs.origin.account_key = tracker.account_key
        tag = "【焕彩】" if obs.is_radiant else ("【新图鉴】" if obs.is_new else "")
        self._log(f"常驻收获统计记录{kind_label}：{obs.name}{tag}。")

    def observe_toast(
        self,
        runtime: _ResidentHarvestRuntime,
        frame: Frame,
        now: float,
    ) -> bool:
        if self.watcher is None:
            return False
        acted = False
        try:
            started = trace_now()
            observations = self.watcher.observe_toast(runtime, frame, now)
            timing = confirmed(started) if observations else None
            for obs in observations:
                self._apply_observation(runtime, obs, frame, mode="record", timing=timing)
                acted = True
        except TaskStopped:
            raise
        except Exception:
            pass
        return acted

    def observe_dialogue(
        self,
        runtime: _ResidentHarvestRuntime,
        probe_frame: Frame,
        now: float,
        *,
        dialogue_sig: Any = None,
        sig_changed: bool = True,
    ) -> None:
        if self.watcher is None:
            return
        try:
            started = trace_now()
            event = self.watcher.observe_dialogue(
                runtime,
                probe_frame,
                now,
                dialogue_sig=dialogue_sig,
                sig_changed=sig_changed,
            )
            if event is not None:
                self._apply_observation(runtime, event.observation, probe_frame, mode=event.mode, timing=confirmed(started))
        except TaskStopped:
            raise
        except Exception:
            pass

    def reset_dialogue_sig(self) -> None:
        if self.watcher is not None:
            self.watcher.reset_dialogue_sig()

    def finish_all(self) -> None:
        try:
            # Snapshot each queue length: requeued failures wait for another
            # opportunity and cannot starve later work or spin during shutdown.
            now = self._clock()
            for _ in range(len(self._pending_closes)):
                self._retry_close(now)
            for tracker in (self.fishing_tracker, self.shore_tracker, self.insect_tracker):
                if tracker is None:
                    continue
                try:
                    self._retire(tracker)
                except TaskStopped:
                    raise
                except Exception:
                    self._log("常驻收获统计未能完成最终写入，请核对统计账本。")
            for _ in range(len(self._pending_upgrades)):
                self._retry_upgrade(now)
            if self._pending_closes:
                self._log(f"常驻收获统计仍有 {len(self._pending_closes)} 个场次未能完成最终写入。")
            if self._pending_upgrades:
                self._log(f"常驻收获统计仍有 {len(self._pending_upgrades)} 条未写入的历史补录。")
        finally:
            self.activity("idle")
