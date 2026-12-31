"""Plays the rhythm challenge on the Alai Stage."""
from __future__ import annotations

import time as wall_time
from typing import TYPE_CHECKING

from obsyc.agent.action.assist.help import Gap, Help, Look, Missing
from obsyc.agent.action.assist.picture import Picture
from obsyc.agent.task_control import TaskStopped

if TYPE_CHECKING:
    from obsyc.agent.action.assist.facts import Assist
    from obsyc.agent.rhythm_audio_runtime import RhythmAudioRuntime
    from obsyc.agent.rhythm_charts import ChartLibrary
    from obsyc.agent.rhythm_free_press import RhythmFreePress
    from obsyc.agent.rhythm_song_card import SongCardReader
    from obsyc.agent.rhythm_vision import RhythmSessionResult

# What plays a song is loaded only for those who want it: no task needs it.


class Rhythm(Help):
    """The first bar of a song is timed by the picture that shows its banner. So this one looks before those who may take their
    time, and says nothing that the player would have to be shown before the song is over."""

    name, switch = "rhythm", "Obsyc_Assist_Rhythm"
    counts = ("rhythm_runs", "rhythm_rounds", "rhythm_notes", "rhythm_failures")
    front, behind, cooldown = 0.10, 0.40, 2.0
    hush = None
    leaves = Gap.BUSY

    def __init__(self, assist: Assist) -> None:
        super().__init__(assist)
        from obsyc.agent.rhythm_vision import RhythmVision

        hands = self.hands
        self.vision = RhythmVision(vertical_scale_fn=lambda: hands.capture_vertical_scale,
                                   horizontal_scale_fn=lambda: hands.capture_horizontal_scale)
        if not self.vision.ready:
            raise Missing("缺少节奏挑战识别模板（resource/image/rhythm/），自动节奏挑战将跳过。")
        self.charts = self._load_charts()
        self.card = None if self.charts is None else self._open_card_reader(self.charts)
        self.free_press = self._open_free_press() if hands.switched_on("Obsyc_Assist_Rhythm_FreePress", False) else None
        self.by_ear = hands.switched_on("Obsyc_Assist_Rhythm_Audio", True)
        self.audio: RhythmAudioRuntime | None = None
        self.said = f"自动节奏挑战（阿莱舞台对局中{'音频识别动作（不可用时改用视觉）' if self.by_ear else '视觉识别动作'}并按节拍按键）"
        self.rhythm_runs = self.rhythm_rounds = self.rhythm_notes = self.rhythm_failures = 0
        self.bars: list[float] = []
        self.reported = 0

    def counted(self) -> dict[str, float]:
        counts = super().counted()
        if self.bars:
            counts["rhythm_avg_bar_sec"] = round(sum(self.bars) / len(self.bars), 3)
        return counts

    # ── what it plays with ──────────────────────────────────────────────
    def _load_charts(self) -> ChartLibrary | None:
        """Those that both ways of recognition align to. None when they cannot be read: then the poses are played as they were seen."""
        try:
            from obsyc.agent.rhythm_charts import load_library

            return load_library()
        except TaskStopped:
            raise
        except Exception as exc:
            self.hands.log(f"节奏挑战：谱面库读取失败（{exc}），视觉识别按识别到的动作回放。")
            return None

    def _open_card_reader(self, charts: ChartLibrary) -> SongCardReader | None:
        """It reads which song comes. None: it can be any."""
        hands = self.hands
        try:
            from obsyc.agent.rhythm_song_card import SongCardReader

            reader = SongCardReader(charts, vertical_scale_fn=lambda: hands.capture_vertical_scale,
                                    horizontal_scale_fn=lambda: hands.capture_horizontal_scale)
        except TaskStopped:
            raise
        except Exception as exc:
            hands.log(f"节奏挑战：曲目识别初始化失败（{exc}），将按全部谱面识别。")
            return None
        if not reader.ready:
            hands.log("缺少节奏挑战曲目模板（resource/image/rhythm/song_card_header.png），将按全部谱面识别。")
            return None
        return reader

    def _open_free_press(self) -> RhythmFreePress | None:
        """It paces the keys that are tried before a song. None: that is left out."""
        if not self.vision.free_press_ready:
            self.hands.log("缺少节奏挑战自由按键提示模板（resource/image/rhythm/free_press_w.png），自由按键阶段试按提示将跳过。", detail=True)
            return None
        from obsyc.agent.rhythm_free_press import RhythmFreePress

        return RhythmFreePress()

    def begin(self) -> None:
        if self.by_ear:
            self.audio = self._open_audio()

    def close(self) -> None:
        if self.audio is not None:
            self.audio.stop()

    def _open_audio(self) -> RhythmAudioRuntime | None:
        """None: by eye."""
        hands = self.hands
        try:
            from obsyc.agent.game_audio import window_process_id
            from obsyc.agent.navigation.controller import is_win32_controller_info
            from obsyc.agent.rhythm_audio_runtime import RhythmAudioRuntime

            info = hands.controller.info
            # Record only the game when its window is known; otherwise the playback device.
            pid = window_process_id(info["hwnd"]) if is_win32_controller_info(info) else None
            audio = RhythmAudioRuntime(pid, charts=self.charts)
            started = audio.start(lambda: hands.stopped)
        except TaskStopped:
            raise
        except Exception as exc:
            hands.log(f"节奏挑战：音频采集初始化失败（{exc}），本次使用视觉识别。")
            return None
        if not started:
            audio.stop()
            if not hands.stopped:
                hands.log(f"节奏挑战：音频采集不可用（{audio.error or '未知错误'}），本次使用视觉识别。")
            return None
        source = "游戏进程" if audio.capture.source == "process" else "系统播放设备"
        hands.log(f"节奏挑战：音频识别已启用（采集{source}的声音）。", detail=True)
        return audio

    # ── a song ──────────────────────────────────────────────────────────
    def look(self, seen: Picture) -> Look:
        self._read_the_card(seen)
        banner = self.vision.detect_banner(seen.frame)
        if banner is None:
            self._try_a_key(seen)
            return Look.NOTHING
        if self.free_press is not None:
            self.free_press.reset()
        hands = self.hands
        self.rhythm_runs += 1
        hands.log(f"检测到阿莱舞台「节奏挑战」（{banner.phase}），开始第 {self.rhythm_runs} 场自动接管。", detail=True)
        began = wall_time.monotonic()
        result = self._play(seen, banner.phase)
        seconds = round(max(0.0, wall_time.monotonic() - began), 1)
        self.rhythm_rounds += int(result.rounds)
        self.rhythm_notes += int(result.notes_played)
        self.rhythm_failures += str(result.outcome) != "completed"
        if float(result.avg_bar_sec) > 0.0:
            self.bars.append(float(result.avg_bar_sec))
        self._report(result, seconds)
        bar = f"，平均小节 {result.avg_bar_sec:.2f}s" if result.avg_bar_sec > 0 else ""
        hands.log(f"自动节奏挑战第 {self.rhythm_runs} 场结束（状态：{result.outcome}，完成 {result.rounds} 轮，按键 {result.notes_played} 次{bar}）。")
        return Look.TOOK_OVER

    def _play(self, seen: Picture, phase: str) -> RhythmSessionResult:
        from obsyc.agent.rhythm_vision import run_rhythm_session

        hands = self.hands
        return run_rhythm_session(
            hands.window, hands.controller, self.vision, capture_frame=hands.take_picture, sleep_fn=hands.pause, is_stopped=lambda: hands.stopped,
            now_fn=wall_time.perf_counter, initial_phase=phase, initial_frame=seen.frame, initial_ts=seen.at, audio=self.audio,
            log_fn=lambda msg: hands.log(msg, detail=True), song=self.card.take(seen.at) if self.card is not None else None, charts=self.charts)

    def _read_the_card(self, seen: Picture) -> None:
        """It shows half a minute before the song. With audio on, its sound says when."""
        if self.card is None:
            return
        try:
            cue = self.audio.song_card_cue() if self.audio is not None else None
            if cue is not None:
                self.card.note_cue(cue)
            card = self.card.poll(seen.frame, seen.at, self.hands.ocr)
        except TaskStopped:
            raise
        except Exception as exc:
            self.card = None
            self.hands.log(f"节奏挑战：曲目识别出错（{exc}），之后按全部谱面识别。")
            return
        if card is not None:
            self.hands.log(f"节奏挑战：读到本场曲目「{card.label}」。", detail=True)

    def _try_a_key(self, seen: Picture) -> None:
        """Before a song the stage lets the player try the keys. While it does, a random one goes down now and then, so that he sees
        that the assist is on. This is not said to be an act: after one, the banner would be looked for only when ``cooldown`` is over."""
        phase, hands = self.free_press, self.hands
        if phase is None:
            return
        shown, before = self.vision.detect_free_press(seen.frame), phase.active
        if phase.observe(shown, seen.at) != before:
            hands.log("节奏挑战：已进入自由按键阶段，自动试按提示生效中。" if phase.active else "节奏挑战：已离开自由按键阶段。", detail=True)
        # The phase outlasts a few pictures without the hints. On those no key goes down: the song may have begun, or a page may be open.
        if not shown or not phase.due(seen.at) or not seen.usable or hands.stopped_by_now:
            return
        from obsyc.agent.rhythm_vision import tap_rhythm_key

        key = phase.pick_key()
        tapped = tap_rhythm_key(key, controller=hands.controller, adapter=hands.window, sleep_fn=hands.pause, is_stopped=lambda: hands.stopped,
                                allow_background=False)
        phase.mark_tapped(seen.at, key)
        if tapped:
            hands.log(f"节奏挑战：自由按键阶段试按 {key}，提示自动节奏已生效。", detail=True)

    def _report(self, result: RhythmSessionResult, seconds: float) -> None:
        """Only of a song that went wrong, and only of a few, so that one that keeps failing leaves the day's events to others."""
        try:
            from obsyc.agent.rhythm_report import EVENTS_PER_RUN
            from obsyc.agent.telemetry import emit_event, get_perf_summary

            if self.reported >= EVENTS_PER_RUN:
                return
            event = result.report.event(outcome=str(result.outcome), rounds=int(result.rounds), notes_played=int(result.notes_played),
                                        avg_bar_sec=float(result.avg_bar_sec), duration_s=seconds)
            if event is None:
                return
            perf = get_perf_summary()
            if "capture_ms_p50" in perf:
                event["capture_ms_p50"], event["capture_ms_p95"] = perf["capture_ms_p50"], perf["capture_ms_p95"]
            if emit_event("rhythm_session", event):
                self.reported += 1
        except TaskStopped:
            raise
        except Exception:
            pass
