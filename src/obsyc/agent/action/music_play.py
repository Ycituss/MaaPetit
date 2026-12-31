from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped


# The seven note keys used by the recorder and guitar, in Do..Ti order.
PLAY_KEYS = ("A", "S", "D", "F", "J", "K", "L")
PLAY_KEY_SET = frozenset(PLAY_KEYS)
PERCUSSION_KEYS = frozenset(("F", "J"))
INSTRUMENT_KEYS = {
    "recorder": PLAY_KEY_SET,
    "guitar": PLAY_KEY_SET,
    "maracas": PERCUSSION_KEYS,
    "snare": PERCUSSION_KEYS,
}
MAX_EVENTS = 8000
MAX_SCHEDULE_MS = 300_000
MAX_HOLD_MS = 10_000
MAX_LEAD_IN_MS = 5_000
# Timings informed by a stable rhythm-game input scheduler: hold a key long
# enough for the game to register it, and leave a clean gap before retriggering.
MIN_HOLD_MS = 38
MIN_RETRIGGER_GAP_MS = 24


@dataclass(frozen=True)
class MusicPlayEvent:
    at_ms: int
    duration_ms: int
    keys: tuple[str, ...]


@dataclass(frozen=True)
class MusicPlaySchedule:
    lead_in_ms: int
    events: tuple[MusicPlayEvent, ...]
    instrument: str = "recorder"


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}必须是整数。")
    return value


def parse_play_schedule(params: Any) -> MusicPlaySchedule:
    """Validate the JSON produced by the music workbench before sending any input."""
    if not isinstance(params, dict):
        raise ValueError("自动演奏参数无效。")
    instrument = params.get("instrument", "recorder")
    if not isinstance(instrument, str) or instrument not in INSTRUMENT_KEYS:
        raise ValueError("自动演奏乐器无效。")
    allowed_keys = INSTRUMENT_KEYS[instrument]
    raw_events = params.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("没有可演奏的旋律。")
    if len(raw_events) > MAX_EVENTS:
        raise ValueError(f"旋律太长：最多支持 {MAX_EVENTS} 步自动演奏。")
    lead_in_ms = _integer(params.get("leadInMs", 0), "准备时间")
    if not 0 <= lead_in_ms <= MAX_LEAD_IN_MS:
        raise ValueError("准备时间超出范围。")

    events: list[MusicPlayEvent] = []
    for index, raw in enumerate(raw_events, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {index} 步参数无效。")
        at_ms = _integer(raw.get("atMs"), f"第 {index} 步的开始时间")
        duration_ms = _integer(raw.get("durationMs"), f"第 {index} 步的时长")
        if at_ms < 0 or at_ms > MAX_SCHEDULE_MS:
            raise ValueError(f"第 {index} 步的开始时间超出范围。")
        if not MIN_HOLD_MS <= duration_ms <= MAX_HOLD_MS:
            raise ValueError(f"第 {index} 步的时长超出范围。")
        if lead_in_ms + at_ms + duration_ms > MAX_SCHEDULE_MS:
            raise ValueError("旋律总时长超过 5 分钟上限。")
        raw_keys = raw.get("keys")
        # Every supported instrument is driven by one key at a time. The
        # recorder is monophonic; guitar keys choose one chord per press and
        # the two percussion keys trigger a single drum articulation.
        if not isinstance(raw_keys, list) or len(raw_keys) != 1:
            raise ValueError(f"第 {index} 步必须是单音（只包含一个按键）。")
        keys: list[str] = []
        for raw_key in raw_keys:
            if not isinstance(raw_key, str) or raw_key.strip().upper() not in allowed_keys:
                raise ValueError(f"第 {index} 步含有该乐器不支持的按键。")
            key = raw_key.strip().upper()
            if key in keys:
                raise ValueError(f"第 {index} 步包含重复按键。")
            keys.append(key)
        events.append(MusicPlayEvent(at_ms, duration_ms, tuple(sorted(keys, key=PLAY_KEYS.index))))
    events.sort(key=lambda event: event.at_ms)
    return MusicPlaySchedule(lead_in_ms=lead_in_ms, events=tuple(events), instrument=instrument)


def build_key_timeline(schedule: MusicPlaySchedule) -> list[tuple[int, str, str]]:
    """Turn scheduled keys into ordered key-down/key-up actions for the Runtime player.

    A lane cannot hold two overlapping notes. Long notes are shortened to leave a
    clean retrigger gap before the next note on the same key. If the next hit is
    too close for a minimum hold plus that gap, skip the later hit rather than
    clipping the earlier press below the game's registration threshold.
    """
    intervals: list[tuple[int, int, str]] = []
    for key in PLAY_KEYS:
        starts = sorted(
            (event.at_ms, event.at_ms + event.duration_ms)
            for event in schedule.events
            if key in event.keys
        )
        merged: list[tuple[int, int]] = []
        for start, end in starts:
            if merged and merged[-1][0] == start:
                merged[-1] = (start, max(merged[-1][1], end))
            else:
                merged.append((start, end))
        playable: list[tuple[int, int]] = []
        for start, end in merged:
            if playable and start - playable[-1][0] < MIN_HOLD_MS + MIN_RETRIGGER_GAP_MS:
                continue
            playable.append((start, end))
        for index, (start, end) in enumerate(playable):
            if index + 1 < len(playable):
                next_start = playable[index + 1][0]
                end = min(end, next_start - MIN_RETRIGGER_GAP_MS)
            if end - start >= MIN_HOLD_MS:
                intervals.append((start + schedule.lead_in_ms, end + schedule.lead_in_ms, key))

    if schedule.instrument == "recorder":
        # One physical voice across ALL keys. Keep the earliest attack,
        # then cut only a conflicting tail. Equal-time releases sort first.
        solo: list[tuple[int, int, str]] = []
        for start, end, key in sorted(intervals, key=lambda i: (i[0], PLAY_KEYS.index(i[2]))):
            if solo:
                onset, release, previous = solo[-1]
                if start - onset < MIN_HOLD_MS:
                    continue
                solo[-1] = (onset, min(start, release), previous)
            solo.append((start, end, key))
        intervals = solo

    actions: list[tuple[int, str, str]] = []
    for start, end, key in intervals:
        actions.append((start, "down", key))
        actions.append((end, "up", key))
    # Releases at a timestamp come before new presses, enabling clean retriggers.
    actions.sort(key=lambda action: (action[0], 0 if action[1] == "up" else 1, PLAY_KEYS.index(action[2])))
    return actions


@agent_action("obsyc.music_play")
class MusicPlayAction(CustomAction):
    """Play the workbench's sequenced notes on the in-game seven-key recorder."""

    def run(self, context, argv: CustomAction.RunArg) -> bool:
        runtime = Runtime(context)
        try:
            schedule = parse_play_schedule(parse_custom_param(argv.custom_action_param))
        except (TypeError, ValueError) as error:
            runtime.log(f"自动演奏参数无效：{error}")
            return False

        try:
            actions = build_key_timeline(schedule)
            runtime.log(
                f"开始自动演奏（{schedule.instrument}）：共 {len(schedule.events)} 步，请保持在游戏演奏界面。"
            )
            runtime.play_key_timeline(actions)
            runtime.log(f"自动演奏完成，共 {len(schedule.events)} 步。")
            return True
        except TaskStopped:
            raise
        except (NavigationError, RuntimeError) as error:
            runtime.log(f"自动演奏已停止：{error}")
            return False
