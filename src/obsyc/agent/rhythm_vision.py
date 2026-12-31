"""Shared OpenCV vision & beat-replay helpers for 阿莱舞台「节奏挑战」in 《星布谷地》(Petit Planet).

Kept in a registration-free module so both resident assist (`action/assist/kinds/rhythm.py`)
and future standalone tasks can import it cleanly without re-running `@agent_action`.

Design overview (vision by default, optional audio chart, BPM-adaptive):
- Every gameplay round alternates between two equal-duration bars:
  1. LISTEN bar: top-center white banner 「记住当前动作」 while host 阿莱 demonstrates
     1..5 single-key poses (`A` left, `W` up, `D` right) from a fixed camera angle.
  2. PLAY bar: top-center yellow banner 「一起跳！」 where the player reproduces those
     exact poses on the matching musical beats.
- Session entry uses strict alpha-masked template matching (`banner_listen.png` /
  `banner_play.png`) for zero false positives anywhere outside the stage.
- During LISTEN, sampling runs at full capture rate (~50-60 FPS) with zero artificial
  sleep padding so high-frequency 8th/16th notes (110..170 BPM) and bar boundaries are
  captured at ~16-20ms resolution instead of 45ms.
- During PLAY, screencap is locked out ahead of every scheduled note and keys fire via
  low-latency key-down/short-hold/key-up (~22ms instead of 66ms blocking click_key),
  using sub-millisecond final pacing so rapid bursts land cleanly on beat.
- Consecutive identical keys (e.g. `W-W-W`, `A-A-D`, `A-A-A-A`) are separated from
  exit-to-idle animations via local motion-valley arming plus a causal post-impulse
  recovery check: a genuine same-pose retrigger dips and snaps back up without falling
  into `IDLE` (even when a different pose follows immediately on Hard difficulty).
- With an audio source (`rhythm_audio_runtime.RhythmAudioRuntime`), the session runs
  on audio alone: the whoosh-fitted beat clock gives the LISTEN/PLAY phases and the
  host's demo sounds give each chart. Vision takes over when audio cannot start.

Tunables (module constants)
---------------------------
- `DEFAULT_REPLAY_BIAS = -0.055 s` (visual pose onsets) and
  `AUDIO_REPLAY_BIAS = -0.13 s` (audio onsets; the game's audio output latency to the
  loopback plus key input, measured live).
- `VISION_CAPTURE_LAG = 0.07 s`: how much older a live frame is than its time stamp; on
  the real clock vision presses lead by it as well (measured live).
- `RHYTHM_KEY_HOLD_SEC = 0.022 s`, `PLAY_CAPTURE_LOCKOUT_SEC = 0.095 s`.
- `BANNER_MATCH_THRESHOLD = 0.72`, `HOST_MIN_CONFIDENCE = 0.45`.
- `FREE_PRESS_ROI`, `FREE_PRESS_MATCH_THRESHOLD = 0.85`: the W key-hint pill shown only in
  the pre-start free-press phase (the resident loop's heartbeat taps, see
  `rhythm_free_press.RhythmFreePress`).
- `POSE_RUN_MIN_PEAK_SCORE = 0.68`, `POSE_RUN_MIN_PEAK_MARGIN = 0.08`.
"""
from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
import time as wall_time
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from obsyc.agent import video_annotations

from obsyc.agent.img_types import Frame
from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.game_view import (
    REFERENCE_SIZE,
    panel_roi,
    resolve_display_scales,
    scale_bottom_anchored_roi,
    scale_vertical_roi,
)
from obsyc.agent.rhythm_report import RhythmSessionReport

if TYPE_CHECKING:
    from obsyc.agent.navigation.controller import ForegroundInput
    from obsyc.agent.rhythm_audio import Note as AudioNote
    from obsyc.agent.rhythm_chart_tracker import Rejection, RoundPlan
    from obsyc.agent.rhythm_charts import Chart, ChartLibrary
    from obsyc.agent.rhythm_song_card import SongCard


class _WaitJob(Protocol):
    @property
    def succeeded(self) -> bool: ...


class _PostHandle(Protocol):
    def wait(self) -> _WaitJob: ...


class _RhythmController(Protocol):
    def post_key_down(self, key: int) -> _PostHandle: ...
    def post_key_up(self, key: int) -> _PostHandle: ...


class RhythmAudioSource(Protocol):
    """The audio side of a session (``rhythm_audio_runtime.RhythmAudioRuntime``).

    Note times are on the audio clock; ``clock_offset`` (session clock minus audio
    clock) is known once ``banner_phase`` has started the phase clock, at the whoosh of
    the first banner's bar or, when the music masks it, from the song's 3-2-1 count-in
    (``count_in_beeps`` beeps heard) or the banner (``phase_source``). ``banner_delay``
    is how long after that start the session's first banner frame came, for logs.
    ``chart_round`` gives the pre-encoded chart's plan for a LISTEN bar (None: replay
    the detected notes, ``chart_rejection`` says why), and ``chart_keys`` chooses its
    keys again from the evidence heard since. ``banner_phase`` says "END" once a locked
    chart's last PLAY bar is over. ``begin_session`` takes the song card read before the
    song; ``known_charts`` are the charts it named while the tracker still trusts them.
    ``diagnostics`` gives anonymous numbers for the session's failure report
    (``rhythm_report``): ``charts`` (a chart library is there), ``error`` (why the last
    ``begin_session`` gave False: "silent", "capture") and the feed statistics.
    """

    @property
    def beat_period(self) -> float | None: ...
    @property
    def error(self) -> str | None: ...
    @property
    def clock_offset(self) -> float | None: ...
    @property
    def banner_delay(self) -> float | None: ...
    @property
    def phase_source(self) -> str | None: ...
    @property
    def count_in_beeps(self) -> int | None: ...
    @property
    def bar_period(self) -> float | None: ...
    @property
    def last_note_at(self) -> float | None: ...
    @property
    def chart_rejection(self) -> Rejection | None: ...
    @property
    def known_charts(self) -> tuple[Chart, ...]: ...
    def begin_session(
        self, initial_ts: float | None = None, initial_phase: str = "LISTEN", song: SongCard | None = None,
    ) -> bool: ...
    def end_session(self) -> None: ...
    def banner_phase(self, now: float) -> str | None: ...
    def chart_round(self, start: float, bar: float) -> RoundPlan | None: ...
    def chart_keys(self, plan: RoundPlan) -> RoundPlan: ...
    def notes_for_session(self, start: float, bar: float) -> list[AudioNote]: ...
    def round_notes(
        self, expected_listen: float, round_index: int, tol: float = 1.5, bar: float | None = None
    ) -> tuple[float, list[AudioNote]]: ...
    def diagnostics(self) -> Mapping[str, object]: ...


# Normalized 1280x720 ROIs calibrated from full 《星布谷地》 rhythm-challenge captures.
LISTEN_BANNER_ROI = (504, 176, 272, 58)
PLAY_BANNER_ROI = (552, 176, 164, 58)
BANNER_COLOR_ROI = (500, 180, 280, 56)
# Pre-start free-press phase: the bottom-centre key hints (「按W键，做向上动作」 and its
# A/D siblings) show only while the stage lets the player try keys, and disappear once
# gameplay begins. The W pill's text differs most from A/D: live frames score 0.987+ on
# W, at most 0.74 against an A/D pill, and at most 0.40 outside the hint row.
FREE_PRESS_ROI = (520, 495, 240, 95)
FREE_PRESS_MATCH_THRESHOLD = 0.85
HOST_POSE_ROI = (570, 330, 140, 180)
HOST_POSE_SEARCH_PAD = 9

# Verified across full 5-minute session capture:
#   non-gameplay max <= 0.245, active gameplay >= 0.993.
BANNER_MATCH_THRESHOLD = 0.72
HOST_MIN_CONFIDENCE = 0.45

# Instantaneous frame-0 banner color thresholds (used ONLY once session is confirmed active).
PLAY_BANNER_YELLOW_MIN = 280
LISTEN_BANNER_WHITE_MIN = 350

# Motion impulse parameters (compared against a ~33.3ms reference frame).
MOTION_REF_TARGET_DT = 0.0333
MOTION_REF_MIN_DT = 0.022
MOTION_REF_MAX_DT = 0.095
# Only gently attenuate wide capture stalls (>55ms); do NOT linearly deflate 40-50ms frames.
MOTION_NORM_START_DT = 0.055
RETRIG_ARM_MOTION = 7.8
RETRIG_SPIKE_MOTION = 10.5
RETRIG_MIN_PROMINENCE = 3.2
# Softer motion threshold used ONLY when paired with a deep V-dip + full score rebound
# (e.g. smooth A->A or D->D same-key repeats whose peak motion hovers around 9.5..10.0).
RETRIG_SOFT_MOTION = 8.5
RETRIG_SOFT_PROMINENCE = 2.8
DUPLICATE_FRAME_DIFF_MAX = 0.5
RETRIG_LOCAL_ARM_MOTION = 23.0
RETRIG_LOCAL_SPIKE_MOTION = 25.0
RETRIG_LOCAL_MIN_PROMINENCE = 7.0
RETRIG_LOCAL_SOFT_MOTION = 23.0
RETRIG_LOCAL_SOFT_PROMINENCE = 5.5
RETRIG_LOCAL_SNAP_MOTION = 38.0
RETRIG_LOCAL_SNAP_PROMINENCE = 15.0
RETRIG_LOCAL_ADAPTIVE_ONSET = 38.0
RETRIG_LOCAL_ADAPTIVE_CAP = 29.0
RETRIG_LOCAL_STRONG_ONSET = 34.0

# Minimum peak confidence across a contiguous pose run to reject low-confidence IDLE sway flickers.
POSE_RUN_MIN_PEAK_SCORE = 0.68
POSE_RUN_MIN_PEAK_MARGIN = 0.08

# Replay timing offset (seconds) relative to `t_play + (t_onset - t_listen)`.
# Visual pose onset crosses classification threshold ~30-45ms AFTER the musical beat
# and key-down IPC + game input frame add ~35-45ms; -0.055s centers key-down inside
# the PERFECT window across both 30 FPS and 60 FPS captures.
DEFAULT_REPLAY_BIAS = -0.055

# A live frame shows the game as it was about this long before the time the session stamps
# it (the capture midpoint): the capture pipeline lags, and vision samples ~26 FPS. The
# vision timing here was calibrated on video time stamps, which have none of it, so on the
# real clock vision presses lead by this too (``run_rhythm_session``'s ``capture_lag``).
# Measured live on two hard songs: vision presses registered 62-72 ms after the audio presses
# of the same songs (the player's press sounds against the chart grid in the game audio).
VISION_CAPTURE_LAG = 0.07

# Audio onsets are the host's sounds as captured, and the game's audio reaches the
# process loopback ~0.1s after the frame that goes with it (banner vs whoosh, host move
# vs its sound, lit key vs the player's PERFECT sound in a live recording). A key-down
# one bar after the sound with the old -0.0175s (the visual bias plus the pose lag)
# registered ~113ms after the host's beat, measured both from the PERFECT sound against
# the host's sound and from the lit key against the host's move start. So lead by that
# output latency plus the key input.
AUDIO_REPLAY_BIAS = -0.13

# Vision chart alignment (``_VisionChart``). A parsed onset comes this long after its note's
# time on the session's banner grid (the LISTEN and PLAY banners' first frames as the
# session sees them): the pose classifier's lag, by key; a same-key W repeat is seen later.
# Medians of 831 notes of 16 recorded sessions (30, 60 and 120 FPS), within ~20 ms.
VISION_ONSET_LAG: dict[str, dict[str, float]] = {
    "POSE": {"A": 0.035, "D": 0.019, "W": 0.022},
    "RETRIG": {"A": 0.033, "D": 0.026, "W": 0.050},
}
# A chart note is pressed one bar after its grid time plus this, then ``replay_bias``: where
# a note seen with the mean lag of those notes is pressed (``t_play + offset + bias``), the
# same for every key.
VISION_GRID_LAG = 0.027
# A parsed note as key evidence: heard, loud enough that a parsed note where a chart round
# has none counts against it, and not confident (``CONFIDENT_SCORE``), so the round's
# same-key pattern picks the keys and outvotes a misread one.
VISION_NOTE_SCORE = 0.52
# Neither heard nor silent (``WEAK_SCORE`` / ``NO_EVIDENCE``): where no frame was parsed, as
# before the late first banner of a session.
VISION_UNSEEN_SCORE = 0.35
# A parsed note this close to a time scores it (onsets scatter ~20 ms about the grid).
VISION_SCORE_TOL = 0.05
# A plan none of whose notes matched a pose, in a round that parsed this many, is not used:
# the screen shows every pose, so the round lies off the plan's grid.
VISION_UNMATCHED_MIN = 2

# Fast key hold duration for rhythm taps (~1.3 frames at 60 FPS, 3x faster than 65ms click_key).
RHYTHM_KEY_HOLD_SEC = 0.022

# Never start a blocking screencap within this window before a scheduled PLAY note.
PLAY_CAPTURE_LOCKOUT_SEC = 0.095
# A chart or detected-audio note already this late is skipped, not pressed: it belongs
# to a bar the audio phase clock entered late (tempo not settled yet), or it resolved, or
# came back from a dropped plan, after its time, and would land on another note.
CHART_LATE_SKIP_SEC = 0.05
# A chart plan not locked yet logs its grid's LISTEN start when it is this far from the
# one the session gave (the session polls the phase every 20 ms).
CHART_GRID_LOG_SEC = 0.03

# Round-1 slow-song opening calibration: on slow tracks (bar >= 2.20s), the "3-2-1"
# countdown's final "1" occupies Beat 0..0.5, so LISTEN banner appears 1/8 bar late (~7/8 bar).
INITIAL_BAR_CALIB_MIN_SEC = 2.20
INITIAL_BAR_CALIB_MAX_EST_SEC = 3.55
INITIAL_BAR_CALIB_ONSET_LAG_SEC = 0.030

# Without the audio bar, a bar interval is checked against the median of the last
# BAR_REFERENCE_LAST measured ones once BAR_REFERENCE_MIN are there (sanitize_bar_duration).
BAR_REFERENCE_MIN = 3
BAR_REFERENCE_LAST = 5

VK_MAP: dict[str, int] = {
    "A": ord("A"),
    "W": ord("W"),
    "D": ord("D"),
}


@dataclass(frozen=True)
class BannerHit:
    phase: str  # "LISTEN" | "PLAY"


@dataclass(frozen=True)
class HostSample:
    t: float
    pose: str  # "IDLE" | "A" | "W" | "D"
    score: float
    motion: float
    margin: float = 0.0
    primary_score: float | None = None
    local_motion: float | None = None
    is_duplicate: bool = False
    motion_valid: bool = True


@dataclass(frozen=True)
class RhythmNote:
    offset: float  # seconds after bar start (t_listen)
    key: str  # "A" | "W" | "D"
    kind: str  # "POSE" | "RETRIG" | "AUDIO" | "CHART"


@dataclass(frozen=True)
class RhythmSessionResult:
    rounds: int
    notes_played: int
    avg_bar_sec: float
    outcome: str  # "completed" | "stopped" | "window_lost"
    # What went wrong, for the anonymous failure event (``rhythm_report``).
    report: RhythmSessionReport = field(default_factory=RhythmSessionReport)


def _load_rgba_template(path: Path) -> tuple[Frame, Frame] | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3:
        return None
    bgr = np.ascontiguousarray(raw[:, :, :3])
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        mask3 = np.ascontiguousarray(cv2.merge([alpha, alpha, alpha]))
    else:
        mask3 = np.full(bgr.shape, 255, dtype=np.uint8)
    return (bgr, mask3)


def _load_bgr_template(path: Path) -> Frame | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.ndim != 3:
        return None
    return np.ascontiguousarray(raw)


class RhythmVision:
    """Fast vision detector for 阿莱舞台「节奏挑战」."""

    _HOST_FILES: dict[str, tuple[str, ...]] = {
        "IDLE": ("host_idle_1.png", "host_idle_2.png"),
        "A": ("host_a.png", "host_a_on.png"),
        "D": ("host_d.png", "host_d_on.png"),
        "W": ("host_w.png", "host_w_in.png", "host_w_on.png"),
    }

    def __init__(
        self,
        image_root: Path = RESOURCE / "image" / "rhythm",
        *,
        vertical_scale_fn: Callable[[], float] | None = None,
        horizontal_scale_fn: Callable[[], float] | None = None,
    ):
        self._image_root = image_root
        self._vertical_scale = vertical_scale_fn or (lambda: 1.0)
        self._horizontal_scale_fn = horizontal_scale_fn
        self._listen_tpl = _load_rgba_template(image_root / "banner_listen.png")
        self._play_tpl = _load_rgba_template(image_root / "banner_play.png")
        self._banner_scale = (1.0, 1.0)
        self._scaled_banners = (self._listen_tpl, self._play_tpl)
        self._free_tpl = _load_rgba_template(image_root / "free_press_w.png")
        self._free_scale = (1.0, 1.0)
        self._scaled_free = self._free_tpl
        self._host_tpls: dict[str, list[Frame]] = {}
        self._primary_tpls: dict[str, Frame] = {}
        for pose, names in self._HOST_FILES.items():
            loaded: list[Frame] = []
            for name in names:
                tpl = _load_bgr_template(image_root / name)
                if tpl is not None:
                    loaded.append(tpl)
                    if name == names[0]:
                        self._primary_tpls[pose] = tpl
            if loaded:
                self._host_tpls[pose] = loaded

    @property
    def ready(self) -> bool:
        return (
            self._listen_tpl is not None
            and self._play_tpl is not None
            and all(pose in self._host_tpls for pose in ("IDLE", "A", "W", "D"))
        )

    @property
    def free_press_ready(self) -> bool:
        return self._free_tpl is not None

    def _scales(self) -> tuple[float, float]:
        """Current ``(vertical, horizontal)`` residual squeeze of the normalized frames."""
        return resolve_display_scales(self._vertical_scale, self._horizontal_scale_fn)

    @staticmethod
    def _match_masked_roi(
        frame: Frame,
        roi: tuple[int, int, int, int],
        tpl_pair: tuple[Frame, Frame],
    ) -> float:
        rx, ry, rw, rh = roi
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return 0.0
        tpl_bgr, tpl_mask = tpl_pair
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.shape[0] < tpl_bgr.shape[0] or crop.shape[1] < tpl_bgr.shape[1]:
            return 0.0
        result = cv2.matchTemplate(crop, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
        valid = np.where(np.isfinite(result) & (result <= 1.01), result, 0.0)
        return float(cv2.minMaxLoc(valid)[1])

    @staticmethod
    def _banner_roi(
        roi: tuple[int, int, int, int], scale: float, horizontal_scale: float = 1.0,
    ) -> tuple[int, int, int, int]:
        # The banner is above the stage center. Cover both the top- and center-anchored positions.
        x, top_y, w, top_h = scale_vertical_roi(roi, scale, anchor_y=0, pad_y=3)
        _, center_y, _, center_h = scale_vertical_roi(roi, scale, anchor_y=360, pad_y=3)
        y = min(top_y, center_y)
        box = (x, y, w, max(top_y + top_h, center_y + center_h) - y)
        # Ultrawide squeezes centered UI horizontally about the screen centre.
        return panel_roi(box, horizontal_scale)

    @staticmethod
    def _scale_banner(
        template: tuple[Frame, Frame], scale: float, horizontal_scale: float = 1.0,
    ) -> tuple[Frame, Frame]:
        if scale == 1.0 and horizontal_scale == 1.0:
            return template
        bgr, mask = template
        h, w = bgr.shape[:2]
        size = (max(1, round(w * horizontal_scale)), max(1, round(h * scale)))
        return (
            cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST),
        )

    def detect_banner_fast(self, frame: Frame) -> str | None:
        """Read the phase color after session entry or before strict template matching."""
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        scale, hscale = self._scales()
        bx, by, bw, bh = self._banner_roi(BANNER_COLOR_ROI, scale, hscale)
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0]
        g = crop[:, :, 1]
        r = crop[:, :, 2]
        area_scale = scale * hscale
        yellow = int(((r > 210) & (g > 180) & (b < 125)).sum())
        if yellow >= PLAY_BANNER_YELLOW_MIN * area_scale:
            return "PLAY"
        white = int(((r > 220) & (g > 220) & (b > 220)).sum())
        if white >= LISTEN_BANNER_WHITE_MIN * area_scale:
            return "LISTEN"
        return None

    def detect_banner(self, frame: Frame) -> BannerHit | None:
        """Confirm a rhythm-challenge banner with the phase's masked template."""
        fast = self.detect_banner_fast(frame)
        if fast is None:
            return None
        scale, hscale = self._scales()
        if (scale, hscale) != self._banner_scale:
            self._scaled_banners = (
                self._scale_banner(self._listen_tpl, scale, hscale) if self._listen_tpl is not None else None,
                self._scale_banner(self._play_tpl, scale, hscale) if self._play_tpl is not None else None,
            )
            self._banner_scale = (scale, hscale)
        listen, play = self._scaled_banners
        candidates = (("LISTEN", LISTEN_BANNER_ROI, listen), ("PLAY", PLAY_BANNER_ROI, play))
        if fast == "PLAY":
            candidates = candidates[::-1]
        for phase, roi, template in candidates:
            if template is None:
                continue
            banner = self._banner_roi(roi, scale, hscale)
            score = self._match_masked_roi(frame, banner, template)
            if score >= BANNER_MATCH_THRESHOLD:
                video_annotations.publish_frame_boxes(
                    frame, (banner,), label=video_annotations.Label.PLAY if phase == "PLAY" else video_annotations.Label.LISTEN,
                    scores=(score,),
                )
                return BannerHit(phase)
        return None

    def free_press_score(self, frame: Frame) -> float:
        """Masked NCC of the free-press W key hint; 0 when it is absent or a banner shows."""
        if (
            self._free_tpl is None
            or frame.ndim != 3
            or frame.shape[0] < 720
            or frame.shape[1] < 1280
        ):
            return 0.0
        if self.detect_banner_fast(frame) is not None:
            return 0.0
        scale, hscale = self._scales()
        if (scale, hscale) != self._free_scale:
            self._scaled_free = self._scale_banner(self._free_tpl, scale, hscale)
            self._free_scale = (scale, hscale)
        if self._scaled_free is None:
            return 0.0
        # Bottom-centre hint row: bottom-anchored vertically (16:10), centred horizontally
        # (21:9 squeezes centred UI by horizontal_scale).
        roi = panel_roi(scale_bottom_anchored_roi(FREE_PRESS_ROI, scale, pad_y=3), hscale)
        return self._match_masked_roi(frame, roi, self._scaled_free)

    def detect_free_press(self, frame: Frame) -> bool:
        """True while the stage shows the pre-start free-press key hints."""
        return self.free_press_score(frame) >= FREE_PRESS_MATCH_THRESHOLD

    def extract_host_crop(self, frame: Frame) -> Frame | None:
        if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        x, y, w, h = HOST_POSE_ROI
        pad = HOST_POSE_SEARCH_PAD
        center_x = REFERENCE_SIZE[0] // 2
        # The stage camera preserves its vertical field of view. Normalizing 16:10 stretches
        # the character horizontally about the screen center, while 21:9 squeezes it; both
        # keep its height. Map the x offsets by horizontal_scale / vertical_scale, then
        # resize the crop back to the template's natural proportions.
        scale, hscale = self._scales()
        x_factor = hscale / scale
        left = round(center_x + (x - pad - center_x) * x_factor)
        right = round(center_x + (x + w + pad - center_x) * x_factor)
        crop = frame[y - pad:y + h + pad, left:right]
        if crop.shape[1] != w + 2 * pad:
            return cv2.resize(crop, (w + 2 * pad, h + 2 * pad), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(crop)

    def classify_host_crop_detail(self, crop: Frame) -> tuple[str, float, float]:
        """Search the padded host crop and return `(pose, best_score, margin)`."""
        return self.classify_host_crop_full(crop)[:3]

    def classify_host_crop_full(self, crop: Frame) -> tuple[str, float, float, float]:
        """Also return the score of the pose's primary template."""
        best_pose = "IDLE"
        best_score = -1.0
        second_score = -1.0
        primary_scores: dict[str, float] = {}
        for pose, tpls in self._host_tpls.items():
            pose_best = -1.0
            primary_tpl = self._primary_tpls.get(pose)
            for tpl in tpls:
                scores = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
                val = float(cv2.minMaxLoc(scores)[1])
                if np.isfinite(val) and val > pose_best:
                    pose_best = val
                if tpl is primary_tpl:
                    primary_scores[pose] = val
            if pose_best > best_score:
                second_score = best_score
                best_score = pose_best
                best_pose = pose
            elif pose_best > second_score:
                second_score = pose_best
        margin = max(0.0, best_score - second_score) if second_score > -1.0 else max(0.0, best_score)
        if best_score < HOST_MIN_CONFIDENCE:
            return ("IDLE", best_score, 0.0, primary_scores.get("IDLE", best_score))
        return (best_pose, best_score, margin, primary_scores.get(best_pose, best_score))


@dataclass(frozen=True)
class _RetrigProfile:
    t_play: float
    use_local: bool
    med_dt: float
    idle_guard_win: float
    rebound_win: float
    min_retrig_gap: float
    snap_thr: float
    snap_prom_thr: float
    soft_dip_thr: float
    soft_recovery_thr: float
    soft_max_score_thr: float
    strong_onset_thr: float


def _evaluate_retrigger(
    tail_samples: list[HostSample],
    start_idx: int,
    *,
    pose: str,
    sample: HostSample,
    p_score: float,
    mot: float,
    valley_motion: float,
    pre_peak: float,
    pre_trough: float,
    pre_trough_t: float,
    has_recent_trough: bool,
    cur_trough_score: float,
    hard_motion_hit: bool,
    soft_dip_hit: bool,
    last_note_t: float,
    has_notes: bool,
    cfg: _RetrigProfile,
) -> tuple[float, float, float] | None:
    """Verify a gated same-pose retrigger impulse and return `(event_t, peak_mot, rebound_peak_t)`."""
    # Causal post-impulse check:
    # 1. Must NOT drop into IDLE during the immediate post-impulse window (rejects exit-to-idle).
    # 2. Scan the contiguous same-pose run up to `rebound_win` so smooth A->A / D->D
    #    retriggers (~0.18-0.25s rebound) are verified without bleeding into a subsequent
    #    different pose (e.g. A->A->D).
    near_samples = [
        tail_samples[m]
        for m in range(start_idx + 1, len(tail_samples))
        if sample.t < tail_samples[m].t <= sample.t + cfg.idle_guard_win
    ]
    if not near_samples or any(fs.pose == "IDLE" for fs in near_samples):
        return None

    same_future: list[HostSample] = []
    for m in range(start_idx + 1, len(tail_samples)):
        wm = tail_samples[m]
        if wm.t <= sample.t:
            continue
        if wm.t > sample.t + cfg.rebound_win:
            break
        if wm.pose != pose:
            break
        if not wm.is_duplicate:
            same_future.append(wm)
    if not same_future:
        return None

    trough_score = cur_trough_score
    trough_t = pre_trough_t if (has_recent_trough and pre_trough < p_score) else sample.t
    best_recovery_gain = max(0.0, p_score - trough_score)
    rebound_peak_t = sample.t
    max_mot = mot
    fall_samples: list[tuple[float, float]] = [(sample.t, mot)]
    rise_samples: list[tuple[float, float]] = [] if trough_t > sample.t else [(sample.t, mot)]
    rising_after_trough = 0
    prev_after = trough_score
    for fs in same_future:
        fs_p = fs.primary_score if fs.primary_score is not None else fs.score
        fs_mot = fs.local_motion if cfg.use_local and fs.local_motion is not None else fs.motion
        if fs_p < trough_score - 0.002:
            # Only treat an immediate wind-up frame (within `idle_guard_win`) as
            # part of THIS impulse's trough; a deeper dip further ahead belongs to
            # a separate upcoming retrigger, so stop scanning before stealing it.
            if fs.t <= sample.t + cfg.idle_guard_win:
                trough_score = fs_p
                trough_t = fs.t
                best_recovery_gain = 0.0
                rebound_peak_t = fs.t
                if fs.motion_valid:
                    fall_samples.append((fs.t, fs_mot))
                rise_samples.clear()
                rising_after_trough = 0
                prev_after = trough_score
            else:
                break
        else:
            if fs_p > prev_after:
                rising_after_trough += 1
            prev_after = fs_p
            if fs.motion_valid:
                rise_samples.append((fs.t, fs_mot))
            gain = fs_p - trough_score
            if gain > best_recovery_gain:
                best_recovery_gain = gain
                rebound_peak_t = fs.t
            if fs.motion_valid and fs_p >= p_score:
                max_mot = max(max_mot, fs_mot)

    max_same_score = max(p_score, trough_score + best_recovery_gain)
    dip_from_peak = max(0.0, pre_peak - trough_score)
    rise_win = [(t_, m_) for t_, m_ in rise_samples if t_ <= rebound_peak_t + 0.01]
    fall_t, fall_m = max(fall_samples, key=lambda x: x[1]) if fall_samples else (sample.t, mot)
    rise_t, rise_m = max(rise_win, key=lambda x: x[1]) if rise_win else (trough_t, 0.0)
    early_decay = soft_dip_hit and (trough_t - sample.t) > 0.045
    end_of_bar = (cfg.t_play - sample.t) <= 0.26

    if hard_motion_hit:
        first_sf = same_future[0]
        first_sf_p = first_sf.primary_score if first_sf.primary_score is not None else first_sf.score
        rebounded = (
            (dip_from_peak >= 0.075 and best_recovery_gain >= 0.055)
            or (
                dip_from_peak >= 0.105
                and best_recovery_gain >= 0.042
                and rising_after_trough >= 3
            )
        )
        if not rebounded and end_of_bar and cfg.use_local:
            rebounded = (
                max(fall_m, rise_m) >= cfg.strong_onset_thr
                and dip_from_peak >= 0.14
                and best_recovery_gain >= 0.035
                and rising_after_trough >= 2
            )
        strong_snap = (
            pre_peak >= 0.85
            and dip_from_peak >= 0.02
            and max_mot >= cfg.snap_thr
            and (max_mot - valley_motion) >= cfg.snap_prom_thr
            and max_same_score >= 0.78
            and (best_recovery_gain >= 0.035 or max_same_score >= (p_score + 0.02))
            and first_sf_p >= (p_score - 0.015)
        )
    else:
        # Softer motion trigger requires an unmistakable deep V-dip and full rebound.
        rebounded = (
            not early_decay
            and dip_from_peak >= cfg.soft_dip_thr
            and best_recovery_gain >= cfg.soft_recovery_thr
            and max_same_score >= cfg.soft_max_score_thr
        )
        strong_snap = False

    enough_evidence = (
        len(same_future) >= 2
        or (cfg.med_dt >= 0.034 and (rebounded or strong_snap))
    )
    if not (enough_evidence and (rebounded or strong_snap)):
        return None

    # Anchor RETRIG on the dominant motion impulse around the V-trough:
    # snap-up exit for W/D, or onset reset frame for A-style impulses.
    if rebounded and cfg.use_local:
        if rise_m > fall_m * 0.92 and rise_m >= 24.0:
            cands = [t_ for t_, m_ in rise_win if m_ >= max(24.0, rise_m * 0.78)]
            event_t = cands[0] if cands else rise_t
        elif fall_m >= 25.0 and trough_t > sample.t:
            cands = [t_ for t_, m_ in fall_samples if m_ >= max(25.0, fall_m * 0.85)]
            event_t = cands[0] if cands else fall_t
        else:
            event_t = max(sample.t, trough_t)
    elif rebounded:
        event_t = max(sample.t, trough_t)
    else:
        event_t = sample.t

    if has_notes and (event_t - last_note_t) < cfg.min_retrig_gap:
        return None
    return (event_t, max(max_mot, fall_m, rise_m), rebound_peak_t)


def sanitize_bar_duration(
    bar_dur: float,
    measured: list[float],
    reference_bar: float | None = None,
) -> tuple[float, bool]:
    """Reject a single failed-bar interval and fall back to the stable bar.

    A missed LISTEN/PLAY transition can turn one bar into 2-3 bars. The reference is
    ``reference_bar`` (audio mode: the beat clock's bar), else the median of the last
    ``BAR_REFERENCE_LAST`` ``measured`` intervals once ``BAR_REFERENCE_MIN`` are there.
    ``measured`` holds the intervals as measured, never the replacements, so one skewed
    bar (a first banner seen late) cannot become the reference of every later round.
    """
    reference = None
    if reference_bar and reference_bar > 0.0:
        reference = reference_bar
    elif len(measured) >= BAR_REFERENCE_MIN:
        recent = sorted(measured[-BAR_REFERENCE_LAST:])
        reference = recent[len(recent) // 2]
    if reference and not (0.70 * reference <= bar_dur <= 1.40 * reference):
        return reference, True
    return bar_dur, False


def listen_parse_window(t_listen: float, t_play: float) -> tuple[float, float]:
    """The span of a LISTEN bar whose host samples ``parse_listen_notes`` reads: from just
    after ``t_listen`` (skipping the banner's frame-0 jitter, ~0.10 s; a pose carried over
    shows in the first sample) to just before ``t_play``."""
    bar_dur = max(0.8, float(t_play - t_listen))
    return t_listen + min(0.11, bar_dur * 0.050), t_play - min(0.05, bar_dur * 0.025)


def parse_listen_notes(
    samples: list[HostSample],
    t_listen: float,
    t_play: float,
) -> list[RhythmNote]:
    """Extract ordered `(offset, key)` notes from one completed LISTEN bar.

    All guard intervals scale proportionally with `bar_dur = t_play - t_listen`,
    supporting fast 8th/16th bursts across 110..170 BPM (including rapid same-key
    retriggers such as `W-W-W`, `A-A-D`, and `W-D-W-D-W`).
    """
    bar_dur = max(0.8, float(t_play - t_listen))
    start, end = listen_parse_window(t_listen, t_play)
    # Allow fast 16th-note / triplet / 8th-note switches & repeats (~140ms @ 110 BPM, ~92ms @ 170 BPM).
    min_pose_gap = max(0.085, min(0.140, bar_dur * 0.065))
    min_retrig_gap = max(0.100, min(0.155, bar_dur * 0.070))
    confirm_win = max(0.068, min(0.115, bar_dur * 0.052))
    # Same-key A/D repeats can take ~0.18-0.25s to rebound from wind-up trough back to full pose.
    rebound_win = max(confirm_win, min(0.30, bar_dur * 0.14))
    idle_guard_win = min(confirm_win, 0.078)

    tail_samples = [
        s for s in samples
        if start <= s.t <= t_play
    ]
    window = [
        s for s in tail_samples
        if s.t <= end
    ]
    if len(window) < 2:
        return []
    use_local = any(s.local_motion is not None for s in window)
    arm_thr = RETRIG_LOCAL_ARM_MOTION if use_local else RETRIG_ARM_MOTION
    spike_thr = RETRIG_LOCAL_SPIKE_MOTION if use_local else RETRIG_SPIKE_MOTION
    prom_thr = RETRIG_LOCAL_MIN_PROMINENCE if use_local else RETRIG_MIN_PROMINENCE
    soft_thr = RETRIG_LOCAL_SOFT_MOTION if use_local else RETRIG_SOFT_MOTION
    soft_prom_thr = RETRIG_LOCAL_SOFT_PROMINENCE if use_local else RETRIG_SOFT_PROMINENCE
    snap_thr = RETRIG_LOCAL_SNAP_MOTION if use_local else 13.0
    snap_prom_thr = RETRIG_LOCAL_SNAP_PROMINENCE if use_local else 5.2
    adaptive_onset = RETRIG_LOCAL_ADAPTIVE_ONSET if use_local else 11.0
    adaptive_cap = RETRIG_LOCAL_ADAPTIVE_CAP if use_local else 10.2
    soft_dip_thr = 0.08 if use_local else 0.10
    soft_recovery_thr = 0.08 if use_local else 0.095
    soft_max_score_thr = 0.91 if use_local else 0.86
    strong_onset_thr = RETRIG_LOCAL_STRONG_ONSET if use_local else 13.0

    # Estimate median inter-frame dt to distinguish 50-60 FPS vs slower ~22-28 FPS machines.
    dts = sorted(
        window[k].t - window[k - 1].t
        for k in range(1, len(window))
        if 0.004 <= (window[k].t - window[k - 1].t) <= 0.20
    )
    med_dt = dts[len(dts) // 2] if dts else 0.033
    retrig_cfg = _RetrigProfile(
        t_play=t_play,
        use_local=use_local,
        med_dt=med_dt,
        idle_guard_win=idle_guard_win,
        rebound_win=rebound_win,
        min_retrig_gap=min_retrig_gap,
        snap_thr=snap_thr,
        snap_prom_thr=snap_prom_thr,
        soft_dip_thr=soft_dip_thr,
        soft_recovery_thr=soft_recovery_thr,
        soft_max_score_thr=soft_max_score_thr,
        strong_onset_thr=strong_onset_thr,
    )

    notes: list[RhythmNote] = []
    # If the host is ALREADY holding a pose at the very start of the bar (carryover from a
    # late beat-3.5 pose at the end of the previous PLAY bar), do NOT emit it as a fake note
    # at +0.16..+0.19s; wait until the host returns to IDLE or switches to a new pose.
    first_s = window[0]
    if first_s.pose != "IDLE" and (first_s.t - t_listen) <= min(0.24, bar_dur * 0.11):
        cur_active = first_s.pose
        last_note_t = t_listen
        first_mot = first_s.local_motion if use_local and first_s.local_motion is not None else first_s.motion
        onset_peak_motion = max(35.0 if use_local else 12.0, first_mot)
        active_peak_score = first_s.primary_score if first_s.primary_score is not None else first_s.score
    else:
        cur_active = "IDLE"
        last_note_t = -1e9
        onset_peak_motion = 0.0
        active_peak_score = 0.0

    motion_armed = False
    valley_motion = 999.0
    # Track recent wind-up dip trough (`score`, `t`) BEFORE the snap frame so rapid 27 FPS
    # repeats whose motion spikes on the snap frame still see the full dip-and-rebound.
    recent_trough_score = 1.0
    recent_trough_t = -1e9
    retrig_settle_t = -1e9

    for j in range(1, len(window)):
        s = window[j]
        pose = s.pose
        p_score = s.primary_score if s.primary_score is not None else s.score
        mot = s.local_motion if use_local and s.local_motion is not None else s.motion
        if pose == "IDLE":
            cur_active = "IDLE"
            motion_armed = False
            valley_motion = 999.0
            onset_peak_motion = 0.0
            active_peak_score = 0.0
            recent_trough_score = 1.0
            recent_trough_t = -1e9
            retrig_settle_t = -1e9
            continue

        if pose != cur_active:
            # Inspect the contiguous run of `pose` frames so low-confidence IDLE sway flickers
            # (e.g., score ~0.60, margin ~0.02) never emit phantom notes.
            run_end = j + 1
            run_peak_score = s.score
            run_peak_margin = s.margin
            while run_end < len(window) and window[run_end].pose == pose:
                rs = window[run_end]
                if rs.score > run_peak_score:
                    run_peak_score = rs.score
                if rs.margin > run_peak_margin:
                    run_peak_margin = rs.margin
                run_end += 1
                if (rs.t - s.t) >= 0.25:
                    break
            next_agrees = (run_end - j) >= 2
            strong_single = (
                med_dt >= 0.034
                and s.score >= 0.72
                and (s.margin >= 0.09 or s.score >= 0.80)
                and (j + 1 >= len(window) or window[j + 1].pose != "IDLE")
            )
            run_confirmed = (
                run_peak_score >= POSE_RUN_MIN_PEAK_SCORE
                and run_peak_margin >= POSE_RUN_MIN_PEAK_MARGIN
            )
            if (next_agrees or strong_single) and run_confirmed:
                if not notes or (s.t - last_note_t) >= min_pose_gap:
                    notes.append(RhythmNote(offset=s.t - t_listen, key=pose, kind="POSE"))
                    cur_active = pose
                    last_note_t = s.t
                    motion_armed = False
                    valley_motion = 999.0
                    onset_peak_motion = mot
                    active_peak_score = p_score
                    recent_trough_score = 1.0
                    recent_trough_t = -1e9
                    retrig_settle_t = -1e9
        else:
            dt_since_note = s.t - last_note_t
            pre_peak = active_peak_score
            pre_trough = recent_trough_score
            pre_trough_t = recent_trough_t
            if s.is_duplicate:
                continue

            settling = dt_since_note < 0.045 or s.t < retrig_settle_t
            if settling and s.motion_valid:
                onset_peak_motion = max(onset_peak_motion, mot)
            elif s.motion_valid:
                valley_motion = min(valley_motion, mot)

                # Arm retrigger as soon as motion dips into a local valley (even a single settled
                # frame at ~74ms between two rapid 200-272ms identical notes).
                adaptive_arm = max(arm_thr, onset_peak_motion * 0.60)
                if not motion_armed and (
                    mot < arm_thr
                    or (onset_peak_motion >= adaptive_onset and mot <= adaptive_arm and mot <= adaptive_cap)
                ):
                    motion_armed = True

                has_recent_trough = (s.t - pre_trough_t) <= 0.16
                cur_trough_score = min(p_score, pre_trough) if has_recent_trough else p_score
                cur_dip = max(0.0, pre_peak - cur_trough_score)
                hard_motion_hit = mot >= spike_thr and (mot - valley_motion) >= prom_thr
                soft_dip_hit = (
                    not hard_motion_hit
                    and mot >= soft_thr
                    and (mot - valley_motion) >= soft_prom_thr
                    and pre_peak >= 0.84
                    and cur_dip >= soft_dip_thr
                )

                if motion_armed and (hard_motion_hit or soft_dip_hit) and dt_since_note >= min_retrig_gap:
                    retrig = _evaluate_retrigger(
                        tail_samples,
                        j,
                        pose=pose,
                        sample=s,
                        p_score=p_score,
                        mot=mot,
                        valley_motion=valley_motion,
                        pre_peak=pre_peak,
                        pre_trough=pre_trough,
                        pre_trough_t=pre_trough_t,
                        has_recent_trough=has_recent_trough,
                        cur_trough_score=cur_trough_score,
                        hard_motion_hit=hard_motion_hit,
                        soft_dip_hit=soft_dip_hit,
                        last_note_t=last_note_t,
                        has_notes=bool(notes),
                        cfg=retrig_cfg,
                    )
                    if retrig is not None:
                        event_t, peak_mot, rebound_peak_t = retrig
                        notes.append(RhythmNote(offset=event_t - t_listen, key=pose, kind="RETRIG"))
                        last_note_t = event_t
                        motion_armed = False
                        valley_motion = 999.0
                        onset_peak_motion = peak_mot
                        # Do NOT teleport the future rebound peak backward into `active_peak_score`
                        # while `j` is still in the trough; let `active_peak_score` climb naturally
                        # through `rebound_peak_t` so the same rebound wave can never double-fire.
                        active_peak_score = p_score
                        recent_trough_score = p_score
                        recent_trough_t = s.t
                        retrig_settle_t = max(s.t, rebound_peak_t - 0.04)
                        continue

            if p_score > active_peak_score:
                active_peak_score = p_score
                recent_trough_score = p_score
                recent_trough_t = s.t
            elif dt_since_note >= 0.045 and ((s.t - recent_trough_t) > 0.18 or p_score < recent_trough_score):
                recent_trough_score = p_score
                recent_trough_t = s.t

    return notes


def _grid_residuals(
    offsets: list[float],
    bar_sec: float,
    delta: float,
    subdiv: int,
) -> tuple[list[float], list[int], float]:
    """Compute per-note deviations from an evenly subdivided beat grid."""
    step = bar_sec / subdiv
    errs: list[float] = []
    slots: list[int] = []
    for off in offsets:
        t = off + delta - INITIAL_BAR_CALIB_ONSET_LAG_SEC
        slot = round(t / step)
        errs.append(abs(t - slot * step))
        slots.append(slot)
    return errs, slots, step


def _calibrate_initial_listen_notes(
    notes: list[RhythmNote],
    bar_dur: float,
) -> tuple[list[RhythmNote], float]:
    """Compensate Round-1 truncation on slow songs where countdown `1` delays LISTEN by 1/8 bar.

    Only accepts the 7/8-bar hypothesis (with bounded PLAY-relative slack for entry polling lag)
    when notes align markedly better on an 8th-note grid than both a full-bar 8th-note grid
    and a full-bar 16th-note grid. Fast songs (< 2.20s) and ambiguous patterns remain untouched.
    """
    if bar_dur < INITIAL_BAR_CALIB_MIN_SEC or len(notes) < 2:
        return notes, bar_dur

    offsets = [n.offset for n in notes]
    first_off_ratio = offsets[0] / bar_dur
    if not (0.08 <= first_off_ratio <= 0.24):
        return notes, bar_dur

    errs0, _, _ = _grid_residuals(offsets, bar_dur, 0.0, 8)
    mean0 = sum(errs0) / len(errs0)
    errs0_16, _, _ = _grid_residuals(offsets, bar_dur, 0.0, 16)
    mean0_16 = sum(errs0_16) / len(errs0_16)

    base_bar1 = bar_dur * (8.0 / 7.0)
    best: tuple[float, float, float, float, float, list[int], float] | None = None
    for i in range(-10, 31):
        bar_est = base_bar1 + i * 0.005
        delta = bar_est - bar_dur
        if delta <= 0.0 or bar_est > INITIAL_BAR_CALIB_MAX_EST_SEC:
            continue
        errs1, slots1, step1 = _grid_residuals(offsets, bar_est, delta, 8)
        m1 = sum(errs1) / len(errs1)
        mx1 = max(errs1)
        obj = m1 + 0.35 * mx1 + 0.15 * abs(bar_est - base_bar1)
        if best is None or obj < best[0]:
            best = (obj, bar_est, delta, m1, mx1, slots1, step1)

    if best is None:
        return notes, bar_dur

    _, best_bar_est, best_delta, mean1, max1, slots1, step1 = best
    if not (
        slots1[0] >= 2
        and mean1 <= min(0.035, step1 * 0.10)
        and max1 <= min(0.052, step1 * 0.15)
        and mean1 + 0.025 < mean0
        and mean1 < mean0 * 0.50
        and mean1 < mean0_16
    ):
        return notes, bar_dur

    calibrated = [
        RhythmNote(key=n.key, offset=n.offset + best_delta, kind=n.kind)
        for n in notes
    ]
    return calibrated, best_bar_est


def _compute_fps_invariant_motion(
    history: deque[tuple[float, Frame]],
    now_t: float,
    crop: Frame,
) -> float:
    """Compute mean absdiff against the frame closest to a 33.3ms lookback."""
    return _compute_fps_invariant_motion_metrics(history, now_t, crop)[0]


def _compute_fps_invariant_motion_metrics(
    history: deque[tuple[float, Frame]],
    now_t: float,
    crop: Frame,
) -> tuple[float, float, bool]:
    """Return mean and local p90 motion when the lookback frame is available."""
    best_ref: tuple[float, Frame] | None = None
    best_err = 999.0
    for prev_t, prev_crop in reversed(history):
        dt = now_t - prev_t
        if dt < MOTION_REF_MIN_DT:
            continue
        if dt > MOTION_REF_MAX_DT:
            break
        err = abs(dt - MOTION_REF_TARGET_DT)
        if err < best_err:
            best_err = err
            best_ref = (dt, prev_crop)
    if best_ref is None:
        return (0.0, 0.0, False)
    dt, ref_crop = best_ref
    diff = cv2.absdiff(crop, ref_crop)
    px_sum = diff.sum(axis=2, dtype=np.uint16)
    n_px = int(px_sum.size)
    if n_px == 0:
        return (0.0, 0.0, False)
    mean_raw = float(px_sum.sum()) / (n_px * 3.0)
    cumsum = np.bincount(px_sum.ravel(), minlength=766).cumsum()
    pos = 0.90 * (n_px - 1)
    lo = int(pos)
    hi = min(n_px - 1, lo + 1)
    v_lo, v_hi = (int(x) for x in np.searchsorted(cumsum, (lo + 1, hi + 1)))
    p90_raw = (v_lo + (pos - lo) * (v_hi - v_lo)) / 3.0
    # Only gently dampen wide capture stalls (>55ms); 33..55ms single-frame steps capture
    # the same animation impulse amplitude and must not be deflated.
    if dt > MOTION_NORM_START_DT:
        scale = MOTION_NORM_START_DT / dt
        mean_raw *= scale
        p90_raw *= scale
    return (mean_raw, p90_raw, True)


# ``_precision_wait`` counts a target this close as reached.
_WAIT_REACHED_SEC = 0.0015


def _precision_wait(
    target_t: float,
    *,
    now_fn: Callable[[], float],
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    real_clock: bool,
) -> bool:
    """Wait accurately until `target_t`, avoiding Windows 15.6ms timer overshoot on real clocks."""
    while True:
        if is_stopped():
            return False
        rem = target_t - now_fn()
        if rem <= _WAIT_REACHED_SEC:
            return True
        if not real_clock:
            if not sleep_fn(rem):
                return False
            continue
        if rem > 0.022:
            if not sleep_fn(min(0.015, rem - 0.020)):
                return False
        elif rem > 0.004:
            wall_time.sleep(0.001)
        else:
            # Final <=4ms tight poll for +-1ms beat accuracy.
            pass


def _rejection_text(rejection: Rejection | None, sense: str = "听到") -> str:
    """Why a round has no chart plan, for the session log; ``sense``: how its notes are
    found ("听到", "看到")."""
    if rejection is None or rejection.reason == "none":
        return "没有对得上的谱面轮次"
    if rejection.reason == "unplaced":
        return "检出音符还不够对齐谱面网格"
    if rejection.reason == "lead":
        return f"{rejection.label} 领先 {rejection.lead:.1f} 不够"
    if rejection.reason == "misses":
        return f"{rejection.label} 有 {rejection.misses} 个音符没{sense}"
    if rejection.reason == "extras":
        return f"{rejection.label} 之外多出 {rejection.extras} 个音"
    if rejection.reason == "unmatched":
        return f"{rejection.label} 的音符一个都没对上{sense}的 {rejection.extras} 个动作"
    return f"{rejection.label} 的音符一个都没{sense}"


def _chart_round_text(plan: RoundPlan) -> str:
    """One round's chart plan for the session log."""
    keys = "".join(n.key or "-" for n in plan.notes)
    parts = [f"谱面 {plan.label}"]
    if plan.locked:
        parts.append(f"已锁定，网格校正 {plan.correction * 1000:+.0f}ms")
    else:
        lead = f"{plan.lead:.1f}" if math.isfinite(plan.lead) else "∞"
        parts.append(f"领先 {lead}")
        # The grid is off the LISTEN start the session gave: the first round's is the
        # banner's, and the opening notes can move a start by whole sixteenths.
        if abs(plan.correction) >= CHART_GRID_LOG_SEC:
            parts.append(f"网格校正 {plan.correction * 1000:+.0f}ms")
    parts.append(f"方向 {keys}（谱型 {plan.pattern}）")
    filled = sum(not n.heard for n in plan.notes)
    if filled:
        parts.append(f"补按 {filled} 个未检出音符")
    if plan.conflict:
        parts.append("高置信音符与谱型矛盾，按音频方向")
    return "，".join(parts)


# After the final PLAY bar finishes, banners disappear for ~25s during celebration;
# 4.2s without seeing any banner cleanly ends the rhythm session.
NO_BANNER_EXIT_SEC = 4.2
# Minimum elapsed time inside a bar before allowing a phase transition (shortest possible
# 4-beat bar at 170 BPM is 1.41s, so 0.85s safely prevents bounce/fade glitches).
MIN_BAR_SWITCH_SEC = 0.85
# A switch less than this after the guard ran out may have waited for it (an entry frame
# late in the bar before it): its banner came earlier, so its time does not place the chart
# grid (``_VisionChart``).
BANNER_TIMED_SLACK_SEC = 0.1
# Cap LISTEN capture only if a machine returns frames faster than ~65 FPS (<15ms).
LISTEN_MIN_STEP_SEC = 0.015
PLAY_IDLE_STEP_SEC = 0.025
# Audio mode polls its phase clock and late notes at least this often while a PLAY
# note is pending, so a long gap between notes cannot skip a phase change.
AUDIO_POLL_SEC = 0.10
# Audio mode waits this long at most for the phase clock's first phase while notes
# are heard (masked first whooshes), before the no-phase timeout applies again.
AUDIO_START_WAIT_SEC = 20.0


def _audio_diagnostics(source: RhythmAudioSource) -> Mapping[str, object]:
    """``source.diagnostics()`` for the session report; empty when it fails."""
    try:
        stats = source.diagnostics()
    except Exception:
        return {}
    return stats if isinstance(stats, Mapping) else {}


class _AudioRounds:
    """The audio side of one session (``RhythmAudioSource``).

    It gives the session its phase from the audio phase clock, and each round's notes as
    replay offsets from the round's PLAY start: the pre-encoded chart's plan when a chart
    round fits, else the detected notes, to which detections resolved after PLAY started
    are added while it runs. Every press of a chart round takes its key from all the key
    evidence heard up to it (``settle``). What it decides goes into the session's
    ``report`` as well as its log.
    """

    def __init__(
        self,
        source: RhythmAudioSource,
        *,
        audio_bias: float,
        replay_bias: float,
        initial_phase: str,
        log_fn: Callable[[str], None] | None,
        report: RhythmSessionReport,
    ) -> None:
        self.source = source
        self.audio_bias = audio_bias
        self.replay_bias = replay_bias
        self.initial_phase = initial_phase
        self.log_fn = log_fn
        self.report = report
        self.song_charts_trusted = False   # the song card's charts, until the tracker drops them
        self.phase_failed = False
        # "谱面" (the round's chart plan) or "音频" (its detected notes); "" before the first round.
        self.note_source = ""
        # The round's chart plan, and the session bar it was asked with.
        self.plan: RoundPlan | None = None
        self.listen_bar = 0.0
        # A round is planned and not reported yet; why its bar has no chart plan.
        self._round_open = False
        self._rejection: Rejection | None = None
        # The round of the detected notes: its LISTEN start on the session clock, the same
        # time on the audio clock (note offsets count from it), the bar the notes were
        # looked up with, and the correction from that bar to the canonical one.
        self._start: float | None = None
        self._whoosh: float | None = None
        self._bar: float | None = None
        self._bar_correction = 0.0

    def begin(self, now: float, song: SongCard | None) -> bool:
        """Start the audio session (logged); False when vision has to run the session."""
        source = self.source
        log_fn = self.log_fn
        report = self.report
        try:
            active = bool(source.begin_session(now, self.initial_phase, song))
            if active and song is not None:
                try:
                    self.song_charts_trusted = bool(source.known_charts)
                except Exception:
                    self.song_charts_trusted = False
            if not active:
                report.audio_fallback = str(_audio_diagnostics(source).get("error") or "unavailable")
            elif song is not None:
                if not self.song_charts_trusted:
                    report.card = "unknown"
                else:
                    report.card = "chart" if len(song.numbers) == 1 else "song"
            if log_fn is not None:
                beat_period = source.beat_period if active else None
                if not active:
                    log_fn(f"节奏挑战：音频采集暂不可用（{source.error or '未知错误'}），本次使用视觉识别。")
                elif beat_period:
                    log_fn(f"节奏挑战：3-2-1 锁定拍子 {beat_period * 1000:.0f}ms。")
                else:
                    log_fn("节奏挑战：未捕获 3-2-1，使用 bar/4 回退网格。")
                if active and song is not None:
                    if self.song_charts_trusted:
                        which = "这张谱面" if len(song.numbers) == 1 else "这首歌的谱面"
                        log_fn(f"节奏挑战：本场曲目「{song.label}」，只按{which}对齐。")
                    else:
                        log_fn(f"节奏挑战：本场曲目「{song.label}」不在谱面库里，按全部谱面识别。")
            return active
        except Exception as exc:
            report.audio_fallback = "error"
            if log_fn is not None:
                log_fn(f"节奏挑战：音频采集启动失败（{exc}），本次使用视觉识别。")
            return False

    def phase(self, at: float) -> str | None:
        """The phase clock's phase at ``at``. A phase clock that fails gives no phase
        (logged once), so the no-banner timeout ends the session."""
        try:
            return self.source.banner_phase(at)
        except Exception as exc:
            if self.log_fn is not None and not self.phase_failed:
                self.log_fn(f"节奏挑战：音频相位钟出错（{exc}），按没有相位处理。")
            self.phase_failed = True
            self.report.phase_error = True
            return None

    def holds_start(self, ts: float, started_at: float) -> bool:
        """Before the phase clock's first phase: notes still being heard mean the song is
        on and its first whooshes were masked, so the no-phase timeout waits for them (up
        to ``AUDIO_START_WAIT_SEC`` after ``started_at``)."""
        if ts - started_at >= AUDIO_START_WAIT_SEC:
            return False
        try:
            last = self.source.last_note_at
        except Exception:
            return False
        return last is not None and ts - last < NO_BANNER_EXIT_SEC

    def bar_period(self) -> float | None:
        """The audio bar that checks the session's bar intervals (None: unknown)."""
        try:
            return self.source.bar_period
        except Exception:
            return None

    def next_round(self) -> None:
        """A new LISTEN bar began: the last round's plan and notes are done."""
        self.plan = None
        self._whoosh = None
        self._bar = None

    def plan_round(self, rounds: int, t_listen: float, t_play: float, bar_dur: float) -> list[RhythmNote]:
        """The notes of the LISTEN bar the session saw from ``t_listen`` to ``t_play`` after
        ``rounds`` rounds: its chart plan when one fits, else its detected notes.

        Audio mode is exclusive: host poses are not parsed and the vision chart is never
        used. Detected notes resolved later can still be added while PLAY runs (``extend``).
        """
        self.listen_bar = bar_dur
        if rounds == 0:
            self._note_clock_start()
        self._round_open = True
        self.plan = self._chart_round(t_listen, bar_dur)
        if self.plan is not None:
            notes = self._chart_notes(self.plan, t_play)
            self.note_source = "谱面"
            return notes
        self.note_source = "音频"
        self._rejection = self._chart_rejection()
        return self._detected_notes(t_listen, bar_dur)

    def log_detected(self, rounds: int, seq: str, bar_dur: float, detail: str) -> None:
        """Log a round replayed from its detected notes, with why no chart plan fit it."""
        if self.log_fn is None:
            return
        rejection = self._rejection
        why = f"，未用谱面：{_rejection_text(rejection)}" if rejection is not None else ""
        self.log_fn(f"节奏挑战第 {rounds} 轮：音频识别到 {seq}（小节 {bar_dur:.2f}s{why}{detail}）。")

    def finish_round(self, rounds: int, timing: str) -> None:
        """The round is over: report it, and log its chart plan, if it had one, with how
        its key-downs landed."""
        if self._round_open:
            self._round_open = False
            if self.plan is not None:
                self.report.note_plan(rounds, self.plan)
            else:
                self.report.note_detected(self._rejection)
        if self.log_fn is None:
            return
        if self.plan is not None:
            tail = f"；{timing}" if timing else ""
            self.log_fn(f"节奏挑战第 {rounds} 轮：{_chart_round_text(self.plan)}{tail}。")
        elif timing:
            self.log_fn(f"节奏挑战第 {rounds} 轮：{timing}。")

    def extend(self, pending: list[RhythmNote], next_idx: int, t_listen: float, rounds: int) -> None:
        """Add to ``pending`` the round's notes the detector resolves after PLAY started.

        The last LISTEN note is detected ~0.4s after it sounds, i.e. just after PLAY
        starts. Keep appending the audio chart while PLAY runs; targets stay in
        chronological order, so appending never disturbs the already-clicked prefix.
        """
        if self.note_source != "音频":
            return
        source = self.source
        try:
            if self._start is not None and self._bar is not None and self._whoosh is not None:
                det_notes = source.notes_for_session(self._start, self._bar)
                whoosh_t = self._whoosh
            else:
                whoosh_t, det_notes = source.round_notes(t_listen, round_index=rounds, bar=self._bar)
        except Exception:
            return
        if not det_notes:
            return
        shift = self.audio_bias - self.replay_bias
        known = {(round(n.offset, 2), n.key) for n in pending}
        for n in det_notes:
            offset = (n.t - whoosh_t) + shift + self._bar_correction
            key = (round(offset, 2), n.key)
            if key in known:
                continue
            # Weak notes (HPSS) can resolve after a later strong note, so insert by
            # offset instead of blindly appending. Never insert behind the cursor.
            pos = len(pending)
            while pos > 0 and pending[pos - 1].offset > offset:
                pos -= 1
            if pos < next_idx:
                continue
            if pos > 0 and offset - pending[pos - 1].offset < 0.09:
                continue
            if pos < len(pending) and pending[pos].offset - offset < 0.09:
                continue
            pending.insert(pos, RhythmNote(offset=offset, key=n.key, kind="AUDIO"))
            known.add(key)

    def settle(
        self, pending: list[RhythmNote], next_idx: int, t_listen: float, t_play: float, rounds: int
    ) -> list[RhythmNote]:
        """Settle the next chart note just before its press; the notes to play from now.

        Before the round's first press, a plan made on incomplete evidence is asked for
        again: its slots can still change, and a bar that no longer fits a chart round
        falls back to the detected notes. Every press takes its key from all the key
        evidence heard so far; notes already pressed keep theirs.
        """
        plan = self.plan
        if plan is None:
            return pending
        try:
            if next_idx == 0 and plan.provisional:
                fresh = self._chart_round(t_listen, self.listen_bar)
                if fresh is None:
                    self.plan = None
                    self._rejection = self._chart_rejection()
                    self.report.dropped_plans += 1
                    notes = self._detected_notes(t_listen, self.listen_bar)
                    self.note_source = "音频"
                    self._log_dropped_plan(rounds, plan, notes)
                    return notes
                self.plan = fresh
                return self._chart_notes(fresh, t_play)
            plan = self.plan = self.source.chart_keys(plan)
        except Exception:
            return pending
        for i in range(next_idx, min(len(pending), len(plan.notes))):
            key = plan.notes[i].key
            if key and key != pending[i].key:
                pending[i] = RhythmNote(offset=pending[i].offset, key=key, kind="CHART")
        return pending

    def _chart_rejection(self) -> Rejection | None:
        try:
            return self.source.chart_rejection
        except Exception:
            return None

    def _log_dropped_plan(self, rounds: int, plan: RoundPlan, notes: list[RhythmNote]) -> None:
        if self.log_fn is None:
            return
        why = _rejection_text(self._rejection)
        seq = "".join(n.key for n in notes) or "(无)"
        self.log_fn(f"节奏挑战第 {rounds} 轮：{plan.label} 在证据补全后不再成立（{why}），改按检出音符 {seq}。")

    def _note_clock_start(self) -> None:
        """Round 1: how the phase clock started (reported and logged). The entry banner
        only times the first whoosh when the session entered on LISTEN."""
        try:
            how = self.source.phase_source
            banner_delay = self.source.banner_delay
            beeps = self.source.count_in_beeps
        except Exception:
            return
        report = self.report
        report.clock_start = how
        if how == "countdown":
            report.count_in_beeps = beeps
        if banner_delay is not None and (how == "countdown" or (how != "banner" and self.initial_phase == "LISTEN")):
            report.banner_delay_ms = round(banner_delay * 1000.0)
        log_fn = self.log_fn
        if log_fn is None:
            return
        if how == "banner":
            log_fn("节奏挑战：首个 whoosh 被音乐盖住，相位钟从横幅起步，谱面网格按检出音符对齐。")
        elif how == "countdown":
            heard = f"（听到 {beeps} 声）" if beeps else ""
            delay = f"，横幅晚 {banner_delay * 1000:.0f}ms 识别" if banner_delay is not None else ""
            log_fn(f"节奏挑战：首个 whoosh 被音乐盖住，相位钟按 3-2-1 倒数{heard}起步{delay}。")
        elif self.initial_phase == "LISTEN" and banner_delay is not None:
            log_fn(
                f"节奏挑战：横幅比首个 whoosh 晚 {banner_delay * 1000:.0f}ms "
                "识别（按键按音频时钟，不受影响）。"
            )

    def _detected_notes(self, listen_start: float, bar_dur: float) -> list[RhythmNote]:
        """The detected notes of the LISTEN bar the session saw start at ``listen_start``.

        Also sets the round that ``extend`` adds to while PLAY runs, before any note is
        found: notes resolved later then count from the same LISTEN start and take the
        same bar correction.
        """
        self._whoosh = None
        self._bar = None
        self._start = None
        self._bar_correction = 0.0
        source = self.source
        try:
            clock_offset = source.clock_offset
            if clock_offset is None:
                return []
            canonical_bar = source.bar_period
            if canonical_bar is None or canonical_bar <= 0.0:
                canonical_bar = bar_dur
            # t_play - t_listen (bar_dur) is the synthetic phase interval and jitters
            # when the phase re-anchors mid-bar; schedule clicks against the canonical
            # whoosh-fitted bar instead.
            self._bar_correction = float(canonical_bar) - bar_dur
            whoosh_t = listen_start - clock_offset
            self._whoosh = whoosh_t
            self._bar = bar_dur
            self._start = listen_start
            det_notes = source.notes_for_session(listen_start, bar_dur)
            shift = self.audio_bias - self.replay_bias
            return [
                RhythmNote(offset=(n.t - whoosh_t) + shift + self._bar_correction, key=n.key, kind="AUDIO")
                for n in det_notes
            ]
        except Exception:
            self._whoosh = None
            self._bar = None
            self._start = None
            self._bar_correction = 0.0
            return []

    def _chart_round(self, listen_start: float, bar_dur: float) -> RoundPlan | None:
        """The chart plan of the LISTEN bar the session saw start at ``listen_start``."""
        source = self.source
        try:
            plan = source.chart_round(listen_start, bar_dur)
        except Exception:
            return None
        if self.song_charts_trusted:
            try:
                still = bool(source.known_charts)
            except Exception:
                still = True
            if not still:
                self.song_charts_trusted = False
                self.report.card_dropped = True
                if self.log_fn is not None:
                    self.log_fn("节奏挑战：本场曲目的谱面连续几轮对不上（曲名可能读错），改按全部谱面识别。")
        return plan

    def _chart_notes(self, plan: RoundPlan, t_play: float) -> list[RhythmNote]:
        """A chart plan's notes as replay offsets from ``t_play``.

        Each LISTEN grid time is pressed one bar later with the audio bias, the press a
        detected note gets in ``_detected_notes`` (``n.t + clock_offset + bar +
        audio_bias``), the chart's grid time standing in for the snapped detection.
        """
        clock_offset = self.source.clock_offset or 0.0
        return [
            RhythmNote(
                offset=(n.t + clock_offset + plan.bar + self.audio_bias) - t_play - self.replay_bias,
                key=n.key,
                kind="CHART",
            )
            for n in plan.notes
        ]


class _VisionRounds:
    """The vision side of one session: the host's poses through each LISTEN bar (even
    after its banner fades), parsed into the round's notes when PLAY starts."""

    def __init__(self, vision: RhythmVision) -> None:
        self.vision = vision
        self.samples: list[HostSample] = []
        self._crops: deque[tuple[float, Frame]] = deque(maxlen=24)
        self._prev_crop: Frame | None = None

    def clear(self) -> None:
        self.samples.clear()
        self._crops.clear()
        self._prev_crop = None

    def record(self, frame: Frame, ts: float) -> None:
        """Classify the host's pose in ``frame`` (captured at ``ts``) and keep it."""
        vision = self.vision
        crop = vision.extract_host_crop(frame)
        if crop is None:
            return
        classify_full = getattr(vision, "classify_host_crop_full", None)
        if callable(classify_full):
            pose, score, margin, primary_score = classify_full(crop)
        else:
            pose, score, margin = vision.classify_host_crop_detail(crop)
            primary_score = score
        pad = HOST_POSE_SEARCH_PAD
        motion_crop = crop[pad:-pad, pad:-pad]
        is_duplicate = (
            self._prev_crop is not None
            and float(np.mean(cv2.absdiff(motion_crop, self._prev_crop))) < DUPLICATE_FRAME_DIFF_MAX
        )
        if is_duplicate:
            motion, local_motion, motion_valid = 0.0, 0.0, False
        else:
            self._prev_crop = motion_crop
            motion, local_motion, motion_valid = _compute_fps_invariant_motion_metrics(self._crops, ts, motion_crop)
            self._crops.append((ts, motion_crop))
        self.samples.append(
            HostSample(
                t=ts, pose=pose, score=score, motion=motion, margin=margin, primary_score=primary_score,
                local_motion=local_motion, is_duplicate=is_duplicate, motion_valid=motion_valid,
            )
        )

    def notes(
        self, t_listen: float, t_play: float, bar_dur: float, first: bool,
    ) -> tuple[list[RhythmNote], float, list[RhythmNote]]:
        """The notes to replay of the LISTEN bar from ``t_listen`` to ``t_play``, its bar,
        and the notes as parsed: the first round of a session entered on LISTEN
        (``first``) can be calibrated for a slow song's late first banner
        (``_calibrate_initial_listen_notes``)."""
        parsed = parse_listen_notes(self.samples, t_listen, t_play)
        if not first:
            return parsed, bar_dur, parsed
        notes, cal_bar = _calibrate_initial_listen_notes(parsed, bar_dur)
        return notes, cal_bar, parsed


@dataclass(frozen=True)
class VisionDetection:
    """A parsed LISTEN onset moved back onto the banner grid by its pose's lag
    (``VISION_ONSET_LAG``): a detection of the chart tracker (zero ``delta``)."""

    t: float
    key: str


class VisionEvidence:
    """The parsed LISTEN notes of a session as the chart tracker's key evidence.

    A time scores ``VISION_NOTE_SCORE`` for a key with a parsed note of that key within
    ``VISION_SCORE_TOL`` of it (or the tracker's tolerance, if wider), else 0 inside the
    parsed spans and ``VISION_UNSEEN_SCORE`` outside them (no evidence either way). A
    round's evidence is complete once parsed (``final_until``).
    """

    def __init__(self) -> None:
        self.detections: list[VisionDetection] = []
        self._times: dict[str, list[float]] = {k: [] for k in VK_MAP}
        self._seen: list[tuple[float, float]] = []
        self._until = -math.inf

    def add_round(self, detections: list[VisionDetection], seen: tuple[float, float], until: float) -> None:
        """Add a parsed LISTEN bar: its detections, the span of grid times whose notes it
        would show (``seen``), and the time up to which the evidence is complete."""
        for d in detections:
            if d.key in self._times:
                bisect.insort(self._times[d.key], d.t)
        self.detections = sorted([*self.detections, *detections], key=lambda d: d.t)
        if seen[1] > seen[0]:
            self._seen.append(seen)
        self._until = max(self._until, until)

    def score(self, key: str, t: float, tol: float) -> float:
        times = self._times.get(key, [])
        tol = max(tol, VISION_SCORE_TOL)
        i = bisect.bisect_left(times, t - tol)
        if i < len(times) and times[i] <= t + tol:
            return VISION_NOTE_SCORE
        if any(lo <= t <= hi for lo, hi in self._seen):
            return 0.0
        return VISION_UNSEEN_SCORE

    def final_until(self, key: str) -> float:
        return self._until


class _VisionChart:
    """The pre-encoded charts on the vision side of one session (``ChartTracker``).

    The tracker takes the parsed LISTEN onsets moved onto the banner grid
    (``VisionDetection``, ``VisionEvidence``) and, as its whooshes, the first frames of the
    banners the session timed itself. It starts on the first of them: the PLAY banner of a
    round whose LISTEN banner the session did not time (the resident loop's 0.1 s poll
    frames the LISTEN banner it enters on late, a slow song's first one half a beat late as
    well; the switch guard holds back a LISTEN switch right after an entry late in a PLAY
    bar), or the next LISTEN banner. The song card's charts are applied then (``know``);
    its first round is favoured when the tracker starts on the round the session entered
    on, right after the card. A round whose chart round fits is pressed on the chart's
    grid, one bar after each note's grid time plus ``VISION_GRID_LAG``, with the keys its
    parsed notes give under the round's same-key pattern; otherwise its parsed notes are
    pressed, also when the round parsed ``VISION_UNMATCHED_MIN`` or more poses and the plan
    matched none of them (``unmatched``).
    """

    def __init__(
        self,
        charts: ChartLibrary,
        *,
        song: SongCard | None,
        entry_ts: float,
        initial_phase: str,
        log_fn: Callable[[str], None] | None,
        report: RhythmSessionReport,
    ) -> None:
        from obsyc.agent.rhythm_chart_tracker import ChartTracker

        self.tracker = ChartTracker(charts, delta=dict.fromkeys(VK_MAP, 0.0), whoosh_bars=1, fit_notes=False)
        self.evidence = VisionEvidence()
        self.banners: list[float] = []
        self.song = song
        self.entry_ts = entry_ts
        self.initial_phase = initial_phase
        self.log_fn = log_fn
        self.report = report
        self.started = False
        self.song_charts_trusted = False
        self.plan: RoundPlan | None = None
        self.rejection: Rejection | None = None
        report.charts = True

    def banner(self, t: float, phase: str, round_index: int) -> None:
        """The session saw a banner first at ``t`` (its own capture: not the resident
        loop's entry frame, not a guessed or a delayed switch); ``round_index``: the
        session's round (0-based) it belongs to."""
        if not self.started:
            self._start(t, phase, round_index)
        self.banners.append(float(t))

    def _start(self, t: float, phase: str, round_index: int) -> None:
        self.started = True
        song = self.song
        if song is not None:
            from obsyc.agent.rhythm_song_card import SONG_START_SEC

            from_start = (
                song.opening and round_index == 0 and self.initial_phase == "LISTEN"
                and 0.0 <= self.entry_ts - song.seen_at <= SONG_START_SEC
            )
            self.song_charts_trusted = self.tracker.know(song.numbers, from_start=from_start)
            if self.song_charts_trusted:
                self.report.card = "chart" if len(song.numbers) == 1 else "song"
            else:
                self.report.card = "unknown"
            if self.log_fn is not None:
                if self.song_charts_trusted:
                    which = "这张谱面" if len(song.numbers) == 1 else "这首歌的谱面"
                    self.log_fn(f"节奏挑战：本场曲目「{song.label}」，只按{which}对齐。")
                else:
                    self.log_fn(f"节奏挑战：本场曲目「{song.label}」不在谱面库里，按全部谱面识别。")
        if phase == "PLAY":
            self.tracker.begin(t, play=True, listened=True)
        else:
            self.tracker.begin(t)

    def plan_round(
        self, round_no: int, t_listen: float, t_play: float, bar_dur: float, parsed: list[RhythmNote],
    ) -> list[RhythmNote] | None:
        """Round ``round_no`` (1-based) parsed ``parsed`` from its LISTEN bar (``t_listen``
        to ``t_play``): its chart notes as replay offsets from ``t_play``, or None when no
        chart round fits it (the parsed notes are pressed). Reported either way."""
        self.plan = None
        self.rejection = None
        if not self.started:
            return None
        detections = []
        for n in parsed:
            lag = VISION_ONSET_LAG.get(n.kind, VISION_ONSET_LAG["POSE"]).get(n.key)
            if lag is not None:
                detections.append(VisionDetection(t_listen + n.offset - lag, n.key))
        start, end = listen_parse_window(t_listen, t_play)
        longest = max(max(lags.values()) for lags in VISION_ONSET_LAG.values())
        self.evidence.add_round(detections, (start, end - longest), t_play + 0.5 * bar_dur)
        try:
            plan = self.tracker.evaluate(t_listen, self.evidence, self.evidence.detections, self.banners)
        except Exception as exc:
            plan = None
            if self.log_fn is not None:
                self.log_fn(f"节奏挑战：谱面对齐出错（{exc}），这一轮按视觉识别的音符。")
        self._check_card()
        if plan is not None and len(detections) >= VISION_UNMATCHED_MIN and not any(n.heard for n in plan.notes):
            # The screen showed the host's poses, and not one is a note of the plan: the
            # round lies off the grid the plan used (the game stalled, moving the banners
            # with it, and a locked fit keeps the old grid). Its poses are pressed.
            from obsyc.agent.rhythm_chart_tracker import Rejection

            slots = tuple(n.slot for n in plan.notes)
            self.rejection = Rejection(plan.label, slots, "unmatched", plan.lead, 0, len(detections))
            plan = None
        elif plan is None:
            self.rejection = self.tracker.rejection
        if plan is None:
            self.report.note_detected(self.rejection)
            return None
        self.plan = plan
        self.report.note_plan(round_no, plan)
        return [
            RhythmNote(offset=n.t + plan.bar + VISION_GRID_LAG - t_play, key=n.key, kind="CHART")
            for n in plan.notes
            if n.key in VK_MAP
        ]

    def _check_card(self) -> None:
        """The tracker dropped the song card's charts (they kept misfitting): say so once."""
        if self.song_charts_trusted and not self.tracker.known:
            self.song_charts_trusted = False
            self.report.card_dropped = True
            if self.log_fn is not None:
                self.log_fn("节奏挑战：本场曲目的谱面连续几轮对不上（曲名可能读错），改按全部谱面识别。")

    def round_text(self) -> str:
        """The round's chart plan, or why it had none, for the round's log line."""
        if self.plan is not None:
            return f"；{_chart_round_text(self.plan)}"
        if not self.started:
            return ""
        return f"；未用谱面：{_rejection_text(self.rejection, sense='看到')}"


def tap_rhythm_key(
    key: str,
    *,
    controller: _RhythmController,
    adapter: ForegroundInput,
    now_fn: Callable[[], float] = wall_time.perf_counter,
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    on_down: Callable[[float, float], None] | None = None,
    allow_background: bool = True,
) -> bool:
    """Tap one rhythm key (A/W/D) with a short hold.

    ``on_down(down_at, posted_at)`` is called for a foreground press, for the session's
    press-timing report. Returns False when the key is unknown, stopped, or could not
    be delivered. ``allow_background=False`` keeps the tap strictly foreground: if
    focus is lost between the caller's check and this call, it returns False instead of
    falling back to ``adapter.click_window_key`` (the formal session keeps the fallback).
    """
    vk = VK_MAP.get(key)
    if vk is None or is_stopped():
        return False
    if adapter.foreground():
        posted_at = now_fn()
        down_job = controller.post_key_down(vk).wait()
        if not down_job.succeeded:
            return False
        down_at = now_fn()
        if on_down is not None:
            on_down(down_at, posted_at)
        try:
            _precision_wait(
                down_at + RHYTHM_KEY_HOLD_SEC,
                now_fn=now_fn,
                sleep_fn=sleep_fn,
                is_stopped=is_stopped,
                real_clock=now_fn is wall_time.perf_counter,
            )
        finally:
            controller.post_key_up(vk).wait()
        return True
    if allow_background and not adapter.capture_requires_foreground and adapter.capturable():
        return bool(adapter.click_window_key(vk, sleep_fn, seconds=RHYTHM_KEY_HOLD_SEC))
    return False


def run_rhythm_session(
    adapter: ForegroundInput,
    controller: _RhythmController,
    vision: RhythmVision,
    *,
    capture_frame: Callable[[], Frame | None],
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    now_fn: Callable[[], float] = wall_time.perf_counter,
    initial_phase: str = "LISTEN",
    initial_frame: Frame | None = None,
    initial_ts: float | None = None,
    replay_bias: float = DEFAULT_REPLAY_BIAS,
    capture_lag: float | None = None,
    audio: RhythmAudioSource | None = None,
    audio_bias: float = AUDIO_REPLAY_BIAS,
    log_fn: Callable[[str], None] | None = None,
    song: SongCard | None = None,
    charts: ChartLibrary | None = None,
) -> RhythmSessionResult:
    """Run one complete rhythm-challenge session until the song ends or user stops.

    With ``audio``, the session runs on audio alone (``_AudioRounds``): ``audio.banner_phase``
    replaces the banner screenshots and the pre-encoded chart or the detected demo sounds
    replace the host-pose chart. If the audio session cannot start, ``vision`` and
    ``capture_frame`` run it instead (``_VisionRounds``), aligned to ``charts`` when given
    (``_VisionChart``). ``song`` is the song card the resident loop read before the song;
    both modes align to its charts.

    Session times (``now_fn``, ``initial_ts``) are on ``time.perf_counter()``, the clock of
    the game audio blocks; any other ``now_fn`` is a simulated clock and is never spun on.
    A frame captured on the real clock is ``capture_lag`` (by default ``VISION_CAPTURE_LAG``)
    older than its time stamp, so vision presses lead by that as well; a simulated clock
    replays recorded frames at the times they were shown and leads by none unless given one.
    Audio presses are timed by the audio blocks and never take it.

    The result's ``report`` says what went wrong, for the anonymous failure event
    (``rhythm_report``).
    """
    real_clock = now_fn is wall_time.perf_counter
    phase = initial_phase
    now = float(initial_ts) if initial_ts is not None else now_fn()
    t_listen: float = now if phase == "LISTEN" else 0.0
    t_play: float = now if phase == "PLAY" else 0.0
    phase_entered_at = now
    last_verified_banner_at = now

    report = RhythmSessionReport(entry=initial_phase)
    audio_rounds: _AudioRounds | None = None
    if audio is not None:
        candidate = _AudioRounds(
            audio, audio_bias=audio_bias, replay_bias=replay_bias, initial_phase=initial_phase, log_fn=log_fn,
            report=report,
        )
        if candidate.begin(now, song):
            audio_rounds = candidate
            report.mode = "audio"
    # Every key-down lands at ``t_play + note.offset + press_bias``. Audio notes take
    # ``replay_bias`` off again (``_AudioRounds``); vision notes are timed by frames that show
    # the game ``capture_lag`` before their stamps.
    if capture_lag is None:
        capture_lag = VISION_CAPTURE_LAG if real_clock else 0.0
    press_bias = replay_bias if audio_rounds is not None else replay_bias - capture_lag
    vision_rounds = _VisionRounds(vision)
    vision_chart: _VisionChart | None = None
    if audio_rounds is None and charts is not None:
        vision_chart = _VisionChart(
            charts, song=song, entry_ts=now, initial_phase=initial_phase, log_fn=log_fn, report=report,
        )
    # Vision: ``t_listen`` is a LISTEN banner the session saw first itself (not the
    # resident loop's entry frame, nor a switch the guard held back), for the chart's grid.
    listen_timed = False

    pending_notes: list[RhythmNote] = []
    next_note_idx = 0
    # The last pending chart note already settled before its press (audio mode).
    chart_settled = -1
    # Audio mode: whether the phase clock has run yet (before it, notes still being
    # heard keep the session open: the first whooshes can be masked).
    phase_seen = False
    session_started_at = now

    rounds = 0
    notes_played = 0
    # A round's notes are planned and the round is not over yet.
    round_open = False
    # The bars the rounds ran on, and the LISTEN-to-PLAY intervals as measured (the
    # reference of sanitize_bar_duration without the audio bar).
    bar_durations: list[float] = []
    measured_bars: list[float] = []
    # This round's foreground key-downs: (delivered minus planned, time to deliver).
    press_timing: list[tuple[float, float]] = []

    def _tap_key(key: str, target_t: float) -> bool:
        def _record(down_at: float, posted_at: float) -> None:
            press_timing.append((down_at - target_t, down_at - posted_at))
            report.note_press(down_at - target_t, down_at - posted_at)

        return tap_rhythm_key(
            key,
            controller=controller,
            adapter=adapter,
            now_fn=now_fn,
            sleep_fn=sleep_fn,
            is_stopped=is_stopped,
            on_down=_record,
        )

    def _observe(at: float) -> tuple[Frame | None, str | None]:
        """Return a frame to classify (vision) or the beat clock's phase (audio).

        Audio mode never captures the screen: the phase comes from the audio clock.
        """
        if audio_rounds is not None:
            return None, audio_rounds.phase(at)
        return capture_frame(), None

    if audio_rounds is None and phase == "LISTEN" and initial_frame is not None:
        vision_rounds.record(initial_frame, now)

    def _finish_round() -> None:
        """The round is over: report it, and log its chart plan, if it had one, and how
        its key-downs landed against their plan, in one line (audio mode)."""
        nonlocal round_open
        if round_open:
            round_open = False
            if not pending_notes:
                report.empty_rounds += 1
        timing = ""
        if press_timing and audio_rounds is not None:
            lates = [late for late, _ in press_timing]
            send = sum(sent for _, sent in press_timing) / len(press_timing)
            timing = (
                f"{len(lates)} 次按键相对计划平均 "
                f"{sum(lates) / len(lates) * 1000:+.0f}ms，最晚 {max(lates) * 1000:+.0f}ms"
                f"（发键平均 {send * 1000:.0f}ms）"
            )
        if audio_rounds is not None:
            audio_rounds.finish_round(rounds, timing)
        press_timing.clear()

    def _result(outcome: str, end: str) -> RhythmSessionResult:
        """The session's result; ``end`` says what ended it (``RhythmSessionReport.end``)."""
        _finish_round()
        report.end = end
        if audio_rounds is not None:
            report.note_audio_stats(_audio_diagnostics(audio_rounds.source))
        return RhythmSessionResult(
            rounds=rounds,
            notes_played=notes_played,
            avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
            outcome=outcome,
            report=report,
        )

    try:
        while not is_stopped():
            if not adapter.window_alive():
                return _result("window_lost", "window_lost")

            if phase == "PLAY" and audio_rounds is not None:
                audio_rounds.extend(pending_notes, next_note_idx, t_listen, rounds)

            # In PLAY phase, prioritize exact beat execution and lock out blocking screencaps
            # whenever a scheduled note is approaching (within PLAY_CAPTURE_LOCKOUT_SEC).
            if phase == "PLAY" and next_note_idx < len(pending_notes):
                note = pending_notes[next_note_idx]
                target_t = t_play + note.offset + press_bias
                rem = target_t - now_fn()
                if note.kind in ("CHART", "AUDIO") and rem < -CHART_LATE_SKIP_SEC:
                    report.late_skips += 1
                    next_note_idx += 1
                    continue
                if note.kind == "CHART" and next_note_idx > chart_settled and rem <= PLAY_CAPTURE_LOCKOUT_SEC:
                    chart_settled = next_note_idx
                    if audio_rounds is not None:
                        pending_notes = audio_rounds.settle(pending_notes, next_note_idx, t_listen, t_play, rounds)
                    continue
                if rem <= 0.002:
                    if _tap_key(note.key, target_t):
                        notes_played += 1
                    elif not is_stopped():
                        report.failed_taps += 1
                    next_note_idx += 1
                    continue
                if rem <= PLAY_CAPTURE_LOCKOUT_SEC:
                    if not _precision_wait(
                        target_t,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
                        is_stopped=is_stopped,
                        real_clock=real_clock,
                    ):
                        break
                    if _tap_key(note.key, target_t):
                        notes_played += 1
                    elif not is_stopped():
                        report.failed_taps += 1
                    next_note_idx += 1
                    continue
                # Even when >95ms away, if we are still well before the bar could possibly end,
                # wait straight toward the note instead of burning screencap IPC overhead. Closer
                # to that point than the wait resolves, poll instead: the wait would return at
                # once, and a simulated clock would never move.
                est_bar = bar_durations[-1] if bar_durations else 2.0
                bar_end_t = t_play + max(MIN_BAR_SWITCH_SEC, est_bar - 0.35)
                if bar_end_t - now_fn() > _WAIT_REACHED_SEC:
                    wake_t = min(target_t, bar_end_t)
                    if audio_rounds is not None:
                        wake_t = min(wake_t, now_fn() + AUDIO_POLL_SEC)
                    if not _precision_wait(
                        wake_t,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
                        is_stopped=is_stopped,
                        real_clock=real_clock,
                    ):
                        break
                    continue

            loop_start = now_fn()
            frame, fast_phase = _observe(loop_start)
            cap_done = now_fn()
            # Use capture midpoint on real clocks to halve FramePool capture-return timestamp lag.
            ts = (loop_start + cap_done) * 0.5 if real_clock else cap_done
            if fast_phase == "END":
                # Audio mode: the locked chart's last PLAY bar is over.
                return _result("completed", "chart_end")
            if frame is None and fast_phase is None:
                # In audio mode a missing phase usually means the beat clock has ended
                # (celebration/lobby). The no-banner timeout applies here as well, so a
                # whoosh-detection dropout ends the session instead of polling silently;
                # only before the first phase do notes still being heard hold it open.
                if (
                    audio_rounds is not None
                    and (ts - last_verified_banner_at) >= NO_BANNER_EXIT_SEC
                    and (phase_seen or not audio_rounds.holds_start(ts, session_started_at))
                ):
                    return _result("completed", "no_phase")
                if not sleep_fn(0.02):
                    break
                continue

            # Fast frame-0 banner check (catches the very first frame of LISTEN/PLAY even during scale-in).
            if frame is not None:
                fast_phase = vision.detect_banner_fast(frame)
            if fast_phase is not None:
                last_verified_banner_at = ts
                phase_seen = True
                if fast_phase != phase and (ts - phase_entered_at) >= MIN_BAR_SWITCH_SEC:
                    if fast_phase == "LISTEN":
                        _finish_round()
                        if audio_rounds is not None:
                            audio_rounds.next_round()
                        phase = "LISTEN"
                        t_listen = ts
                        # A switch the guard held back shows a banner that came earlier.
                        listen_timed = ts - phase_entered_at >= MIN_BAR_SWITCH_SEC + BANNER_TIMED_SLACK_SEC
                        phase_entered_at = ts
                        vision_rounds.clear()
                        pending_notes = []
                        next_note_idx = 0
                    elif fast_phase == "PLAY":
                        prev_phase = phase
                        # A switch the guard held back shows a banner that came earlier.
                        play_timed = ts - phase_entered_at >= MIN_BAR_SWITCH_SEC + BANNER_TIMED_SLACK_SEC
                        phase = "PLAY"
                        t_play = ts
                        phase_entered_at = ts
                        if prev_phase == "LISTEN" and t_listen > 0.0:
                            raw_bar_dur = ts - t_listen
                            reference_bar = audio_rounds.bar_period() if audio_rounds is not None else None
                            bar_dur, corrected = sanitize_bar_duration(raw_bar_dur, measured_bars, reference_bar)
                            if corrected:
                                t_listen = ts - bar_dur
                                report.bar_fixes += 1
                                if log_fn is not None:
                                    log_fn(
                                        f"节奏挑战：小节间隔异常（{raw_bar_dur:.2f}s），"
                                        f"按 {bar_dur:.2f}s 处理。"
                                    )
                            sample_count = len(vision_rounds.samples)
                            eff_fps = (sample_count / raw_bar_dur) if raw_bar_dur > 0.1 else 0.0
                            cal_delta = 0.0
                            chart_settled = -1
                            if audio_rounds is not None:
                                pending_notes = audio_rounds.plan_round(rounds, t_listen, t_play, bar_dur)
                                seen_notes = pending_notes
                            else:
                                pending_notes, cal_bar_dur, parsed = vision_rounds.notes(
                                    t_listen, t_play, bar_dur, rounds == 0 and initial_phase == "LISTEN"
                                )
                                seen_notes = pending_notes
                                if vision_chart is not None:
                                    if listen_timed and not corrected:
                                        vision_chart.banner(t_listen, "LISTEN", rounds)
                                    if play_timed:
                                        vision_chart.banner(t_play, "PLAY", rounds)
                                    chart_notes = vision_chart.plan_round(rounds + 1, t_listen, t_play, bar_dur, parsed)
                                    if chart_notes is not None:
                                        # The chart gives the notes and their grid: a slow
                                        # song's first round needs no calibration of its
                                        # parsed notes, and the log shows them as parsed.
                                        pending_notes, seen_notes, cal_bar_dur = chart_notes, parsed, bar_dur
                                if raw_bar_dur > 0.1:
                                    report.fps.append(eff_fps)
                                if cal_bar_dur > bar_dur:
                                    cal_delta = cal_bar_dur - bar_dur
                                    bar_dur = cal_bar_dur
                                    report.first_round_calibrated = True
                            if 0.8 <= bar_dur <= 6.0:
                                bar_durations.append(bar_dur)
                            if 0.8 <= raw_bar_dur + cal_delta <= 6.0:
                                measured_bars.append(raw_bar_dur + cal_delta)
                            next_note_idx = 0
                            rounds += 1
                            round_open = True
                            if log_fn is not None:
                                seq = "".join(n.key for n in seen_notes) or "(无)"
                                offs = ",".join(
                                    f"{n.key}@{n.offset:.2f}{'r' if n.kind == 'RETRIG' else ''}"
                                    for n in seen_notes
                                )
                                detail_suffix = f" [{offs}]" if offs else ""
                                if audio_rounds is not None:
                                    # A chart round is logged with its press timing when it ends.
                                    if audio_rounds.note_source == "音频":
                                        audio_rounds.log_detected(rounds, seq, bar_dur, detail_suffix)
                                else:
                                    cal_suffix = f"，首轮校准+{cal_delta * 1000:.0f}ms" if cal_delta > 0.0 else ""
                                    chart_text = vision_chart.round_text() if vision_chart is not None else ""
                                    log_fn(
                                        f"节奏挑战第 {rounds} 轮：视觉识别到 {seq}"
                                        f"（小节 {bar_dur:.2f}s，{eff_fps:.0f}fps{cal_suffix}{detail_suffix}）"
                                        f"{chart_text}。"
                                    )
                        else:
                            pending_notes = []
                            next_note_idx = 0
                        vision_rounds.clear()
            else:
                if (ts - last_verified_banner_at) >= NO_BANNER_EXIT_SEC:
                    return _result("completed", "no_banner")

            # CRITICAL: keep recording host poses throughout the ENTIRE LISTEN bar — even after
            # the white banner fades out mid-bar — right up until the PLAY bar begins! (Audio
            # mode has no frame: its chart comes from the detected sounds.)
            if phase == "LISTEN":
                if frame is not None:
                    vision_rounds.record(frame, ts)
                # Run at full capture speed (~50-60 FPS) during LISTEN; only yield if faster than 65 FPS.
                elapsed = now_fn() - loop_start
                if not real_clock or audio_rounds is not None:
                    # Audio mode has no frame to catch: the audio clock gives its phase and
                    # times its presses, so its poll sleeps instead of spinning.
                    wait = max(0.0, LISTEN_MIN_STEP_SEC - elapsed)
                    if wait > 0.002 and not sleep_fn(wait):
                        break
                elif elapsed < LISTEN_MIN_STEP_SEC:
                    if not _precision_wait(
                        loop_start + LISTEN_MIN_STEP_SEC,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
                        is_stopped=is_stopped,
                        real_clock=True,
                    ):
                        break
                continue

            # In PLAY phase near bar end (waiting for next LISTEN frame-0), poll rapidly without
            # Windows 15.6ms sleep inflation so next bar's `t_listen` is caught within ~16-20ms.
            elapsed = now_fn() - loop_start
            est_bar = bar_durations[-1] if bar_durations else 2.0
            near_bar_end = (ts - t_play) >= max(MIN_BAR_SWITCH_SEC, est_bar - 0.35)
            step = LISTEN_MIN_STEP_SEC if near_bar_end else PLAY_IDLE_STEP_SEC
            wait = max(0.0, step - elapsed)
            if next_note_idx < len(pending_notes):
                note = pending_notes[next_note_idx]
                rem = (t_play + note.offset + press_bias) - now_fn()
                wait = min(wait, max(0.0, rem))
            if wait > 0.002:
                if real_clock and wait <= 0.022:
                    if not _precision_wait(
                        now_fn() + wait,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
                        is_stopped=is_stopped,
                        real_clock=True,
                    ):
                        break
                elif not sleep_fn(wait):
                    break

        return _result("stopped", "stopped")
    finally:
        # Also when the loop raises: the game window closed while it slept, a stop.
        if audio is not None:
            try:
                audio.end_session()
            except Exception:
                pass
