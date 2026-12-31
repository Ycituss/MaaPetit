"""Low-frequency, UID-masked coastal scene sampler for improving weather & fish vision.

Registration-free helper module safe to import from task actions. Uploads strictly
require user opt-in (`PI_OBSYC_COASTAL_SAMPLES=1`), release build (`PI_OBSYC_DEV_MODE!=1`),
and a valid HTTPS collector URL (`PI_OBSYC_COASTAL_UPLOAD_URL`). The UID is always
masked via `diagnostics.diagnostic_image(frame, full_frame=True)` before encoding.
"""

from __future__ import annotations

from collections.abc import Mapping
from obsyc.agent.runtime_paths import data_directory
import ctypes
import ctypes.wintypes
from dataclasses import dataclass
import datetime
import json
import os
import random
import struct
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from obsyc.agent.daily_quota import DailyQuotaStore
from obsyc.agent.diagnostics import diagnostic_image
from obsyc.agent.img_types import Frame
from obsyc.agent.task_control import active_session
from obsyc.paths import app_root

if TYPE_CHECKING:
    from obsyc.agent.coastal_vision import AimResult, FishShadow


class _InfoController(Protocol):
    @property
    def info(self) -> object: ...


class _AimSampler(Protocol):
    def submit(
        self,
        frame: Frame | None,
        event: str,
        *,
        meta: Mapping[str, Any] | None = None,
        priority: bool | None = None,
    ) -> object: ...

ROOT = app_root()
DAILY_SAMPLE_LIMIT = 8
DAILY_ROUTINE_LIMIT = 2
JPEG_QUALITY = 82
UPLOAD_TIMEOUT_SEC = 8.0
LIGHTING_SHIFT_INTERVAL_SEC = 1800.0
LIGHTING_CHECK_INTERVAL_SEC = 60.0
_SATURATED_COASTAL_ROUTINE_RATE = 0.25
_JPEG_META_PREFIX = b"MPGT1:"
_MAX_META_BYTES = 2048
_LOW_CONF_PRIORITY_MAX = 0.45

_QUOTA_FILE = data_directory(ROOT) / "config" / "coastal_sample_quota.json"
_SAMPLE_QUOTA = DailyQuotaStore(max_version_len=32)

_VALID_EVENTS = frozenset(
    {
        "startup_ocean",
        "ocean_not_found",
        "lighting_shift",
        "gold_fish",
        "turnaround",
        "bazaar_startup",
        "bazaar_pose_lost",
        "bazaar_gold_fish",
        "bazaar_cast_escape",
        "reticle_hit",
        "reticle_miss",
        "reticle_timeout",
        "inland_startup",
        "inland_line_lost",
        "inland_reticle_miss",
        "tree_startup",
        "tree_line_lost",
    }
)

_PRIORITY_EVENTS = frozenset(
    {
        "reticle_miss",
        "ocean_not_found",
        "bazaar_pose_lost",
        "gold_fish",
        "bazaar_gold_fish",
        "bazaar_cast_escape",
        "inland_line_lost",
        "inland_reticle_miss",
        "tree_line_lost",
    }
)
# sunset_warm and night_bright are well-covered (>2000 samples each); reserve
# lighting-based priority slots for truly scarce night_dark frames.
_RARE_LIGHTING_BUCKETS = frozenset({"night_dark"})
_PRIORITY_FRAME_KINDS = frozenset({"reticle_miss"})
_PRIORITY_SUB_EVENTS = frozenset({"pier_bypass_blocked", "no_fish_patrol"})
_SATURATED_ROUTINE_EVENTS = frozenset({"startup_ocean", "turnaround", "reticle_hit", "reticle_timeout"})
_PROTECTED_META_KEYS = frozenset({"event", "lighting", "env", "scene", "gfx"})


def embed_sample_metadata(jpeg_bytes: bytes, meta: Mapping[str, Any] | None) -> bytes:
    """Embed compact, PII-free ground-truth metadata into a standard JPEG COM (0xFFFE) segment."""
    if not meta or not jpeg_bytes.startswith(b"\xff\xd8") or not jpeg_bytes.endswith(b"\xff\xd9"):
        return jpeg_bytes
    try:
        encoded = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except Exception:
        return jpeg_bytes
    body = _JPEG_META_PREFIX + encoded
    if len(body) > _MAX_META_BYTES:
        return jpeg_bytes
    com_seg = b"\xff\xfe" + struct.pack(">H", len(body) + 2) + body
    return b"\xff\xd8" + com_seg + jpeg_bytes[2:]


def read_sample_metadata(jpeg_bytes: bytes) -> dict[str, Any] | None:
    """Read back ground-truth metadata embedded by `embed_sample_metadata`, or return None."""
    if not jpeg_bytes.startswith(b"\xff\xd8"):
        return None
    pos = 2
    n = len(jpeg_bytes)
    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            return None
        while pos < n and jpeg_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = jpeg_bytes[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS (image scan begins)
            return None
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if pos + 2 > n:
            return None
        seg_len = struct.unpack(">H", jpeg_bytes[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            return None
        payload = jpeg_bytes[pos + 2 : pos + seg_len]
        if marker == 0xFE and payload.startswith(_JPEG_META_PREFIX):
            try:
                parsed = json.loads(payload[len(_JPEG_META_PREFIX) :].decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        pos += seg_len
    return None


def _scene_lighting_metrics(bgr: Frame) -> tuple[str, float, float]:
    """Return `(lighting_bucket, mean_v, warm_diff)` from central non-HUD scene pixels."""
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.13), int(h * 0.86)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    roi = bgr[y0:y1:4, x0:x1:4]
    if roi.size == 0:
        return ("day_bright", 128.0, 0.0)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_b = float(np.mean(roi[:, :, 0]))
    mean_r = float(np.mean(roi[:, :, 2]))
    warm_diff = mean_r - mean_b

    if mean_v < 78.0:
        bucket = "night_dark"
    elif mean_v < 112.0 and warm_diff < 12.0:
        bucket = "night_bright"
    elif warm_diff >= 16.0 and mean_v < 185.0:
        bucket = "sunset_warm"
    elif mean_s < 95.0 or (mean_v < 145.0 and warm_diff < 16.0):
        bucket = "day_overcast"
    else:
        bucket = "day_bright"
    return (bucket, mean_v, warm_diff)


def _scene_shore_palette(bgr: Frame) -> dict[str, Any] | None:
    """Summarize non-blue land/shore color distribution to separate biomes (e.g. 禾夏草滩 / 塔法暖岸 / 雪岛)."""
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = bgr[y0:y1:4, x0:x1:4]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    # Exclude deep cyan-blue ocean pixels so stats reflect dry shore / terrain / foliage.
    is_ocean_like = (hh >= 92) & (hh <= 122) & (ss >= 130) & ((b - g) >= 12) & (b > r + 25)
    land = (~is_ocean_like) & (vv >= 25)
    n_land = int(np.count_nonzero(land))
    if n_land < 120:
        return None
    green_r = float(np.count_nonzero(land & (hh >= 35) & (hh <= 92) & (ss >= 55) & (g >= r - 8))) / n_land
    warm_r = float(
        np.count_nonzero(land & ((hh <= 28) | (hh >= 160)) & (ss >= 35) & (r >= b + 8))
    ) / n_land
    snow_r = float(np.count_nonzero(land & (ss <= 45) & (vv >= 185))) / n_land
    return {
        "green_r": round(green_r, 3),
        "warm_r": round(warm_r, 3),
        "snow_r": round(snow_r, 3),
        "med_h": int(round(float(np.median(hh[land])))),
        "med_s": int(round(float(np.median(ss[land])))),
        "med_v": int(round(float(np.median(vv[land])))),
    }


def _decode_preset_flag(raw_val: int) -> tuple[int, bool]:
    """Decode miHoYo/Unity bit-30 auto-default flag (`0x40000000 | tier`)."""
    val = int(raw_val)
    if val >= 0x40000000:
        return (val & 0xFFFF, True)
    return (val, False)


def _read_game_graphics_settings() -> dict[str, Any] | None:
    """Read strictly non-PII PC graphics/resolution preferences from 《星布谷地》 registry."""
    if os.name != "nt":
        return None
    try:
        import winreg
    except Exception:
        return None

    out: dict[str, Any] = {}
    res_w: int | None = None
    res_h: int | None = None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\miHoYo\星布谷地") as key:
            idx = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(key, idx)
                    idx += 1
                except OSError:
                    break
                if name.startswith("GeneralLocalData_62_"):
                    raw = val.rstrip(b"\x00").decode("utf-8", "ignore") if isinstance(val, bytes) else str(val)
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and isinstance(obj.get("defaultGradeEnum"), int):
                            out["default_grade"] = int(obj["defaultGradeEnum"])
                    except Exception:
                        pass
                elif name.startswith("GeneralLocalData_22_v1_h"):
                    raw = val.rstrip(b"\x00").decode("utf-8", "ignore") if isinstance(val, bytes) else str(val)
                    try:
                        obj = json.loads(raw)
                        items = obj.get("SaveDataItems") if isinstance(obj, dict) else None
                        if isinstance(items, list):
                            gfx_items: dict[str, int | float | bool] = {}
                            for item in items:
                                if not isinstance(item, dict):
                                    continue
                                ik = item.get("key")
                                iv = item.get("value")
                                if ik == 2 and isinstance(iv, int) and not isinstance(iv, bool):
                                    tier, is_auto = _decode_preset_flag(iv)
                                    out["preset"] = tier
                                    out["preset_auto"] = is_auto
                                elif isinstance(ik, int) and 20 <= ik <= 39 and isinstance(iv, (int, float, bool)):
                                    if isinstance(iv, int) and not isinstance(iv, bool) and iv >= 0x40000000:
                                        gfx_items[str(ik)] = iv & 0xFFFF
                                    else:
                                        gfx_items[str(ik)] = iv
                            if gfx_items:
                                out["items"] = gfx_items
                    except Exception:
                        pass
                elif name.startswith("UnityGraphicsQuality_h") and isinstance(val, int):
                    out["unity_q"] = int(val)
                elif name.startswith("Screenmanager Resolution Width_h") and isinstance(val, int):
                    res_w = int(val)
                elif name.startswith("Screenmanager Resolution Height_h") and isinstance(val, int):
                    res_h = int(val)
                elif name.startswith("Screenmanager Fullscreen mode_h") and isinstance(val, int):
                    out["fs"] = int(val)
    except Exception:
        return None

    if res_w is not None and res_h is not None and res_w > 0 and res_h > 0:
        out["res"] = [res_w, res_h]
    return out or None


def _is_windows_hdr_enabled() -> bool | None:
    """Return True if any active Windows display has HDR (Advanced Color) enabled."""
    if os.name != "nt":
        return None
    try:
        wt = ctypes.wintypes
        user32 = ctypes.windll.user32
        qdc_only_active = 2
        info_get_advanced_color = 9

        class _Luid(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _PathSource(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("statusFlags", wt.UINT),
            ]

        class _Rational(ctypes.Structure):
            _fields_ = [("Numerator", wt.UINT), ("Denominator", wt.UINT)]

        class _PathTarget(ctypes.Structure):
            _fields_ = [
                ("adapterId", _Luid),
                ("id", wt.UINT),
                ("modeInfoIdx", wt.UINT),
                ("outputTechnology", wt.UINT),
                ("rotation", wt.UINT),
                ("scaling", wt.UINT),
                ("refreshRate", _Rational),
                ("scanLineOrdering", wt.UINT),
                ("targetAvailable", wt.BOOL),
                ("statusFlags", wt.UINT),
            ]

        class _PathInfo(ctypes.Structure):
            _fields_ = [("sourceInfo", _PathSource), ("targetInfo", _PathTarget), ("flags", wt.UINT)]

        class _ModeInfo(ctypes.Structure):
            _fields_ = [("infoType", wt.UINT), ("id", wt.UINT), ("adapterId", _Luid), ("pad", ctypes.c_byte * 48)]

        class _DeviceInfoHeader(ctypes.Structure):
            _fields_ = [("type", wt.UINT), ("size", wt.UINT), ("adapterId", _Luid), ("id", wt.UINT)]

        class _AdvancedColorInfo(ctypes.Structure):
            _fields_ = [
                ("header", _DeviceInfoHeader),
                ("value", wt.UINT),
                ("colorEncoding", wt.UINT),
                ("bitsPerColorChannel", wt.UINT),
            ]

        n_paths = wt.UINT(0)
        n_modes = wt.UINT(0)
        if user32.GetDisplayConfigBufferSizes(qdc_only_active, ctypes.byref(n_paths), ctypes.byref(n_modes)) != 0:
            return None
        paths = (_PathInfo * n_paths.value)()
        modes = (_ModeInfo * n_modes.value)()
        if user32.QueryDisplayConfig(qdc_only_active, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None) != 0:
            return None
        for i in range(n_paths.value):
            info = _AdvancedColorInfo()
            info.header.type = info_get_advanced_color
            info.header.size = ctypes.sizeof(info)
            info.header.adapterId = paths[i].targetInfo.adapterId
            info.header.id = paths[i].targetInfo.id
            if user32.DisplayConfigGetDeviceInfo(ctypes.byref(info)) == 0 and bool(info.value & 0x2):
                return True
        return False
    except Exception:
        return None


def _read_controller_hdr_info(controller: _InfoController | None) -> tuple[bool | None, bool | None]:
    """Read `(hdr_monitor_active, hdr_tonemap)` booleans from `controller.info` if available."""
    if controller is None:
        return None, None
    try:
        info = controller.info
    except Exception:
        return None, None
    if not isinstance(info, dict):
        return None, None
    mon_hdr = info.get("hdr_monitor_active")
    tonemap = info.get("hdr_tonemap")
    return (
        mon_hdr if isinstance(mon_hdr, bool) else None,
        tonemap if isinstance(tonemap, bool) else None,
    )


def collect_environment_metadata(controller: _InfoController | None = None) -> dict[str, Any]:
    """Collect compact, strictly PII-free graphics & display context for sample telemetry."""
    out: dict[str, Any] = {}
    gfx = _read_game_graphics_settings()
    if gfx:
        out["gfx"] = gfx
    mon_hdr, tonemap = _read_controller_hdr_info(controller)
    # 优先采信 Rust HDR 代理上报的目标窗口单屏 HDR 状态（已排除副屏 HDR 与 Win11 ACM）。
    hdr = mon_hdr if mon_hdr is not None else _is_windows_hdr_enabled()
    if hdr is not None:
        out["hdr"] = hdr
    if tonemap is not None:
        out["hdr_tonemap"] = tonemap
    return out


def _is_priority_sample(
    event: str,
    lighting: str,
    *,
    meta: Mapping[str, Any] | None = None,
    hour: int | None = None,
    explicit_priority: bool | None = None,
) -> bool:
    """Return True when a sample is high-value and allowed to use reserved daily quota slots."""
    del hour  # Retained in signature for compatibility; lighting bucket drives scarcity now.
    if explicit_priority is not None:
        return bool(explicit_priority)
    if event in _PRIORITY_EVENTS:
        return True
    if lighting in _RARE_LIGHTING_BUCKETS:
        return True
    if meta:
        if meta.get("frame_kind") in _PRIORITY_FRAME_KINDS:
            return True
        if meta.get("sub_event") in _PRIORITY_SUB_EVENTS:
            return True
        if meta.get("mode") in ("inland_lake", "tree_chopping") and event not in (
            "inland_startup",
            "tree_startup",
            "reticle_hit",
        ):
            return True
        ai_conf = meta.get("ai_conf")
        if isinstance(ai_conf, (int, float)) and float(ai_conf) <= _LOW_CONF_PRIORITY_MAX:
            return True
        if meta.get("bite_outcome") in ("miss", "escaped", "timeout", "bite_timeout", "reel_timeout"):
            return True
        if meta.get("gold_mismatch") is True:
            return True
    return False


def _routine_sample_rate(event: str, lighting: str, *, is_priority: bool) -> float:
    """Downsample long-collected coastal routine frames while keeping priority & new scenes at 100%."""
    if is_priority or lighting in _RARE_LIGHTING_BUCKETS:
        return 1.0
    if event in _SATURATED_ROUTINE_EVENTS:
        return _SATURATED_COASTAL_ROUTINE_RATE
    return 1.0


def _sample_roll() -> float:
    return random.random()


def _throttle_policy(event: str, meta: Mapping[str, Any] | None) -> tuple[str, int, float]:
    """Return `(throttle_key, max_per_run, cooldown_sec)` for per-run rate limiting."""
    sub = str(meta.get("sub_event") or "").strip() if meta else ""
    fk = str(meta.get("frame_kind") or "").strip() if meta else ""
    if fk == "reticle_miss":
        return (f"{event}:{fk}", 1, 45.0)
    if fk in ("reticle_solid", "reticle_red"):
        return (f"{event}:{fk}", 1, 120.0)
    if sub in ("pier_bypass_ok", "pier_bypass_blocked", "no_fish_patrol"):
        return (f"{event}:{sub}", 1, 120.0 if sub == "pier_bypass_ok" else 60.0)
    if event == "lighting_shift":
        return (event, 1, LIGHTING_SHIFT_INTERVAL_SEC)
    if event == "reticle_hit":
        return (event, 1, 120.0)
    max_run = (
        2
        if event
        in (
            "gold_fish",
            "bazaar_gold_fish",
            "bazaar_pose_lost",
            "bazaar_cast_escape",
            "reticle_miss",
            "inland_line_lost",
            "inland_reticle_miss",
            "tree_line_lost",
        )
        else 1
    )
    cooldown = (
        45.0
        if event
        in (
            "gold_fish",
            "bazaar_gold_fish",
            "bazaar_pose_lost",
            "bazaar_cast_escape",
            "reticle_miss",
            "reticle_timeout",
            "inland_line_lost",
            "inland_reticle_miss",
            "tree_line_lost",
        )
        else 0.0
    )
    return (event, max_run, cooldown)


def _upload_masked_frame(
    url: str,
    frame: Frame,
    event: str,
    lighting: str,
    version: str,
    client_id: str,
    meta: Mapping[str, Any] | None = None,
    env_cache: Mapping[str, Any] | None = None,
    capture_size: tuple[int, int] | None = None,
) -> None:
    try:
        masked, masked_boxes = diagnostic_image(frame, full_frame=True, capture_size=capture_size)
        if masked is None or masked.size == 0 or not masked_boxes:
            return
        ok, buf = cv2.imencode(".jpg", masked, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return
        payload = buf.tobytes()
        fh, fw = frame.shape[:2]
        _, mean_v, warm_diff = _scene_lighting_metrics(frame)
        env_info: dict[str, Any] = {
            "frame_wh": [int(fw), int(fh)],
            "hour": int(datetime.datetime.now().hour),
        }
        base_env = env_cache if env_cache is not None else collect_environment_metadata()
        if "hdr" in base_env:
            env_info["hdr"] = bool(base_env["hdr"])
        if "hdr_tonemap" in base_env:
            env_info["hdr_tonemap"] = bool(base_env["hdr_tonemap"])
        scene_info: dict[str, Any] = {
            "mean_v": round(float(mean_v), 1),
            "warm_diff": round(float(warm_diff), 1),
        }
        shore = _scene_shore_palette(frame)
        if shore is not None:
            scene_info["shore"] = shore
        enriched: dict[str, Any] = {
            "event": event,
            "lighting": lighting,
            "env": env_info,
            "scene": scene_info,
        }
        if "gfx" in base_env:
            enriched["gfx"] = base_env["gfx"]
        if meta:
            for k, v in meta.items():
                if k not in _PROTECTED_META_KEYS:
                    enriched[k] = v
        payload = embed_sample_metadata(payload, enriched)
        if not payload or len(payload) > 512 * 1024:
            return
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "image/jpeg",
                "X-Sample-Event": event,
                "X-Sample-Lighting": lighting,
                "X-Sample-Version": version[:32],
                "X-Sample-Client": client_id,
                "User-Agent": f"Obsyc/{version or '0.0.0'}",
            },
        )
        with urllib.request.urlopen(req, timeout=UPLOAD_TIMEOUT_SEC) as resp:
            resp.read(256)
    except Exception:
        # Silent best-effort telemetry; never disrupt gameplay.
        return


@dataclass(frozen=True, slots=True)
class _LightingBaseline:
    bucket: str
    mean_v: float
    warm_diff: float

    def has_shifted(self, bucket: str, mean_v: float, warm_diff: float) -> bool:
        return (
            bucket != self.bucket
            or abs(mean_v - self.mean_v) >= 22.0
            or abs(warm_diff - self.warm_diff) >= 18.0
        )


class CoastalSampleCollector:
    """Per-run throttled collector for UID-masked fishing scene & reticle samples."""

    def __init__(
        self,
        *,
        mode: str = "coastal",
        quota_path: Path = _QUOTA_FILE,
        controller: _InfoController | None = None,
        enabled: bool | None = None,
    ) -> None:
        enabled_env = os.environ.get("PI_OBSYC_COASTAL_SAMPLES", "0").strip()
        dev_env = os.environ.get("PI_OBSYC_DEV_MODE", "0").strip()
        url = os.environ.get("PI_OBSYC_COASTAL_UPLOAD_URL", "").strip()
        self.version = os.environ.get("PI_OBSYC_APP_VERSION", "").strip()
        self.url = url
        self.mode = str(mode or "coastal").strip() or "coastal"
        self.quota_path = quota_path
        self.controller = controller
        self.enabled = (
            bool(enabled)
            if enabled is not None
            else (
                enabled_env == "1"
                and dev_env != "1"
                and url.startswith("https://")
            )
        )
        self._event_counts: dict[str, int] = {}
        self._last_event_at: dict[str, float] = {}
        self._last_climate_at = 0.0
        self._last_climate_check_at = 0.0
        self._lighting_baseline: _LightingBaseline | None = None
        self._env_cache: dict[str, Any] | None = None

    def submit(
        self,
        frame: Frame | None,
        event: str,
        *,
        meta: Mapping[str, Any] | None = None,
        priority: bool | None = None,
    ) -> bool:
        """Queue a single UID-masked frame if opt-in, per-run caps, and daily quota allow."""
        if not self.enabled or frame is None or frame.size == 0 or event not in _VALID_EVENTS:
            return False

        now = time.monotonic()
        throttle_key, max_per_run, cooldown_s = _throttle_policy(event, meta)
        if self._event_counts.get(throttle_key, 0) >= max_per_run:
            return False
        last_at = self._last_event_at.get(throttle_key)
        if cooldown_s > 0.0 and last_at is not None and now - last_at < cooldown_s:
            return False

        bucket, mean_v, warm_diff = _scene_lighting_metrics(frame)
        meta_copy: dict[str, Any] = dict(meta) if meta else {}
        meta_copy.setdefault("mode", self.mode)
        is_priority = _is_priority_sample(
            event,
            bucket,
            meta=meta_copy,
            explicit_priority=priority,
        )
        meta_copy["priority"] = is_priority
        rate = _routine_sample_rate(event, bucket, is_priority=is_priority)
        if rate < 1.0 and _sample_roll() >= rate:
            return False
        slot_limit = DAILY_SAMPLE_LIMIT if is_priority else DAILY_ROUTINE_LIMIT
        client_id = _SAMPLE_QUOTA.reserve(
            self.quota_path,
            version=self.version,
            limit=slot_limit,
        )
        if client_id is None:
            return False

        self._event_counts[throttle_key] = self._event_counts.get(throttle_key, 0) + 1
        self._last_event_at[throttle_key] = now
        if event in ("startup_ocean", "bazaar_startup", "inland_startup", "tree_startup", "lighting_shift") and meta_copy.get("sub_event") != "no_fish_patrol":
            self._last_climate_at = now
            self._lighting_baseline = _LightingBaseline(
                bucket=bucket,
                mean_v=mean_v,
                warm_diff=warm_diff,
            )

        if self._env_cache is None:
            self._env_cache = collect_environment_metadata(controller=self.controller)
        snapshot = frame.copy()
        env_copy = dict(self._env_cache)
        if self.controller is not None:
            # 每次上报刷新动态 HDR 状态，确保切屏或运行时切换模式后元数据不陈旧。
            mon_hdr, tonemap = _read_controller_hdr_info(self.controller)
            if mon_hdr is not None:
                env_copy["hdr"] = mon_hdr
            if tonemap is not None:
                env_copy["hdr_tonemap"] = tonemap
        session = active_session()
        thread = threading.Thread(
            target=_upload_masked_frame,
            args=(self.url, snapshot, event, bucket, self.version, client_id, meta_copy, env_copy),
            kwargs={"capture_size": session.capture_size if session is not None else None},
            name="obsyc-coastal-sample",
            daemon=True,
        )
        thread.start()
        return True

    def maybe_capture_lighting_shift(self, frame: Frame) -> bool:
        """Capture a sample if >= 15 min elapsed and weather/time-of-day lighting shifted."""
        if not self.enabled or frame.size == 0:
            return False
        now = time.monotonic()
        if now - self._last_climate_check_at < LIGHTING_CHECK_INTERVAL_SEC:
            return False
        self._last_climate_check_at = now
        if self._last_climate_at > 0.0 and now - self._last_climate_at < LIGHTING_SHIFT_INTERVAL_SEC:
            return False

        bucket, mean_v, warm_diff = _scene_lighting_metrics(frame)
        baseline = self._lighting_baseline
        if baseline is not None and not baseline.has_shifted(bucket, mean_v, warm_diff):
            return False
        return self.submit(frame, "lighting_shift", meta={"frame_kind": "patrol"})


def submit_aim_samples(
    sampler: _AimSampler,
    aim_res: AimResult,
    *,
    pre_aim_frame: Frame | None,
    target: FishShadow | None = None,
    bite_outcome: str | None = None,
    catch_name: str | None = None,
    catch_rarity: str | None = None,
    catch_badge_bgr: tuple[int, int, int] | list[int] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    miss_event: str = "reticle_miss",
    collect_out_of_range: bool = False,
) -> None:
    """Submit paired pre-aim & reticle-state samples from an `AimResult` with unified metadata."""
    if aim_res.status in ("stamina", "stopped"):
        return

    meta: dict[str, Any] = {}
    if target is not None:
        meta["target_xy"] = [round(float(target.cx), 1), round(float(target.cy), 1)]
        meta["box"] = [int(v) for v in target.box]
        meta["area_px"] = int(target.area_px)
        src = str(aim_res.target_source or target.source)
        meta["source"] = src
        meta["is_gold"] = bool(target.is_gold or aim_res.target_is_gold)
        if target.source in ("ai_fish", "ai_gold"):
            meta["ai_conf"] = round(float(target.peak_contrast) / 100.0, 3)
        elif aim_res.target_conf is not None:
            meta["ai_conf"] = round(float(aim_res.target_conf), 3)
    else:
        if aim_res.target_box is not None:
            bx, by, bw, bh = aim_res.target_box
            meta["box"] = [int(bx), int(by), int(bw), int(bh)]
            meta["target_xy"] = [round(bx + bw * 0.5, 1), round(by + bh * 0.5, 1)]
        if aim_res.target_source:
            meta["source"] = str(aim_res.target_source)
        meta["is_gold"] = bool(aim_res.target_is_gold)
        if aim_res.target_conf is not None:
            meta["ai_conf"] = round(float(aim_res.target_conf), 3)

    if aim_res.drop_xy is not None:
        meta["drop_xy"] = [int(aim_res.drop_xy[0]), int(aim_res.drop_xy[1])]
    if aim_res.ring_diag is not None:
        meta["ring"] = {
            "cov": round(float(aim_res.ring_diag[0]), 3),
            "tr": int(aim_res.ring_diag[1]),
            "ib": int(aim_res.ring_diag[2]),
        }
    if bite_outcome is not None:
        meta["bite_outcome"] = str(bite_outcome)
    if catch_name:
        meta["catch_name"] = str(catch_name)
    if catch_rarity:
        meta["catch_rarity"] = str(catch_rarity)
        if catch_rarity in ("purple", "gold"):
            meta["catch_is_rare"] = True
        elif catch_rarity in ("normal", "green", "blue"):
            meta["catch_is_rare"] = False
    if catch_badge_bgr is not None and len(catch_badge_bgr) >= 3:
        meta["catch_badge_bgr"] = [int(catch_badge_bgr[0]), int(catch_badge_bgr[1]), int(catch_badge_bgr[2])]
    if (
        bite_outcome in ("caught", "new_catch")
        and isinstance(meta.get("catch_is_rare"), bool)
        and bool(meta.get("is_gold")) != bool(meta["catch_is_rare"])
    ):
        meta["gold_mismatch"] = True
    if extra_meta:
        for k, v in extra_meta.items():
            if v is not None:
                meta[k] = v

    if aim_res.status == "hit_cast":
        if pre_aim_frame is not None:
            sampler.submit(
                pre_aim_frame,
                "reticle_hit",
                meta={**meta, "frame_kind": "pre_aim"},
                priority=True if meta.get("gold_mismatch") else None,
            )
        if aim_res.aim_frame is not None and aim_res.drop_xy is not None:
            ret_info: dict[str, Any] = {
                "state": "hit",
                "xy": [int(aim_res.drop_xy[0]), int(aim_res.drop_xy[1])],
            }
            if "ring" in meta:
                ret_info.update(meta["ring"])
            sampler.submit(
                aim_res.aim_frame,
                "reticle_hit",
                meta={**meta, "frame_kind": "reticle_solid", "reticle": ret_info},
                priority=True if meta.get("gold_mismatch") else None,
            )
    elif aim_res.status == "cancelled":
        cancel_reason = str(aim_res.cancel_reason or "timeout")
        cancel_meta = {**meta, "cancel_reason": cancel_reason}
        # Coastal range misses can be real fish or detector false positives.
        # Keep the reason and share the existing miss budget across both outcomes.
        if cancel_reason == "on_target_miss" or (collect_out_of_range and cancel_reason == "out_of_range"):
            if pre_aim_frame is not None:
                sampler.submit(
                    pre_aim_frame,
                    miss_event,
                    meta={**cancel_meta, "frame_kind": "pre_aim"},
                    priority=True,
                )
            miss_frame = aim_res.miss_frame
            miss_xy = aim_res.miss_xy
            if miss_frame is not None and miss_xy is not None:
                sampler.submit(
                    miss_frame,
                    miss_event,
                    meta={
                        **cancel_meta,
                        "frame_kind": "reticle_miss",
                        "reticle": {"state": "miss", "xy": [int(miss_xy[0]), int(miss_xy[1])]},
                    },
                    priority=True,
                )
        elif cancel_reason in ("timeout", "no_reticle"):
            ret_frame = aim_res.aim_frame if aim_res.aim_frame is not None else aim_res.frame
            sampler.submit(
                ret_frame,
                "reticle_timeout",
                meta={**cancel_meta, "frame_kind": "reticle_timeout"},
            )
    elif aim_res.status == "fallback_cast":
        if aim_res.rejected_sources:
            miss_frame = aim_res.miss_frame
            miss_xy = aim_res.miss_xy
            src_frame = miss_frame if miss_frame is not None else pre_aim_frame
            fk = "reticle_miss" if miss_frame is not None else "pre_aim"
            miss_meta = {
                **meta,
                "frame_kind": fk,
                "rejected_sources": list(aim_res.rejected_sources),
            }
            if fk == "reticle_miss" and miss_xy is not None:
                miss_meta["reticle"] = {"state": "miss", "xy": [int(miss_xy[0]), int(miss_xy[1])]}
            if src_frame is not None:
                sampler.submit(src_frame, miss_event, meta=miss_meta, priority=True)

    red_frame = aim_res.red_frame
    red_xy = aim_res.red_xy
    if red_frame is not None and red_xy is not None:
        sampler.submit(
            red_frame,
            "reticle_timeout",
            meta={
                **meta,
                "frame_kind": "reticle_red",
                "reticle": {"state": "red", "xy": [int(red_xy[0]), int(red_xy[1])]},
            },
        )
