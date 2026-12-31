"""Account identity for fishing and resident harvest statistics.

OCR observations need corroboration. An explicit binding starts a fresh
confirmation sequence and cannot inherit a pending switch.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
import re
from typing import Protocol

import cv2

from obsyc.agent.file_io import read_json
from obsyc.agent.game_view import GameFrameSizeError, parse_game_frame
from obsyc.agent.img_types import Frame, OCRHit
from obsyc.agent.navigation.controller import desktop_captured_window
from obsyc.agent.navigation.models import GameWindowClosed
from obsyc.agent.runtime_paths import data_directory
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.uid_cover import cover_shown, window_picture
from obsyc.paths import app_root


class UidOcrRuntime(Protocol):
    def ocr(
        self,
        *,
        roi: Sequence[int],
        frame: Frame | None = None,
    ) -> Sequence[OCRHit]: ...
    def capture(self) -> Frame: ...


ROOT = app_root()
# Bottom-right HUD UID strip (verified on 16:9 / 16:10 / ultrawide captures: "UID: 123456789").
UID_EXACT_LENGTH = 9
UID_PREFIX_MIN_DIGITS = 6
UID_OCR_REF_SIZE = (1280, 720)
UID_OCR_REF_BOX = (240, 40)
UID_OCR_MIN_SCORE = 0.65
_UID_LABEL_RE = re.compile(r"(?<![A-Za-z])(?:[UuJjVv]?[IiLl1][Dd])\s*[:：;.\-]?\s*(\d+)")
_UID_BARE_9_RE = re.compile(r"(?<!\d)(\d{9})(?!\d)")


def is_valid_game_uid(uid: object) -> bool:
    """Return True iff `uid` is an exact 9-digit ASCII game UID."""
    return isinstance(uid, str) and len(uid) == UID_EXACT_LENGTH and uid.isascii() and uid.isdigit()


def is_multi_account_stats_enabled(root: Path | None = None) -> bool:
    """Return True unless `settings.multiAccountStats` is explicitly `False` in `mxu-Obsyc.json`."""
    try:
        base = Path(root) if root is not None else data_directory(ROOT)
        cfg_path = base / "config" / "mxu-Obsyc.json"
        if not cfg_path.is_file():
            return True
        cfg = read_json(cfg_path, default=None)
        if isinstance(cfg, dict):
            settings: object = cfg.get("settings")
            if isinstance(settings, dict) and settings.get("multiAccountStats") is False:
                return False
    except Exception:
        return True
    return True


def _repair_uid_prefix_to_known(digits: str, known_uids: Iterable[str]) -> str | None:
    """Validate an exact 9-digit UID or uniquely repair a 6-8 digit truncated prefix to a known 9-digit UID."""
    if is_valid_game_uid(digits):
        return digits
    if not (UID_PREFIX_MIN_DIGITS <= len(digits) < UID_EXACT_LENGTH and digits.isascii() and digits.isdigit()):
        return None
    matches = [k for k in known_uids if is_valid_game_uid(k) and k.startswith(digits)]
    if len(matches) == 1:
        return matches[0]
    return None


def normalize_account_key(account_key: str | None) -> str:
    """Normalize a fishing-stats account key (`CN:<digits>` or `default`)."""
    raw = str(account_key or "").strip()
    if not raw or raw == "default":
        return "default"
    if raw.startswith("CN:"):
        uid = raw[3:].strip()
        if uid and len(uid) <= 32 and uid.isascii() and uid.isdigit():
            return f"CN:{uid}"
        return "default"
    if 6 <= len(raw) <= 32 and raw.isascii() and raw.isdigit():
        return f"CN:{raw}"
    return "default"


def compute_uid_ocr_roi(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Anchor the bottom-right UID OCR crop using the same aspect-preserving scale as diagnostics."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    rw, rh = UID_OCR_REF_SIZE
    bw, bh = UID_OCR_REF_BOX
    num, den = (width, rw) if width * rh <= height * rw else (height, rh)
    sw = min(width, max(1, (bw * num + den // 2) // den))
    sh = min(height, max(1, (bh * num + den // 2) // den))
    return (max(0, width - sw), max(0, height - sh), sw, sh)


def uncovered_frame(runtime: object) -> Frame | None:
    """The picture `Runtime.capture` would give if the app's UID cover were not on the screen.

    For a second read after a failed one. `None` when the screenshots do not show the cover, no
    cover is on the screen, or the game window gives no usable picture.
    """
    try:
        info = getattr(getattr(runtime, "controller", None), "info", None)
        hwnd = desktop_captured_window(info)
        if hwnd is None or not cover_shown():
            return None
        picture = window_picture(hwnd)
        if picture is None:
            return None
        viewport, content = parse_game_frame(picture)
        frame = viewport.normalize(content)
    except (OSError, RuntimeError, cv2.error, GameFrameSizeError):
        return None
    x, y, w, h = compute_uid_ocr_roi(frame.shape)
    strip = frame[y:y + h, x:x + w]
    return None if strip.min() == strip.max() else frame  # One flat colour: the window was not drawn.


def extract_uid_from_texts(
    texts: Iterable[str],
    *,
    known_uids: Iterable[str] = (),
    require_full_label: bool = False,
) -> str | None:
    """Extract a validated player UID from bottom-right HUD OCR texts.

    Accepts both `UID:` and `ID:` (when the leading `U` is clipped by the
    bottom-right HUD icon).
    - When `require_full_label=False` (default, stats/account detection): enforces
      exact 9-digit UID length (`UID_EXACT_LENGTH = 9`), rejects 10+ digit trailing
      OCR noise, repairs 6-8 digit truncated prefixes only when uniquely matching a
      known local 9-digit UID, and falls back to a standalone 9-digit match only
      against `known_uids`.
    - When `require_full_label=True` (strict full-strip authorization such as
      orchard ownership checks): requires the entire ordered strip to be one
      labelled 6-15 digit UID.
    """
    lines = [t.strip() for t in texts if t.strip()]
    if not lines:
        return None
    if require_full_label:
        match = _UID_LABEL_RE.fullmatch("".join("".join(lines).split()))
        digits = str(match[1]) if match else ""
        return (
            digits
            if UID_PREFIX_MIN_DIGITS <= len(digits) <= 15 and digits.isascii() and digits.isdigit()
            else None
        )
    known_set = {
        cleaned
        for raw in known_uids
        if is_valid_game_uid(cleaned := str(raw).strip())
    }
    joined = "".join("".join(lines).split())
    candidates = (*lines, joined)
    # Pass 1: prefer an exact labelled 9-digit UID before attempting prefix repair.
    for candidate in candidates:
        match = _UID_LABEL_RE.search(candidate)
        if not match:
            continue
        start, end = match.span(1)
        digits = candidate[start:end]
        if is_valid_game_uid(digits):
            return digits
    # Pass 2: uniquely repair a labelled 6-8 digit truncated prefix against known 9-digit UIDs.
    if known_set:
        for candidate in candidates:
            match = _UID_LABEL_RE.search(candidate)
            if not match:
                continue
            start, end = match.span(1)
            digits = candidate[start:end]
            repaired = _repair_uid_prefix_to_known(digits, known_set)
            if repaired is not None:
                return repaired
        # Pass 3: when the label prefix itself is clipped away, allow exact 9-digit match against known UIDs.
        for candidate_text in candidates:
            for digit_match in _UID_BARE_9_RE.finditer(candidate_text):
                start, end = digit_match.span(1)
                digits = candidate_text[start:end]
                if digits in known_set:
                    return digits
    return None


def _read_uid(
    runtime: UidOcrRuntime,
    frame: Frame,
    *,
    min_score: float,
    root: Path | None,
) -> str | None:
    hits = runtime.ocr(roi=compute_uid_ocr_roi(frame.shape), frame=frame)
    ordered = sorted(
        (
            (int(hit.box[0]), text)
            for hit in hits
            if (text := hit.text.strip()) and float(hit.score) >= min_score
        ),
        key=lambda item: item[0],
    )
    if not ordered:
        return None
    return extract_uid_from_texts(
        (text for _, text in ordered),
        known_uids=list_known_account_uids(root),
    )


def detect_account_key(
    runtime: UidOcrRuntime,
    frame: Frame | None = None,
    *,
    min_score: float = UID_OCR_MIN_SCORE,
    root: Path | None = None,
) -> str | None:
    """Best-effort bottom-right HUD UID detection returning `CN:<uid>`, or `None` if unavailable.

    Control-flow interruption exceptions (`TaskStopped`, `GameWindowClosed`) propagate directly;
    other errors degrade to `None`. Never logs the raw UID to preserve telemetry/diagnostic privacy.
    """
    try:
        img = runtime.capture() if frame is None else frame
        if img.ndim != 3:
            return None
        h, w = img.shape[:2]
        if h < 40 or w < 120:
            return None
        uid = _read_uid(runtime, img, min_score=min_score, root=root)
        if uid is None and (uncovered := uncovered_frame(runtime)) is not None:
            uid = _read_uid(runtime, uncovered, min_score=min_score, root=root)
        if uid:
            return normalize_account_key(f"CN:{uid}")
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        return None
    return None


def list_known_account_uids(root: Path | None = None) -> tuple[str, ...]:
    """Return known valid 9-digit UIDs discovered across local fishing and harvest stats ledgers.

    Strictly ignores non-9-digit files (e.g. historical OCR-truncated or trailing-noise
    ledgers) so they can never poison prefix repair or bare-digit fallback.
    """
    config = (Path(root) if root is not None else data_directory(ROOT)) / "config"
    raw_uids: set[str] = set()
    for folder in (
        config / "fishing_stats" / "CN",
        config / "harvest_stats" / "CN",
    ):
        if not folder.is_dir():
            continue
        try:
            for item in folder.glob("*.json"):
                uid = item.stem.strip()
                if is_valid_game_uid(uid):
                    raw_uids.add(uid)
        except OSError:
            continue
    return tuple(sorted(raw_uids))


class ResidentAccountResolver:
    """Stabilize bottom-right HUD UID OCR with strict 9-digit validation and anti-glitch confirmation.

    In 16:10 or bright terrain scenes, PaddleOCR can clip trailing digits (`102337275` -> `102337`),
    append trailing noise (`1023372750`), or misread a single digit (`102837275`). This resolver:
    1. Strictly accepts only exact 9-digit game UIDs; >9-digit noise and unrepaired <9-digit
       truncations are never bound or written as new accounts.
    2. Repairs a 6-8 digit truncated prefix when it uniquely matches a known local 9-digit UID,
       or treats it as a heartbeat for the already-confirmed 9-digit UID.
    3. Requires consecutive confirmation (`SWITCH_CONFIRM_COUNT = 2`) before switching away from
       a confirmed UID or binding an unseen 9-digit UID when local known UID(s) already exist.
    """

    MIN_DIRECT_BIND_DIGITS = UID_EXACT_LENGTH
    SWITCH_CONFIRM_COUNT = 2

    def __init__(self, *, root: Path | None = None) -> None:
        self.root = root
        self._confirmed: str | None = None
        self._pending_key: str | None = None
        self._pending_hits = 0

    def reset(self) -> None:
        self._confirmed = None
        self._pending_key = None
        self._pending_hits = 0

    def confirm_account(self, key: str) -> None:
        """Bind an explicit account and discard any partial OCR switch."""
        self.reset()
        normalized = normalize_account_key(key)
        if normalized != "default":
            self._confirmed = normalized

    def account_for(self, detected: str | None = None, *, enabled: bool) -> str | None:
        """Return the effective UID for a tracker, retaining an in-flight OCR candidate."""
        if not enabled:
            self.reset()
        elif detected is not None and detected != self._confirmed:
            self.confirm_account(detected)
        return self._confirmed

    def resolve(self, raw_detected_key: str | None) -> str | None:
        key = normalize_account_key(raw_detected_key)
        if key == "default":
            return self._confirmed
        digits = key[3:]
        current = self._confirmed[3:] if self._confirmed else None
        if current and is_valid_game_uid(current) and (
            digits == current
            or (UID_PREFIX_MIN_DIGITS <= len(digits) < UID_EXACT_LENGTH and current.startswith(digits))
            or (len(digits) > UID_EXACT_LENGTH and digits.startswith(current))
        ):
            # Seeing the same UID again, even clipped or with a noisy suffix,
            # breaks a possible switch to a different account.
            self.confirm_account(f"CN:{current}")
            return self._confirmed

        known = list_known_account_uids(self.root)
        repaired = _repair_uid_prefix_to_known(digits, known)
        if repaired is None:
            return self._confirmed
        candidate = f"CN:{repaired}"
        if candidate == self._confirmed or (current is None and (not known or repaired in known)):
            self.confirm_account(candidate)
        else:
            # Initial unknown accounts and switches share one confirmation rule.
            if self._pending_key != candidate:
                self._pending_key = candidate
                self._pending_hits = 0
            self._pending_hits += 1
            if self._pending_hits >= self.SWITCH_CONFIRM_COUNT:
                self.confirm_account(candidate)
        return self._confirmed
