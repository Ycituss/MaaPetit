"""岛屿指纹持久化缓存（`cache/islands/<island_id>/`）与树点过滤工具。

全部 JSON 复用 `file_io.read_json` / `write_json` 原子写；PNG 采用同目录临时文件
`fsync` + Win32 退避 `os.replace` 原子写（经 `cv2.imencode`/`imdecode` 兼容中文路径）。
每日进度复用 `daily.clock.server_day_key()`（server 06:00 服务端日重置）。
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
import copy
import datetime as _dt
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.daily.clock import server_day_key
from obsyc.agent.file_io import read_json, write_json

from .map_objects import MapObjectResult, TreeObject
from .player_locator import clean_player_name_token
from .weighted_grid import WeightedTraversableGrid

WoodcutMode = Literal["plain_only", "fruit_only", "all_chop", "shake_then_chop", "shake_only"]
VALID_MODES: frozenset[str] = frozenset({
    "plain_only", "fruit_only", "all_chop", "shake_then_chop", "shake_only",
})

# `deg_per_mouse_px` 的物理合理域：标定/在线学习/跨岛先验共用同一份上下界。
DEG_PER_MOUSE_PX_MIN: float = 0.02
DEG_PER_MOUSE_PX_MAX: float = 0.45

# 三档速度按 0.6 m/格 换算（多组独立测量相互印证）：
#   walk 2.924 m/s / sprint 4.148 m/s / slow 0.857 m/s，全景 0.0375 m/px。
# 旧的 58/68/31 换算回米制只有 2.175/2.55/1.16 m/s —— walk 慢了 34%，慢走高了 35%，
# 而且 sprint/walk 隐式比例 1.172 与实测的 1.4186 差了一个档位。
DEFAULT_CALIBRATION: dict[str, Any] = {
    "v_walk_px_s": 77.97,
    "v_sprint_px_s": 110.61,
    "v_slow_walk_px_s": 22.85,
    "deg_per_mouse_px": 0.046,
    # `dpp_source` 是「这份 dpp 是否在本岛实测过」的唯一权威（`default`/`measured`）。
    # 常量 0.046 与实机实测 0.10129 相差 2.2×，而落库值可能与常量逐位相同，光看数值无法区分
    # 「从未标定」与「标定结果恰好等于常量」，所以必须显式标记；老文件缺该字段时由 `dpp_source_of` 反推。
    "dpp_source": "default",
    "y_speed_scale": 1.0,
    "self_player_name": "",
    "calibrated": False,
    "source": "default",
}


def default_islands_cache_root() -> Path:
    """默认岛屿缓存根目录：`<data_dir>/cache/islands`。"""
    from obsyc.agent.runtime_paths import data_directory
    from obsyc.paths import app_root
    return data_directory(app_root()) / "cache" / "islands"


def player_profile_path(cache_root: Path | str | None = None) -> Path:
    """跨岛全局本机玩家档案路径：`cache/player_profile.json`（与 `islands/` 同级）。"""
    root = Path(cache_root) if cache_root is not None else default_islands_cache_root()
    base = root.parent if root.name == "islands" else root
    return base / "player_profile.json"


def load_player_name(cache_root: Path | str | None = None) -> str:
    """读取跨岛缓存的本机玩家昵称（经通用清洗过滤停用词/噪声，绝不硬编码）。"""
    raw = read_json(player_profile_path(cache_root), default=None)
    if not isinstance(raw, dict):
        return ""
    return clean_player_name_token(str(raw.get("self_player_name") or ""))


def save_player_name(name: str, cache_root: Path | str | None = None) -> str:
    """清洗并原子持久化本机玩家昵称到 `player_profile.json`；无效噪声不覆盖旧值。"""
    cleaned = clean_player_name_token(name)
    if not cleaned:
        return ""
    path = player_profile_path(cache_root)
    existing = read_json(path, default=None)
    payload = dict(existing) if isinstance(existing, dict) else {}
    if payload.get("self_player_name") == cleaned:
        return cleaned
    payload["self_player_name"] = cleaned
    payload["updated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    write_json(path, payload)
    return cleaned


def default_overrides() -> dict[str, Any]:
    return {
        "revision": 0,
        "excluded_ids": [],
        "forced_ids": [],
        "runtime_false_positives": [],
        "miss_counts": {},
        "include_rects": [],
        "exclude_rects": [],
    }


def default_calibration() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_CALIBRATION)


def dpp_source_of(deg_per_mouse_px: Any, *, explicit: Any = "", calibrated: Any = None) -> str:
    """判定 `deg_per_mouse_px` 的来源：显式标记 > (数值偏离常量且曾标定成功) > `default`。

    反推不出来一律当 `default`（不可信）：宁可多开一次 `M` 图重定位，也不按错误尺度转镜——
    2.2× 的 dpp 误差会让命令 90° 实际转 198°、走 10 格横移 9.5 格。
    """
    src = str(explicit or "").strip().lower()
    if src in {"default", "measured"}:
        return src
    try:
        val = float(deg_per_mouse_px)
    except (TypeError, ValueError):
        return "default"
    base = float(DEFAULT_CALIBRATION["deg_per_mouse_px"])
    if abs(val - base) <= 0.02 * base:
        return "default"
    return "measured" if calibrated else "default"


def machine_dpp_prior(cache_root: Path | str | None = None) -> float | None:
    """本机跨岛 `deg_per_mouse_px` 先验（`cache/player_profile.json`）。

    dpp 是「游戏 + 鼠标灵敏度 + 分辨率」的机器属性而不是岛屿属性：三个实机岛的 `v_walk` 中两个都是
    58 px/s（同一底图缩放）却一个存 0.046 一个存 0.10129，差异来自「从未标定」而非岛屿。
    因此未实测的岛用它起步，远优于写死常量；各岛实测值仍然覆盖它（岛屿间若真有缩放差，会被在线学习纠正）。
    """
    raw = read_json(player_profile_path(cache_root), default=None)
    if not isinstance(raw, dict):
        return None
    try:
        val = float(raw.get("deg_per_mouse_px"))
    except (TypeError, ValueError):
        return None
    return round(val, 5) if DEG_PER_MOUSE_PX_MIN <= val <= DEG_PER_MOUSE_PX_MAX else None


def save_machine_dpp(value: float, cache_root: Path | str | None = None) -> float | None:
    """把已实测 dpp 记入 `player_profile.json`（变化 <1% 不落盘，避免每次在线校准都写文件）。"""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not DEG_PER_MOUSE_PX_MIN <= val <= DEG_PER_MOUSE_PX_MAX:
        return None
    path = player_profile_path(cache_root)
    existing = read_json(path, default=None)
    payload = dict(existing) if isinstance(existing, dict) else {}
    try:
        old = float(payload.get("deg_per_mouse_px", 0.0))
    except (TypeError, ValueError):
        old = 0.0
    if old > 0.0 and abs(val - old) <= 0.01 * old:
        return round(old, 5)
    payload["deg_per_mouse_px"] = round(val, 5)
    payload["deg_per_mouse_px_updated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    write_json(path, payload)
    return round(val, 5)


def _normalize_overrides(raw: Any) -> dict[str, Any]:
    base = default_overrides()
    if not isinstance(raw, dict):
        return base
    base["revision"] = max(0, int(raw.get("revision", 0) or 0))
    for key in ("excluded_ids", "forced_ids", "runtime_false_positives"):
        vals = raw.get(key, ())
        if isinstance(vals, list):
            base[key] = sorted({str(v) for v in vals if str(v)})
    mc = raw.get("miss_counts", {})
    if isinstance(mc, dict):
        base["miss_counts"] = {str(k): max(0, int(v)) for k, v in mc.items() if str(k)}
    for rkey in ("include_rects", "exclude_rects"):
        rects = raw.get(rkey, ())
        if isinstance(rects, list):
            clean: list[list[float]] = []
            for r in rects:
                if isinstance(r, (list, tuple)) and len(r) == 4:
                    rx, ry, rw, rh = (float(v) for v in r)
                    if rw > 0.0 and rh > 0.0:
                        clean.append([round(rx, 2), round(ry, 2), round(rw, 2), round(rh, 2)])
            base[rkey] = clean
    return base


def _write_png_atomic(path: Path, img: Frame) -> Path:
    """编码 PNG 并通过同目录临时文件 + fsync + Win32 退避 replace 原子落盘。"""
    ok, enc = cv2.imencode(".png", img)
    if not ok or enc is None:
        raise ValueError(f"cv2.imencode failed for {path}")
    payload = enc.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError as err:
                if os.name != "nt" or getattr(err, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def _read_png(path: Path, flags: int = cv2.IMREAD_COLOR) -> Frame | None:
    if not path.is_file():
        return None
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(buf, flags)
        return img if (img is not None and img.size > 0) else None
    except (OSError, cv2.error):
        return None


_WIN_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def _validate_island_id(island_id: str) -> str:
    cid = str(island_id or "").strip()
    if not cid or cid in {".", ".."} or any(sep in cid for sep in ("/", "\\", ":")):
        raise ValueError(f"invalid island_id: {island_id!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cid):
        raise ValueError(f"invalid island_id: {island_id!r}")
    if cid.split(".", 1)[0].upper() in _WIN_RESERVED_NAMES:
        raise ValueError(f"reserved Windows device name in island_id: {island_id!r}")
    return cid


class IslandCacheStore:
    """统一管理 `cache/islands/<island_id>/` 下的全部底图、栅格与 JSON 工件。"""

    def __init__(self, cache_root: Path | str | None = None) -> None:
        self.root = Path(cache_root) if cache_root is not None else default_islands_cache_root()

    def island_dir(self, island_id: str) -> Path:
        return self.root / _validate_island_id(island_id)

    def list_island_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir()
            if p.is_dir() and (p / "pano_meta.json").is_file()
        )

    def save_pano(self, island_id: str, pano_rect_bgr: Frame) -> Path:
        out_path = _write_png_atomic(self.island_dir(island_id) / "pano_rect.png", pano_rect_bgr)
        # 超大底图（如 6144×6144）同步写出 2048px 级轻量化预览图，供悬浮小地图秒开且避免触发体积上限。
        preview_path = out_path.with_name("pano_preview.jpg")
        ph, pw = pano_rect_bgr.shape[:2]
        if max(ph, pw) > 2048:
            scale = 2048.0 / float(max(ph, pw))
            prev = cv2.resize(
                pano_rect_bgr,
                (max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            ok_jpg, buf_jpg = cv2.imencode(".jpg", prev, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_jpg:
                tmp_jpg = preview_path.with_suffix(".jpg.tmp")
                tmp_jpg.write_bytes(buf_jpg.tobytes())
                tmp_jpg.replace(preview_path)
        elif preview_path.exists():
            preview_path.unlink(missing_ok=True)
        return out_path

    def load_pano(self, island_id: str) -> Frame | None:
        return _read_png(self.island_dir(island_id) / "pano_rect.png", cv2.IMREAD_COLOR)

    def save_center_thumb(self, island_id: str, center_bgr: Frame) -> Path:
        gray = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2GRAY) if center_bgr.ndim == 3 else center_bgr
        h, w = gray.shape[:2]
        cw, ch = max(8, int(round(w * 0.72))), max(8, int(round(h * 0.72)))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        crop = gray[y0 : y0 + ch, x0 : x0 + cw]
        thumb = cv2.resize(crop, (160, 96), interpolation=cv2.INTER_AREA)
        return _write_png_atomic(self.island_dir(island_id) / "center_thumb.png", thumb)

    def save_diagnostic(self, island_id: str, diag_bgr: Frame) -> Path:
        return _write_png_atomic(self.island_dir(island_id) / "diagnostic_map.png", diag_bgr)

    def save_meta(self, island_id: str, meta: dict[str, Any]) -> Path:
        path = self.island_dir(island_id) / "pano_meta.json"
        write_json(path, dict(meta))
        return path

    def load_meta(self, island_id: str) -> dict[str, Any] | None:
        data = read_json(self.island_dir(island_id) / "pano_meta.json", default=None)
        return data if isinstance(data, dict) else None

    def save_grid(self, island_id: str, grid: WeightedTraversableGrid) -> Path:
        return grid.save(self.island_dir(island_id) / "grid.npz")

    def load_grid(self, island_id: str) -> WeightedTraversableGrid | None:
        path = self.island_dir(island_id) / "grid.npz"
        if not path.is_file():
            return None
        try:
            return WeightedTraversableGrid.load(path)
        except (OSError, ValueError, KeyError):
            return None

    def save_objects(self, island_id: str, result: MapObjectResult) -> Path:
        path = self.island_dir(island_id) / "objects.json"
        write_json(path, result.to_dict())
        return path

    def load_objects(self, island_id: str) -> MapObjectResult | None:
        data = read_json(self.island_dir(island_id) / "objects.json", default=None)
        if not isinstance(data, dict):
            return None
        try:
            return MapObjectResult.from_dict(data)
        except (KeyError, TypeError, ValueError):
            return None

    def load_overrides(self, island_id: str) -> dict[str, Any]:
        raw = read_json(self.island_dir(island_id) / "user_overrides.json", default=None)
        return _normalize_overrides(raw)

    def save_overrides(self, island_id: str, overrides: dict[str, Any]) -> Path:
        path = self.island_dir(island_id) / "user_overrides.json"
        write_json(path, _normalize_overrides(overrides))
        return path

    def load_calibration(self, island_id: str) -> dict[str, Any]:
        base = default_calibration()
        raw = read_json(self.island_dir(island_id) / "calibration.json", default=None)
        if isinstance(raw, dict):
            base.update(raw)
        # 老文件没有 `dpp_source` 时按「数值 + calibrated」反推，见 `dpp_source_of`；结果写回字典供
        # `PoseConfig`/日志使用（内存里带标记，绝不改盘上的旧文件）。
        base["dpp_source"] = dpp_source_of(
            base.get("deg_per_mouse_px"), explicit=raw.get("dpp_source") if isinstance(raw, dict) else "",
            calibrated=base.get("calibrated"),
        )
        if base["dpp_source"] == "default":
            # 未实测的岛不阻断运行（老用户已有 0.046 落库，直接拒绝会让所有人无法砍树），只做两件事：
            # 1) 用本机跨岛先验替换常量值，消掉最常见的 2.2× 系统性缩放误差；
            # 2) 打 `dpp_needs_calibration` 提示，交给上层日志/界面提醒做一次正式标定。
            base["dpp_needs_calibration"] = True
            prior = machine_dpp_prior(self.root)
            if prior is not None:
                base["dpp_file_value"] = base.get("deg_per_mouse_px")
                base["deg_per_mouse_px"] = prior
                base["dpp_prior_from"] = "player_profile"
        else:
            base.pop("dpp_needs_calibration", None)
        return base

    def save_calibration(self, island_id: str, calibration: dict[str, Any]) -> Path:
        merged = default_calibration()
        merged.update(calibration)
        explicit = str((calibration or {}).get("dpp_source") or "").strip().lower()
        merged["dpp_source"] = dpp_source_of(
            merged.get("deg_per_mouse_px"), explicit=explicit, calibrated=merged.get("calibrated"),
        )
        for key in ("dpp_needs_calibration", "dpp_prior_from", "dpp_file_value"):
            merged.pop(key, None)
        path = self.island_dir(island_id) / "calibration.json"
        write_json(path, merged)
        # 只有「实测」值才升级跨岛先验：默认回退 / 未标定岛里的历史值（如某岛残留 0.18 但
        # calibrated=false）绝不能污染其它岛。
        if merged["dpp_source"] == "measured" and (explicit == "measured" or merged.get("calibrated")):
            save_machine_dpp(float(merged["deg_per_mouse_px"]), self.root)
        return path

    def load_daily_progress(
        self,
        island_id: str,
        *,
        now: _dt.datetime | None = None,
    ) -> dict[str, Any]:
        """读取当日砍树/摇果进度；跨过 server 06:00 自动归零返回新日键结构。"""
        today = server_day_key(now)
        raw = read_json(self.island_dir(island_id) / "daily_progress.json", default=None)
        if not isinstance(raw, dict) or str(raw.get("day_key", "")) != today:
            return {"day_key": today, "done_ids": [], "shaken_ids": []}
        done = sorted({str(v) for v in (raw.get("done_ids") or ()) if str(v)})
        shaken = sorted({str(v) for v in (raw.get("shaken_ids") or ()) if str(v)})
        return {"day_key": today, "done_ids": done, "shaken_ids": shaken}

    def save_daily_progress(
        self,
        island_id: str,
        progress: dict[str, Any],
        *,
        now: _dt.datetime | None = None,
    ) -> Path:
        day_key = str(progress.get("day_key") or server_day_key(now))
        payload = {
            "day_key": day_key,
            "done_ids": sorted({str(v) for v in (progress.get("done_ids") or ()) if str(v)}),
            "shaken_ids": sorted({str(v) for v in (progress.get("shaken_ids") or ()) if str(v)}),
        }
        path = self.island_dir(island_id) / "daily_progress.json"
        write_json(path, payload)
        return path


def shift_overrides_rects(
    overrides: dict[str, Any],
    shift_xy: tuple[float, float],
) -> dict[str, Any]:
    """当底图重建/更新发生刚体平移时，同步平移 `include_rects` 与 `exclude_rects`。"""
    norm = _normalize_overrides(overrides)
    sx, sy = float(shift_xy[0]), float(shift_xy[1])
    if abs(sx) < 1e-4 and abs(sy) < 1e-4:
        return norm
    changed = False
    for rkey in ("include_rects", "exclude_rects"):
        if norm[rkey]:
            norm[rkey] = [
                [round(r[0] + sx, 2), round(r[1] + sy, 2), r[2], r[3]]
                for r in norm[rkey]
            ]
            changed = True
    if changed:
        norm["revision"] += 1
    return norm


def record_runtime_miss(
    overrides: dict[str, Any],
    tree_id: str,
    *,
    confirm_threshold: int = 2,
) -> tuple[dict[str, Any], bool]:
    """记录一次运行时近身未见树；连续达到 `confirm_threshold` 次后自动拉入误标黑名单。"""
    tid = str(tree_id or "").strip()
    if not tid:
        raise ValueError("tree_id must be non-empty")
    thr = max(1, int(confirm_threshold))
    updated = _normalize_overrides(overrides)
    count = int(updated["miss_counts"].get(tid, 0)) + 1
    updated["miss_counts"][tid] = count
    confirmed = count >= thr
    if confirmed and tid not in updated["runtime_false_positives"]:
        updated["runtime_false_positives"] = sorted([*updated["runtime_false_positives"], tid])
    updated["revision"] += 1
    return (updated, confirmed)


def _point_in_any_rect(x: float, y: float, rects: Sequence[Sequence[float]]) -> bool:
    for r in rects:
        if len(r) != 4:
            continue
        rx, ry, rw, rh = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        if rx <= x <= rx + rw and ry <= y <= ry + rh:
            return True
    return False


_TREE_MODE_PREDICATES: dict[str, Callable[[TreeObject], bool]] = {
    "plain_only": lambda t: t.species == "plain",
    "fruit_only": lambda t: t.species == "fruit",
    "shake_only": lambda t: t.species == "fruit",
    "all_chop": lambda _t: True,
    "shake_then_chop": lambda _t: True,
}


class _CachedObject(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...


def filter_cached_objects[T: _CachedObject](
    objects: Sequence[T],
    *,
    predicate: Callable[[T], bool] | None = None,
    overrides: dict[str, Any] | None = None,
    done_ids: Collection[str] = (),
) -> list[T]:
    """通用声明式地图目标过滤器：供任意寻路任务按自定义谓词、框选/黑名单覆写与已完成集合筛选目标。"""
    ov = _normalize_overrides(overrides)
    done = set(done_ids)
    forced = set(ov["forced_ids"])
    blocked = set(ov["excluded_ids"]) | set(ov["runtime_false_positives"])
    inc_rects = ov["include_rects"]
    exc_rects = ov["exclude_rects"]

    out: list[T] = []
    for obj in objects:
        if getattr(obj, "removed", False) or obj.id in done:
            continue
        if obj.id not in forced:
            if obj.id in blocked:
                continue
            if _point_in_any_rect(obj.x, obj.y, exc_rects):
                continue
            if inc_rects and not _point_in_any_rect(obj.x, obj.y, inc_rects):
                continue
        if callable(predicate) and not predicate(obj):
            continue
        out.append(obj)
    return out


def filter_target_trees(
    trees: Sequence[TreeObject],
    *,
    mode: WoodcutMode | str = "all_chop",
    overrides: dict[str, Any] | None = None,
    daily_done_ids: Collection[str] = (),
) -> list[TreeObject]:
    """按声明式模式表 `_TREE_MODE_PREDICATES` 与用户覆写过滤目标树。"""
    predicate = _TREE_MODE_PREDICATES.get(str(mode))
    if predicate is None:
        raise ValueError(f"unsupported woodcutting mode: {mode!r}")
    return filter_cached_objects(trees, predicate=predicate, overrides=overrides, done_ids=daily_done_ids)

__all__ = [
    "DEFAULT_CALIBRATION",
    "DEG_PER_MOUSE_PX_MAX",
    "DEG_PER_MOUSE_PX_MIN",
    "IslandCacheStore",
    "VALID_MODES",
    "WoodcutMode",
    "default_calibration",
    "dpp_source_of",
    "machine_dpp_prior",
    "save_machine_dpp",
    "default_islands_cache_root",
    "default_overrides",
    "filter_cached_objects",
    "filter_target_trees",
    "load_player_name",
    "player_profile_path",
    "record_runtime_miss",
    "save_player_name",
    "shift_overrides_rects",
]
