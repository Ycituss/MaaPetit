"""平面 M 图（区域加载 16×16 区块网格）的读取、矫正与拼接基础。

为什么单独做这一层：游戏 M 图在高倍放大下是平面 2D 图，真正稳定的度规来自
游戏自己画的 16×16 区域加载网格，而不是球面/透视 LUT。这里把网格检测、正方形
矫正、BPP（BetterPetitPlanet）扫描产物导入和简单的平移拼接收敛到一个模块，
后续建图/寻路只依赖 `FlatMapBundle`，不再直接理解网格 JSON。

坐标约定：
- 像素 `+x` 向右、`+y` 向下；
- cell 坐标以左上角为 `(0, 0)`，`cell_x` 向右、`cell_y` 向下；
- `cell_meters` 是游戏世界每格米数（默认 0.6，与 BPP 的 WorldGrid 一致），
  仅用于把像素速度换算成 m/s，不参与拼接。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from obsyc.agent.img_types import Frame
from obsyc.agent.vision import read_image

_DEFAULT_CHUNK_SIZE = 16
_DEFAULT_CELL_METERS = 0.6
_MIN_GRID_PITCH_PX = 8.0
# 区块周期物理下限。BPP 在 2K 全图缩放下实测取 220~750 px；低于 220 的"峰"
# 全昁树影和色块边缘，不卡这条会把整张图误切成几十个 14 px 的假区块。
_MIN_CHUNK_PERIOD_PX = 220.0
_MAX_CHUNK_PERIOD_PX = 750.0


def _finite_float(raw: Any, default: float = 0.0) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(default)
    return val if math.isfinite(val) else float(default)


def _dedupe_sorted(values: Iterable[float], min_gap: float = 2.0) -> list[float]:
    vals = sorted(_finite_float(v) for v in values)
    out: list[float] = []
    for v in vals:
        if not out or v - out[-1] >= min_gap:
            out.append(v)
    return out


@dataclass(frozen=True)
class ChunkGrid:
    """16×16 区域加载网格；`x_lines/y_lines` 是拼接图像素坐标。"""

    x_lines: tuple[float, ...]
    y_lines: tuple[float, ...]
    chunk_width_px: float
    chunk_height_px: float
    chunk_size: int = _DEFAULT_CHUNK_SIZE

    def __post_init__(self) -> None:
        xs = _dedupe_sorted(self.x_lines)
        ys = _dedupe_sorted(self.y_lines)
        if len(xs) < 2 or len(ys) < 2:
            raise ValueError("chunk grid needs at least two x/y lines")
        size = int(self.chunk_size)
        if size <= 0:
            raise ValueError("chunk_size must be positive")
        object.__setattr__(self, "x_lines", tuple(xs))
        object.__setattr__(self, "y_lines", tuple(ys))
        object.__setattr__(self, "chunk_size", size)

    @property
    def chunks_x(self) -> int:
        return len(self.x_lines) - 1

    @property
    def chunks_y(self) -> int:
        return len(self.y_lines) - 1

    @property
    def cells_x(self) -> int:
        return self.chunks_x * self.chunk_size

    @property
    def cells_y(self) -> int:
        return self.chunks_y * self.chunk_size

    @property
    def cell_width_px(self) -> float:
        return self.chunk_width_px / self.chunk_size

    @property
    def cell_height_px(self) -> float:
        return self.chunk_height_px / self.chunk_size

    def pixel_to_cell(self, x: float, y: float) -> tuple[float, float]:
        """像素 → 连续 cell 坐标；落在网格外时按首/末段外推。"""
        return (self._axis_pixel_to_cell(x, self.x_lines), self._axis_pixel_to_cell(y, self.y_lines))

    def cell_to_pixel(self, cx: float, cy: float) -> tuple[float, float]:
        """连续 cell 坐标 → 像素；与 `pixel_to_cell` 互逆。"""
        return (self._axis_cell_to_pixel(cx, self.x_lines), self._axis_cell_to_pixel(cy, self.y_lines))

    def _axis_pixel_to_cell(self, value: float, lines: Sequence[float]) -> float:
        v = float(value)
        if v <= lines[0]:
            step = max(lines[1] - lines[0], 1e-6)
            return (v - lines[0]) / step * self.chunk_size
        for idx in range(len(lines) - 1):
            a, b = lines[idx], lines[idx + 1]
            if v <= b:
                step = max(b - a, 1e-6)
                return (idx + (v - a) / step) * self.chunk_size
        step = max(lines[-1] - lines[-2], 1e-6)
        return (len(lines) - 1 + (v - lines[-1]) / step) * self.chunk_size

    def _axis_cell_to_pixel(self, value: float, lines: Sequence[float]) -> float:
        c = float(value)
        if c <= 0.0:
            step = max(lines[1] - lines[0], 1e-6)
            return lines[0] + c / self.chunk_size * step
        for idx in range(len(lines) - 1):
            a, b = lines[idx], lines[idx + 1]
            if c <= (idx + 1) * self.chunk_size:
                step = max(b - a, 1e-6)
                return a + (c - idx * self.chunk_size) / self.chunk_size * step
        step = max(lines[-1] - lines[-2], 1e-6)
        return lines[-1] + (c - (len(lines) - 1) * self.chunk_size) / self.chunk_size * step

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_size": self.chunk_size,
            "chunks_x": self.chunks_x,
            "chunks_y": self.chunks_y,
            "cells_x": self.cells_x,
            "cells_y": self.cells_y,
            "chunk_width_px": round(self.chunk_width_px, 4),
            "chunk_height_px": round(self.chunk_height_px, 4),
            "cell_width_px": round(self.cell_width_px, 4),
            "cell_height_px": round(self.cell_height_px, 4),
            "x_lines": [round(v, 4) for v in self.x_lines],
            "y_lines": [round(v, 4) for v in self.y_lines],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ChunkGrid | None":
        if not isinstance(raw, dict):
            return None
        xs = raw.get("x_lines")
        ys = raw.get("y_lines")
        if not isinstance(xs, (list, tuple)) or not isinstance(ys, (list, tuple)):
            return None
        try:
            cw = _finite_float(raw.get("chunk_width_px"))
            ch = _finite_float(raw.get("chunk_height_px"))
            size = int(raw.get("chunk_size", _DEFAULT_CHUNK_SIZE) or _DEFAULT_CHUNK_SIZE)
            if cw <= 0.0 and len(xs) >= 2:
                cw = (max(xs) - min(xs)) / max(1, len(xs) - 1)
            if ch <= 0.0 and len(ys) >= 2:
                ch = (max(ys) - min(ys)) / max(1, len(ys) - 1)
            return cls(tuple(float(v) for v in xs), tuple(float(v) for v in ys), cw, ch, size)
        except (TypeError, ValueError):
            return None

    @classmethod
    def from_registration(cls, raw: dict[str, Any] | None) -> "ChunkGrid | None":
        """兼容 BPP `live_registration.json`：网格在顶层或 `chunk_grid` 下。"""
        if not isinstance(raw, dict):
            return None
        grid = raw.get("chunk_grid")
        if isinstance(grid, dict):
            return cls.from_dict(grid)
        return cls.from_dict(raw)

    def rectified_size(self, cell_px: int = 32) -> tuple[int, int]:
        px = max(1, int(cell_px))
        return (self.cells_x * px, self.cells_y * px)


def _prominent_peaks(profile: Frame, min_dist: int, min_strength: float = 0.12) -> list[tuple[float, float]]:
    """等权平滑后按强度降序抑制取峰，再用抛物线插值精化亚像素位置。"""
    n = int(profile.size)
    if n < 3:
        return []
    smooth = np.convolve(np.asarray(profile, dtype=np.float32), np.array([0.2, 0.6, 0.2], np.float32), mode="same")
    max_val = float(smooth.max())
    if max_val < min_strength:
        return []
    thr = max(min_strength, max_val * 0.30)
    work = smooth.copy()
    peaks: list[tuple[float, float]] = []
    while True:
        idx = int(np.argmax(work))
        val = float(work[idx])
        if val < thr:
            break
        pos = float(idx)
        if 0 < idx < n - 1:
            lv, cv, rv = float(smooth[idx - 1]), float(smooth[idx]), float(smooth[idx + 1])
            denom = lv + rv - 2.0 * cv
            if denom < -1e-9:
                pos += 0.5 * (lv - rv) / denom
        peaks.append((pos, val))
        work[max(0, idx - min_dist):min(n, idx + min_dist + 1)] = 0.0
    peaks.sort(key=lambda p: p[0])
    return peaks


def _fit_axis_lattice(
    profile: Frame,
    period_min: float,
    period_max: float,
) -> tuple[dict[int, tuple[float, float]], float, float] | None:
    """拟合单轴等距区块晶格 `pos = slope * k + intercept`，返回 `(indexed_peaks, slope, intercept)`。"""
    peaks = _prominent_peaks(profile, max(2, int(round(period_min * 0.75))))
    if len(peaks) < 3:
        return None
    diffs = [peaks[i][0] - peaks[i - 1][0] for i in range(1, len(peaks))]
    valid = [d for d in diffs if period_min <= d <= period_max]
    if not valid:
        return None
    period = float(np.median(valid))
    anchor = max(peaks, key=lambda p: p[1])[0]
    indexed: dict[int, tuple[float, float]] = {}
    for pos, val in peaks:
        k = int(round((pos - anchor) / period))
        if abs((pos - anchor) - k * period) <= period * 0.12:
            if k not in indexed or val > indexed[k][1]:
                indexed[k] = (pos, val)
    if len(indexed) < 3:
        return None
    ks = np.array(sorted(indexed), dtype=np.float64)
    ps = np.array([indexed[int(k)][0] for k in ks], dtype=np.float64)
    if ks.size < 2 or float(np.ptp(ks)) <= 0:
        return None
    slope, intercept = (float(v) for v in np.polyfit(ks, ps, 1))
    if slope < period_min * 0.8 or slope > period_max * 1.2:
        return None
    return indexed, slope, intercept


def materialize_lattice_lines(
    indexed: dict[int, tuple[float, float]],
    slope: float,
    intercept: float,
    k_start: int,
    k_end: int,
) -> list[float]:
    """按晶格索引区间 `[k_start..k_end]` 生成网格线：实测峰在 `0.08*slope` 内优先取实测亚像素位置。"""
    lines: list[float] = []
    for k in range(int(k_start), int(k_end) + 1):
        pred = slope * k + intercept
        hit = indexed.get(k)
        lines.append(hit[0] if (hit is not None and abs(hit[0] - pred) <= slope * 0.08) else pred)
    return lines


def _detect_axis_lines(
    profile: Frame,
    period_min: float,
    period_max: float,
    margin_extend: float | tuple[float, float] = 0.45,
) -> tuple[list[float], float]:
    """先由中位间距定周期，再等距拟合补全测量不到的那几条线（BPP `DetectAxisLines`）。

    为什么要拟合：拼接图边缘可能太小看不到网格线，直接丢会截掉整块区域；
    反过来硬连相邻峰也建不出等距网格。用线性回归取斜率当周期，缺的按 `k*period` 补。
    """
    if isinstance(margin_extend, tuple):
        margin_lo, margin_hi = float(margin_extend[0]), float(margin_extend[1])
    else:
        margin_lo = margin_hi = float(margin_extend)
    n = int(profile.size)
    fit = _fit_axis_lattice(profile, period_min, period_max)
    if fit is None:
        return [], 0.0
    indexed, slope, intercept = fit
    k_min = int(math.floor((0.0 - intercept) / slope))
    k_max = int(math.ceil(((n - 1) - intercept) / slope))
    lines: list[float] = []
    chosen_ks: list[int] = []
    for k in range(k_min, k_max + 1):
        pred = slope * k + intercept
        if pred < -slope * (1.0 - margin_lo) or pred > (n - 1) + slope * (1.0 - margin_hi):
            continue
        hit = indexed.get(k)
        lines.append(hit[0] if (hit is not None and abs(hit[0] - pred) <= slope * 0.08) else pred)
        chosen_ks.append(k)
    # 整岛水平 WorldGrid 为 13 chunk（gx=320..528），M 图相机只画 gx=320..512 共 13 条竖绿线（12 个内区间），
    # 第 14 条边界（gx=528）落在相机东移物理止点外侧。若左右两端同时发生无实测峰外推导致变成 14 chunk，
    # 仅保留东侧第 13 列（与 WorldGrid gx_min=320 零偏移对齐）。
    if (
        margin_hi < margin_lo
        and len(lines) == 15
        and len(indexed) == 13
        and chosen_ks[0] not in indexed
        and chosen_ks[-1] not in indexed
    ):
        lines = lines[1:]
    return lines, slope


def detect_chunk_grid(
    bgr: Frame,
    *,
    period_min: float | None = None,
    period_max: float = _MAX_CHUNK_PERIOD_PX,
    min_chunks: int = 2,
    aspect_tol: float = 0.35,
) -> ChunkGrid | None:
    """从 M 图截帧中检测绿色 16×16 区域加载网格（对齐 BPP `MapChunkGridDetector`）。

    绿色线用 `G + 0.45R - 1.45B` 提亮并减去同尺度模糊，只在明显偏绿处算线；
    列/行投影的局部峰即网格线。三道阀：周期落在合理区间、至少 3 条可解释的等距线、
    两轴周期比在 1±0.35 内。少了它们会把树影和色块边缘当成网格线，
    拉正后整张图被噪声重采样成一片糊。

    `period_min` 默认按输入尺寸自适应：BPP 的 220 px 是 2K 全图缩放下的经验值，
    换分辨率或残图就会把真实网格卡掉。用 `min(h,w)/10` 做下限既挡得住十几像素的噪声峰，
    又能容纳扫得不够高的图（残图 chunk 会变小）。
    """
    if bgr is None or getattr(bgr, "size", 0) == 0 or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if period_min is None:
        period_min = min(220.0, max(110.0, min(h, w) / 14.0))
    if h < period_min * 2 or w < period_min * 2:
        return None
    img = bgr.astype(np.float32)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    green = g + 0.45 * r - 1.45 * b
    blurred = cv2.GaussianBlur(green, (0, 0), 9.0)
    mask = ((green - blurred) > 10.0) & (g > b + 8.0) & (g > r + 6.0)
    prof_x = mask.mean(axis=0)
    prof_y = mask.mean(axis=1)
    # 东侧（右侧）第 13 列区块常因相机东界止点与视口裁剪仅露出约 30%~44% 宽度，放宽右外推阈值至 0.30 以免整列被裁。
    x_lines, dx = _detect_axis_lines(prof_x, period_min, period_max, margin_extend=(0.45, 0.30))
    y_lines, dy = _detect_axis_lines(prof_y, period_min, period_max, margin_extend=0.45)
    if len(x_lines) < min_chunks + 1 or len(y_lines) < min_chunks + 1 or dx <= 0 or dy <= 0:
        return None
    ratio = dy / max(dx, 1e-6)
    if abs(ratio - 1.0) > aspect_tol:
        return None
    try:
        return ChunkGrid(tuple(x_lines), tuple(y_lines), dx, dy, _DEFAULT_CHUNK_SIZE)
    except ValueError:
        return None


def _piecewise_axis_map(lines: Sequence[float], chunk_px: int) -> Frame:
    chunks = len(lines) - 1
    out_len = chunks * chunk_px
    idx = np.clip(np.arange(out_len, dtype=np.int32) // chunk_px, 0, chunks - 1)
    frac = (np.arange(out_len, dtype=np.float64) - idx * chunk_px) / float(chunk_px)
    arr = np.asarray(lines, dtype=np.float64)
    return (arr[idx] + frac * (arr[idx + 1] - arr[idx])).astype(np.float32)


def rectify_to_square_chunks(
    bgr: Frame,
    grid: ChunkGrid,
    *,
    cell_px: int = 32,
    valid_mask: Frame | None = None,
) -> tuple[Frame, Frame]:
    """按 BPP `MapChunkGridDetector.RectifyToSquareChunks` 将每个 chunk 分段线性拉正成正方形。"""
    if bgr is None or bgr.size == 0:
        raise ValueError("empty image")
    px = max(1, int(cell_px))
    chunk_px = int(grid.chunk_size) * px
    src_x = _piecewise_axis_map(grid.x_lines, chunk_px)
    src_y = _piecewise_axis_map(grid.y_lines, chunk_px)
    out_w, out_h = int(src_x.size), int(src_y.size)
    map_x = np.ascontiguousarray(np.broadcast_to(src_x[None, :], (out_h, out_w)))
    map_y = np.ascontiguousarray(np.broadcast_to(src_y[:, None], (out_h, out_w)))
    # 图像层使用 BORDER_REPLICATE 避免三次插值在画布边缘与 (0,0,0) 混色产生暗黑过渡带；几何有效域仍由下方 valid 严格限定。
    out = cv2.remap(
        bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    h, w = bgr.shape[:2]
    base_valid = (
        valid_mask.astype(np.uint8)
        if valid_mask is not None and valid_mask.shape[:2] == (h, w)
        else np.full((h, w), 255, dtype=np.uint8)
    )
    remapped_valid = cv2.remap(
        base_valid, map_x, map_y, interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    in_bounds = (
        (map_x >= 0.0) & (map_x <= w - 1)
        & (map_y >= 0.0) & (map_y <= h - 1)
        & (remapped_valid > 0)
    )
    out_of_bounds = ~in_bounds
    if np.any(out_of_bounds) and np.any(in_bounds):
        # 消除相机物理止点外侧（如东海/北海边缘几十像素）由 BORDER_REPLICATE 产生的一维条形码拉伸纹，
        # 同时保持有效边界内侧零黑晕：用有效边缘海面中位色与大核二维高斯模糊随越界距离平滑过渡。
        border_band = cv2.dilate(out_of_bounds.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0
        edge_samples = out[border_band & in_bounds]
        if edge_samples.size >= 3:
            hsv_e = cv2.cvtColor(edge_samples.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            sea_e = edge_samples[(hsv_e[:, 0] >= 72) & (hsv_e[:, 0] <= 132) & (hsv_e[:, 1] >= 40)]
            ref_bgr = np.median(sea_e if sea_e.shape[0] >= 16 else edge_samples, axis=0).astype(np.float32)
        else:
            ref_bgr = np.array([120.0, 130.0, 88.0], dtype=np.float32)
        sigma = max(4.0, float(px) * 0.85)
        ds = 4 if min(out_h, out_w) >= 256 else 1
        if ds > 1:
            sm = cv2.resize(out, (max(8, out_w // ds), max(8, out_h // ds)), interpolation=cv2.INTER_AREA)
            sm = cv2.GaussianBlur(sm, (0, 0), sigma / ds)
            blurred = cv2.resize(sm, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        else:
            blurred = cv2.GaussianBlur(out, (0, 0), sigma)
        dx_oob = np.maximum(0.0, np.maximum(-map_x, map_x - float(w - 1)))
        dy_oob = np.maximum(0.0, np.maximum(-map_y, map_y - float(h - 1)))
        alpha = np.clip(np.hypot(dx_oob, dy_oob) / max(8.0, float(px) * 1.5), 0.15, 0.88)[out_of_bounds, None]
        blended = blurred[out_of_bounds].astype(np.float32) * (1.0 - alpha) + ref_bgr[None, :] * alpha
        out[out_of_bounds] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    valid = (in_bounds.astype(np.uint8)) * 255
    return out, valid


@dataclass
class FlatMapBundle:
    """一份可导航的平面 M 图：矫正图 + 区块网格 + 元数据。"""

    image: Frame
    grid: ChunkGrid | None = None
    cell_meters: float = _DEFAULT_CELL_METERS
    registration: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def meters_per_pixel(self) -> float:
        if self.grid is None or self.grid.cell_width_px <= 0.0:
            return 0.0
        return max(0.0, float(self.cell_meters)) / self.grid.cell_width_px

    def pixel_to_cell(self, x: float, y: float) -> tuple[float, float]:
        if self.grid is None:
            raise ValueError("flat map has no chunk grid")
        return self.grid.pixel_to_cell(x, y)

    def cell_to_pixel(self, cx: float, cy: float) -> tuple[float, float]:
        if self.grid is None:
            raise ValueError("flat map has no chunk grid")
        return self.grid.cell_to_pixel(cx, cy)

    def px_per_second_to_mps(self, speed_px_s: float) -> float:
        """把图面 px/s 换成 m/s；没有网格时返回 0，调用方应回退旧标定。"""
        mpp = self.meters_per_pixel
        return max(0.0, float(speed_px_s)) * mpp if mpp > 0.0 else 0.0

    def to_meta(self) -> dict[str, Any]:
        meta = dict(self.registration)
        if self.grid is not None:
            meta["chunk_grid"] = self.grid.to_dict()
            meta["cells_x"] = self.grid.cells_x
            meta["cells_y"] = self.grid.cells_y
        meta["cell_meters"] = round(float(self.cell_meters), 6)
        meta["meters_per_pixel"] = round(self.meters_per_pixel, 8)
        meta["flat_map_source"] = self.source
        meta["flat_map_width"] = self.width
        meta["flat_map_height"] = self.height
        return meta

    def save(self, directory: Path | str, *, image_name: str = "flat_map.png") -> dict[str, Any]:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        img_path = out / image_name
        ok, buf = cv2.imencode(".png", self.image)
        if not ok:
            raise OSError(f"failed to encode flat map: {img_path}")
        tmp = img_path.with_suffix(img_path.suffix + ".tmp")
        tmp.write_bytes(buf.tobytes())
        tmp.replace(img_path)
        meta_path = out / "flat_meta.json"
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(self.to_meta(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(meta_path)
        return self.to_meta()

    @classmethod
    def load(
        cls,
        directory: Path | str,
        *,
        image_name: str | None = None,
        meta_name: str | None = None,
        cell_meters: float = _DEFAULT_CELL_METERS,
    ) -> "FlatMapBundle":
        root = Path(directory)
        candidates = [image_name] if image_name else [
            "flat_map.png", "live_stitched_square.png", "live_stitched.png",
        ]
        img_path = next((root / name for name in candidates if name and (root / name).is_file()), None)
        if img_path is None:
            raise FileNotFoundError(f"flat map image not found under {root}")
        img = read_image(img_path, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise OSError(f"failed to read flat map image: {img_path}")
        meta_candidates = [meta_name] if meta_name else ["flat_meta.json", "live_registration.json"]
        meta: dict[str, Any] = {}
        for name in meta_candidates:
            p = root / str(name)
            if p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        meta = raw
                        break
                except (OSError, ValueError):
                    continue
        grid = ChunkGrid.from_registration(meta)
        meters = _finite_float(meta.get("cell_meters"), cell_meters) or cell_meters
        return cls(img, grid, max(0.01, meters), meta, source=str(img_path))


def stitch_flat_frames(
    frames: Sequence[Frame],
    offsets: Sequence[tuple[float, float]],
    *,
    background: int = 0,
) -> Frame:
    """按已知左上角偏移把若干帧贴到同一画布；用于扫描器/离线瓦片重放。"""
    if len(frames) != len(offsets) or not frames:
        raise ValueError("frames and offsets must be non-empty and equal length")
    min_x = min(0.0, min(float(o[0]) for o in offsets))
    min_y = min(0.0, min(float(o[1]) for o in offsets))
    max_x = max(float(o[0]) + f.shape[1] for f, o in zip(frames, offsets))
    max_y = max(float(o[1]) + f.shape[0] for f, o in zip(frames, offsets))
    w, h = int(math.ceil(max_x - min_x)), int(math.ceil(max_y - min_y))
    canvas = np.full((h, w, 3), int(background), dtype=np.uint8)
    for frame, (ox, oy) in zip(frames, offsets):
        x = int(round(float(ox) - min_x))
        y = int(round(float(oy) - min_y))
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + fw), min(h, y + fh)
        if x1 <= x0 or y1 <= y0:
            continue
        canvas[y0:y1, x0:x1] = frame[y0 - y:y1 - y, x0 - x:x1 - x]
    return canvas


def estimate_translation(
    prev: Frame,
    curr: Frame,
    *,
    search_px: int = 220,
    min_score: float = 0.25,
) -> tuple[float, float, float]:
    """用重叠区模板匹配估计 `curr` 相对 `prev` 的平移（dx,dy,score）。

    扫描器只需要相对位移，不必做全局 BA；取 prev 中心块在当前帧搜索，失败时
    返回 `(0,0,0)` 让上层停扫而不是把错误偏移写进画布。
    """
    if prev is None or curr is None or prev.size == 0 or curr.size == 0:
        return (0.0, 0.0, 0.0)
    ph, pw = prev.shape[:2]
    ch, cw = curr.shape[:2]
    tw, th = min(240, max(32, pw // 3)), min(180, max(32, ph // 3))
    tx, ty = max(0, (pw - tw) // 2), max(0, (ph - th) // 2)
    tpl = prev[ty:ty + th, tx:tx + tw]
    sx0, sy0 = max(0, tx - search_px), max(0, ty - search_px)
    sx1, sy1 = min(cw, tx + tw + search_px), min(ch, ty + th + search_px)
    if sx1 - sx0 < tw or sy1 - sy0 < th:
        return (0.0, 0.0, 0.0)
    search = curr[sy0:sy1, sx0:sx1]
    try:
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return (0.0, 0.0, 0.0)
    _, score, _, loc = cv2.minMaxLoc(res)
    if not math.isfinite(score) or score < min_score:
        return (0.0, 0.0, float(max(0.0, score)))
    dx = sx0 + loc[0] - tx
    dy = sy0 + loc[1] - ty
    return (float(dx), float(dy), float(score))


def scan_flat_map(
    capture: Callable[[], Frame | None],
    pan: Callable[[int, int], Frame | None],
    *,
    cols: int = 3,
    rows: int = 3,
    step_x: int = 620,
    step_y: int = 320,
    max_tiles: int = 64,
    settle: Callable[[], None] | None = None,
) -> Frame:
    """按固定步长蛇形平移抓取 M 图并拼接（A 的采集内核）。

    这是最小闭环：每次平移后用重叠区匹配修正实际位移，再累积到画布。真实
    扫描的边界/缩放判定由调用方通过 `capture/pan` 控制；失败时宁可少拼，
    也不把低置信度帧接到错误位置。
    """
    first = capture()
    if first is None or first.size == 0:
        raise RuntimeError("initial M-map frame is empty")
    frames: list[Frame] = [first]
    positions: list[tuple[float, float]] = [(0.0, 0.0)]
    pos = (0.0, 0.0)
    for r in range(max(1, int(rows))):
        for c in range(max(1, int(cols))):
            if r == 0 and c == 0:
                continue
            if len(frames) >= max(1, int(max_tiles)):
                break
            dx = int(step_x) if (c % 2 == 1) else -int(step_x)
            dy = 0 if c > 0 else int(step_y)
            nxt = pan(dx, dy)
            if settle is not None:
                settle()
            if nxt is None or nxt.size == 0:
                continue
            adx, ady, score = estimate_translation(frames[-1], nxt, search_px=max(80, abs(dx) + 40))
            if score < 0.25 or (abs(adx) < 2 and abs(ady) < 2):
                continue
            pos = (pos[0] + adx, pos[1] + ady)
            frames.append(nxt)
            positions.append(pos)
        if len(frames) >= max(1, int(max_tiles)):
            break
    return stitch_flat_frames(frames, positions)


__all__ = [
    "ChunkGrid", "FlatMapBundle", "detect_chunk_grid", "estimate_translation",
    "rectify_to_square_chunks", "scan_flat_map", "stitch_flat_frames",
]
