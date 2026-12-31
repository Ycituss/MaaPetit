"""等距（物理）空间与拼接图面像素空间之间的局部 `2x2` 度规雅可比场（P1 对角模式）。

坐标约定（与 `pose_fusion` / `_woodcutting_io` 严格一致）：
- 图面 `+x` 朝东、`+y` 朝南；`bearing_deg` 返回 `0=北 / 90=东` 的罗盘角。
- P1 对角模式 `diag(sx, sy)`：`from_metric` 返回 `(sx*d_east, -sy*d_north)`（北向位移在图面上 `-y`），
  `to_metric` 是其逆且第二分量为北向为正，`jacobian` 给出 `J = diag(sx, -sy)`，即 `du_map = J @ [d_east, d_north]`。
  罗盘角 = `atan2(d_east, d_north)`（`0=北 / 90=东`），与图面公式 `atan2(dx, -dy)` 等价。

为什么需要它：底图是逐块展平 + 全局 `y_stretch` 的拼接图，东西向与南北向的图面速度并不相等，
只有把位移向量整体经 `J` 变换（而不是把步长乘一个标量）才能同时修正步长与图面切线角。
各向异性系数必须来自实测双轴速度比，**禁止**乘球面理论经纬导数
（见 `docs/analysis/obsyc_pr54_comprehensive_review.md` §4.2）。

P2（瓦片仿射 `J_grid` 双线性插值）已实现但默认关闭：`from_meta` 只有发现 `meta["metric_jacobian"]`
且带 `canvas_w/canvas_h` 时才启用；`edge_length` 的对角分支仍返回欧氏 `hypot`，避免未标定前擅自改变 A* 边代价。
"""
from __future__ import annotations

import math
from typing import Any

# 双轴比例的安全域：留足余量捕捉真实标定值（0.45~1.25 常见），同时挡住 0/负/NaN 造成的除零放大。
_MIN_SCALE: float = 0.20
_MAX_SCALE: float = 5.00


def _sanitize_scale(raw: Any, default: float = 1.0) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(val) or val <= 0.0:
        return float(default)
    return float(max(_MIN_SCALE, min(_MAX_SCALE, val)))


def _positive_float(raw: Any) -> float:
    """取正的有限浮点数（速度/比例原值，不在此处限幅），非法一律返回 0.0 供调用方走回退分支。"""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return val if (math.isfinite(val) and val > 0.0) else 0.0


class MetricField:
    """局部度规雅可比场：`du_map = J(x, y) @ ds_metric`；默认对角常数，带 `J_grid` 时走双线性插值。"""

    def __init__(self, sx: float = 1.0, sy: float = 1.0, meters_per_pixel: float = 0.0) -> None:
        # 度规基准取图面 `+x` 轴：`sx` 恒为 1 时，速度标量 `v_walk_px_s` 就是图面东西向 px/s，
        # `sy = v_y / v_x` 即南北向与东西向的图面速度比（旧 `y_speed_scale` 的物理含义）。
        self.sx = _sanitize_scale(sx)
        self.sy = _sanitize_scale(sy)
        # A/B 地图源给出的米制尺度；0 表示尚未标定，禁止把 px/s 当 m/s 使用。
        self.meters_per_pixel = _positive_float(meters_per_pixel)
        # 预留 P2：`(h, w, 2, 2)` 的 `J_grid`，None 表示走对角分支。
        self._grid: Any = None
        self._canvas: tuple[float, float] | None = None

    @classmethod
    def from_meta(cls, meta: dict[str, Any] | None) -> "MetricField":
        """从 `meta`（或 `calibration`）读取双轴速度比，缺省 `diag(1, 1)`。

        `v_x` / `v_y` 是图面东西向与南北向速度（px/s 或已归一的比例均可），只取比值；
        缺 `v_y` 时兼容旧字段 `y_speed_scale`。
        """
        md: dict[str, Any] = meta if isinstance(meta, dict) else {}
        v_x = _positive_float(md.get("v_x"))
        v_y = _positive_float(md.get("v_y"))
        if v_x > 0.0 and v_y > 0.0:
            ratio = v_y / v_x
        else:
            ratio = _positive_float(md.get("y_speed_scale")) or 1.0
        field = cls(1.0, _sanitize_scale(ratio), _positive_float(md.get("meters_per_pixel")))
        # P2：若建图产物附带 `metric_jacobian`，启用双线性网格；缺 canvas 尺寸时回退对角。
        try:
            from ._metric_export import metric_jacobian_from_meta
            grid = metric_jacobian_from_meta(md)
        except Exception:
            grid = None
        cw, ch = _positive_float(md.get("canvas_w")), _positive_float(md.get("canvas_h"))
        if grid is not None and cw > 0.0 and ch > 0.0:
            field._grid = grid
            field._canvas = (cw, ch)
        return field

    @property
    def scale(self) -> tuple[float, float]:
        return (self.sx, self.sy)

    def speed_mps(self, speed_px_s: float) -> float:
        """图面速度 px/s → m/s；无尺度时返回 0，调用方应保留 px/s 作为内部单位。"""
        return max(0.0, float(speed_px_s)) * self.meters_per_pixel if self.meters_per_pixel > 0.0 else 0.0

    def from_metric(self, x: float, y: float, d_east: float, d_north: float) -> tuple[float, float]:
        """物理（等距）位移 `(d_east, d_north)` → 图面位移 `(dx, dy)`；`+y` 朝南故北向取负。"""
        if self._grid is not None:
            return self._bilinear_apply(x, y, float(d_east), float(d_north), inverse=False)
        return (self.sx * float(d_east), -self.sy * float(d_north))

    def to_metric(self, x: float, y: float, dx: float, dy: float) -> tuple[float, float]:
        """图面位移 `(dx, dy)` → 物理（等距）位移 `(d_east, d_north)`，`from_metric` 的逆变换。"""
        if self._grid is not None:
            return self._bilinear_apply(x, y, float(dx), float(dy), inverse=True)
        return (float(dx) / self.sx, -float(dy) / self.sy)

    def bearing_deg(self, ax: float, ay: float, bx: float, by: float) -> float:
        """`a -> b` 的罗盘方位角（`0=北 / 90=东`）：先还原到等距空间再求角，消除图面各向异性偏角。

        `to_metric` 返回北向为正的 `(d_east, d_north)`，故罗盘角为 `atan2(d_east, d_north)`
        （等价于图面公式 `atan2(dx, -dy)`，图面 `+y` 朝南）；两者不能混用，否则恒定偏 90°。
        """
        cx, cy = 0.5 * (float(ax) + float(bx)), 0.5 * (float(ay) + float(by))
        d_east, d_north = self.to_metric(cx, cy, float(bx) - float(ax), float(by) - float(ay))
        if math.hypot(d_east, d_north) < 1e-9:
            return 0.0
        return math.degrees(math.atan2(d_east, d_north)) % 360.0

    def edge_length(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """图面边 `(x0,y0)-(x1,y1)` 的物理长度。

        对角模式保持与历史一致的欧氏 `hypot`（未拿到 `J_grid` 前不改变 A* 边代价）；
        网格模式在中点取雅可比做一次黎曼弧长，避免沿边逐格累加的开销。
        """
        if self._grid is None:
            return math.hypot(float(x1) - float(x0), float(y1) - float(y0))
        # P2：单段边用中点雅可比做一次黎曼弧长 `sqrt(eᵀ G e)`，避免沿边逐格累加的开销。
        mx, my = 0.5 * (float(x0) + float(x1)), 0.5 * (float(y0) + float(y1))
        de, dn = self.to_metric(mx, my, float(x1) - float(x0), float(y1) - float(y0))
        return math.hypot(de, dn)

    def jacobian(self, x: float, y: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """`du_map = J @ [d_east, d_north]` 的 `2x2` 雅可比（对角模式含图面 `+y` 朝南的符号）。"""
        if self._grid is None:
            return ((self.sx, 0.0), (0.0, -self.sy))
        j = self._bilinear_jacobian(x, y)
        # `_bilinear_jacobian` 的列是 `[d_east, d_south]`；公开 `jacobian` 的列是 `[d_east, d_north]`。
        return ((j[0][0], -j[0][1]), (j[1][0], -j[1][1]))

    def _bilinear_jacobian(self, x: float, y: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """在 `J_grid` 上双线性取 2x2；列序 `[d_east, d_south]`，与 `_metric_export` 一致。"""
        grid = self._grid
        if grid is None or self._canvas is None:
            return ((self.sx, 0.0), (0.0, self.sy))
        gh, gw = int(grid.shape[0]), int(grid.shape[1])
        cw, ch = self._canvas
        fx = max(0.0, min(float(gw - 1), float(x) / cw * gw - 0.5))
        fy = max(0.0, min(float(gh - 1), float(y) / ch * gh - 0.5))
        x0, y0 = int(math.floor(fx)), int(math.floor(fy))
        x1, y1 = min(x0 + 1, gw - 1), min(y0 + 1, gh - 1)
        wx, wy = fx - x0, fy - y0
        out = []
        for r in range(2):
            row = []
            for c in range(2):
                v00 = float(grid[y0, x0, r, c])
                v01 = float(grid[y0, x1, r, c])
                v10 = float(grid[y1, x0, r, c])
                v11 = float(grid[y1, x1, r, c])
                row.append((1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11))
            out.append((row[0], row[1]))
        return (out[0], out[1])

    def _bilinear_apply(
        self, x: float, y: float, a: float, b: float, *, inverse: bool,
    ) -> tuple[float, float]:
        """`a,b` 在正向是 `(d_east, d_north)`，反向是 `(dx, dy)`；`J` 内部列序为 `[d_east, d_south]`。"""
        j = self._bilinear_jacobian(x, y)
        j00, j01 = j[0]
        j10, j11 = j[1]
        det = j00 * j11 - j01 * j10
        if abs(det) < 1e-9:
            de, ds = (float(a), -float(b)) if not inverse else (float(a) / self.sx, -float(b) / self.sy)
        elif inverse:
            dx, dy = float(a), float(b)
            de = (j11 * dx - j01 * dy) / det
            ds = (-j10 * dx + j00 * dy) / det
        else:
            de, ds = float(a), -float(b)
        if inverse:
            return (de, -ds)  # ds 为南向正，换成北向正
        return (j00 * de + j01 * ds, j10 * de + j11 * ds)

    def to_dict(self) -> dict[str, float]:
        return {"sx": round(float(self.sx), 4), "sy": round(float(self.sy), 4)}

    def __repr__(self) -> str:  # pragma: no cover - 仅调试输出
        return f"MetricField(sx={self.sx:.4f}, sy={self.sy:.4f})"



def angle_diff_deg(cur: float, target: float) -> float:
    """将目标角与当前角之差归一化到 `[-180, 180)`。"""
    return (float(target) - float(cur) + 180.0) % 360.0 - 180.0


def bearing_deg(ax: float, ay: float, bx: float, by: float, *, metric_field: Any = None) -> float:
    """`a -> b` 的罗盘方位角（`0=北 / 90=东`）；传入 `metric_field` 时先还原到等距空间。"""
    if metric_field is not None:
        return float(metric_field.bearing_deg(ax, ay, bx, by))
    return math.degrees(math.atan2(bx - ax, -(by - ay))) % 360.0

__all__ = ["MetricField"]
