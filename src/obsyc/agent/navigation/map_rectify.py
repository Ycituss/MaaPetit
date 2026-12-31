"""`M` 地图单帧梯形透视拉正、岛屿指纹匹配与玩家覆盖层剔除。

基于实机最小缩放 `M` 图量化标定（`1024x489` 参考视口下 `top_width_ratio=0.896`,
`center_x_ratio=0.473`, 灭点 `VP≈(484, -4244)`）：
- 采用「顶部保宽、底部内缩」单应映射，将梯形体素地面拉正为正交等距平面，
  同时完整保留顶部左右角（如右上圆顶建筑），零有效像素裁切。
- 岛屿指纹结合星球名 slug + 中心帧 64-bit dHash，并支持基于 NCC 的二次匹配，
  防止 OCR 抖动或好友岛重名导致重复建库。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

DEFAULT_TOP_WIDTH_RATIO: float = 0.896
DEFAULT_CENTER_X_RATIO: float = 0.473
DEFAULT_REF_ASPECT: float = 489.0 / 1024.0
_INVALID_SLUG_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]+')
_KEEP_SLUG_RE = re.compile(r"[^\w\u4e00-\u9fff-]+", re.UNICODE)


@dataclass(frozen=True)
class RectifyConfig:
    """梯形透视拉正参数配置。"""

    top_width_ratio: float = DEFAULT_TOP_WIDTH_RATIO
    center_x_ratio: float = DEFAULT_CENTER_X_RATIO
    ref_aspect: float = DEFAULT_REF_ASPECT
    normalize_aspect: bool = True
    source: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_width_ratio": round(float(self.top_width_ratio), 5),
            "center_x_ratio": round(float(self.center_x_ratio), 5),
            "ref_aspect": round(float(self.ref_aspect), 6),
            "normalize_aspect": bool(self.normalize_aspect),
            "source": str(self.source),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RectifyConfig:
        if not isinstance(data, dict):
            return cls()
        return cls(
            top_width_ratio=float(data.get("top_width_ratio", DEFAULT_TOP_WIDTH_RATIO)),
            center_x_ratio=float(data.get("center_x_ratio", DEFAULT_CENTER_X_RATIO)),
            ref_aspect=float(data.get("ref_aspect", DEFAULT_REF_ASPECT)),
            normalize_aspect=bool(data.get("normalize_aspect", True)),
            source=str(data.get("source", "default")),
        )


def _effective_top_ratio(
    w: int,
    h: int,
    top_width_ratio: float,
    *,
    ref_aspect: float = DEFAULT_REF_ASPECT,
    normalize_aspect: bool = True,
) -> float:
    """按画面高宽比 `h/w` 将参考梯形收敛比换算到当前视口，保持同一灭点物理斜率。"""
    r = float(top_width_ratio)
    if r >= 0.9999:
        return 1.0
    r = max(0.65, min(0.999, r))
    if not normalize_aspect or w <= 0 or h <= 0 or ref_aspect <= 1e-4:
        return r
    aspect = float(h) / float(w)
    if abs(aspect - ref_aspect) <= 1e-4:
        return r
    # 同一俯仰角下灭点距顶边距离与宽度成正比：vp_d = ref_aspect * w * r / (1 - r)。
    vp_over_w = ref_aspect * r / max(1e-5, 1.0 - r)
    r_eff = vp_over_w / (vp_over_w + aspect)
    return float(max(0.70, min(0.999, r_eff)))


def build_trapezoid_homography(
    w: int,
    h: int,
    top_width_ratio: float = DEFAULT_TOP_WIDTH_RATIO,
    center_x_ratio: float = DEFAULT_CENTER_X_RATIO,
    *,
    ref_aspect: float = DEFAULT_REF_ASPECT,
    normalize_aspect: bool = True,
) -> Frame:
    """构造 3×3 单应矩阵，将自下而上收敛的梯形地图拉正为正交等距平面。

    采用「顶部保宽、底部内缩」映射（而非顶部外扩），确保全帧四角落入输出画布
    `[0, w-1] x [0, h-1]`，避免右上/左上角边缘地物被裁切，且底/顶体素尺寸趋于一致。
    """
    iw, ih = int(w), int(h)
    if iw < 2 or ih < 2:
        raise ValueError(f"invalid image size for homography: ({iw}, {ih})")
    r_eff = _effective_top_ratio(
        iw, ih, top_width_ratio, ref_aspect=ref_aspect, normalize_aspect=normalize_aspect
    )
    if abs(1.0 - r_eff) < 1e-5:
        return np.eye(3, dtype=np.float64)

    cx = float(max(0.1, min(0.9, center_x_ratio))) * float(iw - 1)
    max_x = float(iw - 1)
    max_y = float(ih - 1)
    dst_bl_x = cx * (1.0 - r_eff)
    dst_br_x = cx + (max_x - cx) * r_eff

    src = np.array(
        [[0.0, 0.0], [max_x, 0.0], [max_x, max_y], [0.0, max_y]],
        dtype=np.float32,
    )
    dst = np.array(
        [[0.0, 0.0], [max_x, 0.0], [dst_br_x, max_y], [dst_bl_x, max_y]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def estimate_trapezoid_from_image(
    bgr: Frame | None,
    *,
    default_config: RectifyConfig | None = None,
    min_lines: int = 6,
) -> RectifyConfig:
    """基于 Hough 倾斜垂直线段拟合 `slope(x) = k*(x - cx)` 估计梯形参数，样本不足回退默认值。"""
    fallback = default_config if default_config is not None else RectifyConfig()
    if bgr is None or getattr(bgr, "ndim", 0) < 2 or bgr.size == 0:
        return fallback
    h, w = bgr.shape[:2]
    if h < 120 or w < 160:
        return fallback

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    edges = cv2.Canny(blur, 45, 130)
    min_len = max(24, int(round(h * 0.09)))
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 360.0,
        threshold=max(24, min_len // 2),
        minLineLength=min_len,
        maxLineGap=max(6, min_len // 5),
    )
    if lines is None or len(lines) < min_lines:
        return fallback

    xs: list[float] = []
    slopes: list[float] = []
    weights: list[float] = []
    for seg in lines[:, 0, :]:
        x1, y1, x2, y2 = (float(v) for v in seg)
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dy = y2 - y1
        if dy < min_len * 0.85:
            continue
        slope = (x2 - x1) / dy  # dx/dy：左侧应为负、右侧应为正
        if abs(slope) > 0.24:
            continue
        xs.append(0.5 * (x1 + x2))
        slopes.append(slope)
        weights.append(math.hypot(x2 - x1, dy))

    if len(xs) < min_lines:
        return fallback
    xa = np.asarray(xs, dtype=np.float64)
    sa = np.asarray(slopes, dtype=np.float64)
    wa = np.asarray(weights, dtype=np.float64)
    if float(xa.max() - xa.min()) < w * 0.28:
        return fallback

    # 两轮加权最小二乘（第二轮剔除残差 > 0.025 的非网格斜边，如装饰物/河湾）。
    keep = np.ones(len(xa), dtype=bool)
    k = b = 0.0
    for _ in range(2):
        if int(np.count_nonzero(keep)) < min_lines:
            return fallback
        xk, sk, wk = xa[keep], sa[keep], wa[keep]
        if float(xk.max() - xk.min()) < w * 0.25:
            return fallback
        design = np.column_stack([xk, np.ones_like(xk)])
        sw = np.sqrt(wk)[:, None]
        coef, _, _, _ = np.linalg.lstsq(design * sw, sk * np.sqrt(wk), rcond=None)
        k, b = float(coef[0]), float(coef[1])
        resid = np.abs(sa - (k * xa + b))
        keep = resid <= 0.025

    if k <= 1e-6:
        return fallback
    cx_ratio = (-b / k) / float(w)
    vp_dist = 1.0 / k
    top_ratio = vp_dist / (vp_dist + float(h))
    if not (0.30 <= cx_ratio <= 0.70 and 0.76 <= top_ratio <= 0.985):
        return fallback

    return RectifyConfig(
        top_width_ratio=float(top_ratio),
        center_x_ratio=float(cx_ratio),
        ref_aspect=float(h) / float(w),
        normalize_aspect=True,
        source="estimated",
    )


def rectify_map_tile(
    bgr: Frame,
    H: Frame,
    *,
    output_size: tuple[int, int] | None = None,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> Frame:
    """用 3×3 单应矩阵拉正单帧地图图像。"""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        raise ValueError("bgr must be non-empty")
    h, w = bgr.shape[:2]
    ow, oh = (w, h) if output_size is None else (int(output_size[0]), int(output_size[1]))
    h_mat = np.asarray(H, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"H must be (3, 3), got {h_mat.shape}")
    if np.allclose(h_mat, np.eye(3), atol=1e-7) and (ow, oh) == (w, h):
        return bgr.copy()
    return cv2.warpPerspective(bgr, h_mat, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border_mode)


def build_rectify_valid_mask(
    w: int,
    h: int,
    H: Frame,
    *,
    erode_px: int = 2,
) -> Frame:
    """返回拉正画布中来源于原始图像内部的有效区域掩膜（`uint8`, `0/255`）。"""
    ones = np.full((int(h), int(w)), 255, dtype=np.uint8)
    warped = cv2.warpPerspective(
        ones, np.asarray(H, dtype=np.float64), (int(w), int(h)),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    )
    if erode_px > 0:
        k = 2 * int(erode_px) + 1
        warped = cv2.erode(warped, np.ones((k, k), dtype=np.uint8))
    return warped


def transform_points(pts: Sequence[tuple[float, float]] | Frame, H: Frame) -> Frame:
    """用 3×3 单应矩阵批量变换 2D 点集，返回 `float64` `(N, 2)` 数组。"""
    h_mat = np.asarray(H, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"H must be (3, 3), got {h_mat.shape}")
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 2:
            raise ValueError(f"1D point must have length 2, got {arr.shape}")
        arr = arr.reshape(1, 2)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"pts must have shape (N, 2), got {arr.shape}")
    out = cv2.perspectiveTransform(arr.reshape(-1, 1, 2), h_mat)
    return out.reshape(-1, 2).astype(np.float64)


# 16:9 M 图视口条带（1120×398）的宽高比。21:9 自然比例条带在 1px=1 参考像素下同高但更宽，
# 若按整条宽度取 72% 会让中心指纹随显示器比例漂移；按高度封顶宽高比后两种比例裁到同一物理区域。
_STRIP_CENTER_MAX_ASPECT = 1120.0 / 398.0


def _crop_center_gray(
    bgr: Frame, *, crop_ratio: float = 0.72, max_aspect: float | None = None,
) -> Frame:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    r = max(0.3, min(1.0, float(crop_ratio)))
    cw, ch = max(8, int(round(w * r))), max(8, int(round(h * r)))
    if max_aspect is not None and ch > 0:
        cw = min(cw, max(8, int(round(ch * float(max_aspect)))))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return gray[y0 : y0 + ch, x0 : x0 + cw]


def slugify_planet_name(planet_name: str | None) -> str:
    """将 OCR 星球名规范化为安全跨平台目录前缀（保留中文/字母/数字）。"""
    raw = str(planet_name or "").strip().lower()
    cleaned = _INVALID_SLUG_RE.sub("-", raw)
    cleaned = _KEEP_SLUG_RE.sub("", cleaned).strip("-_")
    return cleaned[:24] if cleaned else "island"


def compute_center_dhash(bgr: Frame, *, hash_size: int = 8) -> str:
    """计算图像中心区域的水平差分哈希（默认 64-bit / 16 位十六进制）。"""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        raise ValueError("bgr must be non-empty")
    hs = max(4, int(hash_size))
    center = _crop_center_gray(bgr, crop_ratio=0.72, max_aspect=_STRIP_CENTER_MAX_ASPECT)
    small = cv2.resize(center, (hs + 1, hs), interpolation=cv2.INTER_AREA)
    diff = (small[:, 1:] > small[:, :-1]).reshape(-1)
    bits = 0
    for bit in diff:
        bits = (bits << 1) | int(bool(bit))
    hex_len = (hs * hs + 3) // 4
    return f"{bits:0{hex_len}x}"


def _dhash_hamming(a: str, b: str) -> int | None:
    if not a or not b or len(a) != len(b):
        return None
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return None


def build_island_id(planet_name: str | None, center_bgr: Frame, *, hash_prefix_len: int = 8) -> str:
    """生成稳定岛屿指纹 ID：`slug(planet_name) + "_" + center_dhash_prefix`。"""
    slug = slugify_planet_name(planet_name)
    dhash = compute_center_dhash(center_bgr)
    plen = max(4, min(len(dhash), int(hash_prefix_len)))
    return f"{slug}_{dhash[:plen]}"


def _decode_gray_image(path: Path) -> Frame | None:
    if not path.is_file():
        return None
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error):
        return None


from obsyc.agent.img_types import Frame
from ._panorama_reg import _highpass_map_feature


def _compute_thumb_ncc(query_gray: Frame, ref_gray: Frame) -> float:
    qh, qw = query_gray.shape[:2]
    rh, rw = ref_gray.shape[:2]
    if min(qh, qw, rh, rw) < 8:
        return -1.0
    tw, th = 160, 96
    q_s = cv2.resize(query_gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    r_s = cv2.resize(ref_gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    best = -1.0
    if float(np.std(q_s)) >= 1.0 and float(np.std(r_s)) >= 1.0:
        val = float(cv2.matchTemplate(r_s, q_s, cv2.TM_CCOEFF_NORMED)[0, 0])
        if math.isfinite(val):
            best = max(best, val)
    # 同步评估去暗角对数高通 NCC，消除实机 ~4.8× 径向暗角差异拉低相关度。
    q_hp = _highpass_map_feature(q_s, as_uint8=False)
    r_hp = _highpass_map_feature(r_s, as_uint8=False)
    if float(np.std(q_hp)) >= 0.12 and float(np.std(r_hp)) >= 0.12:
        val_hp = float(cv2.matchTemplate(r_hp, q_hp, cv2.TM_CCOEFF_NORMED)[0, 0])
        if math.isfinite(val_hp):
            best = max(best, val_hp)
    return best


def _slide_ncc_with_angles(
    pano_img: Frame, query_img: Frame, *, angles_deg: tuple[float, ...] = (0.0,),
) -> float:
    ph, pw = pano_img.shape[:2]
    qh, qw = query_img.shape[:2]
    if qh > ph or qw > pw or min(qh, qw) < 8:
        return -1.0
    best = -1.0
    for ang in angles_deg:
        if abs(ang) < 1e-4:
            tpl = query_img
        else:
            m_rot = cv2.getRotationMatrix2D((qw * 0.5, qh * 0.5), float(-ang), 1.0)
            rot = cv2.warpAffine(query_img, m_rot, (qw, qh), flags=cv2.INTER_LINEAR)
            px = max(2, int(math.ceil(qh * 0.5 * abs(math.sin(math.radians(ang))))))
            py = max(2, int(math.ceil(qw * 0.5 * abs(math.sin(math.radians(ang))))))
            if (qw - 2 * px) < 12 or (qh - 2 * py) < 12:
                continue
            tpl = rot[py : qh - py, px : qw - px]
        if tpl.shape[0] > ph or tpl.shape[1] > pw or float(np.std(tpl)) < 0.08:
            continue
        res = cv2.matchTemplate(pano_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, _ = cv2.minMaxLoc(np.where(np.isfinite(res), res, -1.0))
        if math.isfinite(float(mv)):
            best = max(best, float(mv))
    return best


def _compute_pano_template_ncc(
    query_center: Frame,
    pano_gray: Frame,
    *,
    tile_wh: tuple[int, int] | None = None,
    try_small_angles: bool = True,
) -> float:
    """在已存全景图上执行去暗角高通滑窗匹配（兼容缩略图尺度还原与球面 `±6°` 小角度）。"""
    ph, pw = pano_gray.shape[:2]
    qh, qw = query_center.shape[:2]
    if min(ph, pw, qh, qw) < 16:
        return -1.0
    exp_w, exp_h = (qw, qh)
    if tile_wh is not None and tile_wh[0] > 0 and tile_wh[1] > 0:
        # 传入 center_thumb (160x96) 时还原为 tile 中心 72% 的真实全景像素尺度。
        tw_c = max(16, int(round(tile_wh[0] * 0.72)))
        th_c = max(16, int(round(tile_wh[1] * 0.72)))
        if qw < tw_c * 0.5 or qh < th_c * 0.5:
            exp_w, exp_h = tw_c, th_c
    if exp_h > ph or exp_w > pw:
        return _compute_thumb_ncc(query_center, _crop_center_gray(pano_gray, crop_ratio=0.72))

    scale = min(1.0, 320.0 / float(max(pw, ph)))
    p_s = cv2.resize(pano_gray, (max(16, int(pw * scale)), max(16, int(ph * scale))), interpolation=cv2.INTER_AREA)
    q_s = cv2.resize(query_center, (max(12, int(exp_w * scale)), max(12, int(exp_h * scale))), interpolation=cv2.INTER_AREA)
    if q_s.shape[0] > p_s.shape[0] or q_s.shape[1] > p_s.shape[1]:
        return _compute_thumb_ncc(query_center, pano_gray)

    angles = (-6.0, 0.0, 6.0) if (try_small_angles and min(q_s.shape[:2]) >= 28) else (0.0,)
    best = -1.0
    p_hp = _highpass_map_feature(p_s, as_uint8=False)
    q_hp = _highpass_map_feature(q_s, as_uint8=False)
    if float(np.std(p_hp)) >= 0.12 and float(np.std(q_hp)) >= 0.12:
        best = max(best, _slide_ncc_with_angles(p_hp, q_hp, angles_deg=angles))
    if float(np.std(p_s)) >= 1.0 and float(np.std(q_s)) >= 1.0:
        best = max(best, _slide_ncc_with_angles(p_s.astype(np.float32), q_s.astype(np.float32), angles_deg=(0.0,)))
    return best


def same_planet_name(a: str | None, b: str | None) -> bool:
    """判断两个 OCR 星球名是否指同一颗星球（容忍 OCR 抖动，不容忍跨星球）。

    为什么不能只比全等：同一颗星可能被读成「星布小岛」/「星布小島OCR抖动」；
    为什么不能只靠相似度：不同星球的地图都是「海+绿岛」，NCC 会误命中，
    而「梨子星」与「星海星」的字面相似度（0.33）落在噪声区。用前缀 2 字做硬闸最稳。
    """
    sa, sb = slugify_planet_name(a), slugify_planet_name(b)
    if sa in ("", "home", "island") or sb in ("", "home", "island"):
        return True
    if sa == sb:
        return True
    return len(sa) >= 2 and len(sb) >= 2 and sa[:2] == sb[:2]


def match_existing_island_id(
    cache_root: Path | str,
    planet_name: str | None,
    center_bgr: Frame,
    *,
    ncc_thresh: float = 0.58,
    unique_same_name_thresh: float = 0.42,
    dhash_max_hamming: int = 8,
) -> str | None:
    """在 `cache_root` 已存岛屿中匹配当前岛（去暗角高通同时比对 `center_thumb` 与 `pano_rect`）。

    若星球名非空且非 `home`/`island`、缓存中恰有唯一同名目录且高通 NCC >= `unique_same_name_thresh`
    （例如上次仅拼出残图），直接复用该目录 ID 覆盖升级，避免分裂出重复岛屿目录。
    """
    root = Path(cache_root)
    if not root.is_dir() or center_bgr is None or getattr(center_bgr, "size", 0) == 0:
        return None
    target_slug = slugify_planet_name(planet_name)
    has_distinct_name = bool(str(planet_name or "").strip()) and target_slug not in ("", "home", "island")
    query_dhash = compute_center_dhash(center_bgr)
    query_center = _crop_center_gray(center_bgr, crop_ratio=0.72, max_aspect=_STRIP_CENTER_MAX_ASPECT)

    best_id: str | None = None
    best_rank: float = -1.0
    dhash_fallback: tuple[int, str] | None = None
    same_name_entries: list[tuple[str, float]] = []

    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        meta_path = entry / "pano_meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        if str(meta.get("map_source") or "").strip().lower() == "game_cache":
            continue
        same_name = slugify_planet_name(meta.get("planet_name")) == target_slug
        # 星球名有效时它是硬约束（按前缀 2 字比，容忍 OCR 抖动）：
        # 软化成 +0.02 权重会把星海星的数据直接写进梨子星目录
        # （meta.planet_name 变了、目录名没变）。每个星球是独立地图，跨星球永远不该合并。
        if has_distinct_name and not same_planet_name(meta.get("planet_name"), planet_name):
            continue

        ncc = -1.0
        thumb = _decode_gray_image(entry / "center_thumb.png")
        if thumb is not None:
            ncc = max(ncc, _compute_thumb_ncc(query_center, thumb))
        pano_g = _decode_gray_image(entry / "pano_rect.png")
        if pano_g is not None:
            tw_m, th_m = int(meta.get("tile_w", 0) or 0), int(meta.get("tile_h", 0) or 0)
            t_wh = (tw_m, th_m) if (tw_m > 0 and th_m > 0) else None
            ncc = max(ncc, _compute_pano_template_ncc(query_center, pano_g, tile_wh=t_wh))

        if same_name:
            same_name_entries.append((entry.name, ncc))

        if ncc >= float(ncc_thresh):
            rank = ncc
            if rank > best_rank:
                best_rank = rank
                best_id = entry.name
            continue

        # 仅有 meta 无缩略图/底图（或极端光照变化）时，仅允许同名且低汉明距离兜底。
        if same_name and ncc < 0.0:
            hd = _dhash_hamming(query_dhash, str(meta.get("center_dhash", "")))
            if hd is not None and hd <= int(dhash_max_hamming):
                if dhash_fallback is None or hd < dhash_fallback[0]:
                    dhash_fallback = (hd, entry.name)

    if best_id is not None:
        return best_id
    if has_distinct_name and len(same_name_entries) == 1 and same_name_entries[0][1] >= float(unique_same_name_thresh):
        return same_name_entries[0][0]
    return dhash_fallback[1] if dhash_fallback is not None else None


def _pose_field(pose: Any, key: str, default: Any = None) -> Any:
    if isinstance(pose, dict):
        return pose.get(key, default)
    return getattr(pose, key, default)


def build_player_overlay_mask(
    bgr: Frame,
    pose: Any | None,
    *,
    pad_px: int = 4,
) -> Frame:
    """生成覆盖玩家亮橙三角、3D 小人与头顶名字框的 `uint8` (`0/255`) 掩膜。"""
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if pose is None:
        return mask

    pad = max(1, int(pad_px))
    area = float(_pose_field(pose, "area", 0.0) or 0.0)
    sq = max(8.0, math.sqrt(max(area, 64.0)))
    arrow_xy = _pose_field(pose, "arrow_xy", None)
    bbox = _pose_field(pose, "bbox", None)
    name_roi = _pose_field(pose, "name_roi", None)

    def _fill(x0: float, y0: float, x1: float, y1: float) -> None:
        ix0 = max(0, min(w, int(math.floor(x0))))
        iy0 = max(0, min(h, int(math.floor(y0))))
        ix1 = max(0, min(w, int(math.ceil(x1))))
        iy1 = max(0, min(h, int(math.ceil(y1))))
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = 255

    if bbox is not None and len(bbox) == 4:
        bx, by, bw, bh = (float(v) for v in bbox)
        _fill(bx - pad, by - pad, bx + bw + pad, by + bh + pad)
        cx, cy = bx + bw * 0.5, by + bh * 0.5
    elif arrow_xy is not None and len(arrow_xy) == 2:
        cx, cy = float(arrow_xy[0]), float(arrow_xy[1])
        _fill(cx - sq - pad, cy - sq * 0.7 - pad, cx + sq + pad, cy + sq * 0.7 + pad)
    else:
        return mask

    # 3D 小人位于亮橙三角正上方（#102 实测 dy_center≈0.821*sqrt(area), 身高≈1.32*sqrt(area)）。
    _fill(cx - sq * 0.95 - pad, cy - sq * 1.85 - pad, cx + sq * 0.95 + pad, cy + sq * 0.35 + pad)

    if name_roi is not None and len(name_roi) == 4:
        nx, ny, nw, nh = (float(v) for v in name_roi)
        _fill(nx - pad, ny - pad, nx + nw + pad, ny + nh + pad)
    return mask


def mask_player_overlay(
    bgr: Frame,
    pose: Any | None,
    *,
    pad_px: int = 4,
    inpaint_radius: int = 5,
) -> Frame:
    """剔除玩家自身小人、橙三角与头顶名字框并以周围地形平滑补洞，防止树检测误报。"""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        raise ValueError("bgr must be non-empty")
    out = bgr.copy()
    mask = build_player_overlay_mask(out, pose, pad_px=pad_px)
    if not np.any(mask):
        return out
    return cv2.inpaint(out, mask, max(1, int(inpaint_radius)), cv2.INPAINT_TELEA)



def load_homography(meta: dict[str, Any], sw: int, sh: int) -> Frame:
    """从 pano_meta.json 还原 3×3 单应性矩阵；缺失时按 rectify 配置重建梯形单应矩阵。"""
    raw_h = meta.get("H_rect")
    if isinstance(raw_h, list) and len(raw_h) == 3:
        arr = np.asarray(raw_h, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            return arr
    cfg = RectifyConfig.from_dict(meta.get("rectify"))
    return build_trapezoid_homography(
        sw, sh, cfg.top_width_ratio, cfg.center_x_ratio,
        ref_aspect=cfg.ref_aspect, normalize_aspect=cfg.normalize_aspect,
    )

__all__ = [
    "DEFAULT_CENTER_X_RATIO",
    "DEFAULT_REF_ASPECT",
    "DEFAULT_TOP_WIDTH_RATIO",
    "RectifyConfig",
    "build_island_id",
    "build_player_overlay_mask",
    "build_rectify_valid_mask",
    "build_trapezoid_homography",
    "compute_center_dhash",
    "estimate_trapezoid_from_image",
    "mask_player_overlay",
    "load_homography",
    "match_existing_island_id",
    "rectify_map_tile",
    "slugify_planet_name",
    "transform_points",
]
