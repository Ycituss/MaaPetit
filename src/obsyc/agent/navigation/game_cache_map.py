"""把游戏缓存（B）附加到平面 M 图（A）上，提供确定的世界栅格与米制尺度。

为什么不做成独立底图：BTID/NVDB 只有地形/导航，没有树木与可识别地标；单独用它
替换截图底图会让砍树识别失去目标。这里保留 A 的图像，只把 B 的 208×144、0.6m
世界栅格写进 meta，用于速度换算、地形校验和后续 A* 的精确不可通行区。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from obsyc.agent.img_types import F32Array, Frame, MaskBool
from obsyc.agent.task_control import TaskStopped
from .flat_map import (
    ChunkGrid, FlatMapBundle, _MAX_CHUNK_PERIOD_PX, _fit_axis_lattice,
    materialize_lattice_lines, rectify_to_square_chunks,
)
from .game_cache import (
    BtidLayerMask, GameCacheSet, GameCacheWorld, WorldGrid, default_game_cache_root,
    discover_game_cache,
)
from .models import GameWindowClosed

_WORLD_CHUNK_SIZE = 16
_DEFAULT_SCENE = 2
_SUBMERGED_WATERFALL_BED_M = -0.35
_RIVERBANK_LIP_MAX_HEIGHT_M = 0.30
_RIVERBANK_LIP_MIN_COVERAGE = 0.75
_CACHE_TAG_ISLAND_RE = re.compile(r"^cache_([0-9a-f]{8})_")
_UID_SEGMENT_RE = re.compile(r"Uid_\d+", re.IGNORECASE)
_ABS_PATH_PREFIX_PAT = r"""(?:[A-Za-z]:[\\/]|\\\\[^\\/\s\r\n]+[\\/]|/(?:Users|home|var|tmp|mnt|opt|root)/)"""
_QUOTED_ABS_PATH_RE = re.compile(
    r"""(?P<q>['"])(?P<path>(?:[A-Za-z]:[\\/]|\\\\[^\\/\r\n]+[\\/]|/(?:Users|home|var|tmp|mnt|opt|root)/)[^'"<>|\r\n]+)(?P=q)"""
)
_UNQUOTED_ABS_PATH_RE = re.compile(
    rf"""{_ABS_PATH_PREFIX_PAT}(?:[^'"<>|;,\r\n：:]|:(?=[\\/])|[;,](?!\s*{_ABS_PATH_PREFIX_PAT}))+"""
)
_SAFE_FILE_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")
_USER_HOME_PARENT_DIRS = frozenset({"users", "home"})


@dataclass(frozen=True, slots=True)
class CacheWaterMasks:
    """基于本地只读 BTID + NVDB 缓存推导的内陆水体与河岸低覆盖崖唇禁行掩码。"""

    inland_water: MaskBool
    riverbank_lip_blocked: MaskBool
    blocked: MaskBool


class AmbiguousGameCacheAccountError(ValueError):
    """本地存在多个游戏账号缓存目录且未能确定当前活跃账号 UID 时抛出（消息严禁包含原始 UID）。"""


def _split_unbalanced_closing_brackets(raw_path: str) -> tuple[str, str]:
    """仅当末尾括号位于最终文件名之后（后续无路径分隔符且紧跟结尾或空白/标点）时截断外围说明括号。

    路径内部合法字符（如 `(x86)`、`[Work]`、`{guid}`、`（1）` 乃至未配对 `]`/`)` 目录名）全部保留参与脱敏，
    杜绝中途截断导致后段路径泄露。
    """
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "）": "（"}
    for idx, ch in enumerate(raw_path):
        rest = raw_path[idx + 1 :]
        has_later_sep = ("\\" in rest) or ("/" in rest)
        if ch == "（" and not has_later_sep:
            # 路径末段之后出现全角中文说明（如 `Uid_123（权限不足）`），在 `（` 处截断保留中文说明。
            return raw_path[:idx], raw_path[idx:]
        if ch in ("(", "[", "（"):
            stack.append(ch)
        elif ch in pairs:
            if stack and stack[-1] == pairs[ch]:
                stack.pop()
            elif not has_later_sep and (not rest or (not rest[0].isalnum())):
                return raw_path[:idx], raw_path[idx:]
    return raw_path, ""


def _mask_single_path(raw_path: str, *, allow_trailing_prose: bool = False) -> str:
    trailing_tail = ""
    if allow_trailing_prose:
        raw_path, trailing_tail = _split_unbalanced_closing_brackets(raw_path)
    rstripped_ws = raw_path.rstrip(" \t")
    trailing_ws = raw_path[len(rstripped_ws):]
    cleaned = rstripped_ws.rstrip("\\/")
    parts = [p for p in re.split(r"[\\/]+", cleaned) if p]
    if not parts:
        return f"<path>{trailing_ws}{trailing_tail}"
    last = parts[-1]
    if len(parts) >= 2 and parts[-2].strip().lower() in _USER_HOME_PARENT_DIRS:
        return f"<path>{trailing_ws}{trailing_tail}"
    suffix = ""
    if allow_trailing_prose:
        stripped = last.strip()
        if " " in stripped:
            head, tail_rest = stripped.split(" ", 1)
            head_core = head.rstrip(",;")
            head_punct = head[len(head_core):]
            if head_core and _SAFE_FILE_EXT_RE.search(head_core):
                last = head_core
                suffix = f"{head_punct} {tail_rest}"
            elif _SAFE_FILE_EXT_RE.search(stripped.rstrip(",;")):
                last = stripped
            else:
                non_ascii_idx = next((i for i, ch in enumerate(stripped) if ord(ch) > 127), -1)
                if non_ascii_idx > 0:
                    suffix = stripped[non_ascii_idx:]
                return f"<path>{suffix}{trailing_ws}{trailing_tail}"
    last = _UID_SEGMENT_RE.sub("Uid_<redacted>", last.strip())
    return (
        f"<path>/{last}{suffix}{trailing_ws}{trailing_tail}"
        if last
        else f"<path>{suffix}{trailing_ws}{trailing_tail}"
    )


def redact_sensitive_path_text(value: object) -> str:
    """对日志或报错中的本地绝对路径（含空格、引号与合法特殊字符）与 `Uid_<digits>` 脱敏，保证永不抛错。"""
    try:
        if isinstance(value, Path):
            return _mask_single_path(str(value), allow_trailing_prose=False)
        text = str(value or "")
        if not text:
            return ""
        masked = _QUOTED_ABS_PATH_RE.sub(
            lambda m: f"{m.group('q')}{_mask_single_path(m.group('path'), allow_trailing_prose=False)}{m.group('q')}",
            text,
        )
        masked = _UNQUOTED_ABS_PATH_RE.sub(
            lambda m: _mask_single_path(m.group(0), allow_trailing_prose=True),
            masked,
        )
        return _UID_SEGMENT_RE.sub("Uid_<redacted>", masked)
    except Exception:
        return "<redacted>"


def is_synthetic_cache_pano(meta: Mapping[str, Any] | None) -> bool:
    """判断本地岛屿目录落盘的 `pano.png` 是否仅为纯缓存合成预览图（不可作为真实拼接底图做视觉配准）。"""
    if not isinstance(meta, Mapping):
        return False
    return str(meta.get("map_source") or "").strip().lower() == "game_cache"


def _normalize_uid_digits(raw: object) -> str:
    text = str(raw or "").strip()
    if text.startswith("CN:"):
        text = text[3:].strip()
    if 6 <= len(text) <= 32 and text.isascii() and text.isdigit():
        return text
    return ""


def account_cache_tag(uid: str) -> str:
    """将游戏账号 UID 转为不可逆 8 位短哈希标识，用于多账号缓存隔离且避免在 ID/日志中暴露原始 UID。"""
    clean = _normalize_uid_digits(uid)
    if not clean:
        return ""
    return hashlib.sha256(f"obsyc-cache-uid:{clean}".encode("utf-8")).hexdigest()[:8]


def make_cache_island_id(prefix: str, uid: str = "") -> str:
    """构造带账号隔离维度的纯缓存岛屿标识（无原始 UID 明文）。"""
    tag = account_cache_tag(uid)
    clean_prefix = str(prefix or "game_cache").strip()
    return f"cache_{tag}_{clean_prefix}" if tag else f"cache_{clean_prefix}"


def extract_cache_account_tag(meta: Mapping[str, Any] | None, *, island_id: str = "") -> str:
    """从缓存元数据或 `cache_<8hex>_...` 标识提取账号隔离哈希标签（无原始 UID 输出）。"""
    if isinstance(meta, Mapping):
        direct_tag = str(meta.get("account_tag") or "").strip().lower()
        if len(direct_tag) == 8 and all(ch in "0123456789abcdef" for ch in direct_tag):
            return direct_tag
        for section_key in ("game_cache", "world_grid"):
            sec = meta.get(section_key)
            if not isinstance(sec, Mapping):
                continue
            sec_tag = str(sec.get("account_tag") or "").strip().lower()
            if len(sec_tag) == 8 and all(ch in "0123456789abcdef" for ch in sec_tag):
                return sec_tag
            sec_uid = _normalize_uid_digits(sec.get("uid"))
            if sec_uid:
                return account_cache_tag(sec_uid)
    m = _CACHE_TAG_ISLAND_RE.match(str(island_id or "").strip().lower())
    if m is not None:
        return str(m.group(1))
    return ""


def _discover_distinct_cache_uids(
    probe_root: Path | str | None,
    *,
    fallback_default: bool,
) -> set[str]:
    """扫描缓存目录内的有效账号 UID 集合；若旧记录目录已失效且未显式指定根目录，则回退探测默认游戏缓存目录。"""
    def _scan(root_path: Path | str) -> set[str]:
        sets = discover_game_cache(root_path)
        return {s.uid for s in sets if s.uid and s.nav_path is not None and s.btid_paths}

    if probe_root is None:
        return _scan(default_game_cache_root())
    uids = _scan(probe_root)
    if not uids and fallback_default:
        default_root = default_game_cache_root()
        if str(default_root) != str(probe_root):
            uids = _scan(default_root)
    return uids


def check_existing_cache_account(
    meta: Mapping[str, Any] | None,
    *,
    island_id: str = "",
    active_uid: str = "",
    cache_root: Path | str | None = None,
) -> Literal["ok", "account_cache_mismatch", "ambiguous_account_cache"]:
    """校验已有本地岛屿缓存与当前活跃账号 UID 的归属一致性，杜绝跨账号静默复用。"""
    cached_tag = extract_cache_account_tag(meta, island_id=island_id)
    active_tag = account_cache_tag(active_uid)
    gc = meta.get("game_cache") if isinstance(meta, Mapping) else None
    has_game_cache_ref = isinstance(gc, Mapping) or (
        isinstance(meta, Mapping) and str(meta.get("map_source") or "") in ("game_cache", "flat_cache")
    )
    if cached_tag:
        if active_tag:
            return "ok" if cached_tag == active_tag else "account_cache_mismatch"
        probe_root: Path | str | None = cache_root
        fallback_default = cache_root is None
        if probe_root is None and isinstance(gc, Mapping) and gc.get("root"):
            probe_root = str(gc.get("root"))
        try:
            distinct_uids = _discover_distinct_cache_uids(probe_root, fallback_default=fallback_default)
            if len(distinct_uids) > 1:
                return "ambiguous_account_cache"
            if len(distinct_uids) == 1:
                only_tag = account_cache_tag(next(iter(distinct_uids)))
                if only_tag and only_tag != cached_tag:
                    return "account_cache_mismatch"
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            pass
        return "ok"
    if has_game_cache_ref and not active_tag:
        probe_root = cache_root
        fallback_default = cache_root is None
        if probe_root is None and isinstance(gc, Mapping) and gc.get("root"):
            probe_root = str(gc.get("root"))
        try:
            distinct_uids = _discover_distinct_cache_uids(probe_root, fallback_default=fallback_default)
            if len(distinct_uids) > 1:
                return "ambiguous_account_cache"
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            pass
    return "ok"


def resolve_active_cache_uid(
    runtime: Any = None,
    *,
    root: Path | None = None,
    explicit_uid: str = "",
) -> str:
    """按「显式参数 -> 实时右下角 HUD OCR -> account_state.json 当前账号」解析当前活跃账号 UID。

    绝不向日志输出原始 UID；若无可用来源则返回空字符串；控制流停止异常（`TaskStopped`）显式向上传播。
    """
    direct = _normalize_uid_digits(explicit_uid)
    if direct:
        return direct
    if runtime is not None and bool(getattr(runtime, "stopped", False)):
        raise TaskStopped("stopped")
    if runtime is not None and callable(getattr(runtime, "ocr", None)) and callable(getattr(runtime, "capture", None)):
        try:
            from obsyc.agent.stats_accounts import detect_account_key

            detected = detect_account_key(runtime, root=root)
            uid_ocr = _normalize_uid_digits(detected)
            if uid_ocr:
                return uid_ocr
        except (TaskStopped, GameWindowClosed):
            raise
        except Exception:
            pass
    try:
        from obsyc.agent.account_state import load_account_state

        state = load_account_state(root)
        uid_state = _normalize_uid_digits(state.get("current_uid"))
        if uid_state:
            return uid_state
    except (TaskStopped, GameWindowClosed):
        raise
    except Exception:
        pass
    return ""


def _extract_layer_bool_mask(
    layers: Mapping[str, BtidLayerMask | NDArray[np.bool_]],
    name: str,
    shape: tuple[int, int],
) -> MaskBool:
    raw = layers.get(name)
    if raw is None:
        return np.zeros(shape, dtype=np.bool_)
    mask = raw.mask if isinstance(raw, BtidLayerMask) else np.asarray(raw, dtype=np.bool_)
    if mask.shape != shape:
        return np.zeros(shape, dtype=np.bool_)
    return np.asarray(mask, dtype=np.bool_)


def compute_btid_inland_water_mask(
    layers: Mapping[str, BtidLayerMask | NDArray[np.bool_]],
    grid_shape: tuple[int, int],
    *,
    heights: F32Array | None = None,
    coverage: F32Array | None = None,
    lip_height_max_m: float = _RIVERBANK_LIP_MAX_HEIGHT_M,
    lip_min_coverage: float = _RIVERBANK_LIP_MIN_COVERAGE,
    submerged_bed_max_m: float = _SUBMERGED_WATERFALL_BED_M,
) -> CacheWaterMasks:
    """从 BTID `RiverBank`/`OpenArea`/`Fishing` 泛洪提取真实内陆水体与低覆盖河岸崖唇。

    Unity 烘焙的 NVDB 不会把内陆河道与池塘抠空（`flags` 仍保持 `1`/`8` 且存在有限高度），
    因此不能仅在 `~walkable` 空洞中查找水体；改为从画布四边对 `RiverBank` 做 4-邻域泛洪，
    将被 `RiverBank` 围合且非 `OpenArea`/非海岸线的区域与 `Fishing` 刷鱼点统一判为内陆水，
    绝不把普通非 `OpenArea` 广场或二层高台误标为不可走。
    """
    gh, gw = int(grid_shape[0]), int(grid_shape[1])
    shape = (gh, gw)
    if gh <= 0 or gw <= 0:
        empty = np.zeros((0, 0), dtype=np.bool_)
        return CacheWaterMasks(inland_water=empty, riverbank_lip_blocked=empty, blocked=empty)

    river_bank = _extract_layer_bool_mask(layers, "RiverBank", shape)
    open_area = _extract_layer_bool_mask(layers, "OpenArea", shape)
    fishing = _extract_layer_bool_mask(layers, "Fishing", shape)
    beach = _extract_layer_bool_mask(layers, "Beach", shape)
    catching = _extract_layer_bool_mask(layers, "SeaCatchingArea", shape)
    not_coast = ~(beach | catching)

    if np.any(river_bank):
        padded = np.ones((gh + 2, gw + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = np.where(river_bank, 0, 1).astype(np.uint8)
        # 4-邻域从外围填成 2，RiverBank 自身保持 0，被 RiverBank 封闭围合的内部空洞保持 1。
        cv2.floodFill(
            padded,
            np.zeros((gh + 4, gw + 4), dtype=np.uint8),
            (0, 0),
            (2,),
            loDiff=(0,),
            upDiff=(0,),
            flags=4,
        )
        enclosed_by_rb = padded[1:-1, 1:-1] == 1
    else:
        enclosed_by_rb = np.zeros(shape, dtype=np.bool_)

    inland_water: MaskBool = (enclosed_by_rb & (~open_area) & not_coast) | fishing

    h_arr = np.asarray(heights, dtype=np.float32) if heights is not None else None
    cov_arr = np.asarray(coverage, dtype=np.float32) if coverage is not None else None

    if h_arr is not None and h_arr.shape == shape and np.any(inland_water):
        # 将紧邻内陆水体的瀑布跌水深潭（NVDB y <= -0.35 m）一并纳入内陆水掩码。
        submerged = np.isfinite(h_arr) & (h_arr <= float(submerged_bed_max_m)) & not_coast & (~inland_water)
        if np.any(submerged):
            cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            water_adj = cv2.dilate(inland_water.astype(np.uint8), cross) > 0
            n_cc, lbl_cc = cv2.connectedComponents(submerged.astype(np.uint8), connectivity=4)
            for cc_id in range(1, n_cc):
                cm = lbl_cc == cc_id
                if np.any(cm & water_adj):
                    inland_water = inland_water | cm

    if h_arr is not None and cov_arr is not None and h_arr.shape == shape and cov_arr.shape == shape:
        riverbank_lip_blocked: MaskBool = (
            river_bank
            & (~open_area)
            & (~inland_water)
            & np.isfinite(h_arr)
            & (h_arr < float(lip_height_max_m))
            & (cov_arr < float(lip_min_coverage))
        )
    else:
        riverbank_lip_blocked = np.zeros(shape, dtype=np.bool_)

    blocked: MaskBool = inland_water | riverbank_lip_blocked
    return CacheWaterMasks(
        inland_water=inland_water,
        riverbank_lip_blocked=riverbank_lip_blocked,
        blocked=blocked,
    )


def _nav_mtime_ns(cache_set: GameCacheSet) -> int:
    if cache_set.nav_path is None:
        return 0
    try:
        return int(cache_set.nav_path.stat().st_mtime_ns)
    except OSError:
        return 0


def select_cache_set(
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
    strict_multi_account: bool = True,
) -> GameCacheSet | None:
    """按显式 uid/scene/map 或“最新 navmesh 修改时间 + 图层完整度 + 文件体积”选一个缓存集。

    多账号隔离规则：
    - 传入 `uid` 时严格只匹配该账号目录，绝不跨账号回退；
    - 未传 `uid` 且 `strict_multi_account=True`、本地存在多个不同账号目录时抛出
      `AmbiguousGameCacheAccountError`，阻止把旧账号地图误用于当前账号；
    - 同一账号内优先按 `_nav_mtime_ns` 选择最新活跃岛屿，不再被旧存档多出的历史图层抢占。
    """
    sets = discover_game_cache(default_game_cache_root() if root is None else root)
    candidates = [s for s in sets if s.nav_path is not None and s.btid_paths]
    clean_uid = _normalize_uid_digits(uid) if uid else ""
    if uid:
        target_uid = clean_uid or str(uid).strip()
        candidates = [s for s in candidates if s.uid == target_uid]
    if scene is not None:
        candidates = [s for s in candidates if s.scene == int(scene)]
    if map_id is not None:
        candidates = [s for s in candidates if s.map_id == int(map_id)]
    if not candidates:
        return None
    if not uid and strict_multi_account:
        distinct_uids = {s.uid for s in candidates if s.uid}
        if len(distinct_uids) > 1:
            raise AmbiguousGameCacheAccountError(
                "检测到多个本地游戏账号缓存但无法确定当前活跃账号，请先触发账号识别或显式指定账号。"
            )
    return max(
        candidates,
        key=lambda s: (_nav_mtime_ns(s), len(s.btid_paths), s.summarize()["btid_bytes"], s.map_id),
    )


def align_chunk_grid_to_world(
    bgr: Frame,
    base_grid: ChunkGrid,
    world: GameCacheWorld,
    *,
    valid_mask: Frame | None = None,
) -> tuple[ChunkGrid, tuple[int, int], float]:
    """把 M 图实测 16×16 区块晶格与完整 `GameCacheWorld`（含北部扩建区块）做逐区块锁定 + 逐格（0.6 m）核验。

    返回 `(aligned_grid, (residual_col_cells, residual_row_cells), best_score)`：
    - 锁定后的 `aligned_grid` 区块数恒等于 `(world.grid.width // 16, world.grid.height // 16)`，绝不遗漏北部/东部/南部边缘区块；
    - 画布内已实测到的绿线保留亚像素峰值，相机止点外侧用晶格线性回归严丝合缝补齐。
    """
    cs = int(base_grid.chunk_size)
    target_cx = int(world.grid.width // cs)
    target_cy = int(world.grid.height // cs)
    if target_cx < 2 or target_cy < 2 or bgr is None or bgr.size == 0:
        return base_grid, (0, 0), 0.0

    h, w = bgr.shape[:2]
    period_min = min(220.0, max(110.0, min(h, w) / 14.0))
    img_f = bgr.astype(np.float32)
    b, g, r = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]
    green = g + 0.45 * r - 1.45 * b
    blurred = cv2.GaussianBlur(green, (0, 0), 9.0)
    gmask = ((green - blurred) > 10.0) & (g > b + 8.0) & (g > r + 6.0)
    fit_x = _fit_axis_lattice(gmask.mean(axis=0), period_min, _MAX_CHUNK_PERIOD_PX)
    fit_y = _fit_axis_lattice(gmask.mean(axis=1), period_min, _MAX_CHUNK_PERIOD_PX)
    if fit_x is None or fit_y is None:
        return base_grid, (0, 0), 0.0

    idx_x, dx, ix0 = fit_x
    idx_y, dy, iy0 = fit_y
    k_ref = int(round((base_grid.x_lines[0] - ix0) / dx))
    m_ref = int(round((base_grid.y_lines[0] - iy0) / dy))

    pad_c = 2
    wide_xs = materialize_lattice_lines(idx_x, dx, ix0, k_ref - pad_c, k_ref + target_cx + pad_c)
    wide_ys = materialize_lattice_lines(idx_y, dy, iy0, m_ref - pad_c, m_ref + target_cy + pad_c)
    wide_cg = ChunkGrid(tuple(wide_xs), tuple(wide_ys), dx, dy, cs)

    # 先中值滤除 16×16 荧光绿区块线，防止网格线伪梯度干扰海面采样与结构边互相关。
    gmask_dil = cv2.dilate(gmask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    bgr_clean = np.where(gmask_dil[:, :, None], cv2.medianBlur(bgr, 5), bgr)
    rect4, val4 = rectify_to_square_chunks(bgr_clean, wide_cg, cell_px=4, valid_mask=valid_mask)
    cell_bgr = cv2.resize(rect4, (wide_cg.cells_x, wide_cg.cells_y), interpolation=cv2.INTER_AREA)
    cell_val = cv2.resize(val4, (wide_cg.cells_x, wide_cg.cells_y), interpolation=cv2.INTER_NEAREST) > 0

    gray4 = cv2.cvtColor(rect4, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad4 = np.hypot(cv2.Sobel(gray4, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray4, cv2.CV_32F, 0, 1, ksize=3))
    grad_cell = cv2.resize(grad4, (wide_cg.cells_x, wide_cg.cells_y), interpolation=cv2.INTER_AREA)
    p95 = float(np.percentile(grad_cell[cell_val], 95)) if np.any(cell_val) else 1.0
    grad_norm = np.where(cell_val, np.clip(grad_cell / max(1e-6, p95), 0.0, 1.5), 0.0)

    # 光照无关的自适应海面分割：从有效画布外围低梯度海面环带提取当前时段（正午/黄昏/夜晚）真实海面 Lab 色。
    inner_val = cv2.erode(cell_val.astype(np.uint8), np.ones((13, 13), dtype=np.uint8)) > 0
    rim_mask = cell_val & (~inner_val)
    if np.any(rim_mask):
        rim_grad_q65 = float(np.percentile(grad_norm[rim_mask], 65))
        flat_rim = rim_mask & (grad_norm <= max(0.18, rim_grad_q65))
        if not np.any(flat_rim):
            flat_rim = rim_mask
        cell_lab = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        sea_lab = np.median(cell_lab[flat_rim], axis=0)
        lab_dist = np.linalg.norm(cell_lab - sea_lab[None, None, :], axis=2)
        rim_d75 = float(np.percentile(lab_dist[flat_rim], 75))
        sea_thr = max(14.0, min(30.0, rim_d75 * 1.45 + 6.0))
        vis_water = (lab_dist <= sea_thr) & (grad_norm <= 0.35)
    else:
        hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
        vis_water = (hsv[:, :, 0] >= 60) & (hsv[:, :, 0] <= 132) & (hsv[:, :, 1] >= 40) & (grad_norm <= 0.35)
    vis_land = cell_val & (~vis_water)

    # 构建缓存世界栅格的陆地轮廓与悬崖/河岸/海岸结构边。
    layers = world.layers
    raw_beach = layers["Beach"].mask if "Beach" in layers else np.zeros((world.grid.height, world.grid.width), dtype=bool)
    catching = layers["SeaCatchingArea"].mask if "SeaCatchingArea" in layers else np.zeros_like(raw_beach)
    nav_h = np.asarray(world.nav.height, dtype=np.float32)
    nav_cov = np.asarray(world.nav.coverage, dtype=np.float32)
    beach = raw_beach & (~(catching & np.isfinite(nav_h) & (nav_h < -0.22)))
    coast = beach | catching
    ev = np.zeros_like(raw_beach)
    for lname in ("OpenArea", "RiverBank", "Cliff", "Farmland", "Fishing"):
        if lname in layers:
            ev |= layers[lname].mask
    gt_land = beach | ((((nav_cov >= 0.35) & np.isfinite(nav_h) & (nav_h >= -0.05)) | ev) & (~coast))
    pad_gt = np.ones((world.grid.height + 2, world.grid.width + 2), dtype=np.uint8)
    pad_gt[1:-1, 1:-1] = (~gt_land).astype(np.uint8)
    cv2.floodFill(pad_gt, np.zeros((world.grid.height + 4, world.grid.width + 4), dtype=np.uint8), (0, 0), (2,))
    gt_island = pad_gt[1:-1, 1:-1] != 2
    coast_edge = cv2.morphologyEx(gt_island.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
    gt_struct = coast_edge.copy()
    for lname in ("Cliff", "RiverBank", "Fishing", "Farmland"):
        if lname in layers:
            gt_struct |= layers[lname].mask
    non_struct = ~gt_struct

    def _window_alignment_score(r0: int, c0: int) -> float:
        v_sub = cell_val[r0 : r0 + gh, c0 : c0 + gw]
        cov = float(np.mean(v_sub))
        if cov < 0.45:
            return -1.0
        l_sub = vis_land[r0 : r0 + gh, c0 : c0 + gw]
        # 严格对完整 gt_island 计算全岛 IoU（禁止用 `& v_sub` 截断真值，防止靠越界裁掉海面作弊偏移）。
        inter = int(np.logical_and(l_sub, gt_island).sum())
        union = int(np.logical_or(l_sub, gt_island).sum())
        iou = inter / max(1, union)
        g_sub = grad_norm[r0 : r0 + gh, c0 : c0 + gw]
        edge_pos = float(g_sub[gt_struct].mean()) if np.any(gt_struct) else 0.0
        edge_neg = float(g_sub[non_struct].mean()) if np.any(non_struct) else 0.0
        return iou + 0.35 * (edge_pos - edge_neg) + 0.15 * cov

    gh, gw = world.grid.height, world.grid.width
    best_score = -1.0
    best_dk, best_dm = 0, 0
    for dk in range(-pad_c, pad_c + 1):
        c0 = (pad_c + dk) * cs
        if c0 < 0 or c0 + gw > wide_cg.cells_x:
            continue
        for dm in range(-pad_c, pad_c + 1):
            r0 = (pad_c + dm) * cs
            if r0 < 0 or r0 + gh > wide_cg.cells_y:
                continue
            score = _window_alignment_score(r0, c0)
            if score > best_score:
                best_score = score
                best_dk, best_dm = dk, dm

    if best_score < 0.0:
        return base_grid, (0, 0), 0.0

    # 在最优区块位置周围 ±4 格做逐格（0.6 m）微移核验，确认 0 格残差。
    win_c0 = (pad_c + best_dk) * cs
    win_r0 = (pad_c + best_dm) * cs
    best_sub_score = -1.0
    res_dc, res_dr = 0, 0
    for dc in range(-4, 5):
        c0 = win_c0 + dc
        if c0 < 0 or c0 + gw > wide_cg.cells_x:
            continue
        for dr in range(-4, 5):
            r0 = win_r0 + dr
            if r0 < 0 or r0 + gh > wide_cg.cells_y:
                continue
            sc = _window_alignment_score(r0, c0)
            if sc > best_sub_score:
                best_sub_score = sc
                res_dc, res_dr = dc, dr

    aligned_xs = materialize_lattice_lines(idx_x, dx, ix0, k_ref + best_dk, k_ref + best_dk + target_cx)
    aligned_ys = materialize_lattice_lines(idx_y, dy, iy0, m_ref + best_dm, m_ref + best_dm + target_cy)
    return ChunkGrid(tuple(aligned_xs), tuple(aligned_ys), dx, dy, cs), (res_dc, res_dr), round(best_score, 5)


def world_grid_meta(grid: WorldGrid) -> dict[str, Any]:
    return {
        "gx_min": int(grid.gx_min),
        "gz_min": int(grid.gz_min),
        "width": int(grid.width),
        "height": int(grid.height),
        "meters_per_cell": float(grid.meters_per_cell),
        "origin_gx": float(grid.origin_gx),
        "origin_gz": float(grid.origin_gz),
        "chunk_size": _WORLD_CHUNK_SIZE,
        "chunks_x": int(grid.width // _WORLD_CHUNK_SIZE),
        "chunks_y": int(grid.height // _WORLD_CHUNK_SIZE),
    }


def attach_game_cache(
    bundle: FlatMapBundle,
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
    grid: WorldGrid | None = None,
    strict_multi_account: bool = True,
) -> tuple[FlatMapBundle, GameCacheWorld, GameCacheSet]:
    """读取缓存并附加到 bundle；网格 chunk 数不匹配时拒绝，避免错位。"""
    chosen = select_cache_set(
        root,
        uid=uid,
        scene=scene,
        map_id=map_id,
        strict_multi_account=strict_multi_account,
    )
    if chosen is None:
        raise FileNotFoundError(
            f"未找到可用的 BTID/NVDB 缓存：{redact_sensitive_path_text(root or default_game_cache_root())}"
        )
    world = chosen.to_world_grid(grid=grid, samples=1)
    expected_x = world.grid.width // _WORLD_CHUNK_SIZE
    expected_y = world.grid.height // _WORLD_CHUNK_SIZE
    if bundle.grid is None:
        raise ValueError("平面图缺少区块网格，无法附加游戏缓存。")
    got_x, got_y = bundle.grid.chunks_x, bundle.grid.chunks_y
    if (got_x, got_y) != (expected_x, expected_y):
        raise ValueError(
            f"平面图区块 {got_x}×{got_y} 与缓存世界栅格 {expected_x}×{expected_y} 不一致；"
            "请确认扫描的是整岛且未裁掉边缘。"
        )
    bundle.cell_meters = float(world.grid.meters_per_cell)
    chosen_uid = str(getattr(chosen, "uid", "") or "")
    acct_tag = account_cache_tag(chosen_uid)
    meta = world_grid_meta(world.grid)
    meta.update({
        "uid": chosen_uid,
        "account_tag": acct_tag,
        "scene": chosen.scene,
        "map_id": chosen.map_id,
        "prefix": chosen.prefix,
        "layers": sorted(world.layers),
        "polygons": world.polygon_count,
        "nav_coverage": round(world.nav_coverage, 6),
    })
    if acct_tag:
        bundle.registration["account_tag"] = acct_tag
        old_id = str(bundle.registration.get("island_id") or "").strip()
        if old_id:
            old_tag = extract_cache_account_tag(None, island_id=old_id)
            if old_tag != acct_tag:
                # 防止旧账号导出的 FlatMapBundle 附加新账号缓存后继续复用旧账号目录。
                bundle.registration.pop("island_id", None)
    bundle.registration["world_grid"] = meta
    bundle.registration["game_cache"] = {
        "root": str(chosen.root), "uid": chosen_uid,
        "account_tag": acct_tag,
        "scene": chosen.scene, "map_id": chosen.map_id,
        "layers": sorted(world.layers),
    }
    mpp = float(world.grid.meters_per_cell) / max(bundle.grid.cell_width_px, 1e-6)
    bundle.registration["meters_per_pixel"] = mpp
    return bundle, world, chosen


def flat_cell_to_world(
    cell_x: float,
    cell_y: float,
    grid: WorldGrid,
    *,
    chunk_size: int = _WORLD_CHUNK_SIZE,
) -> tuple[float, float]:
    """平面图连续 cell → 世界米制 `(x, z)`；y 轴按 WorldGrid 的南向翻转。"""
    col = float(cell_x)
    row = float(cell_y)
    gx = float(grid.gx_min) + col
    gz = float(grid.gz_min + grid.height - 1) - row
    x = (gx - float(grid.origin_gx)) * float(grid.meters_per_cell)
    z = (gz - float(grid.origin_gz)) * float(grid.meters_per_cell)
    return x, z


def build_cache_bundle(
    root: Path | str | None = None,
    *,
    uid: str = "",
    scene: int | None = _DEFAULT_SCENE,
    map_id: int | None = None,
    cell_px: int = 16,
    grid: WorldGrid | None = None,
    nav_samples: int = 1,
    strict_multi_account: bool = True,
) -> tuple[FlatMapBundle, GameCacheWorld, GameCacheSet]:
    """仅用游戏缓存渲染一张世界栅格底图（B 的独立地图源）。

    缓存没有树木/地标，所以这张图只承担地形、不可通行区与米制坐标；树木识别
    仍由 A（截图平面图）负责。网格线按 16 cell 画，保持与 A 的 ChunkGrid 同构。
    """
    chosen = select_cache_set(
        root,
        uid=uid,
        scene=scene,
        map_id=map_id,
        strict_multi_account=strict_multi_account,
    )
    if chosen is None:
        raise FileNotFoundError(
            f"未找到可用的 BTID/NVDB 缓存：{redact_sensitive_path_text(root or default_game_cache_root())}"
        )
    world = chosen.to_world_grid(grid=grid, samples=max(1, int(nav_samples)))
    px = max(1, int(cell_px))
    height, width = world.grid.height * px, world.grid.width * px
    image = np.full((height, width, 3), (62, 58, 50), dtype=np.uint8)
    # 图层按从大到小覆盖：先铺大区域，再用窄条带覆盖边缘。
    palette = {
        "OpenArea": (86, 138, 86),
        "Beach": (150, 205, 225),
        "Cliff": (112, 112, 122),
        "RiverBank": (166, 142, 102),
        "Fishing": (150, 130, 90),
        "SeaCatchingArea": (180, 190, 126),
    }
    for name, color in palette.items():
        layer = world.layers.get(name)
        if layer is None or not layer.mask.size:
            continue
        mask = np.repeat(np.repeat(layer.mask, px, axis=0), px, axis=1)
        image[mask] = color
    # 导航覆盖用一层很淡的提亮，便于区分“有地形但不可走”。
    cov = world.nav.coverage
    if cov.size and cov.shape == (world.grid.height, world.grid.width):
        cov_big = np.repeat(np.repeat(cov > 0.0, px, axis=0), px, axis=1)
        image[cov_big] = np.clip(image[cov_big].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    xs = tuple(float(i * _WORLD_CHUNK_SIZE * px) for i in range(grid_count_x(world.grid) + 1))
    ys = tuple(float(i * _WORLD_CHUNK_SIZE * px) for i in range(grid_count_y(world.grid) + 1))
    _draw_grid(image, xs, ys)
    chunk_grid = ChunkGrid(xs, ys, _WORLD_CHUNK_SIZE * px, _WORLD_CHUNK_SIZE * px, _WORLD_CHUNK_SIZE)
    chosen_uid = str(getattr(chosen, "uid", "") or "")
    acct_tag = account_cache_tag(chosen_uid)
    cache_island_id = make_cache_island_id(chosen.prefix, chosen_uid)
    meta = world_grid_meta(world.grid)
    meta.update({
        "uid": chosen_uid,
        "account_tag": acct_tag,
        "island_id": cache_island_id,
        "scene": chosen.scene,
        "map_id": chosen.map_id,
        "prefix": chosen.prefix,
        "layers": sorted(world.layers),
        "polygons": world.polygon_count,
        "nav_coverage": round(world.nav_coverage, 6),
    })
    bundle = FlatMapBundle(
        image, chunk_grid, float(world.grid.meters_per_cell),
        registration={
            "map_source": "game_cache",
            "island_id": cache_island_id,
            "account_tag": acct_tag,
            "world_grid": meta,
            "game_cache": {"root": str(chosen.root), "uid": chosen_uid,
                            "account_tag": acct_tag,
                            "scene": chosen.scene, "map_id": chosen.map_id,
                            "layers": sorted(world.layers)},
            "meters_per_pixel": float(world.grid.meters_per_cell) / (chunk_grid.cell_width_px),
        },
        source=f"game_cache:{acct_tag}:{chosen.prefix}" if acct_tag else f"game_cache:{chosen.prefix}",
    )
    return bundle, world, chosen


def grid_count_x(grid: WorldGrid) -> int:
    return int(grid.width // _WORLD_CHUNK_SIZE)


def grid_count_y(grid: WorldGrid) -> int:
    return int(grid.height // _WORLD_CHUNK_SIZE)


def _draw_grid(image: Frame, xs: tuple[float, ...], ys: tuple[float, ...]) -> None:
    h, w = image.shape[:2]
    for x in xs:
        cv2.line(image, (int(round(x)), 0), (int(round(x)), h - 1), (0, 210, 0), 1)
    for y in ys:
        cv2.line(image, (0, int(round(y))), (w - 1, int(round(y))), (0, 210, 0), 1)


__all__ = [
    "AmbiguousGameCacheAccountError", "CacheWaterMasks", "account_cache_tag",
    "align_chunk_grid_to_world", "attach_game_cache", "build_cache_bundle",
    "check_existing_cache_account", "compute_btid_inland_water_mask",
    "extract_cache_account_tag", "flat_cell_to_world", "is_synthetic_cache_pano",
    "make_cache_island_id", "redact_sensitive_path_text", "resolve_active_cache_uid",
    "select_cache_set", "world_grid_meta",
]
