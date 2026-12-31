import { Slider } from '@/components/ui/Slider';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
/** Tauri v2 独立透明置顶悬浮小地图子窗口（运行态鼠标穿透 / 编辑态点选排除与矩形框选）。 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { emitTo, listen } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { subscribeDevicePixelRatioChange } from '@/utils/overlaySizing';
import { AppWindow, Camera, Compass, Eye, Layers, Lock, Maximize2, MousePointerClick, Navigation, Shield, SquareDashed, SquareX, Trash2, X } from 'lucide-react';
import { pickTreeAtScreen, renderMinimapCanvas, screenToWorld } from './minimapCanvas';
import { formatMinimapPoseDisplay } from './minimapPoseFormat';
import { resolveMinimapStatus } from './minimapStatus';
import {
  DEFAULT_MINIMAP_SETTINGS,
  EMPTY_OVERRIDES,
  type IslandSummary,
  type MinimapEditTool,
  type MinimapOverrides,
  type MinimapOverridesPatch,
  type MinimapPose,
  type MinimapSettings,
  type MinimapSnapshot,
  type MinimapTreeItem,
  type MinimapViewMode,
  type MinimapWindowMode,
  type RectTuple,
  type ViewportTransform,
} from '@/types/minimap';

const PREFS_STORAGE_KEY = 'obsyc:minimap_prefs';
type SyncedMinimapConfig = Partial<MinimapSettings> & { language?: string | null };

function loadStoredPrefs(): Partial<MinimapSettings> {
  try {
    const raw = window.localStorage.getItem(PREFS_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Partial<MinimapSettings>) : {};
  } catch {
    return {};
  }
}

function saveStoredPrefs(patch: Partial<MinimapSettings>): void {
  try {
    const merged = { ...loadStoredPrefs(), ...patch };
    window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(merged));
  } catch {
    // 忽略沙盒存储写入失败。
  }
}

function lerpAngleDeg(cur: number, target: number, alpha: number): number {
  const diff = ((((target - cur) % 360) + 540) % 360) - 180;
  return (cur + diff * alpha + 360) % 360;
}

export const MinimapOverlay: React.FC = () => {
  const { t, i18n } = useTranslation();
  const stored = useMemo(() => loadStoredPrefs(), []);

  const [editMode, setEditMode] = useState(false);
  const [tool, setTool] = useState<MinimapEditTool>('toggle');
  const [opacity, setOpacity] = useState<number>(stored.opacity ?? DEFAULT_MINIMAP_SETTINGS.opacity);
  const [viewMode, setViewMode] = useState<MinimapViewMode>(stored.viewMode ?? DEFAULT_MINIMAP_SETTINGS.viewMode);
  const [zoom, setZoom] = useState<number>(stored.zoom ?? DEFAULT_MINIMAP_SETTINGS.zoom);
  const [windowMode, setWindowMode] = useState<MinimapWindowMode>(stored.windowMode ?? DEFAULT_MINIMAP_SETTINGS.windowMode);
  const [allowCapture, setAllowCapture] = useState<boolean>(stored.allowCapture ?? DEFAULT_MINIMAP_SETTINGS.allowCapture);
  const [captureNotice, setCaptureNotice] = useState<string>('');
  const noticeTimerRef = useRef<number | null>(null);

  const [snapshot, setSnapshot] = useState<MinimapSnapshot | null>(null);
  const [islands, setIslands] = useState<IslandSummary[]>([]);
  const [previewIslandId, setPreviewIslandId] = useState<string>('');
  const [previewTrees, setPreviewTrees] = useState<MinimapTreeItem[]>([]);
  const [overrides, setOverrides] = useState<MinimapOverrides>(EMPTY_OVERRIDES);
  const [draftRect, setDraftRect] = useState<{ kind: 'include' | 'exclude'; rect: RectTuple } | null>(null);
  const [pendingTarget, setPendingTarget] = useState<[number, number] | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const requestDrawRef = useRef<(() => void) | null>(null);
  const vpRef = useRef<ViewportTransform>({ scale: 1, offsetX: 0, offsetY: 0, worldW: 1, worldH: 1 });
  const imgCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const [panoImg, setPanoImg] = useState<HTMLImageElement | null>(null);
  const panoImgRef = useRef<HTMLImageElement | null>(null);
  panoImgRef.current = panoImg;
  const [panoReloadTick, setPanoReloadTick] = useState(0);
  const lastReadyMsRef = useRef<number | null>(null);
  const lastDimReloadKeyRef = useRef<string>('');
  const lastSnapIslandRef = useRef<string>('');
  const lastReadyStatusKeyRef = useRef<string>('');
  const islandListReqRef = useRef(0);
  const smoothPoseRef = useRef<MinimapPose | null>(null);
  const dragStartRef = useRef<[number, number] | null>(null);

  const activeIslandId = useMemo(() => {
    if (snapshot?.active && snapshot.island_id) return snapshot.island_id;
    return previewIslandId || snapshot?.island_id || islands[0]?.island_id || '';
  }, [snapshot, previewIslandId, islands]);

  const activeIslandIdRef = useRef<string>(activeIslandId);
  activeIslandIdRef.current = activeIslandId;
  const i18nRef = useRef(i18n);
  i18nRef.current = i18n;

  const activeIslandMeta = useMemo(
    () => islands.find((it) => it.island_id === activeIslandId) ?? null,
    [islands, activeIslandId],
  );

  const trees = useMemo<MinimapTreeItem[]>(() => {
    if (snapshot?.active && snapshot.island_id === activeIslandId && snapshot.trees.length > 0) {
      return snapshot.trees;
    }
    if (previewTrees.length > 0) return previewTrees;
    if (snapshot?.island_id === activeIslandId) return snapshot.trees;
    return [];
  }, [snapshot, activeIslandId, previewTrees]);

  const syncPrefsToMain = useCallback((patch: Partial<MinimapSettings>) => {
    saveStoredPrefs(patch);
    // 先写 Rust 权威态（broadcast=false 防回流乒乓），再通知主窗持久化到 AppConfig。
    void invoke('sync_minimap_settings', { settings: patch, broadcast: false }).catch(() => {});
    void emitTo('main', 'minimap:prefs-changed', patch).catch(() => {});
  }, []);

  // 仅挂载一次：拉取快照、编辑态、缓存岛屿与 Rust 同步的偏好/语言，并对异步 listen 做 StrictMode 卸载防泄漏。
  useEffect(() => {
    let alive = true;
    const unlisteners: Array<() => void> = [];

    const applyConfig = (cfg: SyncedMinimapConfig | null | undefined) => {
      if (!cfg) return;
      if (typeof cfg.opacity === 'number' && Number.isFinite(cfg.opacity)) {
        const nextOp = cfg.opacity;
        setOpacity((prev) => (Math.abs(prev - nextOp) > 1e-4 ? nextOp : prev));
      }
      if (cfg.viewMode === 'follow' || cfg.viewMode === 'overview') {
        const nextVm = cfg.viewMode;
        setViewMode((prev) => (prev !== nextVm ? nextVm : prev));
      }
      if (typeof cfg.zoom === 'number' && Number.isFinite(cfg.zoom)) {
        const nextZoom = cfg.zoom;
        setZoom((prev) => (Math.abs(prev - nextZoom) > 1e-4 ? nextZoom : prev));
      }
      if (cfg.windowMode === 'overlay' || cfg.windowMode === 'windowed') {
        const nextWm = cfg.windowMode;
        setWindowMode((prev) => (prev !== nextWm ? nextWm : prev));
      }
      if (typeof cfg.allowCapture === 'boolean') {
        const nextAc = cfg.allowCapture;
        setAllowCapture((prev) => (prev !== nextAc ? nextAc : prev));
      }
      const lang = typeof cfg.language === 'string' ? cfg.language.trim() : '';
      if (lang && i18nRef.current.resolvedLanguage !== lang && i18nRef.current.language !== lang) {
        void i18nRef.current.changeLanguage(lang);
      }
    };

    const register = async (pending: Promise<() => void>) => {
      const unsub = await pending;
      if (alive) unlisteners.push(unsub);
      else unsub();
    };

    const bootstrap = async () => {
      try {
        const [snap, em, list, synced] = await Promise.all([
          invoke<MinimapSnapshot | null>('get_minimap_snapshot'),
          invoke<boolean>('get_minimap_edit_mode'),
          invoke<IslandSummary[]>('list_cached_islands'),
          invoke<SyncedMinimapConfig>('get_minimap_settings'),
        ]);
        if (!alive) return;
        applyConfig(synced);
        if (snap) setSnapshot(snap);
        lastSnapIslandRef.current = snap?.island_id ?? '';
        if (snap?.phase === 'ready') {
          lastReadyStatusKeyRef.current = `${snap.island_id}:${snap.updated_at_ms}`;
        }
        setEditMode(Boolean(em));
        setIslands(list);
        if (!snap?.island_id && list.length > 0) {
          setPreviewIslandId(list[0].island_id);
        }
      } catch {
        // 允许空缓存态静默启动。
      }
      if (!alive) return;

      await Promise.all([
        register(
          listen<MinimapSnapshot>('minimap:state', (ev) => {
            if (!alive || !ev.payload) return;
            const next = ev.payload;
            setSnapshot(next);
            // 初始化/更新任务在悬浮窗打开之后才落盘缓存：快照就绪或岛屿变化时补拉岛屿列表，
            // 否则状态栏会一直停留在「无缓存，请先运行自动化任务」。
            // ready 状态每 100ms 都会随快照重发，必须按 updated_at_ms 取边沿；并发请求用序号丢弃过期响应。
            const islandChanged = next.island_id !== lastSnapIslandRef.current;
            const readyKey = next.phase === 'ready' ? `${next.island_id}:${next.updated_at_ms}` : '';
            const readyEdge = Boolean(readyKey) && readyKey !== lastReadyStatusKeyRef.current;
            if (readyEdge || islandChanged) {
              lastSnapIslandRef.current = next.island_id;
              if (readyEdge) lastReadyStatusKeyRef.current = readyKey;
              const req = ++islandListReqRef.current;
              void invoke<IslandSummary[]>('list_cached_islands')
                .then((list) => {
                  if (alive && req === islandListReqRef.current) setIslands(list);
                })
                .catch(() => {});
            }
          }),
        ),
        register(
          listen<boolean>('minimap:edit-mode', (ev) => {
            if (!alive) return;
            const next = Boolean(ev.payload);
            setEditMode(next);
            if (next) {
              void invoke<IslandSummary[]>('list_cached_islands')
                .then((list) => { if (alive) setIslands(list); })
                .catch(() => {});
            }
          }),
        ),
        register(
          listen<SyncedMinimapConfig>('minimap:config', (ev) => {
            if (alive) applyConfig(ev.payload);
          }),
        ),
        register(
          listen<{ island_id: string; overrides: MinimapOverrides }>('minimap:overrides-updated', (ev) => {
            if (alive && ev.payload?.overrides && ev.payload.island_id === activeIslandIdRef.current) {
              setOverrides(ev.payload.overrides);
            }
          }),
        ),
      ]);
    };

    void bootstrap();
    return () => {
      alive = false;
      for (const fn of unlisteners) fn();
    };
  }, []);

  // 窗口移动与缩放防抖持久化至主配置（含 StrictMode 异步解绑守卫）。
  useEffect(() => {
    const win = getCurrentWindow();
    let alive = true;
    let timer: number | null = null;
    const unsubs: Array<() => void> = [];

    const scheduleSave = () => {
      if (!alive) return;
      if (timer !== null) window.clearTimeout(timer);
      timer = window.setTimeout(async () => {
        if (!alive) return;
        try {
          const [pos, size, sf] = await Promise.all([win.outerPosition(), win.innerSize(), win.scaleFactor()]);
          if (!alive) return;
          const scale = Math.max(0.5, sf);
          syncPrefsToMain({
            x: Math.round(pos.x / scale),
            y: Math.round(pos.y / scale),
            width: Math.round(size.width / scale),
            height: Math.round(size.height / scale),
          });
        } catch {
          // 忽略隐藏态几何读取错误。
        }
      }, 300);
    };

    void Promise.all([
      win.onMoved(scheduleSave),
      win.onResized(scheduleSave),
      win.onScaleChanged(() => requestDrawRef.current?.()),
    ]).then((listeners) => {
      if (alive) unsubs.push(...listeners);
      else listeners.forEach((unsubscribe) => unsubscribe());
    });
    return () => {
      alive = false;
      if (timer !== null) window.clearTimeout(timer);
      for (const u of unsubs) u();
    };
  }, [syncPrefsToMain]);

  // 切换岛屿时重置同尺寸重载去重标记，确保切回原岛后可正常触发一次尺寸对齐重载。
  useEffect(() => {
    lastDimReloadKeyRef.current = '';
  }, [activeIslandId]);

  // 同岛重建底图（phase="ready" 时间戳更新）或快照画布尺寸与内存底图不一致时，主动清缓存并重载底图/树点/岛屿列表。
  useEffect(() => {
    if (!snapshot || !activeIslandId || snapshot.island_id !== activeIslandId) return;
    const curImg = panoImgRef.current;
    const readyUpdated = snapshot.phase === 'ready' && snapshot.updated_at_ms !== lastReadyMsRef.current;
    const hadPrevReady = lastReadyMsRef.current !== null;
    if (readyUpdated) {
      lastReadyMsRef.current = snapshot.updated_at_ms;
      lastDimReloadKeyRef.current = '';
    }
    const dimKey = snapshot.pano_w > 0 && snapshot.pano_h > 0 ? `${activeIslandId}:${snapshot.pano_w}x${snapshot.pano_h}` : '';
    const aspectMismatch = Boolean(
      curImg && dimKey && curImg.naturalHeight > 0 && snapshot.pano_h > 0
      && Math.abs(curImg.naturalWidth / curImg.naturalHeight - snapshot.pano_w / snapshot.pano_h) > 0.03,
    );
    // 同一目标尺寸仅触发一次重载（底图预览 pano_preview.jpg 为降采样等比图，仅在宽高比真正改变或 ready 更新时清缓存重载）。
    const shouldDimReload = aspectMismatch && lastDimReloadKeyRef.current !== dimKey;
    const shouldReload = shouldDimReload || (readyUpdated && (hadPrevReady || imgCacheRef.current.has(activeIslandId) || curImg !== null));
    if (!shouldReload) return;
    if (shouldDimReload) {
      lastDimReloadKeyRef.current = dimKey;
    }
    let alive = true;
    imgCacheRef.current.delete(activeIslandId);
    setPanoImg(null);
    setPanoReloadTick((t) => t + 1);
    void invoke<IslandSummary[]>('list_cached_islands')
      .then((list) => { if (alive) setIslands(list); })
      .catch(() => {});
    return () => { alive = false; };
  }, [snapshot, activeIslandId]);

  // 按 island_id 缓存加载底图、overrides 与空闲树点清单。
  useEffect(() => {
    if (!activeIslandId) {
      setPanoImg(null);
      setPreviewTrees([]);
      setOverrides(EMPTY_OVERRIDES);
      return;
    }
    let alive = true;
    const cached = imgCacheRef.current.get(activeIslandId);
    if (cached) {
      setPanoImg(cached);
    } else {
      void invoke<string>('get_minimap_pano_data_url', { islandId: activeIslandId })
        .then((dataUrl) => {
          if (!alive) return;
          const img = new Image();
          img.onload = () => {
            imgCacheRef.current.set(activeIslandId, img);
            if (alive) setPanoImg(img);
          };
          img.src = dataUrl;
        })
        .catch(() => { if (alive) setPanoImg(null); });
    }

    void invoke<MinimapOverrides>('get_minimap_overrides', { islandId: activeIslandId })
      .then((ov) => { if (alive && ov) setOverrides({ ...EMPTY_OVERRIDES, ...ov }); })
      .catch(() => { if (alive) setOverrides(EMPTY_OVERRIDES); });

    void invoke<{ trees?: Array<Record<string, unknown>> }>('get_minimap_island_objects', { islandId: activeIslandId })
      .then((obj) => {
        if (!alive) return;
        const list = (obj?.trees ?? [])
          .filter((item) => !item.removed)
          .map((item) => ({
            id: String(item.id ?? ''),
            x: Number(item.x ?? 0),
            y: Number(item.y ?? 0),
            approach_x: Number(item.approach_x ?? item.x ?? 0),
            approach_y: Number(item.approach_y ?? item.y ?? 0),
            species: (item.species === 'fruit' ? 'fruit' : 'plain') as 'plain' | 'fruit',
            has_fruit_now: Boolean(item.has_fruit_now),
            state: 'pending',
          }));
        setPreviewTrees(list);
      })
      .catch(() => { if (alive) setPreviewTrees([]); });

    return () => { alive = false; };
  }, [activeIslandId, snapshot?.overrides_revision, panoReloadTick]);

  // 空闲预览只在数据或尺寸变化时绘制；任务中的位姿插值和点选目标的脉冲仍需逐帧刷新。
  useEffect(() => {
    let rafId: number | null = null;
    const cancel = () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = null;
    };
    const requestDraw = () => {
      if (document.hidden) return cancel();
      if (rafId === null) rafId = window.requestAnimationFrame(draw);
    };
    const draw = (ts: number) => {
      rafId = null;
      const canvas = canvasRef.current;
      const box = containerRef.current;
      if (canvas && box) {
        const cssW = Math.max(80, box.clientWidth);
        const cssH = Math.max(80, box.clientHeight);
        const dpr = Math.max(1, window.devicePixelRatio || 1);
        const pw = Math.round(cssW * dpr);
        const ph = Math.round(cssH * dpr);
        if (canvas.width !== pw || canvas.height !== ph) {
          canvas.width = pw;
          canvas.height = ph;
        }
        const targetPose = snapshot?.pose ?? null;
        if (!targetPose) {
          smoothPoseRef.current = null;
        } else if (!smoothPoseRef.current) {
          smoothPoseRef.current = { ...targetPose };
        } else {
          const cur = smoothPoseRef.current;
          const jumpDist = Math.hypot(targetPose.x - cur.x, targetPose.y - cur.y);
          // 硬锚点大幅纠偏 (>40px) 时直接跳转避免拖尾错觉。
          const alpha = jumpDist > 40 ? 1.0 : 0.28;
          smoothPoseRef.current = {
            ...targetPose,
            x: cur.x + (targetPose.x - cur.x) * alpha,
            y: cur.y + (targetPose.y - cur.y) * alpha,
            yaw_deg: lerpAngleDeg(cur.yaw_deg, targetPose.yaw_deg, alpha),
          };
        }

        const hasSnapDims = Boolean(snapshot?.island_id === activeIslandId && snapshot.pano_w > 0 && snapshot.pano_h > 0);
        const snapDimKey = hasSnapDims && snapshot ? `${activeIslandId}:${snapshot.pano_w}x${snapshot.pano_h}` : '';
        const dimMismatch = Boolean(
          panoImg && hasSnapDims && snapshot && panoImg.naturalHeight > 0 && snapshot.pano_h > 0
          && Math.abs(panoImg.naturalWidth / panoImg.naturalHeight - snapshot.pano_w / snapshot.pano_h) > 0.03,
        );
        // 仅宽高比不匹配的旧图重载途中隐藏；pano_preview.jpg 为等比缩略图，绘制到完整逻辑世界尺寸 [worldW, worldH]。
        const hideStaleImg = dimMismatch && (Boolean(snapshot?.active) || lastDimReloadKeyRef.current !== snapDimKey);
        const drawImg = hideStaleImg ? null : panoImg;
        const worldW = (hasSnapDims ? snapshot!.pano_w : 0) || activeIslandMeta?.pano_w || drawImg?.naturalWidth || 800;
        const worldH = (hasSnapDims ? snapshot!.pano_h : 0) || activeIslandMeta?.pano_h || drawImg?.naturalHeight || 400;
        const liveTarget: [number, number] | null =
          (snapshot?.active && snapshot.target_xy && snapshot.target_xy.length >= 2)
            ? [snapshot.target_xy[0], snapshot.target_xy[1]]
            : pendingTarget;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          vpRef.current = renderMinimapCanvas({
            ctx, cssW, cssH, dpr, panoImg: drawImg, worldW, worldH, viewMode, zoom,
            displayPose: snapshot?.active ? smoothPoseRef.current : null,
            trees, overrides,
            currentPath: snapshot?.active ? snapshot.current_path : [],
            remainingRouteIds: snapshot?.active ? snapshot.remaining_route_ids : [],
            currentTargetId: snapshot?.active ? snapshot.current_target_id : null,
            targetPoint: liveTarget,
            draftRect,
            pulsePhase: ts * 0.006,
          });
        }
      }
      if (snapshot?.active || pendingTarget) requestDraw();
    };
    requestDrawRef.current = requestDraw;
    requestDraw();
    return () => {
      requestDrawRef.current = null;
      cancel();
    };
  }, [panoImg, snapshot, activeIslandId, activeIslandMeta, viewMode, zoom, trees, overrides, draftRect, pendingTarget]);

  // 工具栏显隐也会改变画布的可用高度；避免在每次任务快照到达时重绑监听。
  useEffect(() => {
    const box = containerRef.current;
    const canvas = canvasRef.current;
    if (!box || !canvas) return;
    const redraw = () => requestDrawRef.current?.();
    const observer = new ResizeObserver(redraw);
    observer.observe(box);
    const unsubscribeDpr = subscribeDevicePixelRatioChange(
      () => window.devicePixelRatio,
      typeof window.matchMedia === 'function' ? (query) => window.matchMedia(query) : undefined,
      redraw,
    );
    canvas.addEventListener('contextrestored', redraw);
    window.addEventListener('resize', redraw);
    document.addEventListener('visibilitychange', redraw);
    return () => {
      observer.disconnect();
      unsubscribeDpr();
      canvas.removeEventListener('contextrestored', redraw);
      window.removeEventListener('resize', redraw);
      document.removeEventListener('visibilitychange', redraw);
    };
  }, []);

  const applyOverridesPatch = useCallback(
    async (patch: MinimapOverridesPatch) => {
      if (!activeIslandId) return;
      try {
        const next = await invoke<MinimapOverrides>('save_minimap_overrides', { islandId: activeIslandId, patch });
        setOverrides({ ...EMPTY_OVERRIDES, ...next });
      } catch {
        // 写盘失败时保留原状态。
      }
    },
    [activeIslandId],
  );

  useEffect(() => () => {
    if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
  }, []);

  const isWindowed = windowMode === 'windowed';
  const interactive = editMode || isWindowed;

  const showNotice = useCallback((msg: string) => {
    setCaptureNotice(msg);
    if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => setCaptureNotice(''), 3000);
  }, []);

  const handleToggleWindowMode = async () => {
    const next: MinimapWindowMode = isWindowed ? 'overlay' : 'windowed';
    try {
      const applied = await invoke<MinimapWindowMode>('set_minimap_window_mode', { windowMode: next });
      setWindowMode(applied);
      saveStoredPrefs({ windowMode: applied });
    } catch {
      // 切换失败保持现状。
    }
  };

  const handleToggleAllowCapture = async () => {
    if (isWindowed) return;
    const next = !allowCapture;
    try {
      const applied = await invoke<boolean>('set_minimap_allow_capture', { allowCapture: next });
      setAllowCapture(applied);
      saveStoredPrefs({ allowCapture: applied });
    } catch {
      // 切换失败保持现状。
    }
  };

  const handleSaveScreenshot = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      const dataUrl = canvas.toDataURL('image/png');
      const savedPath = await invoke<string>('save_minimap_screenshot', { dataUrl });
      const fileName = savedPath.split(/[\\/]/).pop() || savedPath;
      showNotice(`${t('minimap.screenshotSaved')}: ${fileName}`);
    } catch {
      showNotice(t('minimap.screenshotFailed'));
    }
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!interactive || e.button !== 0 || !activeIslandId) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;

    if (tool === 'navigate') {
      const [rawWx, rawWy] = screenToWorld(sx, sy, vpRef.current);
      const wx = Math.max(0, Math.min(vpRef.current.worldW - 1, rawWx));
      const wy = Math.max(0, Math.min(vpRef.current.worldH - 1, rawWy));
      setPendingTarget([wx, wy]);
      void invoke('request_minimap_navigate', {
        islandId: activeIslandId,
        x: Math.round(wx * 100) / 100,
        y: Math.round(wy * 100) / 100,
      })
        .then(() => {
          showNotice(`${t('minimap.navDispatched')}: (${Math.round(wx)}, ${Math.round(wy)})`);
        })
        .catch(() => {});
      return;
    }

    if (tool === 'toggle') {
      const hit = pickTreeAtScreen(sx, sy, trees, vpRef.current, 12);
      if (!hit) return;
      if (overrides.runtime_false_positives.includes(hit.id)) {
        void applyOverridesPatch({ restore_ids: [hit.id] });
        return;
      }
      const nextExc = new Set(overrides.excluded_ids);
      if (nextExc.has(hit.id)) nextExc.delete(hit.id);
      else nextExc.add(hit.id);
      void applyOverridesPatch({ excluded_ids: Array.from(nextExc) });
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    const [wx, wy] = screenToWorld(sx, sy, vpRef.current);
    dragStartRef.current = [wx, wy];
    setDraftRect({ kind: tool === 'include_rect' ? 'include' : 'exclude', rect: [wx, wy, 0, 0] });
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current || !draftRect) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, vpRef.current);
    const [x0, y0] = dragStartRef.current;
    setDraftRect({
      kind: draftRect.kind,
      rect: [Math.min(x0, wx), Math.min(y0, wy), Math.abs(wx - x0), Math.abs(wy - y0)],
    });
  };

  const handleCanvasPointerUp = () => {
    if (!dragStartRef.current || !draftRect) return;
    const finished = draftRect;
    dragStartRef.current = null;
    setDraftRect(null);
    if (finished.rect[2] < 8 || finished.rect[3] < 8) return;
    if (finished.kind === 'include') {
      void applyOverridesPatch({ include_rects: [...overrides.include_rects, finished.rect] });
    } else {
      void applyOverridesPatch({ exclude_rects: [...overrides.exclude_rects, finished.rect] });
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!interactive || viewMode !== 'follow') return;
    const next = Math.max(0.75, Math.min(3.0, Number((zoom + (e.deltaY < 0 ? 0.15 : -0.15)).toFixed(2))));
    setZoom(next);
    syncPrefsToMain({ zoom: next });
  };

  const toggleViewMode = () => {
    const next: MinimapViewMode = viewMode === 'follow' ? 'overview' : 'follow';
    setViewMode(next);
    syncPrefsToMain({ viewMode: next });
  };

  const done = snapshot?.progress?.done ?? 0;
  const total = snapshot?.active ? (snapshot.progress?.total ?? trees.length) : trees.length;
  const statusLabel = resolveMinimapStatus(
    snapshot,
    activeIslandId,
    activeIslandMeta?.planet_name,
    captureNotice,
    { idle: t('minimap.idle'), noCache: t('minimap.noCache') },
  );
  // 仅展示与当前视图同岛（或快照未标注岛屿）的三维坐标，避免编辑态切换预览岛时错显旧岛坐标。
  const visiblePose =
    snapshot?.pose && (!snapshot.island_id || snapshot.island_id === activeIslandId)
      ? snapshot.pose
      : null;
  const poseDisplay = useMemo(
    () =>
      formatMinimapPoseDisplay(visiblePose, {
        grid: t('minimap.coordGrid'),
        worldGrid: t('minimap.coordWorldGrid'),
        tier: t('minimap.coordTier'),
        zSource: t('minimap.coordZSource'),
        calibrationMode: t('minimap.coordCalibrationMode'),
        modeImageRecognition: t('minimap.modeImageRecognition'),
        modeAxisIntersection: t('minimap.modeAxisIntersection'),
        zSourceNavmesh: t('minimap.zSourceNavmesh'),
        zSourceInferredTier: t('minimap.zSourceInferredTier'),
        zSourceNone: t('minimap.zSourceNone'),
      }),
    [visiblePose, t],
  );

  return (
    <div
      className={`mp-hud-surface w-full h-full flex flex-col overflow-hidden select-none ${isWindowed ? 'rounded-none' : 'rounded-xl'}`}
      style={{
        opacity: isWindowed ? 1.0 : Math.max(0.3, Math.min(1.0, opacity)),
        backgroundColor: isWindowed ? 'rgba(16, 18, 24, 0.96)' : (editMode ? 'rgba(16, 18, 24, 0.88)' : 'rgba(16, 18, 24, 0.68)'),
        backdropFilter: isWindowed ? undefined : 'blur(6px)',
        border: isWindowed
          ? '1px solid var(--mp-hud-border)'
          : (editMode ? '2px dashed var(--mp-hud-warning)' : '1px solid var(--mp-hud-border)'),
      }}
    >
      {interactive && (
        <div
          data-tauri-drag-region
          className={`flex flex-wrap items-center gap-1 px-1.5 py-1 bg-[var(--mp-hud-bar)] text-xs shrink-0 ${
            isWindowed ? 'border-b border-[var(--mp-hud-border)]' : 'border-b border-[var(--mp-hud-warning-border)]'
          }`}
        >
          {!isWindowed && (
            <button
              onClick={() => void invoke('set_minimap_edit_mode', { editing: false })}
              className="flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-[var(--mp-hud-warning)] text-[var(--mp-hud-on-solid)] font-semibold hover:brightness-110"
              data-mp-tooltip={t('minimap.lockDone')}
            >
              <Lock className="w-3 h-3" />
              <span>{t('minimap.lockDone')}</span>
            </button>
          )}
          <button
            onClick={toggleViewMode}
            className="p-1 rounded bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]"
            data-mp-tooltip="" aria-label={viewMode === 'follow' ? t('minimap.viewOverview') : t('minimap.viewFollow')}
          >
            {viewMode === 'follow' ? <Maximize2 className="w-3 h-3" /> : <Compass className="w-3 h-3" />}
          </button>
          <button
            onClick={() => setTool('navigate')}
            className={`p-1 rounded ${tool === 'navigate' ? 'bg-[var(--mp-hud-accent)] text-[var(--mp-hud-on-solid)]' : 'bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]'}`}
            data-mp-tooltip="" aria-label={t('minimap.toolNavigate')}
          >
            <Navigation className="w-3 h-3" />
          </button>
          <button
            onClick={() => setTool('toggle')}
            className={`p-1 rounded ${tool === 'toggle' ? 'bg-[var(--mp-hud-accent)] text-[var(--mp-hud-on-solid)]' : 'bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]'}`}
            data-mp-tooltip="" aria-label={t('minimap.toolToggle')}
          >
            <MousePointerClick className="w-3 h-3" />
          </button>
          <button
            onClick={() => setTool('include_rect')}
            className={`p-1 rounded ${tool === 'include_rect' ? 'bg-[var(--mp-hud-success)] text-[var(--mp-hud-on-solid)]' : 'bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]'}`}
            data-mp-tooltip="" aria-label={t('minimap.toolIncludeRect')}
          >
            <SquareDashed className="w-3 h-3" />
          </button>
          <button
            onClick={() => setTool('exclude_rect')}
            className={`p-1 rounded ${tool === 'exclude_rect' ? 'bg-[var(--mp-hud-danger)] text-[var(--mp-hud-on-solid)]' : 'bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]'}`}
            data-mp-tooltip="" aria-label={t('minimap.toolExcludeRect')}
          >
            <SquareX className="w-3 h-3" />
          </button>
          <button
            onClick={() => void applyOverridesPatch({ include_rects: [], exclude_rects: [] })}
            className="p-1 rounded bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-danger-bg)] hover:text-[var(--mp-hud-danger)]"
            data-mp-tooltip="" aria-label={t('minimap.clearRects')}
          >
            <Trash2 className="w-3 h-3" />
          </button>
          <button
            onClick={() => void handleToggleWindowMode()}
            className={`p-1 rounded ${isWindowed ? 'bg-[var(--mp-hud-purple)] text-[var(--mp-hud-on-solid)]' : 'bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-control-hover)]'}`}
            data-mp-tooltip="" aria-label={isWindowed ? t('minimap.switchToOverlay') : t('minimap.switchToWindowed')}
          >
            {isWindowed ? <Layers className="w-3 h-3" /> : <AppWindow className="w-3 h-3" />}
          </button>
          <button
            onClick={() => void handleToggleAllowCapture()}
            disabled={isWindowed}
            className={`p-1 rounded ${
              isWindowed || allowCapture
                ? 'bg-[var(--mp-hud-success-bg)] text-[var(--mp-hud-success)]'
                : 'bg-[var(--mp-hud-warning-bg)] text-[var(--mp-hud-warning)]'
            } ${isWindowed ? 'opacity-90 cursor-default' : ''}`}
            data-mp-tooltip="" aria-label={
              isWindowed
                ? t('minimap.captureAlwaysAllowedWindowed')
                : allowCapture
                  ? t('minimap.captureAllowed')
                  : t('minimap.captureProtected')
            }
          >
            {isWindowed || allowCapture ? <Eye className="w-3 h-3" /> : <Shield className="w-3 h-3" />}
          </button>
          <button
            onClick={() => void handleSaveScreenshot()}
            className="p-1 rounded bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-accent-bg)] hover:text-[var(--mp-hud-accent)]"
            data-mp-tooltip="" aria-label={t('minimap.saveScreenshot')}
          >
            <Camera className="w-3 h-3" />
          </button>
          {!isWindowed && (
            <Slider
              label={t('minimap.opacity')}
              percent
              step={1}
              min={30}
              max={100}
              value={Math.round(opacity * 100)}
              onChange={value => {
                const next = value / 100;
                setOpacity(next);
                syncPrefsToMain({ opacity: next });
              }}
              className="w-12"
            />
          )}
          {!snapshot?.active && islands.length > 0 && (
            <SelectDropdown value={activeIslandId} onChange={setPreviewIslandId}
              className="min-w-0 max-w-[92px]" triggerClassName="!h-6 !px-1 !text-caption"
              ariaLabel={t('minimap.selectIsland')} minMenuWidth={148}
              options={islands.map(isl => ({ value: isl.island_id, label: `${isl.planet_name} (${isl.tree_count})` }))} />
          )}
          <button
            onClick={() => void invoke('close_minimap_window')}
            className="ml-auto p-1 rounded bg-[var(--mp-hud-control)] hover:bg-[var(--mp-hud-danger-bg)] hover:text-[var(--mp-hud-danger)]"
            data-mp-tooltip="" aria-label={t('minimap.close')}
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      <div ref={containerRef} className="relative flex-1 min-h-0">
        <canvas
          ref={canvasRef}
          onPointerDown={handleCanvasPointerDown}
          onPointerMove={handleCanvasPointerMove}
          onPointerUp={handleCanvasPointerUp}
          onWheel={handleWheel}
          className={`w-full h-full block ${interactive ? (tool === 'toggle' ? 'cursor-pointer' : 'cursor-crosshair') : ''}`}
        />
        {!activeIslandId && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--mp-hud-secondary)] px-3 text-center pointer-events-none">
            {t('minimap.noCache')}
          </div>
        )}
      </div>

      {poseDisplay && (
        <div
          data-mp-tooltip={poseDisplay.tooltip}
          className="flex items-center justify-between gap-2 px-2 py-0.5 bg-[var(--mp-hud-bar)] border-t border-[var(--mp-hud-border)] text-caption leading-tight shrink-0"
        >
          <span className="font-mono tabular-nums tracking-tight text-[var(--mp-hud-accent)] truncate">
            {poseDisplay.text}
          </span>
          {poseDisplay.tierBadge && (
            <span className="font-mono text-caption px-1 rounded bg-[var(--mp-hud-control)] text-[var(--mp-hud-secondary)] shrink-0">
              {poseDisplay.tierBadge}
            </span>
          )}
        </div>
      )}

      <div className="flex items-center justify-between gap-2 px-2 py-0.5 bg-[var(--mp-hud-bar)] text-caption leading-tight shrink-0">
        <span className="font-mono font-semibold tabular-nums text-[var(--mp-hud-gold)]">{done}/{total}</span>
        <span className="truncate text-[var(--mp-hud-secondary)] flex-1">{statusLabel}</span>
        <span className="px-1 rounded bg-[var(--mp-hud-control)] text-[var(--mp-hud-text)] uppercase">
          {viewMode === 'follow' ? t('minimap.badgeFollow') : t('minimap.badgeOverview')}
        </span>
      </div>
    </div>
  );
};

export default MinimapOverlay;
