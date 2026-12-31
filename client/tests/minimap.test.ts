import { resolveMinimapStatus } from '@/windows/minimapStatus';
import type { MinimapSnapshot } from '@/types/minimap';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, createElement } from 'react';
import type { Root } from 'react-dom/client';
import { emit } from '@tauri-apps/api/event';
import { clearMocks, mockIPC, mockWindows } from '@tauri-apps/api/mocks';
import i18n from '@/i18n';
import { makeWorkbenchDom, WorkbenchEvent } from './stubs/workbenchDom';
import { formatMinimapPoseDisplay } from '@/windows/minimapPoseFormat';
import { DEFAULT_MINIMAP_SETTINGS, type MinimapPose } from '@/types/minimap';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { initializeAllOptionValues } from '@/tasks/optionValues';
import { generateTaskPipelineOverride } from '@/tasks/pipelineOverride';

const basePose: MinimapPose = {
  x: 128.5,
  y: 256.25,
  yaw_deg: 45,
  sigma_xy: 3.2,
  sigma_yaw: 5.0,
  confidence: 0.92,
  source: 'map_anchor',
};

describe('formatMinimapPoseDisplay', () => {
  it('formats full XYZ coordinates, tier badge, and diagnostic tooltip', () => {
    const res = formatMinimapPoseDisplay({
      ...basePose,
      z: 0.64,
      z_source: 'navmesh',
      world_xyz: [12.34, -4.52, 0.64],
      grid_cell: [42, 19],
      world_grid_xy: [108, -23],
      elevation_tier: 2,
      calibration_mode: 'axis_intersection',
    });

    expect(res).not.toBeNull();
    expect(res?.text).toBe('X 12.3  Y -4.5  Z 0.6');
    expect(res?.tierBadge).toBe('T2');
    expect(res?.tooltip).toContain('Grid: (42, 19)');
    expect(res?.tooltip).toContain('World grid: (108, -23)');
    expect(res?.tooltip).toContain('Tier: 2');
    expect(res?.tooltip).toContain('Z source: NavMesh');
    expect(res?.tooltip).toContain('Calibration: Two-line intersection');
  });

  it('handles null elevation, fallback pose.z, and avoids negative zero', () => {
    const noZ = formatMinimapPoseDisplay({
      ...basePose,
      world_xyz: [-0.02, 8.04, null],
      z: null,
      z_source: 'none',
    });
    expect(noZ?.text).toBe('X 0.0  Y 8.0  Z --');
    expect(noZ?.tierBadge).toBeNull();
    expect(noZ?.tooltip).toContain('Z source: Unknown');

    const fallbackZ = formatMinimapPoseDisplay({
      ...basePose,
      world_xyz: [3.2, -1.7, null],
      z: 1.26,
      z_source: 'inferred_tier',
      calibration_mode: 'custom_provider',
    });
    expect(fallbackZ?.text).toBe('X 3.2  Y -1.7  Z 1.3');
    expect(fallbackZ?.tooltip).toContain('Z source: Inferred tier');
    expect(fallbackZ?.tooltip).toContain('Calibration: custom_provider');
  });

  it('returns null for legacy snapshots without valid world_xyz', () => {
    expect(formatMinimapPoseDisplay(null)).toBeNull();
    expect(formatMinimapPoseDisplay(undefined)).toBeNull();
    expect(formatMinimapPoseDisplay(basePose)).toBeNull();
    expect(formatMinimapPoseDisplay({ ...basePose, world_xyz: null })).toBeNull();
    expect(
      formatMinimapPoseDisplay({ ...basePose, world_xyz: [Number.NaN, 1.0, 0.0] }),
    ).toBeNull();
  });
});

describe('PlayerPositionCalibration global_option override compatibility', () => {
  const pi: ProjectInterface = {
    interface_version: 2,
    name: 'Obsyc',
    controller: [{ name: 'Win32', type: 'Win32' }],
    resource: [{ name: 'Default', path: ['./resource'] }],
    global_option: ['PlayerPositionCalibration'],
    option: {
      PlayerPositionCalibration: {
        type: 'select',
        default_case: 'ImageRecognition',
        cases: [
          {
            name: 'ImageRecognition',
            pipeline_override: {
              Obsyc_PlayerPositionCalibration: {
                custom_action_param: { mode: 'image_recognition' },
              },
            },
          },
          {
            name: 'AxisIntersection',
            pipeline_override: {
              Obsyc_PlayerPositionCalibration: {
                custom_action_param: { mode: 'axis_intersection' },
              },
            },
          },
        ],
      },
    },
    task: [{ name: 'minimap_goto', entry: 'Obsyc_MinimapGoto' }],
  };

  const task: SelectedTask = {
    id: 't1',
    taskName: 'minimap_goto',
    enabled: true,
    expanded: false,
    optionValues: {},
  };

  it('initializes default ImageRecognition and emits selected AxisIntersection override', () => {
    const initialized = initializeAllOptionValues(pi.global_option ?? [], pi.option ?? {}, {});
    expect(initialized.PlayerPositionCalibration).toEqual({
      type: 'select',
      caseName: 'ImageRecognition',
    });

    const defaultOverride = JSON.parse(
      generateTaskPipelineOverride(task, pi, 'Win32', 'Default', initialized),
    ) as Array<Record<string, unknown>>;
    expect(defaultOverride).toContainEqual({
      Obsyc_PlayerPositionCalibration: {
        custom_action_param: { mode: 'image_recognition' },
      },
    });

    const axisOverride = JSON.parse(
      generateTaskPipelineOverride(task, pi, 'Win32', 'Default', {
        PlayerPositionCalibration: { type: 'select', caseName: 'AxisIntersection' },
      }),
    ) as Array<Record<string, unknown>>;
    expect(axisOverride).toContainEqual({
      Obsyc_PlayerPositionCalibration: {
        custom_action_param: { mode: 'axis_intersection' },
      },
    });
  });

  it('enables capture protection by default in overlay minimap settings', () => {
    expect(DEFAULT_MINIMAP_SETTINGS.windowMode).toBe('overlay');
    expect(DEFAULT_MINIMAP_SETTINGS.allowCapture).toBe(false);
  });
});

const labels = { idle: '空闲', noCache: '暂无岛屿地图缓存，请先运行自动化任务「岛屿地图初始化」' };

function snapshot(patch: Partial<MinimapSnapshot> = {}): MinimapSnapshot {
  return {
    schema_version: 1,
    updated_at_ms: 1,
    active: false,
    task_name: '',
    phase: 'idle',
    status_text: '',
    island_id: '',
    planet_name: '',
    pano_w: 0,
    pano_h: 0,
    tile_px: 0,
    pose: null,
    current_path: [],
    remaining_route_ids: [],
    current_target_id: null,
    progress: { done: 0, total: 0, plain_done: 0, fruit_done: 0, shaken: 0, skipped: 0 },
    trees: [],
    overrides_revision: 0,
    ...patch,
  };
}

describe('resolveMinimapStatus', () => {
  it('tells the user to run the automated task when no cache exists', () => {
    expect(resolveMinimapStatus(null, '', undefined, '', labels)).toBe(labels.noCache);
    expect(resolveMinimapStatus(snapshot({ phase: 'ready' }), '', undefined, '', labels)).toBe(labels.noCache);
  });

  it('falls back to the snapshot planet after an island was initialised', () => {
    const fresh = snapshot({ island_id: 'home_abc', planet_name: '禾夏', phase: 'ready' });
    // 悬浮窗在初始化前打开时，岛屿列表仍是空的，但快照已带出新岛名。
    expect(resolveMinimapStatus(fresh, '', undefined, '', labels)).toBe('禾夏 (空闲)');
    expect(resolveMinimapStatus(fresh, '', '梨子', '', labels)).toBe('梨子 (空闲)');
    // 初始化完成发布的摘要（如「梨子 (136)」）比通用「空闲」更有信息量。
    expect(resolveMinimapStatus({ ...fresh, status_text: '梨子 (136)' }, '', undefined, '', labels)).toBe('梨子 (136)');
  });

  it('shows the live task status while active and gives notices priority', () => {
    const active = snapshot({ active: true, phase: 'navigating', status_text: '前往 (12,34)', planet_name: '禾夏' });
    expect(resolveMinimapStatus(active, '', undefined, '', labels)).toBe('前往 (12,34)');
    expect(resolveMinimapStatus(active, '', undefined, '截图已保存', labels)).toBe('截图已保存');
    expect(resolveMinimapStatus(snapshot({ active: true, phase: 'navigating' }), '', undefined, '', labels)).toBe('navigating');
  });

  it('does not bleed island A status into island B preview', () => {
    const islandA = snapshot({
      island_id: 'home_a', planet_name: '禾夏', phase: 'ready', status_text: '禾夏 (136)',
    });
    // 用户切换到岛 B，但岛屿列表尚未刷新出 B 的元数据：宁可显示无缓存，也不借用 A 的摘要。
    expect(resolveMinimapStatus(islandA, 'home_b', undefined, '', labels)).toBe(labels.noCache);
    // 岛屿列表刷新后则显示当前选中岛的空闲态。
    expect(resolveMinimapStatus(islandA, 'home_b', '梨子', '', labels)).toBe('梨子 (空闲)');
    // 预览岛与快照同岛时仍可使用快照摘要。
    expect(resolveMinimapStatus(islandA, 'home_a', '禾夏', '', labels)).toBe('禾夏 (136)');
  });

  it('does not treat a planet name without an island id as a cached island', () => {
    expect(resolveMinimapStatus(snapshot({ planet_name: '禾夏' }), '', undefined, '', labels)).toBe(labels.noCache);
  });
});

describe('MinimapOverlay canvas invalidation', () => {
  let dom: ReturnType<typeof makeWorkbenchDom>;
  let root: Root;
  let resize: () => void;
  let dprQuery: EventTarget;
  let clear: ReturnType<typeof vi.fn>;

  beforeEach(async () => {
    dom = makeWorkbenchDom();
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    vi.stubGlobal('document', dom.document);
    vi.stubGlobal('window', Object.assign(dom.document.defaultView, {
      crypto: globalThis.crypto,
      setTimeout, clearTimeout,
      requestAnimationFrame: dom.scheduleFrame,
      cancelAnimationFrame: dom.cancelFrame,
      matchMedia: () => (dprQuery = new EventTarget()),
    }));
    vi.stubGlobal('ResizeObserver', class {
      constructor(private readonly notify: () => void) {}
      observe(target: unknown) {
        resize = () => {
          if (target === dom.document.body.elements('canvas')[0].parentNode) this.notify();
        };
      }
      disconnect() { resize = () => {}; }
    });
    mockWindows('minimap');
    mockIPC((cmd) => cmd === 'list_cached_islands' ? [] : null, { shouldMockEvents: true });
    const { createRoot } = await import('react-dom/client');
    const { MinimapOverlay } = await import('@/windows/MinimapOverlay');
    root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
    await act(async () => root.render(createElement(MinimapOverlay)));
    clear = vi.fn();
    const ctx = {
      clearRect: clear, save() {}, restore() {}, setTransform() {}, fillRect() {},
      beginPath() {}, arc() {}, fill() {}, fillText() {}, moveTo() {}, lineTo() {}, stroke() {},
    };
    Object.assign(dom.document.body.elements('canvas')[0], { getContext: () => ctx });
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    clearMocks();
    vi.unstubAllGlobals();
    expect(dom.pendingFrames()).toBe(0);
  });

  it('draws idle data once, animates while active and stops after the final snapshot', async () => {
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(1);
    expect(dom.pendingFrames()).toBe(0);
    await act(() => emit('minimap:state', snapshot({ active: true })));
    dom.flushFrames();
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(3);
    await act(() => emit('minimap:state', snapshot()));
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(4);
    expect(dom.pendingFrames()).toBe(0);
  });

  it('coalesces idle size changes and repaints at the new pixel ratio', async () => {
    dom.flushFrames();
    expect(dom.pendingFrames()).toBe(0);
    const canvas = dom.document.body.elements('canvas')[0];
    Object.assign(canvas.parentNode!, { clientWidth: 260, clientHeight: 200 });
    resize();
    resize();
    expect(dom.pendingFrames()).toBe(1);
    dom.flushFrames();
    expect(clear).toHaveBeenLastCalledWith(0, 0, 260, 200);
    Object.assign(window, { devicePixelRatio: 1.5 });
    dprQuery.dispatchEvent(new Event('change'));
    dom.flushFrames();
    expect(canvas).toMatchObject({ width: 390, height: 300 });
    Object.assign(window, { devicePixelRatio: 2 });
    await emit('tauri://scale-change', { scaleFactor: 2 });
    dom.flushFrames();
    expect(canvas).toMatchObject({ width: 520, height: 400 });
    expect(dom.pendingFrames()).toBe(0);
  });

  it('redraws a restored canvas without starting another animation loop', () => {
    dom.flushFrames();
    dom.document.body.elements('canvas')[0].dispatchEvent(new WorkbenchEvent('contextrestored'));
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(2);
    expect(dom.pendingFrames()).toBe(0);
  });

  it('keeps a manually placed target pulsing before the task starts', async () => {
    await act(() => emit('minimap:config', { windowMode: 'windowed' }));
    await act(() => emit('minimap:state', snapshot({ island_id: 'home' })));
    dom.flushFrames();
    expect(dom.pendingFrames()).toBe(0);
    const navigate = dom.document.body.elements('button').find(
      (button) => button.getAttribute('aria-label') === i18n.t('minimap.toolNavigate'),
    );
    await act(() => navigate!.click());
    const canvas = dom.document.body.elements('canvas')[0];
    Object.assign(canvas, { getBoundingClientRect: () => ({ left: 0, top: 0 }) });
    await act(async () => {
      canvas.dispatchEvent(Object.assign(new WorkbenchEvent('pointerdown'), { clientX: 40, clientY: 40 }));
    });
    dom.flushFrames();
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(3);
    expect(dom.pendingFrames()).toBe(1);
  });

  it('resumes with the latest state when the hidden window reopens', async () => {
    const visible = (show: boolean) => {
      Object.assign(dom.document, { hidden: !show });
      dom.document.dispatchEvent(new WorkbenchEvent('visibilitychange'));
    };
    visible(false);
    await act(() => emit('minimap:state', snapshot({ active: true })));
    dom.flushFrames();
    expect(clear).not.toHaveBeenCalled();
    visible(true);
    dom.flushFrames();
    expect(clear).toHaveBeenCalledTimes(1);
    expect(dom.pendingFrames()).toBe(1);
    visible(false);
    expect(dom.pendingFrames()).toBe(0);
  });
});
