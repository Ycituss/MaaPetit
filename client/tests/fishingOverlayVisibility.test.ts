import { describe, expect, it, vi } from 'vitest';

import {
  activeIslandActivity,
  beachcombingInstance,
  fishingInstance,
  islandTask,
  overlayDragUpdate,
  isBeachcombingOverlayActive,
  isFishingOverlayActive,
  isIslandOverlayActive,
  residentAssistStatus,
  resolveOverlaySyncState,
  shouldShowFishingOverlay,
} from '@/hooks/useFishingOverlaySync';
import type { Instance, ProjectInterface, SelectedTask } from '@/types/interface';
import {
  applyIncomingOverlayConfig,
  createOverlaySyncQueue,
  initializeOverlayConfigSubscription,
} from '@/utils/fishingOverlayProtocol';

const PROJECT_INTERFACE: Pick<ProjectInterface, 'task'> = {
  task: [
    { name: 'claim_mail', label: '领取邮件', entry: 'Obsyc_ClaimMail' },
    { name: 'fishing_inland_lake', label: '鱼塘自动钓鱼', entry: 'Obsyc_InlandLakeFishing' },
    { name: 'fishing_coastal', label: '海岸巡逻自动钓鱼', entry: 'Obsyc_CoastalFishing' },
    { name: 'fishing_bazaar_bridge', label: '星空街市绕桥钓鱼', entry: 'Obsyc_BazaarBridgeFishing' },
    { name: 'beachcombing', label: '海岸巡逻自动赶海', entry: 'Obsyc_Beachcombing' },
    { name: 'auto_cook', label: '自动做菜', entry: 'Obsyc_AutoCook' },
    { name: 'close_game', label: '关闭游戏', entry: 'Obsyc_CloseGame' },
  ],
};

function makeTask(
  id: string,
  taskName: string,
  enabled = true,
  customName?: string,
): SelectedTask {
  return {
    id,
    taskName,
    enabled,
    expanded: false,
    optionValues: {},
    customName,
  };
}

function makeInstance(
  id: string,
  isRunning: boolean,
  selectedTasks: SelectedTask[],
): Pick<Instance, 'id' | 'isRunning' | 'selectedTasks'> {
  return { id, isRunning, selectedTasks };
}

describe('fishing overlay visibility & active detection', () => {
  it('follows the assist switch through task pauses, non-task pauses, resumption and shutdown', () => {
    expect(residentAssistStatus({ enabled: false, status: 'off', pauseReason: null })).toBe('disabled');
    expect(residentAssistStatus({ enabled: true, status: 'waiting', pauseReason: null })).toBe('enabled');
    expect(residentAssistStatus({ enabled: true, status: 'paused', pauseReason: 'task' })).toBe('pausedByTask');
    expect(residentAssistStatus({ enabled: true, status: 'paused', pauseReason: 'update' })).toBe('paused');
    expect(residentAssistStatus({ enabled: true, status: 'paused', pauseReason: 'reconnect' })).toBe('paused');
    expect(residentAssistStatus({ enabled: true, status: 'paused', pauseReason: null })).toBe('paused');
    expect(residentAssistStatus({ enabled: true, status: 'paused' })).toBe('paused');
    expect(residentAssistStatus({ enabled: true, status: 'running', pauseReason: null })).toBe('enabled');
    expect(residentAssistStatus({ enabled: false, status: 'paused', pauseReason: 'task' })).toBe('disabled');
  });

  it('stays inactive when no fishing task is running', () => {
    const active = isFishingOverlayActive({
      instances: [
        makeInstance('inst-1', false, [makeTask('t1', 'fishing_coastal', true)]),
        makeInstance('inst-2', true, [makeTask('t2', 'auto_cook', true)]),
      ],
      instanceTaskRunStatus: {
        'inst-2': { t2: 'running' },
      },
      projectInterface: PROJECT_INTERFACE,
    });

    expect(active).toBe(false);
    expect(shouldShowFishingOverlay(true, 'fishing', active)).toBe(false);
    expect(shouldShowFishingOverlay(true, 'fishing', active, true)).toBe(true);
    expect(shouldShowFishingOverlay(true, 'always', active)).toBe(true);
    expect(shouldShowFishingOverlay(false, 'always', true)).toBe(false);
    expect(shouldShowFishingOverlay(false, 'fishing', false, true)).toBe(false);
  });

  it.each(['fishing_coastal', 'fishing_inland_lake', 'fishing_bazaar_bridge'])(
    'shows the overlay while %s runs',
    (name) => {
      expect(isFishingOverlayActive({
        instances: [makeInstance('inst-1', true, [makeTask('task', name)])],
        projectInterface: PROJECT_INTERFACE,
      })).toBe(true);
    },
  );

  it('activates only during the fishing step in a multi-task instance queue', () => {
    const instance = makeInstance('inst-queue', true, [
      makeTask('t-mail', 'claim_mail', true),
      makeTask('t-fish', 'fishing_coastal', true),
      makeTask('t-close', 'close_game', true),
    ]);

    // 刚点击开始尚未收到后端状态时，首任务是领邮件，不应提前弹出钓鱼悬浮窗
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {},
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 领邮件执行中
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'running', 't-fish': 'pending', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 领邮件刚结束，即将进入钓鱼任务
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'pending', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 钓鱼任务执行中
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'running', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 钓鱼已结束，进入关闭游戏阶段时立即退出挂机态
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'succeeded', 't-close': 'running' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 全部任务终态但 isRunning 尚未回落的一帧也应返回 false
    expect(
      isFishingOverlayActive({
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'succeeded', 't-close': 'succeeded' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);
  });

  it('activates immediately when a standalone fishing preset starts and supports single-task runs', () => {
    const fishingPreset = makeInstance('inst-fish', true, [
      makeTask('t-fish', 'fishing_bazaar_bridge', true),
      makeTask('t-close', 'close_game', false),
    ]);

    expect(
      isFishingOverlayActive({
        instances: [fishingPreset],
        instanceTaskRunStatus: {},
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 未勾选但被单任务触发运行的钓鱼任务同样生效
    const singleRunInstance = makeInstance('inst-single', true, [
      makeTask('t-fish', 'custom_task', false, '自定义钓鱼'),
    ]);
    expect(
      isFishingOverlayActive({
        instances: [singleRunInstance],
        instanceTaskRunStatus: {
          'inst-single': { 't-fish': 'running' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);
  });

  it('activates the beachcombing island scene while leaving fishingInstance fishing-only', () => {
    const beachInst = makeInstance('inst-beach', true, [
      makeTask('t-mail', 'claim_mail', true),
      makeTask('t-beach', 'beachcombing', true),
      makeTask('t-close', 'close_game', true),
    ]);

    expect(
      activeIslandActivity({
        instances: [beachInst],
        instanceTaskRunStatus: { 'inst-beach': { 't-mail': 'running', 't-beach': 'pending' } },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBeNull();

    const runningState = {
      instances: [beachInst],
      instanceTaskRunStatus: { 'inst-beach': { 't-mail': 'succeeded' as const, 't-beach': 'running' as const } },
      projectInterface: PROJECT_INTERFACE,
    };
    expect(activeIslandActivity(runningState)).toEqual({ instance: beachInst, scene: 'beachcombing' });
    expect(isIslandOverlayActive(runningState)).toBe(true);
    expect(isBeachcombingOverlayActive(runningState)).toBe(true);
    expect(beachcombingInstance(runningState)).toBe(beachInst);
    expect(fishingInstance(runningState)).toBeNull();
    expect(isFishingOverlayActive(runningState)).toBe(false);

    const customBeach = makeInstance('inst-custom', true, [
      makeTask('t-custom', 'custom_task', false, '自定义赶海'),
    ]);
    expect(
      activeIslandActivity({
        instances: [customBeach],
        instanceTaskRunStatus: { 'inst-custom': { 't-custom': 'running' } },
        projectInterface: PROJECT_INTERFACE,
      })?.scene,
    ).toBe('beachcombing');

    // Multi-instance: active selected instance runs beachcombing while another instance runs fishing
    const fishInst = makeInstance('inst-fish-bg', true, [
      makeTask('t-fish', 'fishing_inland_lake', true),
    ]);
    const mixedState = {
      instances: [beachInst, fishInst],
      activeInstanceId: 'inst-beach',
      instanceTaskRunStatus: {
        'inst-beach': { 't-mail': 'succeeded' as const, 't-beach': 'running' as const },
        'inst-fish-bg': { 't-fish': 'running' as const },
      },
      projectInterface: PROJECT_INTERFACE,
    };
    expect(activeIslandActivity(mixedState)).toEqual({ instance: beachInst, scene: 'beachcombing' });
    expect(beachcombingInstance(mixedState)).toBe(beachInst);
    expect(fishingInstance(mixedState)).toBe(fishInst);
    expect(isFishingOverlayActive(mixedState)).toBe(true);
  });
});

describe('fishing overlay sync queue and config ordering', () => {
  it('coalesces rapid preview/toggle updates and sends strictly monotonic syncSeq', async () => {
    const sent: Array<{ enabled: boolean; preview: boolean; syncSeq: number }> = [];
    let releaseFirst!: () => void;
    const firstBlocked = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });

    const queue = createOverlaySyncQueue<{ enabled: boolean; preview: boolean }>(async (payload) => {
      sent.push(payload);
      if (sent.length === 1) {
        await firstBlocked;
      }
    });

    // 1. 开启预览（首个请求进入在途）
    queue.enqueue({ enabled: true, preview: true });
    // 2. 在途期间快速修改为关闭预览，随后立刻关闭总开关
    queue.enqueue({ enabled: true, preview: false });
    queue.enqueue({ enabled: false, preview: false });

    expect(sent).toEqual([{ enabled: true, preview: true, syncSeq: 1 }]);

    // 释放首个在途请求后，仅下发合并后的最终态（seq=3），绝不回放中间态或乱序覆写
    releaseFirst();
    await vi.waitFor(() => {
      expect(sent).toHaveLength(2);
    });
    expect(sent).toEqual([
      { enabled: true, preview: true, syncSeq: 1 },
      { enabled: false, preview: false, syncSeq: 3 },
    ]);
    expect(queue.getLastSeq()).toBe(3);
  });

  it('continues draining newer updates after a failed sync call', async () => {
    const sent: number[] = [];
    const errors: unknown[] = [];
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });

    const queue = createOverlaySyncQueue<{ enabled: boolean }>(
      async (payload) => {
        sent.push(payload.syncSeq);
        if (payload.syncSeq === 1) {
          await firstGate;
          throw new Error('transient ipc failure');
        }
      },
      (err) => errors.push(err),
    );

    queue.enqueue({ enabled: true });
    queue.enqueue({ enabled: false });
    releaseFirst();

    await vi.waitFor(() => {
      expect(sent).toEqual([1, 2]);
    });
    expect(errors).toHaveLength(1);
  });

  it('normalizes malformed server values at the IPC boundary and preserves omitted fields', () => {
    const state = { configSeq: 2, gameServer: 'us' };
    for (const gameServer of ['', 'unknown', 'constructor', null]) {
      const patch = { configSeq: 3, gameServer };
      expect(applyIncomingOverlayConfig<{ configSeq: number; gameServer: unknown }>(
        state, 2, patch,
      ).nextConfig.gameServer).toBe('cn');
    }
    expect(applyIncomingOverlayConfig(state, 2, { configSeq: 3 }).nextConfig.gameServer).toBe('us');
    expect(applyIncomingOverlayConfig(state, 2, { configSeq: 1, gameServer: '' }).nextConfig).toBe(state);
  });

  it('subscribes before fetching snapshot and prevents stale snapshots from overwriting newer events', async () => {
    const order: string[] = [];
    let emitEvent!: (cfg: { visible: boolean; configSeq: number }) => void;
    let resolveSnapshot!: (cfg: { visible: boolean; configSeq: number }) => void;

    let state = { visible: false, configSeq: 0 };
    let lastSeq = -1;
    const apply = (incoming: Partial<{ visible: boolean; configSeq: number }>) => {
      const res = applyIncomingOverlayConfig(state, lastSeq, incoming);
      if (res.applied) {
        state = res.nextConfig;
        lastSeq = res.nextSeq;
      }
    };

    const initPromise = initializeOverlayConfigSubscription<{ visible: boolean; configSeq: number }>(
      {
        subscribe: async (onEvent) => {
          order.push('subscribe');
          emitEvent = onEvent;
          return () => order.push('unlisten');
        },
        fetchSnapshot: async () => {
          order.push('fetchSnapshot');
          return await new Promise((resolve) => {
            resolveSnapshot = resolve;
          });
        },
        onConfig: apply,
      },
      () => false,
    );

    await vi.waitFor(() => {
      expect(order).toEqual(['subscribe', 'fetchSnapshot']);
    });

    // 快照返回前已收到较新的隐藏事件（seq=5, visible=false）
    emitEvent({ visible: false, configSeq: 5 });
    expect(state).toEqual({ visible: false, configSeq: 5 });

    // 迟到的旧快照（seq=4, visible=true）必须被忽略，不能重新打开前端轮询
    resolveSnapshot({ visible: true, configSeq: 4 });
    const unlisten = await initPromise;
    expect(state).toEqual({ visible: false, configSeq: 5 });

    // 后续更新的恢复显示事件（seq=6, visible=true）正常生效
    emitEvent({ visible: true, configSeq: 6 });
    expect(state).toEqual({ visible: true, configSeq: 6 });

    unlisten();
    expect(order).toEqual(['subscribe', 'fetchSnapshot', 'unlisten']);
  });

  it('allocates distinct syncSession across remounted queues so new queue resets seq while stale in-flight request is identifiable', async () => {
    let nextSessionId = 0;
    const allocateSession = async () => ++nextSessionId;
    const received: Array<{ enabled: boolean; preview: boolean; syncSession?: number; syncSeq: number }> = [];

    let oldSendStarted = false;
    let releaseOldInFlight!: () => void;
    const oldGate = new Promise<void>((resolve) => {
      releaseOldInFlight = resolve;
    });

    // 模拟旧队列（session=1）已有在途请求尚未到达后端
    const oldQueue = createOverlaySyncQueue<{ enabled: boolean; preview: boolean }>({
      initSession: allocateSession,
      send: async (payload) => {
        if (payload.syncSeq === 1) {
          oldSendStarted = true;
          await oldGate;
        }
        received.push(payload);
      },
    });
    oldQueue.enqueue({ enabled: true, preview: true });

    // 等待旧队列进入在途发送后再卸载并挂载新队列（模拟前端重载/重挂）
    await vi.waitFor(() => {
      expect(oldSendStarted).toBe(true);
    });
    oldQueue.dispose();

    const newQueue = createOverlaySyncQueue<{ enabled: boolean; preview: boolean }>({
      initSession: allocateSession,
      send: async (payload) => {
        received.push(payload);
      },
    });
    newQueue.enqueue({ enabled: false, preview: false });

    await vi.waitFor(() => {
      expect(received).toHaveLength(1);
    });
    expect(received[0]).toEqual({
      enabled: false,
      preview: false,
      syncSession: 2,
      syncSeq: 1,
    });

    // 旧队列的迟到在途请求携带旧 session=1 到达，Rust 端按 session=1 < last_sync_session=2 丢弃
    releaseOldInFlight();
    await vi.waitFor(() => {
      expect(received).toHaveLength(2);
    });
    expect(received[1]).toEqual({
      enabled: true,
      preview: true,
      syncSession: 1,
      syncSeq: 1,
    });
    expect(received[0].syncSession!).toBeGreaterThan(received[1].syncSession!);
  });

  it('preserves pending payload and retries with bounded delay after transient initSession failure', async () => {
    vi.useFakeTimers();
    try {
      let attempts = 0;
      const sent: Array<{ enabled: boolean; syncSession?: number; syncSeq: number }> = [];
      const errors: unknown[] = [];

      const queue = createOverlaySyncQueue<{ enabled: boolean }>({
        initSession: async () => {
          attempts += 1;
          if (attempts === 1) {
            throw new Error('transient session init failure');
          }
          return 9;
        },
        send: async (payload) => {
          sent.push(payload);
        },
        onError: (err) => errors.push(err),
        sessionRetryDelaysMs: [100, 200],
      });

      queue.enqueue({ enabled: true });
      await vi.advanceTimersByTimeAsync(0);
      expect(attempts).toBe(1);
      expect(sent).toEqual([]);
      expect(errors).toHaveLength(1);

      // 延迟 100ms 自动重试并送达被保留的最新快照
      await vi.advanceTimersByTimeAsync(100);
      expect(attempts).toBe(2);
      expect(sent).toEqual([{ enabled: true, syncSession: 9, syncSeq: 1 }]);
      queue.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it('caps session retries on repeated failure, delivers updated pending, and cancels retry on dispose', async () => {
    vi.useFakeTimers();
    try {
      // 1. 连续失败达到重试上限后停止无限重试
      let failedAttempts = 0;
      const exhaustedQueue = createOverlaySyncQueue<{ enabled: boolean }>({
        initSession: async () => {
          failedAttempts += 1;
          throw new Error('persistent failure');
        },
        send: async () => {},
        sessionRetryDelaysMs: [50, 100],
      });
      exhaustedQueue.enqueue({ enabled: true });
      await vi.advanceTimersByTimeAsync(0);
      expect(failedAttempts).toBe(1);
      await vi.advanceTimersByTimeAsync(50);
      expect(failedAttempts).toBe(2);
      await vi.advanceTimersByTimeAsync(100);
      expect(failedAttempts).toBe(3);
      await vi.advanceTimersByTimeAsync(1000);
      expect(failedAttempts).toBe(3);
      exhaustedQueue.dispose();

      // 2. 等待重试期间更新 pending，并在 dispose 后取消待触发定时器
      let cancelAttempts = 0;
      const cancelQueue = createOverlaySyncQueue<{ enabled: boolean }>({
        initSession: async () => {
          cancelAttempts += 1;
          throw new Error('transient failure');
        },
        send: async () => {},
        sessionRetryDelaysMs: [100, 200],
      });
      cancelQueue.enqueue({ enabled: true });
      await vi.advanceTimersByTimeAsync(0);
      expect(cancelAttempts).toBe(1);
      cancelQueue.dispose();
      await vi.advanceTimersByTimeAsync(500);
      expect(cancelAttempts).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('island delivery and positioning', () => {
  it('retries a failed final close with the same sequence number and bounded delays', async () => {
    vi.useFakeTimers();
    const send = vi.fn().mockRejectedValue(new Error('IPC'));
    const queue = createOverlaySyncQueue({ send, sessionRetryDelaysMs: [50, 100] });
    try {
      queue.enqueue({ enabled: false });
      await vi.advanceTimersByTimeAsync(49);
      expect(send).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(1000);
      expect(send).toHaveBeenCalledTimes(3);
      expect(send).toHaveBeenLastCalledWith({ enabled: false, syncSeq: 1 });
    } finally {
      queue.dispose();
      vi.useRealTimers();
    }
  });

  it('supersedes a failed close and cancels retries on disposal', async () => {
    vi.useFakeTimers();
    const send = vi.fn().mockRejectedValue(new Error('IPC'));
    const queue = createOverlaySyncQueue({ send, sessionRetryDelaysMs: [100] });
    try {
      queue.enqueue({ enabled: false });
      await vi.advanceTimersByTimeAsync(10);
      queue.enqueue({ enabled: true });
      await vi.advanceTimersByTimeAsync(10);
      expect(send).toHaveBeenLastCalledWith({ enabled: true, syncSeq: 2 });
      queue.dispose();
      await vi.advanceTimersByTimeAsync(1000);
      expect(send).toHaveBeenCalledTimes(2);
    } finally {
      queue.dispose();
      vi.useRealTimers();
    }
  });

  it('keeps the active preset when a drag from the previous area arrives late', () => {
    expect(overlayDragUpdate('game', 'desktop', -30, 40)).toEqual({ desktopCustomX: -30, desktopCustomY: 40 });
    expect(overlayDragUpdate('desktop', 'game', 100, 200)).toEqual({ customX: 100, customY: 200 });
    expect(overlayDragUpdate('game', 'game', 99.8, 200)).toEqual({ position: 'custom', customX: 100, customY: 200 });
  });
});

describe('native scene ownership', () => {
  const state = {
    instances: [
      { ...makeInstance('a', true, [makeTask('s', 'beachcombing')]), activeRunId: 'shore-run' },
      { ...makeInstance('b', true, [makeTask('f', 'fishing_coastal')]), activeRunId: 'fish-run' },
    ],
    instanceTaskRunStatus: { a: { s: 'running' }, b: { f: 'running' } } as const,
    projectInterface: PROJECT_INTERFACE,
  };
  it('selects only a running step and binds its run and instance', () => {
    expect(islandTask(state, 'auto')).toEqual({ scene: 'shore', run: 'shore-run', instance: 'a' });
    expect(islandTask(state, 'fish')?.run).toBe('fish-run');
    expect(islandTask(state, 'insect')).toBeNull();
    expect(islandTask({ ...state, instanceTaskRunStatus: { a: { s: 'pending' } } }, 'auto')).toBeNull();
    expect(islandTask({ ...state, activeInstanceId: 'b' }, 'auto')?.scene).toBe('fish');
  });
  it('does not switch when a different running task is renamed', () => {
    const instances = [makeInstance('a', true, [makeTask('s', 'auto_cook', true, '钓鱼')])];
    expect(islandTask({ ...state, instances }, 'auto')).toBeNull();
  });

  it('binds Six Fishing to the current native task and ignores route-only runs', () => {
    const task = makeTask('s', 'six_fishing');
    const current = {
      ...state,
      activeInstanceId: 'a',
      instances: [{ ...makeInstance('a', true, [task]), activeRunId: 'six' }],
      obsycTaskIdMapping: { a: { 11: 'prev', 12: 's' } },
      projectInterface: { task: [{ name: 'six_fishing', label: '六池', entry: 'Obsyc_SixFishing' }] },
    };
    expect(islandTask(current, 'auto')).toMatchObject({ run: 'six', scene: 'fish', taskId: 12 });
    expect(islandTask({ ...current, projectInterface: null }, 'fish')?.scene).toBe('fish');
    expect(islandTask({ ...current, instanceTaskRunStatus: {} }, 'auto')).toBeNull();
    task.optionValues.SixFishing_RouteOnly = { type: 'switch', value: true };
    expect(islandTask(current, 'auto')).toBeNull();
    expect(islandTask({ ...current, projectInterface: null }, 'fish')).toBeNull();
  });

  it('only keeps the previous automatic scene for the instance that ran it', () => {
    const idle = (activeInstanceId: string) => resolveOverlaySyncState({
      enabled: true, trackActive: true, uiMode: 'dynamic-island', islandSceneMode: 'auto',
      showMode: 'always', preview: false, residentRun: null,
      lastAutoInstance: 'a', lastAutoScene: 'beachcombing',
      activeTaskState: { ...state, activeInstanceId, instanceTaskRunStatus: {} },
    });
    expect(idle('a').resourceScene).toBe('beachcombing');
    expect(idle('b')).toMatchObject({ resourceScene: 'fish', ownerInstance: 'b', fishingRunId: null });
  });

  it('keeps a non-selected running instance from driving the island', () => {
    expect(islandTask({ ...state, activeInstanceId: 'missing' }, 'auto')).toBeNull();
  });

  it('routes running beachcombing in auto mode to the rich beachcombing scene immediately', () => {
    const resolved = resolveOverlaySyncState({
      enabled: true,
      trackActive: true,
      uiMode: 'dynamic-island',
      islandSceneMode: 'auto',
      showMode: 'fishing',
      preview: false,
      activeTaskState: { ...state, activeInstanceId: 'a' },
      residentRun: 'resident-run',
    });
    expect(resolved.resourceScene).toBe('beachcombing');
    expect(resolved.islandScene).toBe('shore');
    expect(resolved.fishingActive).toBe(true);
    expect(resolved.harvestInstance).toBeNull();
    expect(resolved.watchHarvest).toBe(false);
    expect(resolved.fishingRunId).toBe('shore-run');
    expect(resolved.visible).toBe(true);
    expect(resolved.loadResources).toBe(true);
  });

  it('does not treat Obsyc_DailyRoutine as a resident harvest source', () => {
    const dailyInterface: Pick<ProjectInterface, 'task'> = {
      task: [
        ...PROJECT_INTERFACE.task,
        { name: 'daily_routine', label: '日常一条龙', entry: 'Obsyc_DailyRoutine' },
      ],
    };
    const dailyState = {
      instances: [{ ...makeInstance('d', true, [makeTask('t', 'daily_routine')]), activeRunId: 'daily-run' }],
      activeInstanceId: 'd',
      instanceTaskRunStatus: { d: { t: 'running' } } as const,
      projectInterface: dailyInterface,
    };
    const resolved = resolveOverlaySyncState({
      enabled: true,
      trackActive: true,
      uiMode: 'dynamic-island',
      islandSceneMode: 'auto',
      showMode: 'fishing',
      preview: false,
      activeTaskState: dailyState,
      residentRun: null,
    });
    expect(resolved.task).toBeNull();
    expect(resolved.watchHarvest).toBe(false);
    expect(resolved.harvestInstance).toBeNull();
    expect(resolved.fishingRunId).toBeNull();
    expect(resolved.visible).toBe(false);
    expect(resolved.loadResources).toBe(false);
  });

  it('does not fall back fishingRunId to residentRun when not watching harvest', () => {
    const classic = resolveOverlaySyncState({
      enabled: true,
      trackActive: true,
      uiMode: 'classic',
      islandSceneMode: 'auto',
      showMode: 'always',
      preview: false,
      activeTaskState: { instances: [], projectInterface: PROJECT_INTERFACE },
      residentRun: 'exploration-run',
    });
    expect(classic.watchHarvest).toBe(false);
    expect(classic.fishingRunId).toBeNull();

    for (const islandSceneMode of ['auto', 'fish'] as const) {
      const always = resolveOverlaySyncState({
        enabled: true,
        trackActive: true,
        uiMode: 'dynamic-island',
        islandSceneMode,
        showMode: 'always',
        preview: false,
        activeTaskState: { instances: [], projectInterface: PROJECT_INTERFACE },
        residentRun: 'exploration-run',
      });
      expect(always.watchHarvest).toBe(false);
      expect(always.fishingRunId).toBeNull();
      expect(always.visible).toBe(true);
      expect(always.loadResources).toBe(true);
    }
  });

  it('keeps fixed scenes aligned across visible, resource loading, and resident standby', () => {
    const idleState = { instances: [], projectInterface: PROJECT_INTERFACE };
    // Activity-only without running task or resident: hidden and no resource spin.
    const idleFixed = resolveOverlaySyncState({
      enabled: true,
      trackActive: true,
      uiMode: 'dynamic-island',
      islandSceneMode: 'shore',
      showMode: 'fishing',
      preview: false,
      activeTaskState: idleState,
      residentRun: null,
    });
    expect(idleFixed.visible).toBe(false);
    expect(idleFixed.watchHarvest).toBe(false);
    expect(idleFixed.loadResources).toBe(false);

    // Activity-only with resident running: standby (visible=false, watchHarvest=true, loadResources=true).
    const residentStandby = resolveOverlaySyncState({
      enabled: true,
      trackActive: true,
      uiMode: 'dynamic-island',
      islandSceneMode: 'insect',
      showMode: 'fishing',
      preview: false,
      activeTaskState: idleState,
      residentRun: 'exp-run',
    });
    expect(residentStandby.visible).toBe(false);
    expect(residentStandby.watchHarvest).toBe(true);
    expect(residentStandby.fishingRunId).toBe('exp-run');
    expect(residentStandby.loadResources).toBe(true);

    // Always-on or preview with fixed scene: visible=true and loadResources=true.
    for (const [showMode, preview] of [
      ['always', false],
      ['fishing', true],
    ] as const) {
      const shown = resolveOverlaySyncState({
        enabled: true,
        trackActive: true,
        uiMode: 'dynamic-island',
        islandSceneMode: 'insect',
        showMode,
        preview,
        activeTaskState: idleState,
        residentRun: null,
      });
      expect(shown.islandScene).toBe('insect');
      expect(shown.visible).toBe(true);
      expect(shown.loadResources).toBe(true);
    }
  });
});
