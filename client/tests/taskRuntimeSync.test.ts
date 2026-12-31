import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  getAllStates: vi.fn(),
  stopAgent: vi.fn(),
  state: {
    instances: [{ id: 'q', isRunning: true }],
    restoreBackendStates: vi.fn(),
    updateInstance: vi.fn(),
    setInstanceCurrentTaskId: vi.fn(),
    clearScheduleExecution: vi.fn(),
    setInstanceTaskStatus: vi.fn(),
    registerTaskIdName: vi.fn(),
  },
}));
vi.mock('@/stores/appStore', () => ({ useAppStore: { getState: () => mocks.state } }));
vi.mock('@/services/obsycService', () => ({ obsycService: mocks }));

import { beginTaskStart, reconcileStartError, refreshBackendStates, registerSubmittedTaskNames } from '@/services/taskRuntimeSync';

const snapshot = (isRunning: boolean) => ({
  instances: { q: { isRunning, taskRunState: { mappings: { 21: 'b', 23: 'c' } } } },
});

beforeEach(() => {
  vi.clearAllMocks();
  mocks.state.instances = [{ id: 'q', isRunning: true }];
  mocks.state.restoreBackendStates.mockImplementation((data) => {
    if (data.instances.q) mocks.state.instances[0].isRunning = data.instances.q.isRunning;
  });
});

describe('start error recovery', () => {
  it.each([true, false])('preserves a different running queue (cancelled=%s)', async (cancelled) => {
    mocks.getAllStates.mockResolvedValueOnce(snapshot(true));
    await reconcileStartError('q', cancelled);
    expect(mocks.stopAgent).not.toHaveBeenCalled();
    expect(mocks.state.clearScheduleExecution).not.toHaveBeenCalled();
    expect(mocks.state.setInstanceCurrentTaskId).not.toHaveBeenCalled();
    expect(mocks.state.setInstanceTaskStatus).not.toHaveBeenCalled();
  });

  it('clears idle scheduling without reporting cancellation as failure', async () => {
    mocks.getAllStates.mockResolvedValueOnce(snapshot(false));
    await reconcileStartError('q', true);
    expect(mocks.state.clearScheduleExecution).toHaveBeenCalledWith('q');
    expect(mocks.state.setInstanceTaskStatus).not.toHaveBeenCalled();
  });

  it('retries a missing snapshot without forcing the newer queue idle', async () => {
    vi.useFakeTimers();
    try {
      mocks.getAllStates.mockResolvedValueOnce(null).mockResolvedValueOnce(snapshot(true));
      const recovery = reconcileStartError('q', true);
      await vi.advanceTimersByTimeAsync(300);
      await recovery;
      expect(mocks.getAllStates).toHaveBeenCalledTimes(2);
      expect(mocks.state.clearScheduleExecution).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it('clears optimistic running state for a destroyed instance', async () => {
    mocks.getAllStates.mockResolvedValueOnce({ instances: {} });
    await reconcileStartError('q', false);
    expect(mocks.state.updateInstance).toHaveBeenCalledWith('q', { isRunning: false });
    expect(mocks.state.setInstanceTaskStatus).toHaveBeenCalledWith('q', 'Failed');
  });

  it.each([true, false])('recovers after two missed snapshots unless replaced (restart=%s)', async (restart) => {
    vi.useFakeTimers();
    try {
      mocks.getAllStates.mockResolvedValueOnce(null).mockResolvedValueOnce(null).mockResolvedValueOnce(snapshot(false));
      const recovering = reconcileStartError('q', false);
      await vi.advanceTimersByTimeAsync(300);
      await recovering;
      expect(mocks.state.clearScheduleExecution).not.toHaveBeenCalled();
      if (restart) beginTaskStart('q');
      await vi.advanceTimersByTimeAsync(1000);
      expect(mocks.state.clearScheduleExecution).toHaveBeenCalledTimes(restart ? 0 : 1);
      expect(mocks.state.instances[0].isRunning).toBe(restart);
    } finally {
      mocks.getAllStates.mockReset();
      vi.useRealTimers();
    }
  });

  it('keeps a completion refresh for other instances when a new queue starts', async () => {
    const data = { instances: { ...snapshot(false).instances, other: snapshot(false).instances.q } };
    mocks.getAllStates.mockResolvedValueOnce(data);
    const completion = refreshBackendStates(true);
    beginTaskStart('other');
    await expect(completion).resolves.toBe(true);
    expect(mocks.state.restoreBackendStates).toHaveBeenCalledWith(data, {
      skipRunningState: false,
      skipRunningFor: new Set(['other']),
    });
    expect(mocks.state.instances[0].isRunning).toBe(false);

    mocks.getAllStates.mockResolvedValueOnce(data);
    await refreshBackendStates(true);
    expect(mocks.state.restoreBackendStates).toHaveBeenLastCalledWith(data, { skipRunningState: false });
  });

  it('ignores a late idle snapshot after a newer state event', async () => {
    let release!: (data: ReturnType<typeof snapshot>) => void;
    mocks.getAllStates.mockReturnValueOnce(new Promise((resolve) => { release = resolve; }));
    const old = reconcileStartError('q', false);
    mocks.getAllStates.mockResolvedValueOnce(snapshot(true));
    await refreshBackendStates(false);
    release(snapshot(false));
    await old;
    expect(mocks.state.restoreBackendStates).toHaveBeenCalledTimes(1);
    expect(mocks.state.restoreBackendStates).toHaveBeenCalledWith(snapshot(true), { skipRunningState: false });
    expect(mocks.state.clearScheduleExecution).not.toHaveBeenCalled();
  });
});

describe('task log names', () => {
  const names = new Map([['a', 'A'], ['b', 'B'], ['c', 'C']]);
  it('maps later successes by selected ID when an earlier submission failed', async () => {
    mocks.getAllStates.mockResolvedValueOnce(snapshot(true));
    await registerSubmittedTaskNames('q', [21, 23], names);
    expect(mocks.state.registerTaskIdName.mock.calls).toEqual([[21, 'B'], [23, 'C']]);
  });
  it('does not guess when the mapping is unavailable', async () => {
    mocks.getAllStates.mockResolvedValueOnce(null);
    await registerSubmittedTaskNames('q', [21], names);
    expect(mocks.state.registerTaskIdName).not.toHaveBeenCalled();
  });
  it('uses the original order without another request on full success', async () => {
    await registerSubmittedTaskNames('q', [1, 2, 3], names);
    expect(mocks.getAllStates).not.toHaveBeenCalled();
    expect(mocks.state.registerTaskIdName.mock.calls).toEqual([[1, 'A'], [2, 'B'], [3, 'C']]);
  });
});
