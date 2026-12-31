import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useAppStore } from '@/stores/appStore';
// The @ alias resolves to a Vitest stub. Exercise the actual WebUI transport here.
import { obsycService } from '../src/services/obsycService';
import { stopInstanceTasks } from '@/services/taskStopService';

describe('taskStopService & obsycService.isRunning (Issue #207)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    useAppStore.setState({
      instances: [{ id: 'inst-1', name: 'Flow', selectedTasks: [], isRunning: true, activeRunId: 'A' }],
    });
  });

  afterEach(() => {
    useAppStore.setState(useAppStore.getInitialState(), true);
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('propagates network/HTTP errors in WebUI obsycService.isRunning instead of returning false', async () => {
    vi.stubGlobal('window', { location: { host: 'localhost' } });
    vi.stubGlobal('fetch', vi.fn()
      .mockResolvedValueOnce(new Response('unavailable', { status: 500 }))
      .mockResolvedValueOnce(Response.json({ instances: { 'inst-1': { is_running: true } } }))
      .mockResolvedValueOnce(Response.json({ instances: { 'inst-1': { is_running: false } } })));
    await expect(obsycService.isRunning('inst-1')).rejects.toThrow('500');
    await expect(obsycService.isRunning('inst-1')).resolves.toBe(true);
    await expect(obsycService.isRunning('inst-1')).resolves.toBe(false);
  });

  it('sends exactly one stop and waits through transient read failures', async () => {
    const stop = vi.spyOn(obsycService, 'stopTask').mockResolvedValue('requested');
    vi.spyOn(obsycService, 'getAllStates')
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(null)
      .mockResolvedValue({ instances: {} } as Awaited<ReturnType<typeof obsycService.getAllStates>>);
    const waiting = stopInstanceTasks('inst-1');
    await vi.advanceTimersByTimeAsync(600);
    expect(await waiting).toBe(true);
    expect(stop).toHaveBeenCalledExactlyOnceWith('inst-1', 'A');
  });

  it('waits for collection without changing a terminal result into cancellation', async () => {
    const stop = vi.spyOn(obsycService, 'stopTask');
    vi.spyOn(obsycService, 'getAllStates')
      .mockResolvedValueOnce({ instances: { 'inst-1': { isRunning: true, activeRun: { id: 'A' } } } } as Awaited<ReturnType<typeof obsycService.getAllStates>>)
      .mockResolvedValue({ instances: {} } as Awaited<ReturnType<typeof obsycService.getAllStates>>);
    const waiting = stopInstanceTasks('inst-1', 'A', 'collect');
    await vi.advanceTimersByTimeAsync(250);
    expect(await waiting).toBe(true);
    expect(stop).not.toHaveBeenCalled();
  });

  it('never stops or clears a replacement run', async () => {
    const stop = vi.spyOn(obsycService, 'stopTask').mockResolvedValue('noLongerActive');
    vi.spyOn(obsycService, 'getAllStates').mockResolvedValue({
      instances: { 'inst-1': { isRunning: true, activeRun: { id: 'B' } } },
    } as Awaited<ReturnType<typeof obsycService.getAllStates>>);
    useAppStore.setState({
      instances: [{ ...useAppStore.getState().instances[0], activeRunId: 'B' }],
    });
    expect(await stopInstanceTasks('inst-1', 'A')).toBe(false);
    expect(stop).toHaveBeenCalledExactlyOnceWith('inst-1', 'A');
    expect(useAppStore.getState().instances[0]).toMatchObject({ isRunning: true, activeRunId: 'B' });
  });

  it('fails closed when the host cannot confirm release', async () => {
    vi.spyOn(obsycService, 'stopTask').mockResolvedValue('alreadyStopping');
    vi.spyOn(obsycService, 'getAllStates').mockResolvedValue(null);
    const waiting = stopInstanceTasks('inst-1');
    await vi.advanceTimersByTimeAsync(12000);
    expect(await waiting).toBe(false);
  });
});
