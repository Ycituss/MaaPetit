import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ConfigEvent } from '@/types/configEvent';

class MockWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: MockWebSocket[] = [];

  readyState = MockWebSocket.CONNECTING;
  url: string;
  private listeners = new Map<string, Set<(event: unknown) => void>>();

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  addEventListener(type: string, cb: (event: unknown) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(cb);
  }

  removeEventListener(type: string, cb: (event: unknown) => void) {
    this.listeners.get(type)?.delete(cb);
  }

  emit(type: string, extra: Record<string, unknown> = {}) {
    const event = { currentTarget: this, ...extra };
    for (const cb of [...(this.listeners.get(type) ?? [])]) {
      cb(event);
    }
  }

  close() {
    this.readyState = MockWebSocket.CLOSED;
  }
}

vi.mock('@/utils/logger', () => ({
  createLogger: () => ({
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    debug: vi.fn(),
  }),
}));

describe('wsService (Issue #208)', () => {
  const reloadMock = vi.fn();

  beforeEach(() => {
    vi.useFakeTimers();
    MockWebSocket.instances = [];
    reloadMock.mockReset();
    vi.stubGlobal('WebSocket', MockWebSocket);
    vi.stubGlobal('window', {
      location: {
        protocol: 'http:',
        hostname: '127.0.0.1',
        host: '127.0.0.1:12701',
        reload: reloadMock,
      },
    });
  });

  afterEach(async () => {
    const wsService = await import('@/services/wsService');
    wsService.disconnect();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.resetModules();
  });

  it('keeps the browser origin and stops reconnecting after logout', async () => {
    const wsService = await import('@/services/wsService');
    vi.stubGlobal('window', { location: { protocol: 'https:', host: 'host.local:8443', reload: reloadMock } });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 401 })));
    wsService.connect();
    const socket = MockWebSocket.instances[0];
    expect(socket.url).toBe('wss://host.local:8443/api/ws');
    socket.emit('open');
    socket.emit('close', { code: 1006 });
    wsService.disconnect();
    await vi.advanceTimersByTimeAsync(5000);
    expect(reloadMock).not.toHaveBeenCalled();
    expect(MockWebSocket.instances).toHaveLength(1);
  });

  it('ignores stale socket events and resets state on disconnect so reconnect does not reload', async () => {
    const wsService = await import('@/services/wsService');
    wsService.connect();
    const first = MockWebSocket.instances[0];
    first.readyState = MockWebSocket.OPEN;
    first.emit('open');
    expect(wsService.isConnected()).toBe(true);

    // Explicit disconnect resets hasEverConnected & unbinds first socket
    wsService.disconnect();
    expect(wsService.isConnected()).toBe(false);

    // Reconnect should NOT trigger window.location.reload()
    wsService.connect();
    const second = MockWebSocket.instances[1];
    second.readyState = MockWebSocket.OPEN;
    second.emit('open');
    expect(reloadMock).not.toHaveBeenCalled();

    // Delayed close from stale first socket must not tear down second socket
    first.emit('close', { code: 1006 });
    expect(wsService.isConnected()).toBe(true);
  });

  it('preserves config revisions and nullable writer IDs across a new subscription', async () => {
    const service = await import('@/services/wsService');
    const received: ConfigEvent[] = [];
    const off = service.onConfigChanged(event => received.push(event));
    const emit = (socket: MockWebSocket, payload: ConfigEvent) =>
      socket.emit('message', { data: JSON.stringify({ type: 'config-changed', payload }) });
    const own = { revision: 4, change: 'writer:1' };
    const external = { revision: 5, change: null };
    service.connect();
    const first = MockWebSocket.instances[0];
    first.emit('open');
    emit(first, own);
    service.disconnect();
    service.connect();
    const current = MockWebSocket.instances[1];
    current.emit('open');
    emit(first, external);
    emit(current, external);
    off();
    emit(current, { revision: 6, change: 'writer:2' });
    expect(received).toEqual([own, external]);
  });

  it('returns to authentication when a dropped connection loses its session', async () => {
    const service = await import('@/services/wsService');
    const heartbeat = Promise.resolve(new Response(null, { status: 401 }));
    const fetch = vi.fn(() => heartbeat);
    vi.stubGlobal('fetch', fetch);
    service.connect();
    const socket = MockWebSocket.instances[0];
    socket.emit('open');
    socket.emit('close', { code: 1006 });
    expect(fetch).toHaveBeenCalledWith('/api/heartbeat', expect.objectContaining({
      cache: 'no-store',
      signal: expect.anything(),
    }));
    await heartbeat;
    expect(reloadMock).toHaveBeenCalledTimes(1);
    expect(service.isConnected()).toBe(false);
  });

  it('separates committed snapshots from legacy journal and radiant notifications', async () => {
    const service = await import('@/services/wsService');
    const snapshot = vi.fn();
    const journal = vi.fn();
    const radiant = vi.fn();
    const off = service.onHarvestSessionCommitted(snapshot);
    const { watchJournal } = await import('@/utils/hostClient');
    watchJournal('fishing-stats-changed', journal);
    watchJournal('harvest-stats-changed', snapshot);
    service.onAgentEvent(radiant);
    service.connect();
    const sock = MockWebSocket.instances[0];
    const payload = {
      v: 1, event_id: 'coastal-0123456789:104', kind: 'harvest.session_committed',
      instance_id: 'i', run_id: 'r', occurred_at: '2026-12-20T16:08:01+08:00', gap: true,
      data: {
        scene: 'fish', session_id: 'coastal-0123456789', revision: 104,
        day_key: '2026-12-20', account_ref: 'acct-0123456789abcdef',
        reason: 'finish', status: 'stopped', stats: { catches: 3 },
      },
    };
    const data = JSON.stringify({ type: 'harvest-session-committed', payload });
    sock.emit('message', { data });
    expect(snapshot).toHaveBeenCalledWith(payload);
    expect(journal).not.toHaveBeenCalled();
    off();
    sock.emit('message', { data });
    sock.emit('message', { data: JSON.stringify({ type: 'fishing-stats-changed' }) });
    expect(snapshot).toHaveBeenCalledTimes(1);
    expect(journal).toHaveBeenCalledTimes(1);
    expect(radiant).not.toHaveBeenCalled();
  });

  it('forwards structured agent events to every subscriber', async () => {
    const wsService = await import('@/services/wsService');
    const received: unknown[] = [];
    const unsubscribe = wsService.onAgentEvent((payload) => received.push(payload));

    wsService.connect();
    const sock = MockWebSocket.instances[0];
    sock.readyState = MockWebSocket.OPEN;
    sock.emit('open');
    const payload = { v: 1, kind: 'fishing.radiant_catch' };
    sock.emit('message', {
      data: JSON.stringify({ type: 'obsyc-agent-event', payload }),
    });

    expect(received).toEqual([payload]);
    unsubscribe();
  });

  it('isolates subscriber errors in message dispatch, onClose, and onConnectionStatus replay', async () => {
    const wsService = await import('@/services/wsService');
    const received: string[] = [];

    const unsubBadMsg = wsService.onStateChanged(() => {
      throw new Error('boom');
    });
    const unsubGoodMsg = wsService.onStateChanged((id, kind) => {
      received.push(`${id}:${kind}`);
    });

    wsService.connect();
    const sock = MockWebSocket.instances[0];
    sock.readyState = MockWebSocket.OPEN;
    sock.emit('open');

    sock.emit('message', {
      data: JSON.stringify({ type: 'state-changed', payload: { instance_id: 'i1', kind: 'task' } }),
    });
    expect(received).toEqual(['i1:task']);

    // Late subscriber that throws during immediate replay must still return unsub function
    const unsubThrowingStatus = wsService.onConnectionStatus(() => {
      throw new Error('replay boom');
    });
    expect(typeof unsubThrowingStatus).toBe('function');

    // Unexpected close must still schedule reconnect despite throwing status handler
    const statusEvents: boolean[] = [];
    const unsubGoodStatus = wsService.onConnectionStatus((c) => statusEvents.push(c));
    sock.emit('close', { code: 1006 });
    expect(statusEvents).toContain(false);

    await vi.advanceTimersByTimeAsync(1100);
    expect(MockWebSocket.instances.length).toBe(2);

    unsubBadMsg();
    unsubGoodMsg();
    unsubThrowingStatus();
    unsubGoodStatus();
  });

  it('reports a proxy upgrade block instead of a backend outage when HTTP stays reachable', async () => {
    const wsService = await import('@/services/wsService');
    const states: boolean[] = [];
    const off = wsService.onProxyUpgradeBlocked(blocked => states.push(blocked));
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 200 })));

    wsService.connect();
    MockWebSocket.instances[0].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(1100);
    MockWebSocket.instances[1].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(0);
    expect(states).toContain(true);
    expect(reloadMock).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(2100);
    MockWebSocket.instances[2].readyState = MockWebSocket.OPEN;
    MockWebSocket.instances[2].emit('open');
    expect(states[states.length - 1]).toBe(false);
    off();
  });

  it('clears proxy upgrade suppression when later heartbeats lose HTTP reachability', async () => {
    const wsService = await import('@/services/wsService');
    const states: boolean[] = [];
    const off = wsService.onProxyUpgradeBlocked(blocked => states.push(blocked));
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response(null, { status: 200 }))
      .mockRejectedValueOnce(new Error('network down'));
    vi.stubGlobal('fetch', fetch);

    wsService.connect();
    MockWebSocket.instances[0].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(1100);
    MockWebSocket.instances[1].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(0);
    expect(states).toEqual([true]);

    await vi.advanceTimersByTimeAsync(3000);
    expect(states).toEqual([true, false]);
    off();
  });

  it('serializes heartbeats so overlapping ticks cannot send stale responses', async () => {
    const wsService = await import('@/services/wsService');
    const states: boolean[] = [];
    const off = wsService.onProxyUpgradeBlocked(blocked => states.push(blocked));
    let resolveFirst: (response: Response) => void = () => {};
    const first = new Promise<Response>(resolve => { resolveFirst = resolve; });
    const fetch = vi.fn()
      .mockReturnValueOnce(first)
      .mockResolvedValueOnce(new Response(null, { status: 500 }));
    vi.stubGlobal('fetch', fetch);

    wsService.connect();
    MockWebSocket.instances[0].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(1100);
    MockWebSocket.instances[1].emit('close', { code: 1006 });
    await vi.advanceTimersByTimeAsync(0);
    expect(fetch).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(3000);
    expect(fetch).toHaveBeenCalledTimes(1);

    resolveFirst(new Response(null, { status: 200 }));
    await vi.advanceTimersByTimeAsync(0);
    expect(states).toEqual([true]);

    await vi.advanceTimersByTimeAsync(3000);
    expect(states).toEqual([true, false]);
    off();
  });

  it('ensureConnected reconnects immediately during backoff and stays no-op when inactive or connected', async () => {
    const wsService = await import('@/services/wsService');

    // Before connect(): no-op
    wsService.ensureConnected();
    expect(MockWebSocket.instances).toHaveLength(0);

    // Connect and open: ensureConnected is a no-op while OPEN
    wsService.connect();
    const first = MockWebSocket.instances[0];
    first.readyState = MockWebSocket.OPEN;
    first.emit('open');
    wsService.ensureConnected();
    expect(MockWebSocket.instances).toHaveLength(1);

    // Unexpected close enters backoff timer; ensureConnected cancels backoff and reconnects immediately
    first.emit('close', { code: 1006 });
    expect(MockWebSocket.instances).toHaveLength(1);
    wsService.ensureConnected();
    expect(MockWebSocket.instances).toHaveLength(2);

    // After explicit disconnect(): ensureConnected does not reconnect
    wsService.disconnect();
    wsService.ensureConnected();
    expect(MockWebSocket.instances).toHaveLength(2);
  });
});
