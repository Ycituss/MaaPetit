import { resetRadiantCatchEventServiceForTests, subscribeRadiantCatch } from '@/services/radiantCatchEventService';
import { parseRadiantCatchEvent, radiantCatchPlaceKey } from '@/utils/radiantCatchEvent';
import { afterEach, describe, expect, it, vi } from 'vitest';

let backendHandler: (event: unknown) => void;
vi.mock('@/utils/backendEvent', () => ({
  subscribeBackendEvent: (_name: string, handler: typeof backendHandler) => {
    backendHandler = handler;
    return () => {};
  },
}));
vi.mock('@/services/wsService', () => ({
  onAgentEvent: () => () => {},
}));
const event = {
  v: 1,
  event_id: '1d8ee7b79ce34f92bbf2281c64ec93ab',
  kind: 'fishing.radiant_catch',
  occurred_at: '2026-12-12T16:08:01.284+08:00',
  instance_id: 'obsyc',
  data: { mode: 'coastal', fish_name: '青鱼', cast_index: 12 },
};

describe('radiant catch event service', () => {
  afterEach(resetRadiantCatchEventServiceForTests);

  it('fans out a valid event once and ignores a repeated event id', () => {
    const listener = vi.fn();
    subscribeRadiantCatch(listener);
    subscribeRadiantCatch(listener);

    backendHandler(event);
    backendHandler(event);

    expect(listener).toHaveBeenCalledTimes(1);
    expect(listener).toHaveBeenCalledWith(event);
  });

  it('fans out a valid inland lake event as well as coastal', () => {
    const listener = vi.fn();
    subscribeRadiantCatch(listener);
    const inland = {
      ...event,
      event_id: 'inland-1',
      data: { ...event.data, mode: 'inland_lake' },
    };

    backendHandler(event);
    backendHandler(inland);

    expect(listener).toHaveBeenCalledTimes(2);
    expect(listener).toHaveBeenNthCalledWith(1, event);
    expect(listener).toHaveBeenNthCalledWith(2, inland);
  });

  it('drops malformed events and isolates throwing listeners', () => {
    const good = vi.fn();
    subscribeRadiantCatch(() => {
      throw new Error('listener failed');
    });
    subscribeRadiantCatch(good);

    backendHandler({ ...event, data: { ...event.data, mode: 'spot' } });
    expect(good).not.toHaveBeenCalled();

    backendHandler(event);
    expect(good).toHaveBeenCalledOnce();
  });
});

describe('radiant catch client event', () => {
  it('accepts the versioned coastal and inland lake event contracts', () => {
    expect(parseRadiantCatchEvent(event)).toEqual(event);
    const inland = { ...event, data: { ...event.data, mode: 'inland_lake' } } as const;
    expect(parseRadiantCatchEvent(inland)).toEqual(inland);
  });

  it.each([
    ['inland_lake', 'six_ponds', 'radiantCatch.sixPonds'],
    ['inland_lake', undefined, 'radiantCatch.pond'],
    ['inland_lake', 'future_route', 'radiantCatch.pond'],
    ['coastal', 'six_ponds', 'radiantCatch.coast'],
  ])('uses the right place for %s with route %s', (mode, route, expected) => {
    const parsed = parseRadiantCatchEvent({ ...event, data: { ...event.data, mode, route } });
    expect(parsed).not.toBeNull();
    expect(radiantCatchPlaceKey(parsed!.data)).toBe(expected);
  });

  it('rejects unsupported modes, invalid ids, and oversized fish names', () => {
    expect(parseRadiantCatchEvent({ ...event, v: 2 })).toBeNull();
    expect(parseRadiantCatchEvent({
      ...event,
      data: { ...event.data, mode: 'spot' },
    })).toBeNull();
    expect(parseRadiantCatchEvent({
      ...event,
      data: { ...event.data, mode: 'bazaar_bridge' },
    })).toBeNull();
    expect(parseRadiantCatchEvent({ ...event, event_id: 'bad id' })).toBeNull();
    expect(parseRadiantCatchEvent({
      ...event,
      data: { ...event.data, fish_name: '鱼'.repeat(41) },
    })).toBeNull();
  });
});
