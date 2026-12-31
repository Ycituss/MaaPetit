import { channelKey } from '@/notifications/delivery';
import { describe, expect, it } from 'vitest';
import type { ChannelDeliveryResult, DeliveryHistory } from '@/stores/types';
import { receiptFor } from '@/notifications/receipts';
import { beginDelivery, finishDelivery, reconcileTests } from '@/utils/notificationDeliveryHistory';

const initial: DeliveryHistory = { generation: 0, manual: new Map(), latest: null };

function accepted(id: string): ChannelDeliveryResult {
  return {
    id, type: 'qqBot', success: true, error: null, status: 'accepted', phase: 'finished',
    acceptedSegments: 1, totalSegments: 1, currentSegment: { index: 1, state: 'accepted' },
    safeErrorCode: null,
  };
}

describe('delivery history', () => {
  const qq = accepted('qq');
  const key = channelKey(qq);

  it('keeps the latest global receipt separate from the manual result in both reply orders', () => {
    const uncertain = { ...qq, success: false, status: 'unknown' as const };
    let history = beginDelivery(initial, [qq], 'run');
    history = beginDelivery(history, [qq], 'test');
    history = finishDelivery(history, 2, [uncertain], 'test', 2);
    history = finishDelivery(history, 1, [qq], 'run', 3);
    expect(history.latest?.results).toEqual([uncertain]);
    expect(history.manual.get(key)?.result).toEqual(uncertain);
    history = beginDelivery(history, [qq], 'test');
    history = beginDelivery(history, [qq], 'run');
    history = finishDelivery(history, 4, [qq], 'run', 4);
    expect(history.manual.get(key)?.result).toBeNull();
    history = finishDelivery(history, 3, [uncertain], 'test', 5);
    expect(history.manual.get(key)?.result).toEqual(uncertain);
    expect(history.latest?.results).toEqual([qq]);
  });

  it('requires matching type and generation and releases only the completed attempt', () => {
    const hook = { ...qq, type: 'customWebhook' };
    let history = beginDelivery(initial, [qq], 'test');
    history = beginDelivery(history, [hook], 'test');
    history = finishDelivery(history, 1, [hook], 'test', 1);
    expect(history.manual.has(key)).toBe(false);
    expect(history.manual.get(channelKey(hook))?.result).toBeNull();
    history = finishDelivery(history, 2, [], 'test', 2);
    expect(history.manual.size).toBe(0);
  });

  it('supports legacy results without guessing segment totals or exposing arbitrary errors', () => {
    expect(receiptFor(qq, { id: 'qq', type: 'qqBot', success: true })).toMatchObject({
      status: 'accepted', totalSegments: null, acceptedSegments: 0,
    });
    expect(receiptFor(qq, { id: 'qq', type: 'qqBot', success: false, error: 'secret' })).toMatchObject({
      status: 'unknown', phase: null, error: null,
    });
    const partial = { ...accepted('qq'), success: false, status: 'partial' as const, totalSegments: 2 };
    expect(receiptFor(qq, partial)).toEqual(partial);
  });
});

it('keeps only the target identity when segment evidence is missing', () => {
  const channel = { id: 'q', type: 'qqBot', appSecret: 'private', success: true };
  const lost = receiptFor(channel, null);
  expect(lost).toEqual(receiptFor(channel, { id: 'q', type: 'qqBot', success: false }));
  expect(lost).not.toHaveProperty('appSecret');
  expect(receiptFor(channel, channel)).not.toHaveProperty('appSecret');
});

it('normalizes v2 flags from evidence and removes free-form text', () => {
  for (const status of ['accepted', 'failed', 'unknown', 'partial', 'not_attempted'] as const) {
    const reply = { ...accepted('id'), status, success: status !== 'accepted', error: 'private', appSecret: 'private' };
    const result = receiptFor(accepted('id'), reply);
    expect(result).not.toHaveProperty('appSecret');
    expect(result.success).toBe(status === 'accepted');
    expect(result.error).toBeNull();
  }
});

it('does not keep arbitrary IPC fields in segment evidence', () => {
  const target = accepted('q');
  const reply = { ...target, currentSegment: { ...target.currentSegment, url: 'private' } };
  expect(receiptFor(target, reply)).toEqual(target);
});

it.each([
  { label: 'missing phase', patch: { phase: undefined } },
  { label: 'missing acceptedSegments', patch: { acceptedSegments: undefined } },
  { label: 'missing totalSegments', patch: { totalSegments: undefined } },
  { label: 'missing safeErrorCode', patch: { safeErrorCode: undefined } },
  { label: 'missing currentSegment', patch: { currentSegment: undefined } },
  { label: 'invalid phase', patch: { phase: 'bogus' } },
  { label: 'numeric phase', patch: { phase: 123 } },
  { label: 'negative acceptedSegments', patch: { acceptedSegments: -1 } },
  { label: 'float acceptedSegments', patch: { acceptedSegments: 1.5 } },
  { label: 'NaN totalSegments', patch: { totalSegments: Number.NaN } },
  { label: 'acceptedSegments exceeding totalSegments', patch: { acceptedSegments: 3, totalSegments: 2 } },
  { label: 'non-object currentSegment', patch: { currentSegment: 'bad' } },
  { label: 'array currentSegment', patch: { currentSegment: [] } },
  { label: 'zero segment index', patch: { currentSegment: { index: 0, state: 'accepted' } } },
  { label: 'segment index exceeding totalSegments', patch: { totalSegments: 1, currentSegment: { index: 2, state: 'accepted' } } },
  { label: 'unknown segment state', patch: { currentSegment: { index: 1, state: 'bogus' } } },
  { label: 'free-form Chinese safeErrorCode', patch: { status: 'failed', safeErrorCode: '投递失败：原始错误' } },
  { label: 'unknown safeErrorCode', patch: { status: 'failed', safeErrorCode: 'unknown_future_code' } },
  { label: 'non-string safeErrorCode', patch: { status: 'failed', safeErrorCode: 500 } },
])('downgrades malformed evidence to unknown ($label)', ({ patch }) => {
  const target = accepted('q');
  const malformed = { ...target, ...patch } as unknown as ChannelDeliveryResult;
  const receipt = receiptFor(target, malformed);
  expect(receipt).toEqual({
    id: 'q',
    type: 'qqBot',
    success: false,
    error: null,
    status: 'unknown',
    phase: null,
    acceptedSegments: 0,
    totalSegments: null,
    currentSegment: { index: null, state: 'unknown' },
    safeErrorCode: null,
  });
});

it.each(['botToken', 'chatId', 'messageThreadId'])('discards a late Telegram result after editing %s and reverting', field => {
  const tg = { id: 'tg', type: 'telegram' as const, enabled: false, botToken: 'token', chatId: '-1', messageThreadId: '12' };
  const settings = (target: typeof tg) => ({
    externalNotification: {
      delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
      configs: [target],
    },
    lockedSecrets: [],
  });
  const original = settings(tg);
  const changed = settings({ ...tg, [field]: '123' });
  const result = { ...accepted(tg.id), type: tg.type };
  const started = beginDelivery(initial, [result], 'test', 0);
  const edited = reconcileTests(started, original, changed);
  const reverted = reconcileTests(edited, changed, original);
  expect(finishDelivery(reverted, 1, [result], 'test', 10).manual.size).toBe(0);
});

it.each([
  ['deviceKey', 'ReplacedBarkDeviceKey22'],
  ['group', 'OtherGroup'],
  ['level', 'passive'],
] as const)('discards a late Bark result after editing %s and reverting', (field, nextValue) => {
  const bark = {
    id: 'bk', type: 'bark' as const, enabled: false,
    deviceKey: 'SyntheticBarkDeviceKey22', group: 'Obsyc', level: 'timeSensitive' as const,
  };
  const settings = (target: typeof bark) => ({
    externalNotification: {
      delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
      configs: [target],
    },
    lockedSecrets: [],
  });
  const original = settings(bark);
  const changed = settings({ ...bark, [field]: nextValue });
  const result = { ...accepted(bark.id), type: bark.type };
  const started = beginDelivery(initial, [result], 'test', 0);
  const edited = reconcileTests(started, original, changed);
  const reverted = reconcileTests(edited, changed, original);
  expect(finishDelivery(reverted, 1, [result], 'test', 10).manual.size).toBe(0);
});

it('revokes a ServerChan Max manual receipt when its SendKey changes', () => {
  const keyA = `scx-475415-${'Ab3'.repeat(8)}`;
  const keyB = `scx-475415-${'Cd4'.repeat(8)}`;
  const makeSettings = (sendKey: string) => ({
    externalNotification: {
      delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
      configs: [{ id: 'scm', type: 'serverChanMax' as const, sendKey }],
    },
    lockedSecrets: [],
  });
  const scm = { ...accepted('scm'), type: 'serverChanMax' };
  const started = beginDelivery(initial, [scm], 'test');
  const finished = finishDelivery(started, 1, [scm], 'test', 10);
  expect(finished.manual.has(channelKey(scm))).toBe(true);
  // Changing only non-secret metadata preserves the slot.
  expect(reconcileTests(finished, makeSettings(keyA), makeSettings(keyA)).manual.has(channelKey(scm))).toBe(true);
  // Editing sendKey revokes it immediately, even if reverted later (A -> B -> A).
  const afterEdit = reconcileTests(finished, makeSettings(keyA), makeSettings(keyB));
  expect(afterEdit.manual.has(channelKey(scm))).toBe(false);
  const afterRevert = reconcileTests(afterEdit, makeSettings(keyB), makeSettings(keyA));
  expect(afterRevert.manual.has(channelKey(scm))).toBe(false);
  // A late response to A cannot revalidate a reverted draft either.
  const editedWhileSending = reconcileTests(started, makeSettings(keyA), makeSettings(keyB));
  const revertedWhileSending = reconcileTests(editedWhileSending, makeSettings(keyB), makeSettings(keyA));
  const late = finishDelivery(revertedWhileSending, 1, [scm], 'test', 10);
  expect(late.manual.has(channelKey(scm))).toBe(false);
});
