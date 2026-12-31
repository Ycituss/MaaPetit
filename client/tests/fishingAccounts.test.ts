import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { FishingStatsAccount } from '@/components/FishingReportPanel';
import {
  buildFishingStatsApiPath,
  buildFishingStatsExportFilename,
  formatFishingAccountOption,
  getSelectedFishingAccountKey,
  rememberSelectedFishingAccountKey,
  resolveClearAccountTarget,
  resolvePreferredAccountKey,
  resolveRemovableUidTarget,
  sortFishingAccounts,
} from '@/utils/fishingAccounts';
import { setLanguage } from '@/i18n';

beforeEach(() => setLanguage('zh-CN'));
afterEach(() => {
  rememberSelectedFishingAccountKey(null);
});

describe('fishingAccounts helpers', () => {
  const accounts: FishingStatsAccount[] = [
    { key: 'default', uid: null, label: '默认记录', days_count: 5, updated_at: '2026-12-08T10:00:00+08:00' },
    { key: 'CN:100000001', uid: '100000001', label: 'UID 100000001', days_count: 2, updated_at: '2026-12-09T12:00:00+08:00' },
    { key: 'CN:200000002', uid: '200000002', label: 'UID 200000002', days_count: 1, updated_at: '2026-12-10T18:00:00+08:00' },
  ];

  it('sorts accounts by updated_at descending and places UID accounts before default on ties', () => {
    const sorted = sortFishingAccounts(accounts);
    expect(sorted.map((a) => a.key)).toEqual(['CN:200000002', 'CN:100000001', 'default']);

    const tied = sortFishingAccounts([
      { key: 'default', uid: null, label: '默认记录', days_count: 0, updated_at: null },
      { key: 'CN:300000003', uid: '300000003', label: 'UID 300000003', days_count: 0, updated_at: null },
    ]);
    expect(tied.map((a) => a.key)).toEqual(['CN:300000003', 'default']);
  });

  it('resolves preferred account key preserving explicit valid selection and defaulting to most recent', () => {
    expect(resolvePreferredAccountKey(accounts, null, 'CN:100000001')).toBe('CN:200000002');
    expect(resolvePreferredAccountKey(accounts, 'CN:100000001', 'CN:200000002')).toBe('CN:100000001');
    expect(resolvePreferredAccountKey(accounts, 'CN:999999999', 'default')).toBe('CN:200000002');
    expect(resolvePreferredAccountKey([], null, 'default')).toBe('default');
  });

  it('remembers the stats-page-selected account for page-external consumers', () => {
    rememberSelectedFishingAccountKey('CN:200000002');
    expect(getSelectedFishingAccountKey()).toBe('CN:200000002');
    rememberSelectedFishingAccountKey('default');
    expect(getSelectedFishingAccountKey()).toBeNull();
    rememberSelectedFishingAccountKey('   ');
    expect(getSelectedFishingAccountKey()).toBeNull();
  });

  it('builds Web API paths with accountKey query parameter', () => {
    expect(buildFishingStatsApiPath('/fishing-stats', null)).toBe('/fishing-stats');
    expect(buildFishingStatsApiPath('/fishing-stats', 'CN:123456789')).toBe(
      '/fishing-stats?accountKey=CN%3A123456789',
    );
    expect(buildFishingStatsApiPath('/fishing-stats/clear', 'default')).toBe(
      '/fishing-stats/clear?accountKey=default',
    );
  });

  it('formats account option labels and scoped export filenames', () => {
    expect(formatFishingAccountOption(accounts[1])).toBe('UID 100***001（2 天）');
    expect(formatFishingAccountOption(accounts[1], true)).toBe('UID 100000001（2 天）');
    expect(
      formatFishingAccountOption({ key: 'default', uid: null, label: '默认记录', days_count: 0 }),
    ).toBe('默认记录');
    expect(buildFishingStatsExportFilename('CN:123456789', '2026-12-10')).toBe(
      'obsyc-fishing-stats-CN-123456789-2026-12-10.json',
    );
    expect(buildFishingStatsExportFilename('default', '2026-12-10')).toBe(
      'obsyc-fishing-stats-2026-12-10.json',
    );
  });

  it('localizes account option labels and the backend default ledger label', () => {
    setLanguage('vi-VN');
    expect(formatFishingAccountOption(accounts[1])).toBe('UID 100***001 (2 ngày)');
    expect(formatFishingAccountOption(accounts[0])).toBe('Bản ghi mặc định (5 ngày)');
    expect(resolveClearAccountTarget({ selected_key: 'default', accounts }, 'default')?.label).toBe(
      'Bản ghi mặc định',
    );

    setLanguage('en-US');
    expect(formatFishingAccountOption(accounts[1])).toBe('UID 100***001 (2 d)');
    expect(
      formatFishingAccountOption({ key: 'default', uid: null, label: '默认记录', days_count: 0 }),
    ).toBe('Default record');
  });

  it('resolves clear target only when loaded ledger matches selected account', () => {
    const loadedA = { selected_key: 'CN:100000001', accounts };

    // Account switch in flight (UI selected B while loaded data still shows A): disallow clearing.
    expect(resolveClearAccountTarget(loadedA, 'CN:200000002')).toBeNull();

    // Exact match returns the exact loaded target & label.
    expect(resolveClearAccountTarget(loadedA, 'CN:100000001')).toEqual({
      key: 'CN:100000001',
      label: 'UID 100***001',
      isScoped: true,
    });

    // Single default account is not scoped.
    expect(
      resolveClearAccountTarget(
        { selected_key: 'default', accounts: [accounts[0]] },
        'default',
      ),
    ).toEqual({
      key: 'default',
      label: '默认记录',
      isScoped: false,
    });

    // Missing data returns null.
    expect(resolveClearAccountTarget(null, 'CN:100000001')).toBeNull();
  });

  it('defaults to default ledger when multiAccountEnabled is false while preserving explicit selection', () => {
    expect(resolvePreferredAccountKey(accounts, null, 'CN:200000002', false)).toBe('default');
    expect(resolvePreferredAccountKey(accounts, 'CN:100000001', 'default', false)).toBe('CN:100000001');
    expect(resolvePreferredAccountKey(accounts, 'CN:999999999', 'CN:200000002', false)).toBe('default');
  });

  it('resolves removable UID targets for CN accounts (including 0-day ledgers) and rejects default/mismatch', () => {
    const emptyBogusUid: FishingStatsAccount = {
      key: 'CN:102337',
      uid: '102337',
      label: 'UID 102337',
      days_count: 0,
      updated_at: null,
    };
    expect(
      resolveRemovableUidTarget(
        { selected_key: 'CN:102337', accounts: [emptyBogusUid] },
        { selected_key: 'default', accounts: [accounts[0]] },
        'CN:102337',
      ),
    ).toEqual({
      key: 'CN:102337',
      uid: '102337',
      label: 'UID 10***7',
    });

    // Rejects default ledger.
    expect(
      resolveRemovableUidTarget(
        { selected_key: 'default', accounts: [accounts[0]] },
        { selected_key: 'default', accounts: [accounts[0]] },
        'default',
      ),
    ).toBeNull();

    // Rejects in-flight account switch mismatch.
    expect(
      resolveRemovableUidTarget(
        { selected_key: 'CN:100000001', accounts },
        { selected_key: 'CN:100000001', accounts },
        'CN:200000002',
      ),
    ).toBeNull();

    // Supports UID present only in harvest stats response.
    expect(
      resolveRemovableUidTarget(
        { selected_key: 'default', accounts: [accounts[0]] },
        { selected_key: 'CN:200000002', accounts },
        'CN:200000002',
      ),
    ).toEqual({
      key: 'CN:200000002',
      uid: '200000002',
      label: 'UID 200***002',
    });
  });
});
