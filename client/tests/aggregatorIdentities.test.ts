import { afterEach, describe, expect, it, vi } from 'vitest';

import { identityLabel, newIdentity, type Identities } from '@/records/aggregator';
import { savedIdentities, savedIdentity, saveIdentities } from '@/records/aggregator/store';
import cn from '../src/i18n/locales/zh-CN';
import tw from '../src/i18n/locales/zh-TW';
import en from '../src/i18n/locales/en-US';
import ja from '../src/i18n/locales/ja-JP';
import ko from '../src/i18n/locales/ko-KR';

let storage: Map<string, string>;

function useStorage() {
  storage = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
}

afterEach(() => vi.unstubAllGlobals());
/** Saves it as the dialog does that was opened just before */
const save = (edited: Identities) => { saveIdentities(edited, savedIdentities()); return savedIdentities(); };

describe('aggregator multi-identity storage', () => {
  it('migrates a legacy single identity automatically without losing fields', () => {
    useStorage();
    storage.set('obsyc.aggregator.identity', JSON.stringify({ starCode: 'ab12cd34', authorName: ' 大号 ', authorUid: '123456789' }));

    const store = savedIdentities();
    expect(store).toEqual({
      profiles: [
        { id: 'default', label: '', starCode: 'AB12CD34', authorName: '大号', authorUid: '123456789' },
      ],
      defaultId: 'default',
    });
    expect(savedIdentity()).toEqual({
      starCode: 'AB12CD34',
      authorName: '大号',
      authorUid: '123456789',
    });
  });

  it('saves multiple profiles, switches default identity, and syncs legacy key', () => {
    useStorage();
    const saved = save({
      profiles: [
        { id: 'main', label: '大号', starCode: 'ab12cd34', authorName: '旅人甲', authorUid: '123456789' },
        { id: 'alt', label: '小号', starCode: 'cd34ef56', authorName: '旅人乙', authorUid: '987654321' },
        { id: 'blank', label: '  ', starCode: '', authorName: '', authorUid: '' },
      ],
      defaultId: 'alt',
    });

    expect(saved.profiles).toHaveLength(2);
    expect(saved.defaultId).toBe('alt');
    expect(savedIdentity()).toEqual({
      starCode: 'CD34EF56',
      authorName: '旅人乙',
      authorUid: '987654321',
    });
    expect(JSON.parse(storage.get('obsyc.aggregator.identity') ?? '{}')).toEqual({
      starCode: 'CD34EF56',
      authorName: '旅人乙',
      authorUid: '987654321',
    });
  });

  it('falls back defaultId to the first remaining profile or null when cleared', () => {
    useStorage();
    save({
      profiles: [
        { id: 'p1', label: '一号', starCode: 'AB12CD34', authorName: '甲', authorUid: '' },
        { id: 'p2', label: '二号', starCode: 'CD34EF56', authorName: '乙', authorUid: '' },
      ],
      defaultId: 'missing-id',
    });
    expect(savedIdentities().defaultId).toBe('p1');

    const cleared = save({ profiles: [], defaultId: 'p1' });
    expect(cleared).toEqual({ profiles: [], defaultId: null });
    expect(savedIdentity()).toEqual({ starCode: '', authorName: '', authorUid: '' });
  });

  it('keeps one that another window has added meanwhile, and lets go what the player has taken out', () => {
    useStorage();
    const [main, alt, other] = [
      { id: 'main', label: '大号', starCode: 'AB12CD34', authorName: '甲', authorUid: '111111111' },
      { id: 'alt', label: '小号', starCode: 'CD34EF56', authorName: '乙', authorUid: '222222222' },
      { id: 'other', label: '', starCode: 'EF56GH78', authorName: '', authorUid: '' },
    ];
    const opened = save({ profiles: [main, alt], defaultId: 'main' });
    saveIdentities({ ...opened, profiles: [...opened.profiles, other] }, opened);
    saveIdentities({ profiles: [{ ...main, authorName: '新甲' }], defaultId: 'main' }, opened);
    expect(savedIdentities()).toEqual({ profiles: [{ ...main, authorName: '新甲' }, other], defaultId: 'main' });
  });

  it('rejects invalid profiles and tolerates corrupt storage safely', () => {
    useStorage();
    expect(() =>
      save({
        profiles: [{ id: 'bad', label: '错码', starCode: '12345678', authorName: '', authorUid: '' }],
        defaultId: 'bad',
      }),
    ).toThrow();
    expect(() =>
      save({
        profiles: [{ id: 'bad-uid', label: '错UID', starCode: 'AB12CD34', authorName: '', authorUid: '123' }],
        defaultId: 'bad-uid',
      }),
    ).toThrow();

    storage.set('obsyc.aggregator.identities', '{corrupt');
    expect(savedIdentities()).toEqual({ profiles: [], defaultId: null });
  });

  it('begins a new one with an id of its own', () => {
    const [one, two] = [newIdentity(), newIdentity()];
    expect(one).toEqual({ id: expect.stringMatching(/^id-[\da-f]{8}$/), label: '', starCode: '', authorName: '', authorUid: '' });
    expect(one.id).not.toBe(two.id);
  });

  it('formats readable profile labels with graceful fallbacks', () => {
    expect(
      identityLabel(
        { label: '大号', authorName: '旅人甲', starCode: 'AB12CD34', authorUid: '123456789' },
        '身份 1',
      ),
    ).toBe('大号 (旅人甲 · AB12CD34)');
    expect(
      identityLabel(
        { label: '', authorName: '旅人乙', starCode: 'CD34EF56', authorUid: '' },
        '身份 2',
      ),
    ).toBe('旅人乙 (CD34EF56)');
    expect(
      identityLabel(
        { label: '', authorName: '', starCode: 'AB12CD34', authorUid: '' },
        '身份 3',
      ),
    ).toBe('AB12CD34');
    expect(
      identityLabel(
        { label: '', authorName: '', starCode: '', authorUid: '123456789' },
        '身份 4',
      ),
    ).toBe('UID 123***789');
  });

  it('provides nonempty multi-identity translations in all five locales', () => {
    const keys = [
      'identityLabel',
      'identityLabelPlaceholder',
      'identityDefault',
      'setDefaultIdentity',
      'addIdentity',
      'removeIdentity',
      'identityEmpty',
      'switchIdentity',
      'customIdentity',
      'identityItemTitle',
    ] as const;
    for (const locale of [cn, tw, en, ja, ko]) {
      for (const key of keys) {
        expect(locale.aggregator[key].trim()).not.toBe('');
      }
    }
  });
});
