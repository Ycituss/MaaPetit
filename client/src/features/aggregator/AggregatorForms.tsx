import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { AlertCircle, Camera, Flower2, HandHeart, Minus, Package, Sprout, Store, Plus, Star, Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import {
  aggregatorMutate, captureShopItemFromGame, getAggregatorClientToken, releaseShopOcrSession, setAggregatorOwnerToken,
} from '@/services/aggregatorService';
import { appendShopItemName, replaceShopItemName, splitShopItemNames } from './shopNames';
import { normalizeStarCode } from '@/catalog/starCode';
import {
  DEFAULT_VEGETABLE_CROPS, FEATURED_FLOWER_TYPES, getCropPriceRange, CHANNEL_ENDPOINT_MAP, type AggregatorChannel,
  type AggregatorItem,
} from '@/catalog/listing';
import {
  buildPublishDraftIfDirty, hasUnsavedPublishDraft, identityLabel, MAX_IDENTITIES, newIdentity, resolvePublishDraftIdentity, retainUnsentVegetableRows,
  type AggregatorIdentity, type AggregatorIdentityProfile, type Identities, type PublishDraft, type VegetableRowInput,
} from '@/records/aggregator';
import { keepPublishDraft, keepShopHotkey, savedIdentities, savedIdentity, savedPublishDraft, savedShopHotkey, saveIdentities } from '@/records/aggregator/store';
import { AggregatorDialog, Field, inputClass, buttonClass, primaryClass } from './AggregatorDialog';
import { CatalogItemNameInput } from './CatalogItemNameInput';
import { Button } from '@/components/ui/Button';
import { HelpTip } from '@/components/ui/HelpTip';
import { SwitchTrack } from '@/components/ui/SwitchTrack';
import { AggregatorItemVisual } from './AggregatorItemVisual';
import { listingIcons } from './listingIcons';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { validateIdentityInput } from './formRules';
import { buildPublishRequests, validatePublishPayload } from './publishRequests';
import { extractOwnerEntriesFromMutationResponse, extractWantedMatches } from '@/services/aggregatorPosts';
import { gameItemName } from '@/catalog/itemNames';
import { getAggregatorErrorKey } from './errorText';
import { checkShopItemNames, type CatalogItemCheckResult } from '@/services/shopCatalogCheck';
import { formatShortcutFromKeyEvent, getShopOcrErrorKey } from './shopReading';
import { isTauri } from '@/utils/paths';

const MAX_SHOP_CATALOG_CHECK_ITEMS = 50;

// Serialize native global-shortcut register/unregister across hotkey switches & StrictMode remounts.
let shopOcrHotkeyPending: Promise<void> = Promise.resolve();

let nextFormRowSeq = 0;
const nextRowId = () => `row-${++nextFormRowSeq}`;

type KeyedVegetableRow = VegetableRowInput & { rowId: string };
type KeyedFlowerRow = { flower: string; starCode: string; rowId: string };
type KeyedConsignmentRow = { itemName: string; itemCount: string; rowId: string };

const withRowId = <T extends object>(row: T): T & { rowId: string } => ({ ...row, rowId: nextRowId() });

const sameIdentity = (a: AggregatorIdentity, b: AggregatorIdentity) =>
  normalizeStarCode(a.starCode) === normalizeStarCode(b.starCode) &&
  a.authorName.trim() === b.authorName.trim() &&
  a.authorUid.trim() === b.authorUid.trim();

export function IdentityFields({ value, onChange }: { value: AggregatorIdentity; onChange: (next: AggregatorIdentity) => void }) {
  const { t } = useTranslation();
  return <div className="grid grid-cols-1 sm:grid-cols-3 items-end gap-3">
    <Field label={t('aggregator.starCode')}><input className={inputClass} value={value.starCode} placeholder="AB12CD34" maxLength={20} onChange={e => onChange({ ...value, starCode: normalizeStarCode(e.target.value) })} autoComplete="off" /></Field>
    <Field label={t('aggregator.authorName')}><input className={inputClass} value={value.authorName} maxLength={30} onChange={e => onChange({ ...value, authorName: e.target.value })} /></Field>
    <Field label={t('aggregator.authorUid')}><input className={inputClass} inputMode="numeric" value={value.authorUid} maxLength={9} onChange={e => onChange({ ...value, authorUid: e.target.value })} /></Field>
  </div>;
}

/** 多身份快捷切换器：仅当本机保存了 2 个及以上身份时显示，单身份玩家仍默认无感使用。 */
export function IdentitySwitcher({
  profiles,
  defaultId,
  value,
  onSelect,
  compact = false,
  disabled = false,
}: {
  profiles: readonly AggregatorIdentityProfile[];
  defaultId: string | null;
  value: AggregatorIdentity;
  onSelect: (identity: AggregatorIdentity) => void;
  compact?: boolean;
  disabled?: boolean;
}) {
  const { t } = useTranslation();
  if (profiles.length <= 1) return null;

  const matched = profiles.find(profile => sameIdentity(profile, value));
  const labelOf = (profile: AggregatorIdentityProfile, index: number) =>
    identityLabel(profile, t('aggregator.identityItemTitle', { count: index + 1 }));

  if (compact || profiles.length > 4) {
    return <SelectDropdown
      align="end"
      ariaLabel={t('aggregator.switchIdentity')}
      placeholder={t('aggregator.customIdentity')}
      disabled={disabled}
      value={matched?.id ?? ''}
      onChange={val => {
        const picked = profiles.find(profile => profile.id === val);
        if (picked) onSelect({ starCode: picked.starCode, authorName: picked.authorName, authorUid: picked.authorUid });
      }}
      className={compact ? 'w-[184px] max-w-full shrink-0' : 'w-full sm:w-[240px] max-w-full'}
      triggerClassName="mp-control-sm"
      minMenuWidth={200}
      options={profiles.map((profile, index) => ({
        value: profile.id,
        label: `${labelOf(profile, index)}${profile.id === defaultId ? ` · ${t('aggregator.identityDefault')}` : ''}`,
        leading: profile.id === defaultId ? <Star className="w-3 h-3 text-accent fill-current shrink-0" /> : undefined,
      }))}
    />;
  }

  return <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={t('aggregator.switchIdentity')}>
    <span className="text-xs font-medium text-text-secondary mr-1">{t('aggregator.switchIdentity')}</span>
    {profiles.map((profile, index) => {
      const active = matched?.id === profile.id;
      const isDefault = profile.id === defaultId;
      return <button
        key={profile.id}
        type="button"
        disabled={disabled}
        aria-pressed={active}
        className={`${buttonClass} mp-btn-sm ${active ? 'mp-btn-primary' : ''}`}
        onClick={() => onSelect({ starCode: profile.starCode, authorName: profile.authorName, authorUid: profile.authorUid })}
      >
        {isDefault && <Star className="w-3 h-3 shrink-0 fill-current" />}
        <span className="truncate max-w-44">{labelOf(profile, index)}</span>
      </button>;
    })}
  </div>;
}

export function IdentityDialog({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const initialStore = useRef(savedIdentities());
  const [profiles, setProfiles] = useState<readonly AggregatorIdentityProfile[]>(() => {
    if (initialStore.current.profiles.length > 0) return initialStore.current.profiles;
    return [newIdentity()];
  });
  const [defaultId, setDefaultId] = useState<string | null>(() => {
    if (initialStore.current.profiles.length > 0) return initialStore.current.defaultId ?? initialStore.current.profiles[0].id;
    return null;
  });
  const [error, setError] = useState('');

  const effectiveDefaultId =
    defaultId && profiles.some(p => p.id === defaultId) ? defaultId : (profiles[0]?.id ?? null);

  const updateProfile = (id: string, patch: Partial<AggregatorIdentityProfile>) => {
    setError('');
    setProfiles(prev => prev.map(profile => profile.id === id ? { ...profile, ...patch } : profile));
  };
  const addProfile = () => {
    if (profiles.length >= MAX_IDENTITIES) return;
    const next = newIdentity();
    setProfiles(prev => [...prev, next]);
    if (!effectiveDefaultId) setDefaultId(next.id);
  };

  const removeProfile = (id: string) => {
    setError('');
    setProfiles(prev => {
      const next = prev.filter(profile => profile.id !== id);
      if (effectiveDefaultId === id) {
        setDefaultId(next[0]?.id ?? null);
      }
      return next;
    });
  };

  const save = () => {
    setError('');
    const nonEmpty: AggregatorIdentityProfile[] = [];
    for (let i = 0; i < profiles.length; i++) {
      const profile = profiles[i];
      const hasAny = Boolean(
        profile.label.trim() ||
        profile.starCode.trim() ||
        profile.authorName.trim() ||
        profile.authorUid.trim(),
      );
      if (!hasAny) continue;
      const issue = validateIdentityInput({ ...profile, requireStarCode: false });
      if (issue) {
        const prefix = profiles.length > 1 ? `${t('aggregator.identityItemTitle', { count: i + 1 })} · ` : '';
        setError(`${prefix}${t(`aggregator.validation.${issue.code}`)}`);
        return;
      }
      nonEmpty.push(profile);
    }
    try {
      saveIdentities({ profiles: nonEmpty, defaultId: effectiveDefaultId }, initialStore.current);
      toast.success(t('aggregator.identitySaved'));
      onClose();
    } catch {
      setError(t('aggregator.validation.invalid_star_code'));
    }
  };

  return <AggregatorDialog
    width={620}
    title={t('aggregator.identityTitle')}
    onClose={onClose}
    footer={<>
      <button type="button" className={`${buttonClass} mr-auto`} disabled={profiles.length >= MAX_IDENTITIES} onClick={addProfile}>
        <Plus className="w-4 h-4" />{t('aggregator.addIdentity')}
      </button>
      <button type="button" className={buttonClass} onClick={onClose}>{t('common.cancel')}</button>
      <button type="button" className={primaryClass} onClick={save}>{t('common.save')}</button>
    </>}
  >
    <p className="text-sm text-text-secondary">{t('aggregator.identityHint')}</p>
    {profiles.length === 0 ? (
      <p className="rounded-md border border-dashed border-border-strong bg-bg-elevated px-4 py-6 text-center text-sm text-text-muted">{t('aggregator.identityEmpty')}</p>
    ) : (
      <div className="space-y-3">
        {profiles.map((profile, index) => {
          const isDefault = profile.id === effectiveDefaultId;
          return <section key={profile.id} className={`rounded-panel border p-3.5 space-y-3 transition-colors ${isDefault ? 'border-[var(--mp-selected-border)] bg-[var(--mp-accent-soft)]' : 'border-border bg-bg-canvas'}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <span className="text-xs font-semibold text-text-secondary shrink-0">
                  {t('aggregator.identityItemTitle', { count: index + 1 })}
                </span>
                <input
                  className={`${inputClass} mp-control-sm max-w-48`}
                  aria-label={t('aggregator.identityLabel')}
                  placeholder={t('aggregator.identityLabelPlaceholder')}
                  value={profile.label}
                  maxLength={20}
                  onChange={e => updateProfile(profile.id, { label: e.target.value })}
                />
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  aria-pressed={isDefault}
                  className={`${buttonClass} mp-btn-sm ${isDefault ? 'mp-btn-selected' : ''}`}
                  onClick={() => setDefaultId(profile.id)}
                >
                  <Star className={`w-3.5 h-3.5 ${isDefault ? 'fill-current' : ''}`} />
                  {isDefault ? t('aggregator.identityDefault') : t('aggregator.setDefaultIdentity')}
                </button>
                <button
                  type="button"
                  className={`${buttonClass} mp-btn-sm hover:text-error hover:border-error/40`}
                  aria-label={t('aggregator.removeIdentity')}
                  data-mp-tooltip={t('aggregator.removeIdentity')}
                  onClick={() => removeProfile(profile.id)}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
            <IdentityFields value={profile} onChange={next => updateProfile(profile.id, next)} />
          </section>;
        })}
      </div>
    )}
    {error && <p role="alert" className="text-error text-sm">{error}</p>}
  </AggregatorDialog>;
}

export function PublishDialog({ channel, onClose, onPublished }: { channel: AggregatorChannel; onClose: () => void; onPublished: (matches: AggregatorItem[]) => void }) {
  const { t, i18n } = useTranslation(); const id = useId(), lock = useRef(false);
  const initialized = useRef(false), publishedRef = useRef(false), savedIdentityRef = useRef<AggregatorIdentity>({ starCode: '', authorName: '', authorUid: '' });
  const savedStoreRef = useRef<Identities>({ profiles: [], defaultId: null });
  const initialDraftRef = useRef<PublishDraft | null>(null);
  if (!initialized.current) { savedStoreRef.current = savedIdentities(); savedIdentityRef.current = savedIdentity(); initialDraftRef.current = savedPublishDraft(channel); initialized.current = true; }
  const savedProfiles = savedStoreRef.current.profiles;
  const defaultProfileId = savedStoreRef.current.defaultId;
  const flowerProfiles = savedProfiles.filter(profile => Boolean(profile.starCode));
  const initialDraft = initialDraftRef.current;
  const restoredIdentity = resolvePublishDraftIdentity(initialDraft, savedIdentityRef.current);
  const [identity, setIdentity] = useState<AggregatorIdentity>(restoredIdentity), [names, setNames] = useState(initialDraft?.channel === 'shop' ? initialDraft.names : ''), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const namesRef = useRef(names);
  namesRef.current = names;
  const [itemName, setItemName] = useState(initialDraft?.channel === 'wanted' ? initialDraft.itemName : ''), [itemCount, setItemCount] = useState(initialDraft && 'itemCount' in initialDraft ? initialDraft.itemCount : '1'), [post, setPost] = useState(initialDraft?.channel === 'wanted' ? initialDraft.post : '');
  const [vegetables, setVegetables] = useState<KeyedVegetableRow[]>(() => initialDraft?.channel === 'vegetable_price' ? initialDraft.vegetables.map(withRowId) : [withRowId({ starCode: savedIdentityRef.current.starCode, authorName: savedIdentityRef.current.authorName, gameUid: savedIdentityRef.current.authorUid, cropName: '小麦', price: '', note: '' })]);
  const [flowers, setFlowers] = useState<KeyedFlowerRow[]>(() => initialDraft?.channel === 'featured_flower' ? initialDraft.flowers.map(withRowId) : [withRowId({ flower: FEATURED_FLOWER_TYPES[0] as string, starCode: savedIdentityRef.current.starCode })]);
  const [consignments, setConsignments] = useState<KeyedConsignmentRow[]>(() => initialDraft?.channel === 'consignment' ? initialDraft.consignments.map(withRowId) : [withRowId({ itemName: '', itemCount: '1' })]);
  const [restoredFromDraft, setRestoredFromDraft] = useState(initialDraft !== null);
  const [catalogChecks, setCatalogChecks] = useState<CatalogItemCheckResult[]>([]);
  const [catalogChecking, setCatalogChecking] = useState(false);
  const [ocrBusy, setOcrBusy] = useState(false);
  const [ocrHotkey, setOcrHotkey] = useState(savedShopHotkey);
  const [ocrHotkeyEnabled, setOcrHotkeyEnabled] = useState(true);
  const [recordingHotkey, setRecordingHotkey] = useState(false);
  const [ocrHotkeyError, setOcrHotkeyError] = useState('');
  const ocrLockRef = useRef(false);
  const lastOcrTriggerRef = useRef(0);
  const catalogCacheRef = useRef(new Map<string, CatalogItemCheckResult>());
  const catalogSeqRef = useRef(0);
  const invalidCatalogItems = catalogChecks.filter(item => item.status === 'invalid');

  const triggerShopOcrCapture = useCallback(async () => {
    if (ocrLockRef.current || lock.current) return;
    const now = Date.now();
    if (now - lastOcrTriggerRef.current < 500) return;
    lastOcrTriggerRef.current = now;
    ocrLockRef.current = true;
    setOcrBusy(true);
    try {
      const result = await captureShopItemFromGame();
      const captured = result.itemName?.trim() ?? '';
      if (!captured) {
        toast.info(t('aggregator.ocr.noItemFound'), { id: 'aggregator-shop-ocr' });
        return;
      }
      setError('');
      const res = appendShopItemName(namesRef.current, captured);
      if (res.added) {
        namesRef.current = res.next;
        setNames(res.next);
        toast.success(t('aggregator.ocr.captured', { name: captured }), { id: 'aggregator-shop-ocr' });
      } else {
        toast.info(t('aggregator.ocr.duplicate', { name: captured }), { id: 'aggregator-shop-ocr' });
      }
    } catch (cause) {
      toast.error(t(getShopOcrErrorKey(cause)), { id: 'aggregator-shop-ocr' });
    } finally {
      ocrLockRef.current = false;
      setOcrBusy(false);
    }
  }, [t]);

  useEffect(() => {
    if (channel !== 'shop' || !isTauri()) return;
    return () => {
      void releaseShopOcrSession().catch(() => {});
    };
  }, [channel]);

  useEffect(() => {
    if (channel !== 'shop' || !isTauri() || !ocrHotkeyEnabled || recordingHotkey) {
      setOcrHotkeyError('');
      return;
    }
    const accelerator = ocrHotkey.replace(/^Ctrl\+/i, 'CommandOrControl+');
    let disposed = false;
    let registered = false;

    const registerShortcut = async () => {
      if (disposed) return;
      try {
        const mod = await import('@tauri-apps/plugin-global-shortcut');
        if (disposed) return;
        await mod.register(accelerator, event => {
          if (event.state === 'Pressed') {
            void triggerShopOcrCapture();
          }
        });
        if (disposed) {
          await mod.unregister(accelerator).catch(() => {});
          return;
        }
        registered = true;
        setOcrHotkeyError('');
      } catch {
        if (!disposed) {
          setOcrHotkeyError(t('aggregator.ocr.hotkeyFailed', { hotkey: ocrHotkey }));
        }
      }
    };

    const cleanupShortcut = async () => {
      if (!registered) return;
      registered = false;
      try {
        const mod = await import('@tauri-apps/plugin-global-shortcut');
        await mod.unregister(accelerator);
      } catch {
        // Ignore already-unregistered shortcut errors during teardown.
      }
    };

    shopOcrHotkeyPending = shopOcrHotkeyPending.then(registerShortcut).catch(() => {});
    return () => {
      disposed = true;
      shopOcrHotkeyPending = shopOcrHotkeyPending.then(cleanupShortcut).catch(() => {});
    };
  }, [channel, ocrHotkey, ocrHotkeyEnabled, recordingHotkey, triggerShopOcrCapture, t]);

  useEffect(() => {
    if (!recordingHotkey) return;
    document.documentElement.dataset.obsycKeyCapture = 'active';
    const finishRecording = () => {
      document.documentElement.dataset.obsycKeyCapture = String(Date.now() + 300);
      setRecordingHotkey(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      event.preventDefault();
      event.stopPropagation();
      if (event.key === 'Escape') {
        finishRecording();
        return;
      }
      const next = formatShortcutFromKeyEvent(event);
      if (!next) return;
      const saved = keepShopHotkey(next);
      setOcrHotkey(saved);
      setOcrHotkeyEnabled(true);
      finishRecording();
      toast.success(t('aggregator.ocr.hotkeyUpdated', { hotkey: saved }), { id: 'aggregator-shop-ocr-key' });
    };
    const onWindowBlur = () => {
      finishRecording();
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('blur', onWindowBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('blur', onWindowBlur);
      document.documentElement.dataset.obsycKeyCapture = String(Date.now() + 300);
    };
  }, [recordingHotkey, t]);
  useEffect(() => {
    if (channel !== 'shop') {
      setCatalogChecks([]);
      setCatalogChecking(false);
      return;
    }
    const items = splitShopItemNames(names)
      .slice(0, MAX_SHOP_CATALOG_CHECK_ITEMS)
      .filter(name => Array.from(name).length <= 15);
    if (items.length === 0) {
      catalogSeqRef.current += 1;
      setCatalogChecks([]);
      setCatalogChecking(false);
      return;
    }
    const seq = ++catalogSeqRef.current;
    const allCached = items.every(name => {
      const cached = catalogCacheRef.current.get(name);
      return cached && cached.status !== 'error';
    });
    if (allCached) {
      setCatalogChecks(items.map(name => catalogCacheRef.current.get(name)!));
      setCatalogChecking(false);
      return;
    }
    setCatalogChecking(true);
    const timer = setTimeout(() => {
      void checkShopItemNames(items, undefined, { cache: catalogCacheRef.current }).then(results => {
        if (catalogSeqRef.current !== seq) return;
        setCatalogChecks(results);
        setCatalogChecking(false);
      });
    }, 350);
    return () => {
      clearTimeout(timer);
    };
  }, [channel, names]);
  const applyCatalogCorrection = (wrongName: string, correctedName: string) => {
    setError('');
    setNames(prev => replaceShopItemName(prev, wrongName, correctedName));
  };
  const form = channel === 'shop' ? { names, identity }
    : channel === 'vegetable_price' ? { vegetables }
      : channel === 'featured_flower' ? { flowers }
        : channel === 'consignment' ? { consignments, identity } : { itemName, itemCount, post, identity };
  const hasUnsavedDraft = hasUnsavedPublishDraft(channel, form, savedIdentityRef.current);
  useEffect(() => {
    if (publishedRef.current) return;
    const draft = buildPublishDraftIfDirty(channel, form, savedIdentityRef.current);
    keepPublishDraft(channel, draft);
    if (!draft) setRestoredFromDraft(false);
  }, [channel, identity, names, vegetables, flowers, consignments, itemName, itemCount, post]);
  const resetDraft = () => {
    const latestIdentity = savedIdentity();
    savedIdentityRef.current = latestIdentity;
    setIdentity(latestIdentity); setNames(''); setVegetables([withRowId({ starCode: latestIdentity.starCode, authorName: latestIdentity.authorName, gameUid: latestIdentity.authorUid, cropName: '小麦', price: '', note: '' })]);
    setFlowers([withRowId({ flower: FEATURED_FLOWER_TYPES[0], starCode: latestIdentity.starCode })]); setConsignments([withRowId({ itemName: '', itemCount: '1' })]);
    setItemName(''); setItemCount('1'); setPost(''); setError(''); setCatalogChecks([]); setCatalogChecking(false); setRestoredFromDraft(false); keepPublishDraft(channel, null);
  };
  const changeVegetable = (rowId: string, patch: Partial<VegetableRowInput>) => setVegetables(rows => rows.map(row => row.rowId === rowId ? { ...row, ...patch } : row));
  const changeFlower = (rowId: string, patch: Partial<{ flower: string; starCode: string }>) => setFlowers(rows => rows.map(row => row.rowId === rowId ? { ...row, ...patch } : row));
  const changeConsignment = (rowId: string, patch: Partial<{ itemName: string; itemCount: string }>) => setConsignments(rows => rows.map(row => row.rowId === rowId ? { ...row, ...patch } : row));
  const publish = async () => {
    if (lock.current) return; setError('');
    const payload = { identity, names, vegetables, flowers, consignments, itemName, itemCount, post };
    const { error: issue, shopItemNames } = validatePublishPayload(channel, payload);
    if (issue) { setError(`${t(`aggregator.validation.${issue.code}`)}${issue.detail ? ` · ${issue.detail}` : ''}`); return; }
    lock.current = true; setBusy(true); let completed = 0;
    try {
      if (channel === 'shop') {
        const seq = ++catalogSeqRef.current;
        setCatalogChecking(true);
        const results = await checkShopItemNames(shopItemNames, undefined, { cache: catalogCacheRef.current });
        if (catalogSeqRef.current === seq) {
          setCatalogChecks(results);
          setCatalogChecking(false);
        }
        const invalidItems = results.filter(item => item.status === 'invalid');
        if (invalidItems.length > 0) {
          setError(t('aggregator.catalog.invalidSubmitHint', { count: invalidItems.length }));
          return;
        }
      }
      const requests = buildPublishRequests(channel, payload, shopItemNames, getAggregatorClientToken());
      let matches: AggregatorItem[] = [];
      for (const request of requests) {
        const response = await aggregatorMutate(request);
        for (const entry of extractOwnerEntriesFromMutationResponse(response)) setAggregatorOwnerToken(CHANNEL_ENDPOINT_MAP[channel], entry.id, entry.ownerToken);
        matches = [...matches, ...extractWantedMatches(response.data)]; completed++;
      }
      publishedRef.current = true;
      keepPublishDraft(channel, null); setRestoredFromDraft(false);
      toast.success(t('aggregator.published')); onPublished(matches);
    } catch (cause) {
      if (getAggregatorErrorKey(cause) === 'aggregator.publicationAccepted') {
        completed++;
        if (channel !== 'vegetable_price' || completed === vegetables.length) {
          publishedRef.current = true;
          keepPublishDraft(channel, null);
          toast.warning(t('aggregator.publicationAccepted'));
          onPublished([]);
          return;
        }
      }
      // Retain only unsent/failed rows so a retry cannot duplicate successful friends.
      if (channel === 'vegetable_price' && completed) setVegetables(rows => retainUnsentVegetableRows(rows, completed));
      setError(`${completed ? `${t('aggregator.partialPublished', { count: completed })} ` : ''}${t(getAggregatorErrorKey(cause))}`);
    } finally { lock.current = false; setBusy(false); }
  };
  const ChannelIcon = { shop: Store, vegetable_price: Sprout, featured_flower: Flower2, consignment: Package, wanted: HandHeart }[channel];
  const help = [t('aggregator.publishHint')];
  if (channel === 'wanted') help.push(t('aggregator.matchHint'));
  const choice = (name: string) => ({
    value: name,
    label: gameItemName(name, i18n.language),
    leading: <AggregatorItemVisual variant="inline" language={i18n.language} icons={listingIcons(channel, name)} />,
  });
  const options = channel === 'vegetable_price' ? DEFAULT_VEGETABLE_CROPS.map(choice)
    : channel === 'featured_flower' ? FEATURED_FLOWER_TYPES.map(choice) : [];
  const removeRow = (remove: () => void) => (
    <button type="button" aria-label={t('aggregator.removeRow')} data-mp-tooltip={t('aggregator.removeRow')}
      className="mp-btn mp-btn-ghost shrink-0 hover:text-error" onClick={remove}>
      <Trash2 size={16} />
    </button>
  );
  const addRow = (count: number, add: () => void) => (
    <button type="button" disabled={count >= 50} onClick={add} className="mp-btn mp-btn-sm mp-btn-ghost text-accent">
      <Plus size={15} />{t(channel === 'vegetable_price' ? 'aggregator.addFriend' : 'aggregator.addRow')}
    </button>
  );
  const labelClass = 'flex min-w-0 flex-col gap-1.5 text-xs font-medium text-text-secondary';
  const itemFields = (name: string, count: string, onName: (v: string) => void, onCount: (v: string) => void, labels = true) => (
    <div className="grid flex-1 min-w-0 grid-cols-1 @xs:grid-cols-[minmax(0,1fr)_auto] items-end gap-3">
      <div className={labelClass}>
        {labels && t('aggregator.itemName')}
        <CatalogItemNameInput value={name} disabled={busy} onChange={onName} placeholder={t('aggregator.subscriptions.itemPlaceholder')} />
      </div>
      <div className={labelClass}>
        {labels && t('aggregator.quantity')}
        <div className="mp-segmented self-start [&_.mp-action]:[--mp-action-size:var(--mp-control-xs)]">
          <Button size="sm" iconOnly icon={<Minus size={14} />} ariaLabel={'− ' + t('aggregator.quantity')}
            disabled={Number(count) <= 1} onClick={() => onCount(String(Number(count) - 1))} />
          <input type="number" min="1" step="1" aria-label={t('aggregator.quantity')} value={count}
            className="w-14 min-w-0 bg-transparent text-center text-body tabular-nums font-semibold text-accent [&::-webkit-inner-spin-button]:appearance-none"
            onFocus={e => e.currentTarget.select()} onChange={e => onCount(e.target.value)} />
          <Button size="sm" iconOnly icon={<Plus size={14} />} ariaLabel={'+ ' + t('aggregator.quantity')}
            disabled={!Number.isSafeInteger(Number(count) + 1)} onClick={() => onCount(String(Math.max(1, Number(count) + 1)))} />
        </div>
      </div>
    </div>
  );

  return <AggregatorDialog
    width={channel === 'featured_flower' && flowerProfiles.length <= 1 ? 480 : 600}
    title={<span className="flex items-center gap-2"><ChannelIcon size={19} className="text-accent" />{t(`aggregator.publishTitles.${channel}`, { shop: t('aggregator.channels.shop') })}</span>}
    headerMeta={<HelpTip alwaysVisible content={help.join('\n')} />}
    busy={busy} onClose={onClose} closeOnBackdrop={!hasUnsavedDraft}
    onBackdropBlocked={() => toast.info(t('aggregator.backdropCloseHint'), { id: 'aggregator-publish-backdrop-hint' })}
    footer={<>
      {hasUnsavedDraft && <button type="button" className="mp-btn mp-btn-sm mp-btn-ghost mr-auto" disabled={busy} onClick={resetDraft}>
        <Trash2 size={14} />{t('aggregator.clearDraft')}
      </button>}
      <button className={buttonClass} disabled={busy} onClick={onClose}>{t('common.cancel')}</button>
      <button className={primaryClass} disabled={busy} type="submit" form={id}>{busy ? t('common.loading') : t('aggregator.publish')}</button>
    </>}>
    <form id={id} onSubmit={event => { event.preventDefault(); void publish(); }}>
      <fieldset disabled={busy} className="@container space-y-4 min-w-0">
        {restoredFromDraft && <p role="status" className="text-xs text-accent">{t('aggregator.draftRestored')}</p>}
        {channel === 'shop' && <div className="space-y-2">
          <div className="flex items-center gap-2 text-xs text-text-secondary">
            <label htmlFor={id + '-names'} className="font-medium">{t('aggregator.batchNames')}</label>
            <span className="ml-auto tabular-nums text-text-muted">{splitShopItemNames(names).length}/50</span>
          </div>
          <textarea id={id + '-names'} className={`${inputClass} block min-h-32 resize-y`}
            value={names} onChange={e => { setError(''); setNames(e.target.value); }} placeholder={t('aggregator.batchHint')} />
          {isTauri() && <div className="flex flex-wrap items-center gap-2">
            <button type="button" disabled={busy || ocrBusy} className="mp-btn mp-btn-sm" onClick={() => void triggerShopOcrCapture()}>
              <Camera size={15} />{t(ocrBusy ? 'aggregator.ocr.capturing' : 'aggregator.ocr.captureNow')}
            </button>
            <HelpTip alwaysVisible content={t('aggregator.ocr.hint', { hotkey: ocrHotkey })} />
            <div className="ml-auto flex items-center gap-2">
              <button type="button" className="mp-kbd hover:text-accent" aria-pressed={recordingHotkey}
                aria-label={recordingHotkey ? t('aggregator.ocr.pressAnyKey') : t('aggregator.ocr.hotkeyLabel', { hotkey: ocrHotkey })}
                data-mp-tooltip={t(recordingHotkey ? 'aggregator.ocr.pressAnyKey' : 'optionEditor.hotkeyPlaceholder')}
                onClick={() => setRecordingHotkey(prev => !prev)}>
                {recordingHotkey ? t('aggregator.ocr.pressAnyKey') : ocrHotkey}
              </button>
              <button type="button" role="switch" aria-checked={ocrHotkeyEnabled} disabled={recordingHotkey}
                aria-label={t('aggregator.ocr.hotkeyLabel', { hotkey: ocrHotkey })}
                data-mp-tooltip={t(ocrHotkeyEnabled ? 'aggregator.ocr.hotkeyOn' : 'aggregator.ocr.hotkeyOff')}
                onClick={() => setOcrHotkeyEnabled(prev => !prev)}>
                <SwitchTrack checked={ocrHotkeyEnabled} />
              </button>
            </div>
          </div>}
          {ocrHotkeyError && <p role="alert" className="text-caption text-error">{ocrHotkeyError}</p>}
          {catalogChecking && (
            <p role="status" className="text-xs text-text-muted">{t('aggregator.catalog.checking')}</p>
          )}
          {!catalogChecking && invalidCatalogItems.length > 0 && (
            <div role="region" aria-label={t('aggregator.catalog.mismatchTitle')} className="rounded-panel border border-error/35 bg-error/5 p-3 space-y-2.5 text-xs">
              <div className="flex items-start gap-2 text-error font-medium">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{t('aggregator.catalog.mismatchTitle')}</span>
              </div>
              <ul className="space-y-2">
                {invalidCatalogItems.map(item => (
                  <li key={item.input} className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-flex items-center rounded-md bg-error/10 px-2 py-0.5 font-medium text-error">{item.input}</span>
                      {item.suggestions.length > 0 ? (
                        <span className="text-text-secondary">{t('aggregator.catalog.clickToCorrect')}</span>
                      ) : (
                        <span className="text-text-muted">{t('aggregator.catalog.noSuggestions')}</span>
                      )}
                    </div>
                    {item.suggestions.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {item.suggestions.map(suggestion => (
                          <button
                            key={suggestion}
                            type="button"
                            disabled={busy}
                            className={`${buttonClass} mp-btn-xs`}
                            onClick={() => applyCatalogCorrection(item.input, suggestion)}
                          >
                            {gameItemName(suggestion, i18n.language)}
                          </button>
                        ))}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>}
        {channel === 'vegetable_price' && <div className="space-y-3">
          {vegetables.map((row, i) => {
            const range = getCropPriceRange(row.cropName);
            const owner = { starCode: row.starCode, authorName: row.authorName, authorUid: row.gameUid };
            const updateOwner = (v: AggregatorIdentity) => changeVegetable(row.rowId, {
              starCode: v.starCode, authorName: v.authorName, gameUid: v.authorUid,
            });
            const label = t('aggregator.friendRow', { count: i + 1 });
            return <section key={row.rowId} role="group" aria-label={label} className="space-y-3 pt-3 first:pt-0">
              {vegetables.length > 1 && <div className="flex items-center justify-between text-sm font-medium">
                {label}
                {removeRow(() => setVegetables(rows => rows.filter(r => r.rowId !== row.rowId)))}
              </div>}
              <div className="grid grid-cols-2 @md:grid-cols-3 gap-3">
                <div className={labelClass}>
                  {t('aggregator.crop')}
                  <SelectDropdown align="start" ariaLabel={t('aggregator.crop')} disabled={busy} value={row.cropName}
                    onChange={cropName => changeVegetable(row.rowId, { cropName })} minMenuWidth={150} options={options} />
                </div>
                <Field label={t('aggregator.price')}>
                  <input className={inputClass} type="number" min={range[0]} max={range[1]} step="any" value={row.price}
                    placeholder={range.join('–')} onChange={e => changeVegetable(row.rowId, { price: e.target.value })} />
                </Field>
                <div className="col-span-2 @md:col-span-1">
                  <Field label={t('aggregator.note')}>
                    <input className={inputClass} value={row.note} maxLength={500} onChange={e => changeVegetable(row.rowId, { note: e.target.value })} />
                  </Field>
                </div>
              </div>
              <IdentitySwitcher compact disabled={busy} profiles={savedProfiles} defaultId={defaultProfileId} value={owner} onSelect={updateOwner} />
              <IdentityFields value={owner} onChange={updateOwner} />
            </section>;
          })}
          {addRow(vegetables.length, () => setVegetables(rows => [...rows, { ...rows[rows.length - 1], price: '', cropName: '小麦', rowId: nextRowId() }]))}
        </div>}
        {channel === 'featured_flower' && <div className="space-y-3">
          {flowers.map((row, i) => <div key={row.rowId} role="group" className="flex items-end gap-2">
            <div className="grid flex-1 min-w-0 grid-cols-1 @xs:grid-cols-2 gap-3">
              <div className={labelClass}>
                {i === 0 && t('aggregator.flower')}
                <SelectDropdown align="start" ariaLabel={t('aggregator.flower')} disabled={busy} value={row.flower}
                  onChange={flower => changeFlower(row.rowId, { flower })} minMenuWidth={150} options={options} />
              </div>
              <div className={labelClass}>
                {i === 0 && t('aggregator.starCode')}
                <div className="flex flex-wrap gap-2">
                  <input aria-label={t('aggregator.starCode')} placeholder="AB12CD34" className={`${inputClass} flex-1 basis-28`}
                    value={row.starCode} onChange={e => changeFlower(row.rowId, { starCode: normalizeStarCode(e.target.value) })} />
                  {flowerProfiles.length > 1 && <SelectDropdown align="end" ariaLabel={t('aggregator.switchIdentity')}
                    placeholder={t('aggregator.switchIdentity')} disabled={busy} minMenuWidth={180} className="flex-1 basis-28"
                    value={flowerProfiles.find(p => p.starCode === normalizeStarCode(row.starCode))?.id ?? ''}
                    onChange={val => {
                      const picked = flowerProfiles.find(p => p.id === val);
                      if (picked) changeFlower(row.rowId, { starCode: picked.starCode });
                    }}
                    options={flowerProfiles.map((p, idx) => ({
                      value: p.id,
                      label: identityLabel(p, t('aggregator.identityItemTitle', { count: idx + 1 })),
                      leading: p.id === defaultProfileId ? <Star className="w-3 h-3 text-accent fill-current shrink-0" /> : undefined,
                    }))} />}
                </div>
              </div>
            </div>
            {flowers.length > 1 && removeRow(() => setFlowers(rows => rows.filter(r => r.rowId !== row.rowId)))}
          </div>)}
          {addRow(flowers.length, () => setFlowers(rows => [...rows, withRowId({ flower: FEATURED_FLOWER_TYPES[0], starCode: identity.starCode })]))}
        </div>}
        {channel === 'consignment' && <div className="space-y-3">
          {consignments.map((row, i) => <div key={row.rowId} role="group" className="flex items-end gap-2">
            {itemFields(row.itemName, row.itemCount,
              itemName => changeConsignment(row.rowId, { itemName }),
              itemCount => changeConsignment(row.rowId, { itemCount }), i === 0)}
            {consignments.length > 1 && removeRow(() => setConsignments(rows => rows.filter(r => r.rowId !== row.rowId)))}
          </div>)}
          {addRow(consignments.length, () => setConsignments(rows => [...rows, withRowId({ itemName: '', itemCount: '1' })]))}
        </div>}
        {channel === 'wanted' && <>
          {itemFields(itemName, itemCount, setItemName, setItemCount)}
          <Field label={t('aggregator.communityPost')}>
            <input className={inputClass} value={post} maxLength={2048} placeholder="https://" onChange={e => setPost(e.target.value)} />
          </Field>
        </>}
        {channel !== 'vegetable_price' && channel !== 'featured_flower' && <div className="space-y-3">
          <IdentitySwitcher profiles={savedProfiles} defaultId={defaultProfileId} value={identity} onSelect={setIdentity} disabled={busy} />
          <IdentityFields value={identity} onChange={setIdentity} />
        </div>}
        {error && <p role="alert" className="text-error text-sm whitespace-pre-wrap">{error}</p>}
      </fieldset>
    </form>
  </AggregatorDialog>;
}
