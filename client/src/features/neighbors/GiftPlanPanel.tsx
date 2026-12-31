/**
 * 友邻手册「礼物推荐」：今天给每位已入住、还没送过的友邻送什么。怎么挑在 `giftPlan`，手头有什么在 `giftSupply`。
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Check, RefreshCw } from 'lucide-react';
import { useHandbookMarks, useMarks } from '@/records/marks/store';
import { markGiven, undoGiven } from '@/flows/giftGiven';
import { usePurchasesLeft } from '@/records/purchases/store';
import { petitServerDayKey } from '@/catalog/gameClock';
import { useAppStore } from '@/stores/appStore';
import { useCookingRecordStore } from '@/records/cooking/store';
import { loadBackpack, useBackpack } from '@/records/inventory/store';
import { useDeviceRecord } from '@/records/device';
import { giftPlanOptions, skippedToday, spentFrom, useGiftPlanStore } from '@/records/giftPlan/store';
import type { AccountRecord } from '@/records/account';
import { foundCount, giftDay, preferenceByKey, type NeighborRecord } from '@/records/neighbors';
import { DialogFrame } from '@/components/ui/DialogFrame';
import { undoToast } from '@/components/ui/undoToast';
import { NeighborGifts } from './NeighborGifts';
import { useGiftPreferences, type PreferenceLink } from './useGiftPreferences';
import { markPreferenceFound, useNeighborRecord } from '@/records/neighbors/store';
import { useBackpackItemIds } from './useBackpackItemIds';
import {
  dislikeTests, giftPieces, giftReceiver, giftSupply, givenName, outfitsToPrepare, planGifts, takenBy, withoutThings, type GiftChoice, type GiftGoal, type GiftSupply, type Receiver,
} from '@/records/giftPlan';
import { autoCookServings, worthPlanning, type AutoCookServings } from '@/records/cookingPlan';
import { useAutoCookSettings } from '@/records/cookingPlan/store';
import { plannable } from '@/records/cookingPlan';
import { certainCount, everScanned } from '@/records/inventory';
import type { Recipe } from '@/catalog/recipes';
import { recipeByName } from '@/catalog/handbookCooking';
import type { neighbors } from '@/catalog/handbookNeighbors';
import type { LivingCatalog, LivingItem } from '@/catalog/livingCatalog';
import type { LivingEntries } from '@/catalog/livingLookup';
import { PlanButton } from '@/components/items/PlanButton';
import { ShopSearchButton, type SearchAggregator } from '@/components/items/ShopSearchButton';
import { CraftButton } from '@/components/items/CraftButton';
import { livingButton } from '@/components/items/livingCardInfo';
import { HandbookItemIcon } from '@/components/items/HandbookItemIcon';
import { RecordLine } from '@/components/items/RecordLine';

type Neighbor = (typeof neighbors)[number];
const GOALS: readonly GiftGoal[] = ['cost', 'visits'];
/** 每行一样的几列，各栏各行之间都对齐：友邻、东西、怎么弄到、操作。窄的时候叠起来 */
const COLUMNS = '@3xl:grid @3xl:grid-cols-[auto_minmax(0,1fr)_auto_auto] @3xl:gap-x-5';
const LIST = 'mp-surface overflow-hidden @3xl:col-span-full @3xl:grid @3xl:grid-cols-subgrid';
const ROW = 'grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-2 border-t border-border px-4 py-3 first:border-t-0 @3xl:col-span-full @3xl:grid-cols-subgrid @3xl:gap-x-5';
/** 今天要送的每行一样高，不管那一格放的是按钮还是字 */
const TODAY = clsx(ROW, '@3xl:min-h-[4.5rem]');
/** 一位友邻的几样东西：先试的反感在上，今天的礼物在下，每样占一条，和各行的列对齐 */
const LINES = 'col-span-2 grid gap-y-3 @3xl:col-span-3 @3xl:grid-cols-subgrid';
const LINE = 'grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-2 @3xl:col-span-full @3xl:grid-cols-subgrid @3xl:gap-x-5';
/** 窄的时候独占一行的一格 */
const WIDE = 'col-span-2 @3xl:col-span-1';

/** 游戏里的今天，过了刷新时间自动换 */
function useGameDay(): string {
  const server = useAppStore((state) => state.gameServer);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(timer);
  }, []);
  return petitServerDayKey(now, server);
}

const catalogOf = (living: LivingEntries, id: 'furniture' | 'clothing') => [...living.values()].find((entry) => entry.catalog.id === id)?.catalog;

interface Props {
  /** 已结识的友邻（`metNeighbors`） */
  met: readonly Neighbor[];
  /** 知道的就是全部；不是时一位也没有，也不能说还没结识谁 */
  whole: boolean;
  /** 家具和服饰的资料；加载完之前是空的 */
  living: LivingEntries;
  neighborLabel: (neighbor: Neighbor) => string;
  tagLabel: (name: string) => string;
  itemLabel: (name: string) => string;
  /** 点开一样东西；没有资料可看的返回 undefined */
  opener: (name: string) => (() => void) | undefined;
  onSearch?: SearchAggregator;
}

/** 还没读到、读不出来的时候什么也不排：不知道是谁的记录，标了可能记错账号。页头下面说是怎么了 */
export function GiftPlanPanel(props: Props) {
  const record = useNeighborRecord((state) => state.record);
  useEffect(() => {
    void loadBackpack();
    const cooking = useCookingRecordStore.getState();
    if (!cooking.record) void cooking.load();
  }, []);
  return record && <GiftPlan key={record.accountKey} {...props} record={record} />;
}

function GiftPlan({ met, whole, living, record: current, ...labels }: Props & { record: AccountRecord<NeighborRecord> }) {
  const { t } = useTranslation();
  const day = useGameDay();
  // 小卡里的改动随手保存。保留打开时的方案，关闭后再一起重排，避免底下的列表跳动。
  const [viewing, setViewing] = useState<{ neighbor: Neighbor; record: AccountRecord<NeighborRecord>; link?: PreferenceLink } | null>(null);
  const onPreferences: OpenPreferences = (neighbor, link) => setViewing({ neighbor, record: current, link });
  const neighborRecord = viewing?.record ?? current;
  const { found, settled, sent } = neighborRecord;
  const change = useNeighborRecord((state) => state.change);
  const { goal, giveLast } = useDeviceRecord(giftPlanOptions);
  const skipped = useGiftPlanStore((state) => state.skipped);
  const inventory = useBackpack((state) => state.record?.inventory ?? null);
  const spent = useGiftPlanStore((state) => spentFrom(state, inventory));
  const record = useCookingRecordStore((state) => state.record);
  const { left } = usePurchasesLeft(day);
  const purchases = left ?? 0;
  const cookSettings = useAutoCookSettings();
  const ids = useBackpackItemIds(true);

  const { housed, waiting, given, away } = useMemo(() => giftDay(met, neighborRecord, day), [met, neighborRecord, day]);
  /** 刚在这里点成已入住的，还能改回去。换了账号整个页签重来（`key`），不会带过去 */
  const [movedIn, setMovedIn] = useState<readonly string[]>([]);
  const [furniture, clothing] = useMemo(() => [catalogOf(living, 'furniture'), catalogOf(living, 'clothing')], [living]);
  const collected = useMarks(furniture);
  const supply = useMemo(() => (ids && living.size ? withoutThings(giftSupply({
    living, ids, inventory, record, giveLast, purchases, collected: collected ?? new Set(),
  }), spent) : null), [living, collected, ids, inventory, record, giveLast, purchases, spent]);
  const receivers = useMemo(() => new Map<string, Receiver>(housed.map((neighbor) => [
    neighbor.id, giftReceiver(neighbor, found[neighbor.id], living, new Set(skippedToday({ skipped }, neighborRecord.accountKey, day, neighbor.id))),
  ])), [housed, found, living, skipped, neighborRecord.accountKey, day]);
  const plan = useMemo(() => supply && planGifts(waiting.map(({ id }) => receivers.get(id)!), supply, goal), [waiting, receivers, supply, goal]);

  if (!housed.length && !away.length) return whole && <Empty>{t('giftPlan.empty')}</Empty>;
  if (!supply || !plan) return <Empty>{t('giftPlan.loading')}</Empty>;
  const gifts = [...plan.gifts.values()];
  const fresh = gifts.filter((gift) => gift.fresh && !gift.doubtful).length;
  return (
    <div className="flex flex-col gap-3" data-gift-plan>
      <div className="mp-surface flex flex-wrap items-center gap-2 px-3.5 py-3">
        <span className="text-caption text-text-secondary">{t('giftPlan.first')}</span>
        {GOALS.map((id) => (
          <button key={id} type="button" aria-pressed={goal === id} data-gift-goal={id} onClick={() => giftPlanOptions.change((now) => ({ ...now, goal: id }))} className={clsx('mp-btn mp-btn-sm', goal === id && 'mp-btn-selected')}>
            {t(`giftPlan.goals.${id}`)}
          </button>
        ))}
        <span className="mx-1 hidden h-5 border-l border-border sm:block" aria-hidden="true" />
        <button type="button" aria-pressed={giveLast} data-gift-last onClick={() => giftPlanOptions.change((now) => ({ ...now, giveLast: !giveLast }))} className={clsx('mp-btn mp-btn-sm', giveLast && 'mp-btn-selected')}>
          {t('giftPlan.giveLast')}
        </button>
        {waiting.length > 0 && (
          <span className="ml-auto text-caption tabular-nums text-text-secondary" data-gift-summary>
            {[t('giftPlan.left', { count: waiting.length }), t('giftPlan.fresh', { count: fresh }),
              plan.visits ? t('giftPlan.visits', { count: plan.visits }) : t('giftPlan.noVisits'),
              t('giftPlan.total', { price: t('handbook.coinsAmount', { price: plan.cost }) })].join(' · ')}
          </span>
        )}
      </div>
      {inventory && !everScanned(inventory) && <p className="text-caption text-text-secondary" data-gift-no-bag>{t('giftPlan.noBag')}</p>}
      {away.length > 0 && (
        <p className="flex flex-wrap items-center gap-2 text-caption text-text-secondary" data-gift-away>
          {t('giftPlan.away')}
          {away.map((neighbor) => (
            <button
              key={neighbor.id}
              type="button"
              onClick={() => { setMovedIn([...movedIn, neighbor.id]); void change({ settled: { [neighbor.id]: true } }); }}
              className="mp-btn mp-btn-xs"
              data-mp-tooltip={t('giftPlan.markSettled')}
            >
              {labels.neighborLabel(neighbor)}
            </button>
          ))}
        </p>
      )}
      <div className="@container"><div className={COLUMNS}>
        <div className={LIST}>
          {waiting.map((neighbor) => {
            const gift = plan.gifts.get(neighbor.id) ?? null;
            return (
              <WaitingRow
                key={neighbor.id}
                onPreferences={onPreferences}
                neighbor={neighbor}
                gift={gift}
                pieces={gift ? giftPieces(plan, gift.name, gift.source) : 0}
                supply={supply}
                autoCook={(recipe) => autoCookServings(recipe, record, inventory, cookSettings)}
                unsettled={settled[neighbor.id] === undefined || movedIn.includes(neighbor.id)}
                tests={found[neighbor.id] ? dislikeTests(receivers.get(neighbor.id)!, supply) : []}
                living={living}
                account={neighborRecord.accountKey}
                day={day}
                {...labels}
              />
            );
          })}
          {given.map((neighbor) => {
            const gift = givenName(supply, sent[neighbor.id].gift);
            return (
              <article key={neighbor.id} className={TODAY} data-gift-given={neighbor.id}>
                <Face onPreferences={onPreferences} neighbor={neighbor} label={labels.neighborLabel(neighbor)} />
                <p className="flex min-w-0 items-center gap-3 text-body text-text-secondary @3xl:col-span-2">
                  <Check className="mx-2.5 h-5 w-5 shrink-0 text-success" />
                  {gift ? t('giftPlan.sentToday', { gift: labels.itemLabel(gift) }) : t('giftPlan.sentOther')}
                </p>
                <div className="flex justify-end"><button type="button" data-gift-undo onClick={() => void undoGiven(neighbor.id)} className="mp-btn mp-btn-sm">{t('common.undo')}</button></div>
              </article>
            );
          })}
        </div>
        {clothing && <LaterList onPreferences={onPreferences} neighbors={housed.filter(({ id }) => found[id])} receivers={receivers} supply={supply} living={living} catalog={clothing} {...labels} />}
      </div></div>
      {viewing && <PreferenceCard link={viewing.link} neighbor={viewing.neighbor} living={living} {...labels} onClose={() => setViewing(null)} />}
    </div>
  );
}

type PreferenceProps = Pick<Props, 'living' | 'neighborLabel' | 'tagLabel' | 'itemLabel' | 'opener' | 'onSearch'>;

function PreferenceCard({ link, neighbor, living, neighborLabel, tagLabel, itemLabel, opener, onSearch, onClose }: PreferenceProps & {
  neighbor: Neighbor;
  link?: PreferenceLink;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const { controls, tagPeek } = useGiftPreferences(neighbor.id, { link, onClose });
  const peek = tagPeek(living, itemLabel, opener, Boolean(onSearch), tagLabel);
  if (link) return peek;
  return (
    <>
      <DialogFrame open width={696} onClose={onClose} closeLabel={t('common.close')} testId="gift-preferences"
        title={(
          <span className="flex items-center gap-2">
            <HandbookItemIcon name={neighbor.names['zh-CN']} size={36} rounded />
            {neighborLabel(neighbor)}
            <span className="text-sm font-normal text-text-secondary">{t('handbook.gifts')}</span>
          </span>
        )}>
        <NeighborGifts compact neighbor={neighbor} living={living} tagLabel={tagLabel} itemLabel={itemLabel} opener={opener} {...controls} />
      </DialogFrame>
      {peek}
    </>
  );
}

type OpenPreferences = (neighbor: Neighbor, link?: PreferenceLink) => void;

type LaterProps = PreferenceProps & {
  onPreferences: OpenPreferences;
  neighbors: readonly Neighbor[];
  receivers: ReadonlyMap<string, Receiver>;
  supply: GiftSupply;
  /** 服饰图鉴：普通款有没有，就是图鉴里收集了没有 */
  catalog: LivingCatalog;
};

/** 只有友邻服饰能解锁的喜好：先要有哪件普通款，有没有可以直接在这里标 */
function LaterList({ onPreferences, neighbors: housed, receivers, supply, living, catalog, neighborLabel, tagLabel, itemLabel, opener, onSearch }: LaterProps) {
  const { t } = useTranslation();
  const { marked: outfits, notice, toggle } = useHandbookMarks(catalog, true);
  // 列出来的那件不变：取消标记后不换成另一件已有的，下次打开再重新挑
  const [listed, setListed] = useState<ReadonlyMap<string, LivingItem>>(new Map());
  // 还不知道有哪几件时先不挑：挑定了就不换
  const later = !outfits ? [] : housed.flatMap((neighbor) => outfitsToPrepare(receivers.get(neighbor.id)!, supply, living, outfits).map(({ gift, item: picked }) => {
    const key = `${neighbor.id}:${gift}`;
    const item = listed.get(key) ?? picked;
    return { key, neighbor, gift, item, owned: outfits.has(String(item.id)) };
  }));
  useEffect(() => {
    const added = later.filter(({ key }) => !listed.has(key));
    if (added.length) setListed(new Map([...listed, ...added.map(({ key, item }) => [key, item] as const)]));
  });
  if (!later.length) return null;
  return (
    <>
      <div className="flex flex-wrap items-baseline gap-x-2 pb-2 pt-5 @3xl:col-span-full">
        <h3 className="text-heading font-bold text-text-primary">{t('giftPlan.later')}</h3>
        <p className="text-caption text-text-secondary">{t('giftPlan.laterTip')}</p>
        <RecordLine notice={notice} />
      </div>
      <div className={LIST}>
        {later.map(({ key, neighbor, gift, item, owned }) => {
          const label = itemLabel(item.name);
          const state = t(owned ? 'giftPlan.laterOwned' : 'giftPlan.laterNotOwned');
          return (
            <article key={key} className={ROW} data-gift-later={gift}>
              <Face onPreferences={onPreferences} neighbor={neighbor} label={neighborLabel(neighbor)} small />
              <Item name={item.name} label={label} onOpen={opener(item.name)} size={32}>
                <p className="truncate tabular-nums text-text-secondary">
                  {t('giftPlan.laterMissing', { tag: tagLabel(gift) })}
                  {item.neighborPrice !== undefined && ` · ${t('giftPlan.laterPrice', { price: t('handbook.coinsAmount', { price: item.neighborPrice }) })}`}
                </p>
              </Item>
              <div className="flex flex-wrap items-center justify-end gap-1.5 @3xl:col-span-2">
                {!owned && item.glenn !== undefined && onSearch && <ShopSearchButton name={item.name} onSearch={onSearch} />}
                <button type="button" aria-pressed={owned} aria-label={`${state} · ${label}`} data-gift-own={String(item.id)} onClick={() => toggle(String(item.id), label)} className={livingButton(owned)}>
                  {owned && <Check className="h-3 w-3 shrink-0" />}
                  {state}
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </>
  );
}

function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-[200px] items-center justify-center rounded-md border border-dashed border-border bg-bg-elevated p-4 text-sm text-text-secondary" data-gift-plan-empty>
      {children}
    </div>
  );
}

function Face({ onPreferences, neighbor, label, small = false, children }: { onPreferences: OpenPreferences; neighbor: Neighbor; label: string; small?: boolean; children?: ReactNode }) {
  const { t } = useTranslation();
  const counted = foundCount(neighbor, useNeighborRecord(({ record }) => record?.found[neighbor.id]));
  return (
    <div className={clsx(WIDE, 'flex min-w-0 items-center gap-3')}>
      <button type="button" onClick={() => onPreferences(neighbor)} data-gift-preferences={neighbor.id}
        aria-label={label + ' · ' + t('handbook.gifts')} aria-haspopup="dialog" data-mp-tooltip={t('handbook.gifts')}
        className={clsx('inline-flex shrink-0 items-center justify-center overflow-hidden rounded-full border border-border/70 bg-bg-panel p-0.5 transition-colors hover:border-accent', small ? 'mx-1.5 h-8 w-8' : 'h-11 w-11')}>
        <HandbookItemIcon name={neighbor.names['zh-CN']} size={small ? 28 : 40} rounded />
      </button>
      <div className="min-w-0">
        <button type="button" onClick={() => onPreferences(neighbor)} data-gift-name={neighbor.id}
          aria-haspopup="dialog" data-mp-tooltip={t('handbook.gifts')}
          className={clsx('mp-detail-link block max-w-full truncate text-left font-bold text-text-primary', small ? 'text-body' : 'text-heading')}>
          {label}
        </button>
        {!small && (
          <p className="flex gap-2 whitespace-nowrap text-caption tabular-nums text-text-secondary">
            <span>{counted ? t('handbook.giftsFound', counted) : t('giftPlan.noRecord')}</span>
            {children}
          </p>
        )}
      </div>
    </div>
  );
}

function Item({ name, label, onOpen, size, children }: { name: string; label: string; onOpen: (() => void) | undefined; size: number; children?: ReactNode }) {
  const className = 'block max-w-full truncate text-left text-body font-bold text-text-primary';
  return (
    <div className="flex min-w-0 items-center gap-3">
      <HandbookItemIcon name={name} size={size} className={clsx(size < 40 && 'mx-1')} />
      <div className="min-w-0 text-caption">
        {onOpen ? <button type="button" onClick={onOpen} className={clsx(className, 'mp-detail-link')}>{label} ›</button> : <p className={className}>{label}</p>}
        {children}
      </div>
    </div>
  );
}

type RowProps = PreferenceProps & {
  onPreferences: OpenPreferences;
  neighbor: Neighbor;
  gift: GiftChoice | null;
  /** 几位友邻今天都送这一样 */
  pieces: number;
  supply: GiftSupply;
  autoCook: (recipe: Recipe) => AutoCookServings;
  /** 入住了没有不是从游戏里读到的，可以改成还没入住 */
  unsettled: boolean;
  /** 没解锁的反感，拿背包里的哪件试 */
  tests: ReturnType<typeof dislikeTests>;
  account: string;
  day: string;
};

function WaitingRow({ onPreferences, neighbor, gift, pieces, supply, autoCook, unsettled, tests, living, account, day, neighborLabel, tagLabel, itemLabel, opener, onSearch }: RowProps) {
  const { t } = useTranslation();
  const change = useNeighborRecord((state) => state.change);
  const match = gift && preferenceByKey(neighbor, gift.match.reaction, gift.match.key);
  const preference = gift && (match?.kind === 'tag' ? tagLabel(gift.match.name) : itemLabel(gift.match.name));
  const reason = gift && `${t(gift.fresh ? (gift.doubtful ? 'giftPlan.maybeNew' : 'giftPlan.new') : `handbook.${gift.match.reaction}`)} · ${preference}`;
  const markFound = async () => {
    if (!gift?.fresh) return;
    const undo = await markPreferenceFound(neighbor.id, gift.match.reaction, gift.match.key);
    if (undo) undoToast(t('giftPlan.markedFound', { name: neighborLabel(neighbor), gift: preference }), undo, t);
  };
  const skip = useGiftPlanStore((state) => state.skip);
  const inBag = (name: string) => {
    const count = certainCount(supply.bag.get(name)!);
    return count === null ? t('bag.inBag') : t('bag.count', { count });
  };
  return (
    <article className={TODAY} data-gift-for={neighbor.id}>
      <Face onPreferences={onPreferences} neighbor={neighbor} label={neighborLabel(neighbor)}>
        {unsettled && (
          <button type="button" data-gift-not-settled onClick={() => void change({ settled: { [neighbor.id]: false } })} className="underline decoration-dotted underline-offset-2 hover:text-accent" data-mp-tooltip={t('giftPlan.notSettledTip')}>
            {t('giftPlan.notSettled')}
          </button>
        )}
      </Face>
      <div className={LINES}>
        {tests.map(({ key, name, item }) => (
          <div key={name} className={LINE} data-gift-test={name}>
            <Item name={item} label={itemLabel(item)} onOpen={opener(item)} size={40}>
              <p className="truncate text-text-secondary">{t('giftPlan.tests')} · {item === name ? itemLabel(name) : tagLabel(name)}</p>
            </Item>
            <p className="hidden text-caption tabular-nums text-text-secondary @3xl:block">{inBag(item)}</p>
            <div className="flex justify-end @3xl:justify-start">
              <button type="button" data-gift-tried onClick={() => void change({ found: { [neighbor.id]: { dislike: { [key]: true } } } })} data-mp-tooltip={t('giftPlan.triedTip')} className="mp-btn mp-btn-sm">
                <Check className="h-3.5 w-3.5" />
                {t('giftPlan.tried')}
              </button>
            </div>
          </div>
        ))}
        <div className={LINE}>
          {gift ? (
            <div className="contents" data-gift={gift.name}>
              <Item name={gift.name} label={itemLabel(gift.name)} onOpen={opener(gift.name)} size={40}>
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                  {match ? (
                    <button type="button" data-gift-reason={match.name} aria-haspopup="dialog"
                      onClick={() => onPreferences(neighbor, { preference: match, item: gift.name })}
                      className={clsx('mp-detail-link max-w-full truncate rounded-xs text-left', gift.fresh ? 'font-semibold text-accent hover:bg-[var(--mp-accent-soft)]' : 'text-text-secondary')}>
                      {reason} ›
                    </button>
                  ) : <span className="truncate text-text-secondary">{reason}</span>}
                  {gift.fresh && (
                    <button type="button" className="mp-btn mp-btn-xs" data-gift-found onClick={() => void markFound()}>
                      {t('giftPlan.alreadyFound')}
                    </button>
                  )}
                </div>
              </Item>
            </div>
          ) : <p className="text-body text-text-secondary" data-gift-none>{t('giftPlan.none')}</p>}
          <div className="flex flex-col items-end gap-0.5 text-caption tabular-nums text-text-secondary @3xl:items-start @3xl:whitespace-nowrap" data-gift-from={gift?.source}>
            {gift && (
              <>
                {gift.source === 'bag' ? <p>{inBag(gift.name)}</p> : <Source gift={gift} pieces={pieces} autoCook={autoCook} living={living} label={itemLabel(gift.name)} onSearch={onSearch} />}
                <p>{gift.cost === null ? t('giftPlan.noPrice') : t('handbook.coinsAmount', { price: gift.cost })}</p>
                {gift.untried && <p>{t('giftPlan.untried')}</p>}
              </>
            )}
          </div>
          <div className={clsx(WIDE, 'flex flex-wrap items-center justify-end gap-1.5')}>
            {gift && (
              <>
                <button type="button" data-gift-give onClick={() => void markGiven(neighbor.id, day, gift, takenBy(gift, supply))} className="mp-btn mp-btn-sm">
                  <Check className="h-3.5 w-3.5" />
                  {t('giftPlan.give')}
                </button>
                <button type="button" data-gift-another onClick={() => skip(account, day, neighbor.id, gift.name)} className="mp-btn mp-btn-sm">
                  <RefreshCw className="h-3.5 w-3.5" />
                  {t('giftPlan.another')}
                </button>
              </>
            )}
            <button type="button" data-gift-sent onClick={() => void markGiven(neighbor.id, day, null, new Map())} data-mp-tooltip={t('giftPlan.sentTip')} className="mp-btn mp-btn-sm">
              {t('giftPlan.sent')}
            </button>
          </div>
        </div>
      </div>
    </article>
  );
}

/** 怎么弄到这件：把几位要的一起加进自动做菜或自动制作，或者去聚合站找；没有按钮可放的写出来 */
function Source({ gift: { name, source }, pieces, autoCook, living, label, onSearch }: Pick<RowProps, 'pieces' | 'autoCook' | 'living' | 'onSearch'> & { gift: GiftChoice; label: string }) {
  const { t } = useTranslation();
  const recipe = recipeByName.get(name);
  if (source === 'cook' && recipe && plannable(recipe)) {
    // 食材够，按设置却做不出这么多份的，加了也没用
    if (worthPlanning(autoCook(recipe), pieces)) return <PlanButton recipe={recipe} look={livingButton} portions={pieces} />;
  }
  const entry = living.get(name);
  if (source === 'craft' && entry?.item.craft) return <CraftButton item={entry.item} name={label} count={pieces} />;
  if (source === 'shop' && onSearch) return <ShopSearchButton name={name} onSearch={onSearch} />;
  return <p className="max-w-40 whitespace-normal text-right @3xl:max-w-48 @3xl:text-left">{t(source === 'cook' ? 'giftPlan.cook' : source === 'craft' ? 'giftPlan.craft' : 'handbook.living.glenn')}</p>;
}
