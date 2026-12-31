/**
 * 友邻礼物标签及点名礼物的偏好清单。
 *
 * 和 RecipePeekCard 一样原地弹出，不销毁友邻手册上下文。清单来自 giftPreferenceItems：
 * 本地图鉴能归类的直接列出；用到 BWIKI 玩家整理的，浮层里写明出处和「可能不全」。
 * 有解锁提示时，同色的花按推测匹配参与排序。无法赠送的家具与尚未确认的各成一组，列于末尾并淡化图标，与游戏内的送礼界面一致。
 * 扫描过背包时，标出每样有几件，同等解锁条件下成品在前；服饰数的是友邻版。
 */
import { Fragment, useEffect, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { X } from 'lucide-react';

import { loadBackpack, useBackpack } from '@/records/inventory/store';
import { giftTagCount, giftPreferenceItems } from '@/catalog/handbookGiftTags';
import type { LivingEntries } from '@/catalog/livingLookup';
import { giftKey, type FoundState } from '@/records/neighbors';
import { giftReceiver, giftUnlockHints, orderPreferenceItems, type GiftUnlockHint, type PreferenceStock } from '@/records/giftPlan';
import { neighborById, type Gift } from '@/catalog/handbookNeighbors';
import { handbookName } from '@/catalog/gameNames';
import type { GiftReaction } from '@/catalog/neighborGifts';
import { BackpackCount } from '@/components/items/BackpackControls';
import { ModalPortal, useModalFocusTrap } from '@/components/ui/Modal';
import { HandbookItemIcon } from '@/components/items/HandbookItemIcon';
import { FoundToggle } from './NeighborGifts';
import { useBackpackItemIds } from './useBackpackItemIds';

const SOURCE_NOTES = {
  local: 'handbook.itemCount',
  wiki: 'handbook.giftTagWiki',
  recipe: 'handbook.giftTagRecipe',
} as const;

interface Props {
  /** 要展开的偏好；传 null 表示不显示 */
  tag: (Gift & { reaction: GiftReaction }) | null;
  /** 从推荐理由直接打开时，高亮本次推荐的物品。 */
  suggested?: string;
  /** 是哪位友邻的标签 */
  neighborId: string;
  /** 把中文名转成当前界面语言 */
  label: (zhText: string) => string;
  /** 标签名的翻译；不传时与物品名共用 label */
  tagLabel?: (zhText: string) => string;
  onClose: () => void;
  /** 家具和服饰的资料，按中文名 */
  living: LivingEntries;
  /** 点开一样东西；没有资料可看的返回 undefined */
  opener: (name: string) => (() => void) | undefined;
  /** 能跳转聚合站 */
  market?: boolean;
  /** 这条偏好解锁了没有，和点按钮切换；还没读到记录时不能切换 */
  found: FoundState;
  onToggleFound: (() => void) | undefined;
}

export function GiftTagPeek({ tag, suggested, neighborId, label, tagLabel = label, onClose, living, opener, market = false, found, onToggleFound }: Props) {
  const { t, i18n } = useTranslation();
  const neighbor = neighborById.get(neighborId);
  const hints = useMemo(() => {
    if (!tag || !neighbor) return;
    // 清单只看会计入哪一条，其他条目的解锁记录不影响匹配。
    const receiver = giftReceiver(neighbor, undefined, living);
    const matches = giftUnlockHints(receiver, tag.reaction, giftKey(tag));
    return matches.size ? matches : undefined;
  }, [neighbor, tag, living]);
  const starred = [...(hints?.values() ?? [])].filter(hint => hint.kind === 'possible');
  const hasObservations = starred.some(hint => hint.observed);
  const dialog = useRef<HTMLDivElement>(null);
  // 没有清单的标签不弹浮层，焦点也不该被困住
  const list = tag ? giftPreferenceItems(tag, living, neighborId) : null;
  const open = Boolean(list);
  useModalFocusTrap({ active: open, containerRef: dialog, onEscape: onClose });
  const inventory = useBackpack((state) => state.record?.inventory ?? null);
  const ids = useBackpackItemIds(open);
  useEffect(() => {
    if (open) void loadBackpack();
  }, [open]);
  if (!tag || !list) return null;
  const stock = { inventory, living, ids };
  // 格连商店有售的家具和服饰，点开后能去聚合站搜；服饰买到的是普通款，不能直接送，小卡里写明
  const sold = list.items.some((name) => living.get(name)?.item.glenn !== undefined);
  const named = tag.kind !== 'tag';
  const title = named ? `${t(`handbook.${tag.reaction}`)} · ${label(tag.name)}` : `#${tagLabel(tag.name.replace(/^#/, ''))}`;
  const marketTip = market && sold;

  return (
    <ModalPortal>
      {/* z-[160]：压在 HandbookModal(130) 与 DialogFrame(150) 之上。 */}
      <div
        className="fixed inset-x-0 bottom-0 top-[var(--mp-titlebar-height,0px)] z-[160] grid place-items-center p-4"
        style={{ backgroundColor: 'var(--color-backdrop, rgba(15, 23, 42, 0.36))' }}
        onMouseDown={(event) => {
          if (event.target === event.currentTarget) onClose();
        }}
      >
        <div
          ref={dialog}
          role="dialog"
          data-mp-expand=""
          aria-modal="true"
          aria-label={title}
          tabIndex={-1}
          data-gift-tag-peek={tag.name}
          className="mxu-overlay-surface flex max-h-[80vh] w-full max-w-xl flex-col gap-3 rounded-xl border border-border bg-bg-elevated p-4 text-text-primary shadow-[var(--mp-shadow-dialog)] outline-none"
        >
          <div className="flex items-start justify-between gap-3">
            {neighbor && <HandbookItemIcon name={neighbor.names['zh-CN']} rounded size={38} />}
            <div className="min-w-0 flex-1">
              <p className="truncate font-bold">
                {neighbor && `${handbookName(neighbor.names, i18n.resolvedLanguage ?? i18n.language)} · `}{title}
              </p>
              {(!named || marketTip) && (
                <p className="text-xs text-text-secondary" data-gift-tag-source={list.source}>
                  {!named && t(SOURCE_NOTES[list.source], { count: giftTagCount(list) })}
                  {marketTip && <span data-gift-tag-market>{!named && ' · '}{t('handbook.giftTagMarket')}</span>}
                </p>
              )}
            </div>
            {onToggleFound && <FoundToggle state={found} label={title} onToggle={onToggleFound} data-gift-tag-found />}
            <button
              type="button"
              onClick={onClose}
              aria-label={t('handbook.close')}
              className="rounded-lg border border-border bg-bg-primary p-1.5 text-text-secondary hover:border-accent/60"
            >
              <X size={16} />
            </button>
          </div>
          {found === 'unknown' && hints && (
            <p className="text-xs text-text-secondary" data-gift-conditional>{t('handbook.giftIfLocked')}</p>
          )}
          <div className="min-h-0 space-y-2 overflow-y-auto pr-1">
            <ItemGrid items={hints ? [...list.items, ...list.inferred] : list.items}
              label={label} tagLabel={tagLabel} opener={opener} stock={stock} hints={hints} suggested={suggested} />
            {list.inferred.length > 0 && (
              <>
                <p className="text-xs font-semibold text-text-secondary" data-gift-tag-inferred>
                  {t('handbook.giftTagInferred', { count: list.inferred.length })}
                </p>
                {!hints && <ItemGrid items={list.inferred} label={label} opener={opener} stock={stock} />}
              </>
            )}
            {(['unsure', 'refused'] as const).map((giving) => list[giving].length > 0 && (
              <Fragment key={giving}>
                <p className="text-xs font-semibold text-text-secondary" data-gift-tag-giving={giving}>
                  {t(`handbook.giving.${giving}`)} · {t('handbook.itemCount', { count: list[giving].length })}
                </p>
                <ItemGrid items={list[giving]} label={label} opener={opener} stock={stock} faded />
              </Fragment>
            ))}
          </div>
          {starred.length > 0 && (
            <p className="text-xs text-text-secondary" data-gift-unlock-note>
              * {t(hasObservations ? 'handbook.giftObservedNote' : 'handbook.giftMayUnlock')}
            </p>
          )}
        </div>
      </div>
    </ModalPortal>
  );
}

function UnlockHint({ hint, label, tagLabel }: {
  hint: GiftUnlockHint;
  label: Props['label'];
  tagLabel: (zhText: string) => string;
}) {
  const { t } = useTranslation();
  const byName = (name: string) => {
    const translated = tagLabel(name);
    return translated !== name ? translated : label(name);
  };
  if (hint.kind === 'possible' && hint.observed) {
    const hit = hint.observed === 'hit';
    return (
      <span className={`mt-0.5 block break-words text-xs ${hit ? 'text-success' : 'text-error'}`}
        data-gift-unlock={hint.kind} data-gift-observed={hint.observed}>
        {hit ? t('handbook.giftObservedHere') : t('handbook.giftObservedOther', { name: byName(hint.by) })}*
        {hit && <span className="block text-text-secondary">{t('handbook.giftAlsoMatches', { name: byName(hint.by) })}</span>}
      </span>
    );
  }
  const color = hint.kind === 'blocked' ? 'text-error' : hint.kind === 'clear' ? 'text-success' : 'text-warning';
  const text = hint.kind === 'clear'
    ? t('handbook.giftCanUnlock')
    : hint.kind === 'inferred'
      ? t('handbook.giftMayUnlock')
      : hint.kind === 'possible'
        ? t('handbook.giftAlsoMatches', { name: byName(hint.by) })
        : t(hint.reaction === 'dislike' ? 'handbook.giftBlockedByDislike' : 'handbook.giftBlockedBy', { name: byName(hint.by) });
  return (
    <span
      className={`mt-0.5 block break-words text-xs ${color}`}
      data-gift-unlock={hint.kind}
      data-gift-block-reaction={hint.kind === 'blocked' ? hint.reaction : undefined}
    >
      {text}
      {hint.kind === 'possible' && '*'}
    </span>
  );
}

function ItemGrid({ items, label, tagLabel = label, opener, stock, hints, suggested, faded = false }: Pick<Props, 'label' | 'tagLabel' | 'opener' | 'suggested'> & {
  items: readonly string[];
  stock: PreferenceStock;
  hints?: ReadonlyMap<string, GiftUnlockHint>;
  /** 淡化图标 */
  faded?: boolean;
}) {
  const box = 'flex h-full w-full min-w-0 items-center gap-2 rounded-md border bg-bg-elevated p-2 text-left text-sm';
  const sorted = orderPreferenceItems(items, stock, hints, suggested);
  return (
    <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2">
      {sorted.map(({ name: item, entry, hint }) => {
        const highlight = item === suggested && items.length > 1 ? ' border-accent/70' : ' border-border';
        const content = (
          <>
            <HandbookItemIcon name={item} size={38} className={faded ? 'opacity-40' : undefined} />
            <span className="min-w-0 flex-1">
              <span className="block truncate font-semibold" data-mp-tooltip={label(item)}>{label(item)}</span>
              {hint && <UnlockHint hint={hint} label={label} tagLabel={tagLabel} />}
            </span>
            <BackpackCount entry={entry} compact />
          </>
        );
        const open = opener(item);
        return (
          <li key={item} className="min-w-0 only:col-span-full" data-gift-suggested={item === suggested ? item : undefined}>
            {open ? (
              <button type="button" onClick={open} className={`${box}${highlight} transition-colors hover:border-accent/60`}>
                {content}
                <span aria-hidden="true" className="ml-auto shrink-0 text-text-secondary">›</span>
              </button>
            ) : (
              <span className={box + highlight}>{content}</span>
            )}
          </li>
        );
      })}
    </ul>
  );
}
