import { useGiftPreferences } from './useGiftPreferences';
import { useTranslation } from 'react-i18next';
import { daysUntilBirthday, handbookName, hasNeighborText, neighborBondUnlock, neighborText } from '@/catalog/gameNames';
import { recipeByName } from '@/catalog/handbookCooking';
import { neighborById, type neighbors } from '@/catalog/handbookNeighbors';
import { HandbookSection, handbookControl } from '@/components/ui/HandbookUI';
import { HandbookHero, HandbookLink } from '@/components/items/HandbookItem';
import { isletById } from '@/catalog/handbookStarsea';
import { DialogFrame } from '@/components/ui/DialogFrame';
import { HandbookItemIcon } from '@/components/items/HandbookItemIcon';
import { NeighborGifts } from './NeighborGifts';
import type { SearchAggregator } from '@/components/items/ShopSearchButton';
import { useLivingEntries } from './useLivingEntries';
import { useRecordNotice } from '@/records/account/store';
import { isMarked } from '@/records/marks';
import { foundCount, type MetNeighbors } from '@/records/neighbors';
import { useNeighborRecord } from '@/records/neighbors/store';
import { RecordLine } from '@/components/items/RecordLine';
import { useGiftPeeks } from './useGiftPeeks';

interface DetailProps {
  open: boolean;
  isPage: boolean;
  neighbor: (typeof neighbors)[number];
  known: MetNeighbors;
  language: string;
  onSelect: (id: string | null) => void;
  onToggle: (id: string) => void;
  onJumpToRecipe?: (recipeId: string) => void;
  onJumpToStarsea?: (isletId: string) => void;
  onSearchAggregator?: SearchAggregator;
}

export function NeighborDetail({
  open, isPage, neighbor, known: { met, certain }, language, onSelect, onToggle, onJumpToRecipe, onJumpToStarsea, onSearchAggregator,
}: DetailProps) {
  const { t } = useTranslation();
  const living = useLivingEntries(open);
  const { record, controls, closeTag, tagPeek } = useGiftPreferences(neighbor.id);
  const recordNotice = useRecordNotice(useNeighborRecord);
  const counted = foundCount(neighbor, record?.found[neighbor.id]);
  const outfit = neighbor.bestieOutfit?.names['zh-CN'];
  const name = handbookName(neighbor.names, language);
  const nt = (text: string) => neighborText(text, language);
  const { itemLabel, openGift, openRecipe, openLiving, peeks } = useGiftPeeks({
    living, language, onJumpToRecipe, onSearchAggregator, onLeave: closeTag,
  });
  const isZh = language.toLowerCase().startsWith('zh');
  // Player nicknames have no official non-Chinese source; show only translated ones for non-zh locales.
  const playerNicknames = (isZh ? neighbor.playerNicknames : neighbor.playerNicknames.filter((nick) => hasNeighborText(nick, language))).map(nt);
  const recipe = recipeByName.get(neighbor.recipe.names['zh-CN']);
  const friend = neighbor.friendId ? neighborById.get(neighbor.friendId) : undefined;
  const birthday = daysUntilBirthday(neighbor.birthday.month, neighbor.birthday.day);

  const detailContent = (
    <div className="space-y-4">
      <HandbookHero
        name={name}
        icon={neighbor.names['zh-CN']}
        caption={nt(neighbor.nickname)}
      >
        <p className="text-sm">
          {neighbor.hobbies
            .map((hobby) => (hobby.endsWith('高手') ? `☆ ${nt(hobby)}` : nt(hobby)))
            .join(' · ')}
        </p>
        {playerNicknames.length > 0 && <p className="text-sm text-text-secondary">{playerNicknames.join(' · ')}</p>}
        {certain.has(neighbor.id) ? <p className="text-sm text-text-secondary">{t('handbook.met')}</p> : (
          <button
            type="button"
            onClick={() => onToggle(neighbor.id)}
            aria-pressed={isMarked(met, neighbor.id) ?? undefined}
            disabled={!met}
            className={handbookControl}
          >
            {t(isMarked(met, neighbor.id) ? 'handbook.met' : 'handbook.markMet')}
          </button>
        )}
      </HandbookHero>

      <HandbookSection
        title={t('handbook.gifts')}
        actions={counted && <span className="text-xs tabular-nums text-text-secondary" data-gifts-found>{t('handbook.giftsFound', counted)}</span>}
      >
        <p className="text-xs text-text-secondary" data-gifts-hint>
          {t('handbook.giftsOpen')}
        </p>
        {/* 页面上的详情是另一个窗口，盖住了页头下面的那句 */}
        {isPage && <RecordLine notice={recordNotice} />}
        <NeighborGifts
          neighbor={neighbor}
          living={living}
          tagLabel={nt}
          itemLabel={itemLabel}
          opener={openGift}
          {...controls}
        />
        <p className="text-xs text-text-secondary" data-gift-rule>{t('handbook.giftRuleOrder')}</p>
      </HandbookSection>

      <HandbookSection title={t('handbook.signatureRecipe')}>
        <HandbookLink
          icon={neighbor.recipe.names['zh-CN']}
          onClick={recipe ? () => openRecipe(recipe.id) : undefined}
        >
          {handbookName(neighbor.recipe.names, language)}
          {recipe ? ' ›' : ''}
        </HandbookLink>
      </HandbookSection>

      <HandbookSection title={t('handbook.birthdaySchedule')}>
        <div className="flex flex-wrap gap-3 text-sm">
          <span>
            {t('handbook.birthday', neighbor.birthday)} ·{' '}
            {birthday ? t('handbook.daysUntil', { count: birthday }) : t('handbook.today')}
          </span>
          {neighbor.schedule ? (
            <>
              <span>{t('handbook.out', { time: neighbor.schedule.out })}</span>
              <span>{t('handbook.home', { time: neighbor.schedule.home })}</span>
            </>
          ) : (
            <span className="text-text-secondary">{t('handbook.scheduleUnknown')}</span>
          )}
        </div>
        {neighbor.bestieOutfit && (
          <HandbookLink
            icon={neighbor.bestieOutfit.names['zh-CN']}
            onClick={outfit && living.has(outfit) ? () => openLiving(outfit) : undefined}
          >
            {handbookName(neighbor.bestieOutfit.names, language)}
            {outfit && living.has(outfit) ? ' ›' : ''}
          </HandbookLink>
        )}
      </HandbookSection>

      <HandbookSection title={t('handbook.abilities')}>
        <ul className="grid gap-2 sm:grid-cols-2">
          {neighbor.abilities.map((ability) => (
            <li
              key={ability.name}
              className={`rounded-md border p-2.5 text-sm ${ability.common ? 'border-border bg-bg-canvas' : 'border-accent/40 bg-[var(--mp-accent-soft)]'}`}
            >
              <strong>
                Lv.{ability.level} · {nt(ability.name)}
              </strong>
              <p className="mt-0.5 text-xs text-text-secondary">{nt(ability.desc)}</p>
            </li>
          ))}
        </ul>
      </HandbookSection>

      <HandbookSection title={t('handbook.bond')}>
        <ul className="divide-y divide-border rounded-md border border-border bg-bg-canvas">
          {neighbor.bond.map(({ level, unlock }) => {
            const reward = neighbor.rewards.find((r) => r.level === level);
            return (
              <li
                key={level}
                className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="inline-flex w-11 shrink-0 font-semibold tabular-nums text-accent">
                    Lv.{level}
                  </span>
                  <span className="text-text-primary">{neighborBondUnlock(unlock, t, language)}</span>
                </div>
                {reward && (
                  <span className="inline-flex items-center gap-1.5 text-xs text-text-secondary shrink-0">
                    <HandbookItemIcon name={reward.name} size={22} />
                    <span>{nt(reward.name)}</span>
                  </span>
                )}
              </li>
            );
          })}
        </ul>
        {friend && (
          <HandbookLink icon={friend.names['zh-CN']} onClick={() => onSelect(friend.id)}>
            {t('handbook.friend')} · {handbookName(friend.names, language)} ›
          </HandbookLink>
        )}
      </HandbookSection>

      <HandbookSection title={t('handbook.encounters')}>
        <div className="flex flex-wrap gap-2">
          {neighbor.encounterIsletIds.length ? (
            neighbor.encounterIsletIds.map((isletId) => {
              const islet = isletById.get(isletId);
              return (
                islet && (
                  <HandbookLink
                    key={isletId}
                    onClick={onJumpToStarsea && (() => onJumpToStarsea(isletId))}
                  >
                    {handbookName(islet.names, language)} ›
                  </HandbookLink>
                )
              );
            })
          ) : (
            <p className="text-sm text-text-secondary">{t('handbook.noResults')}</p>
          )}
        </div>
      </HandbookSection>
    </div>
  );

  return (
    <>
      {isPage ? (
        <DialogFrame open onClose={() => onSelect(null)} title={name} width={760} closeLabel={t('common.close')}>
          {detailContent}
        </DialogFrame>
      ) : detailContent}
      {tagPeek(living, itemLabel, openGift, Boolean(onSearchAggregator), nt)}
      {peeks}
    </>
  );
}
