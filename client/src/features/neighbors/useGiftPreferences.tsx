import { useState } from 'react';
import type { Gift } from '@/catalog/handbookNeighbors';
import type { LivingEntries } from '@/catalog/livingLookup';
import type { GiftReaction } from '@/catalog/neighborGifts';
import { lastRead } from '@/records/account';
import { foundState, giftKey, NEXT_FOUND } from '@/records/neighbors';
import { useNeighborRecord } from '@/records/neighbors/store';
import { GiftTagPeek } from './GiftTagPeek';

export interface PreferenceLink {
  preference: Gift & { reaction: GiftReaction };
  item: string;
}

/** 详情、小卡和推荐理由共用同一份偏好记录。直接打开一个条目时，关闭即回推荐列表。 */
export function useGiftPreferences(id: string, plan?: { link?: PreferenceLink; onClose: () => void }) {
  const [selected, setTag] = useState<(Gift & { reaction: GiftReaction }) | null>(null);
  const tag = plan?.link?.preference ?? selected;
  const closeTag = plan?.link ? plan.onClose : () => setTag(null);
  const record = useNeighborRecord(lastRead);
  const change = useNeighborRecord((state) => state.change);
  const found = record?.found[id];
  const onToggle = record ? (reaction: GiftReaction, gift: Gift) => {
    const next = NEXT_FOUND[foundState(found, reaction, gift)];
    void change({ found: { [id]: { [reaction]: { [giftKey(gift)]: next } } } });
  } : undefined;
  const onOpenTag = (reaction: GiftReaction, gift: Gift) => setTag({ ...gift, reaction });
  const tagPeek = (living: LivingEntries, label: (name: string) => string, opener: (name: string) => (() => void) | undefined, market: boolean, tagLabel?: (name: string) => string) => (
    <GiftTagPeek
      tag={tag}
      suggested={plan?.link?.item}
      neighborId={id}
      label={label}
      tagLabel={tagLabel}
      onClose={closeTag}
      living={living}
      opener={opener}
      market={market}
      found={tag ? foundState(found, tag.reaction, tag) : 'unknown'}
      onToggleFound={tag && onToggle ? () => onToggle(tag.reaction, tag) : undefined}
    />
  );
  return { record, controls: { found, onToggle, onOpenTag }, closeTag, tagPeek };
}
