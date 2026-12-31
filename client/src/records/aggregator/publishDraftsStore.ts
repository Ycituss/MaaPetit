/** The drafts on this device. Nobody is told when they cannot be saved: the form still has all that was typed */
import type { AggregatorChannel } from '@/catalog/listing';
import { createDeviceRecord } from '@/records/device';
import { readPublishDraft, readPublishDrafts, type PublishDraft, type PublishDrafts } from './publishDrafts';

const drafts = createDeviceRecord<PublishDrafts>('obsyc.aggregator.publishDrafts.v1', {
  read: readPublishDrafts,
  write: (next) => (Object.keys(next).length ? next : undefined),
}, null);

export const savedPublishDraft = (channel: AggregatorChannel): PublishDraft | null => drafts.read()[channel] ?? null;

/** Keeps the draft of this list, or none of it. The other lists keep theirs */
export function keepPublishDraft(channel: AggregatorChannel, draft: PublishDraft | null): void {
  drafts.change((now) => {
    const kept = draft && readPublishDraft(channel, draft);
    if (kept) return { ...now, [channel]: kept };
    const { [channel]: _, ...others } = now;
    return others;
  });
}
