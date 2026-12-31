/** The identities on this device. Nobody is told when they cannot be saved */
import { createDeviceRecord, savedText, saveText } from '@/records/device';
import { defaultIdentity, editedIdentities, readIdentities, tidyIdentities, type AggregatorIdentity, type Identities } from './identities';

/** The single identity from before there could be several. An earlier version still reads the default one there */
const BEFORE = 'obsyc.aggregator.identity';

function before(): unknown {
  try {
    return JSON.parse(savedText(BEFORE) ?? 'null');
  } catch {
    return null;
  }
}

const saved = createDeviceRecord<Identities>('obsyc.aggregator.identities', { read: (stored) => readIdentities(stored, before()) }, null);

export const savedIdentities = saved.read;

export const savedIdentity = (): AggregatorIdentity => defaultIdentity(saved.read());

/** Saves what the player made of the ones he had `opened`. Those that another window has added meanwhile stay. Throws when one of them cannot be right */
export function saveIdentities(edited: Identities, opened: Identities): void {
  const tidy = tidyIdentities(edited);
  if (!saved.change((now) => editedIdentities(now, opened, tidy))) return;
  try {
    saveText(BEFORE, JSON.stringify(savedIdentity()));
  } catch {
    // An earlier version has the one from before
  }
}
