/** Which key reads the name of a thing off the shop in the game, while the form for 格连商店 is open. Nobody is told when that cannot be saved */
import { savedText, saveText } from '@/records/device';

/** Kept as a plain word, not as JSON */
const KEY = 'obsyc.aggregator.shopOcrHotkey';
const DEFAULT = 'F8';

export function savedShopHotkey(): string {
  const hotkey = savedText(KEY)?.trim();
  return hotkey && hotkey.length <= 32 ? hotkey : DEFAULT;
}

/** Gives back what the key is now */
export function keepShopHotkey(hotkey: string): string {
  const next = hotkey.trim() || DEFAULT;
  try {
    saveText(KEY, next);
  } catch {
    // It works until the client is closed
  }
  return next;
}
