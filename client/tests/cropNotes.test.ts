/** The planting level and the pity of the kings, as the player notes them, on this device (`records/cropNotes`) */
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

const KEY = 'obsyc-crop-meta-v1';
const storage = new Map<string, string>();
let window: EventTarget;

beforeEach(() => {
  storage.clear();
  window = new EventTarget();
  vi.stubGlobal('window', window);
  vi.stubGlobal('localStorage', { getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, text: string) => { storage.set(key, text); } });
});
afterEach(() => vi.unstubAllGlobals());

/** The page, loaded in a browser that has kept this text */
async function load(kept?: string) {
  if (kept !== undefined) storage.set(KEY, kept);
  vi.resetModules();
  const { useCropNotes } = await import('@/records/cropNotes/store');
  return () => { const { plantingLevel, pityCount, ...change } = useCropNotes.getState(); return { notes: { plantingLevel, pityCount }, ...change }; };
}

it.each([
  [undefined, 6, 0], ['{', 6, 0], ['null', 6, 0], ['{}', 6, 0], ['{"plantingLevel":"9","pityCount":null}', 6, 0],
  ['{"plantingLevel":40,"pityCount":-3}', 12, 0], ['{"plantingLevel":0,"pityCount":9}', 1, 4], ['{"plantingLevel":7.9,"pityCount":2}', 7, 2],
] as const)('are read as %s means it', async (kept, plantingLevel, pityCount) => {
  expect((await load(kept))().notes).toEqual({ plantingLevel, pityCount });
});

it('are saved one beside the other, and follow another window', async () => {
  const page = await load('{"plantingLevel":7,"pityCount":2}');
  storage.set(KEY, '{"plantingLevel":7,"pityCount":3}'); // elsewhere, and no word of it yet
  page().setLevel(8);
  expect([storage.get(KEY), page().notes]).toEqual(['{"plantingLevel":8,"pityCount":3}', { plantingLevel: 8, pityCount: 3 }]);
  storage.set(KEY, '{"plantingLevel":8,"pityCount":0}');
  window.dispatchEvent(Object.assign(new Event('storage'), { key: KEY }));
  expect(page().notes.pityCount).toBe(0);
});
