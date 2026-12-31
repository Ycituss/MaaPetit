/** The host that the tests of the marks have (`stubs/marksHost.ts`) is asked the case that the real one is held to (`obsyc-web/src/cases.rs`) */
import { expect, it } from 'vitest';
import CASE from '../../tests/fixtures/records/marks.json';
import type { Exchange } from './stubs/caseHost';
import { marksHost, withMarks } from './stubs/marksHost';

interface Client {
  apiGet: (address: string) => Promise<unknown>;
  apiPost: (address: string, body: object) => Promise<unknown>;
}

/** Without the moments at which something was marked, which are others every time */
const timeless = (told: unknown): unknown => JSON.parse(JSON.stringify(told), (_, part: unknown) => (typeof part === 'string' && /^\d{4}-.*Z$/.test(part) ? 'now' : part));

it('answers what the real one does: whose marks they are, for a page and for a flow, and what becomes of a change', async () => {
  Object.assign(marksHost, { accounts: [] });
  const { apiGet, apiPost } = withMarks({}) as Client;
  // It has no files, so none that it cannot read in part
  const played = (CASE as (Exchange & { signed_in?: string | null; found?: unknown })[]).filter(({ found }) => !found);
  for (const { signed_in: active, asked, answers } of played) {
    if (active !== undefined) marksHost.active = active;
    for (const [request, body = {}] of asked) {
      const [method, address] = request.split(' ');
      const answer = await (method === 'POST' ? apiPost(address, body) : apiGet(address));
      expect(timeless(answer), request).toEqual(timeless(answers));
    }
  }
  expect(played.length).toBeGreaterThan(5);
});
