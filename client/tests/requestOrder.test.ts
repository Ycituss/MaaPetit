/**
 * The host works on several requests at once, so two that are on their way together may change places. A page that sends the second
 * without waiting for the first has to be right either way round. These would not be, so the second waits here.
 */
import { act, createElement } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { ConfigTransfer } from '@/features/settings/system/ConfigTransfer';
import i18n from '@/i18n';
import { useAppStore } from '@/stores/appStore';
import { makeWorkbenchDom } from './stubs/workbenchDom';

let dom: ReturnType<typeof makeWorkbenchDom>;
/** What was asked, in this order. Each is answered when the test says so, however long that takes */
let asked: { what: string; answer: (value: unknown) => Promise<void> }[];
const whatWasAsked = () => asked.map(({ what }) => what);
const settled = () => act(async () => { for (let i = 0; i < 20; i += 1) await Promise.resolve(); });

beforeEach(() => {
  asked = [];
  dom = makeWorkbenchDom();
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', Object.assign(dom.document.defaultView, { location: new URL('http://127.0.0.1:12701/'), setTimeout, clearTimeout }));
  vi.stubGlobal('fetch', (url: string, { method = 'GET', body = '' }: { method?: string; body?: string } = {}) => new Promise((done) => {
    asked.push({ what: `${method} ${url.replace('/api', '')} ${body}`.trim(), answer: (value) => act(async () => done(Response.json(value))) });
  }));
});
afterEach(() => vi.unstubAllGlobals());

it('saves debug images as the switch says after two quick clicks', async () => {
  const clicks = [true, false].map((enabled) => useAppStore.getState().setSaveDraw(enabled));
  await settled();
  expect(whatWasAsked()).toEqual(['POST /obsyc/save-draw {"enabled":true}']);
  await asked[0].answer(true);
  await settled();
  expect(whatWasAsked().slice(1)).toEqual(['POST /obsyc/save-draw {"enabled":false}']);
  await asked[1].answer(true);
  await Promise.all(clicks);
});

it('shows a credential as saved when its status was still being read', async () => {
  const status = { storage: 'os', available: true, cdkConfigured: false, githubPatConfigured: false, credentialVersion: 3, legacyPending: false };
  const opened = useAppStore.getState().refreshCredentialStatus();
  const saved = useAppStore.getState().saveMirrorChyanCdk('fixture-test');
  await settled();
  expect(whatWasAsked()).toEqual(['GET /credentials']);
  await asked[0].answer(status);
  await settled();
  expect(whatWasAsked().slice(1)).toEqual(['POST /credentials/set {"kind":"cdk","value":"fixture-test"}']);
  await asked[1].answer({ ...status, cdkConfigured: true, revision: 1 });
  await Promise.all([opened, saved]);
  expect(useAppStore.getState().credentialStatus?.cdkConfigured).toBe(true);
});

it('lists a backup made while the page was still looking which there are', async () => {
  const { document } = dom;
  const { createRoot } = await import('react-dom/client');
  const root = createRoot(document.body.appendChild(document.createElement('div')) as unknown as HTMLElement);
  const button = (label: string) => document.body.elements('button').find((element) => element.getAttribute('aria-label') === i18n.t(label));
  await act(async () => root.render(createElement(ConfigTransfer)));
  await act(async () => button('transfer.backup')!.click());
  await settled();
  expect(whatWasAsked()).toEqual(['GET /config/backups']);
  await asked[0].answer([]);
  await settled();
  expect(whatWasAsked().slice(1)).toEqual(['POST /config/backups']);
  await asked[1].answer('mxu-Obsyc.20261227-120000.json');
  await settled();
  await asked[2].answer(['mxu-Obsyc.20261227-120000.json']);
  await settled();
  expect(button('transfer.restore')).toBeDefined();
  await act(async () => root.unmount());
});
