/**
 * The host as the cases of `tests/fixtures/{tasks,records}` have it: what it is asked, and what it answers then. It stands
 * where the client ends, at Tauri's `invoke` on the desktop and at `fetch` in a browser, so a test with it does not depend
 * on which module of the client asks. Both are asked at the same address. The real host is held to the same cases
 * (`obsyc-web/src/cases.rs`).
 */
import { expect, vi } from 'vitest';

/** The method and the address, and for a POST what is sent along */
export type Question = [request: string, body?: Record<string, unknown>];

/**
 * `found` and `stored`, the files the agent leaves for the host and the host for the agent, are for the tests of those two, and so is
 * `signed_in`, who plays from then on.
 */
export interface Exchange {
  /** A change and whatever is answered alike after it */
  asked: Question[];
  answers: unknown;
  /** The long tables in it that the case shows only some entries of */
  some_of?: string[];
  /** The events that every client gets then */
  tells?: string[];
}

const isTable = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);

/** Of a list of ids the case has some, for a page may send one for every item of the catalog */
function someOf(value: unknown): unknown {
  if (isTable(value)) return Object.fromEntries(Object.entries(value).map(([name, part]) => [name, someOf(part)]));
  if (!Array.isArray(value)) return value;
  return value.length && value.every((part) => typeof part === 'string') ? expect.arrayContaining(value) : value.map(someOf);
}

/** The same text for the same question, in whichever order its parts were written */
const asText = (question: unknown): string =>
  JSON.stringify(question, (_, part: unknown) => (isTable(part) ? Object.fromEntries(Object.entries(part).sort()) : part));
const sorted = (questions: unknown[][]) => [...questions].sort((one, other) => (asText(one) < asText(other) ? -1 : 1));

/** Plays the host until `vi.unstubAllGlobals()`. What the case does not mention at all cannot be reached. */
export function playHost(exchanges: Exchange[], desktop: boolean) {
  const known = exchanges.flatMap(({ asked, answers }) => asked.map((question) => ({ question, answers })));
  const asked = new Map<string, unknown[]>();
  const listened = new Set<string>();
  /** The address, and for a record of an account which one: they are all asked for in one way */
  const about = ([request, body]: unknown[]): string => {
    const [path, query] = String(request).split('?');
    return `${path} ${new URLSearchParams(query).get('record') ?? (isTable(body) ? String(body.record) : '')}`;
  };

  const answer = (...question: unknown[]): unknown => {
    const said = asText(question);
    const possible = known.filter((row) => about(row.question) === about(question));
    if (!possible.length) throw new Error(`the case has no ${said}`);
    asked.set(said, question);
    return (possible.find((row) => asText(row.question) === said) ?? possible[0]).answers;
  };

  const stored = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
    removeItem: (key: string) => void stored.delete(key),
  });
  vi.stubGlobal('window', Object.assign(new EventTarget(), {
    location: { protocol: 'http:', hostname: '127.0.0.1', host: '127.0.0.1:12701' },
    ...(desktop && {
      __TAURI__: {},
      __TAURI_INTERNALS__: {
        transformCallback: () => 0,
        invoke: async (command: string, { event, method, address, body }: Record<string, string>) => {
          if (command === 'api') return answer(`${method} ${address}`, ...(body ? [body] : []));
          if (command !== 'plugin:event|listen') throw new Error(`the case has no command, and this is ${command}`);
          listened.add(event);
          return 0;
        },
      },
    }),
  }));
  vi.stubGlobal('fetch', async (url: string, { method = 'GET', body }: { method?: string; body?: string } = {}) =>
    Response.json(answer(`${method} ${url.replace('/api', '')}`, ...(body ? [JSON.parse(body)] : []))));

  return {
    /** The events the pages wait for on the desktop */
    listened,
    /** Everything in the case was asked for, and nothing else of the kind */
    check: () => expect(sorted([...asked.values()])).toEqual(sorted(known.map(({ question }) => question)).map(someOf)),
  };
}

/** What anything can be asked, a list, or a promise */
const COMMON = new Set([...Object.getOwnPropertyNames(Object.prototype), ...Object.getOwnPropertyNames(Array.prototype), 'then', 'toJSON']);

/** Puts down which parts of the reports are read, and which names are asked for that none of them has. */
export function watch() {
  const [parts, read, names, asked] = Array.from({ length: 4 }, () => new Set<string>());

  function watched<T>(value: T, at = ''): T {
    if (value === null || typeof value !== 'object') return value;
    const path = (name: string) => (Array.isArray(value) ? `${at}[]` : at ? `${at}.${name}` : name);
    for (const [name, part] of Object.entries(value)) {
      parts.add(path(name));
      if (isTable(value)) names.add(name);
      watched(part, path(name));
    }
    return new Proxy(value, {
      get(target, name, self) {
        if (typeof name === 'symbol' || COMMON.has(name)) return Reflect.get(target, name, self);
        read.add(path(name));
        if (isTable(target)) asked.add(name);
        return watched(Reflect.get(target, name) as unknown, path(name));
      },
      ownKeys(target) {
        for (const name of Object.keys(target)) read.add(path(name));
        return Reflect.ownKeys(target);
      },
    }) as T;
  }
  return {
    watched,
    unread: () => [...parts].filter((part) => !read.has(part)),
    missing: () => [...asked].filter((name) => !names.has(name)),
  };
}
