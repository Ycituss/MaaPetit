/**
 * Whatever the client asks the host for is there, and what it waits for is sent. An address, and the name of a command or an event, are words
 * in a string, so no type check sees one that is wrong, and nothing else says that a line stands on the list that only a browser is answered from.
 */
import { readdirSync, readFileSync } from 'node:fs';
import ts from 'typescript';
import { expect, it } from 'vitest';
import { journal } from '@/utils/hostClient';
import { report } from './report';

const host = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');
/** What stands in `protected_routes!`. `both`: on a list `for Host`, so the desktop is answered as well */
const ADDRESSES = ['../src-tauri/crates/obsyc-web/src/lib.rs', '../src-tauri/crates/obsyc-web/src/obsyc/mod.rs']
  .flatMap((file) => [...host(file).matchAll(/^protected_routes! \{\n[^\n]* for (\w+);\n([\s\S]*?)^\}/gm)])
  .flatMap(([, state, rows]) => [...rows.matchAll(/^ {4}(\w+) "([^"]+)" =>/gm)].map(([, method, path]) => ({ method, path, both: state === 'Host' })));
const COMMANDS = new Set([...host('../src-tauri/src/commands/mod.rs').matchAll(/^ {8}(?:\w+::)+(\w+),$/gm)].map(([, name]) => name));

/** What is found and is let be, by what is said of it, and why. So is a question that only a browser gets to, where the source cannot say so */
const KNOWN: Readonly<Record<string, string>> = {
  'services/updateService.ts: the host has nothing at /local-file': 'it went with #465, and the changelog has had no address since',
};

const METHODS: Record<string, string> = { apiGet: 'get', apiPost: 'post', apiPut: 'put', apiDelete: 'delete', query: 'get', command: 'post' };
const CALLS_A_COMMAND = /^(?:\w*[iI]nvoke|inv|ipc)$/;
const ASKS = /\b(?:apiGet|apiPost|apiPut|apiDelete|query|command|getApiBase|\w*[iI]nvoke|inv|ipc)\b\s*[<(]/;
/** What is only known when the program runs */
const SOMETHING = '*';

/** What is wrong with the questions in this file */
function wrongIn(file: string, source: string): string[] {
  const tree = ts.createSourceFile(file, source, ts.ScriptTarget.Latest, true, file.endsWith('x') ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const constants = new Map<string, ts.Expression[]>();
  const names: ts.Identifier[] = [];
  const wrong: string[] = [];

  const textOf = (node: ts.Expression): string => {
    if (ts.isStringLiteralLike(node)) return node.text;
    if (ts.isTemplateExpression(node)) return node.head.text + node.templateSpans.map(({ expression, literal }) => textOf(expression) + literal.text).join('');
    if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.PlusToken) return textOf(node.left) + textOf(node.right);
    if (ts.isIdentifier(node) && constants.get(node.text)?.length === 1) return textOf(constants.get(node.text)![0]);
    // `buildFishingStatsApiPath('/fishing-stats', account)` puts a query behind the address it is given
    if (ts.isCallExpression(node) && node.arguments[0] && ts.isStringLiteralLike(node.arguments[0]) && node.arguments[0].text.startsWith('/')) return node.arguments[0].text;
    return SOMETHING;
  };

  /** Which side settles the whole, whatever the other one is: of `&&` one that is false, of `||` one that is true */
  const settledBy = (node: ts.Node): boolean | undefined => {
    if (!ts.isBinaryExpression(node)) return undefined;
    if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) return false;
    return node.operatorToken.kind === ts.SyntaxKind.BarBarToken || undefined;
  };
  /** What a condition is in the desktop app, as far as this file says so */
  const onDesktop = (node: ts.Expression): boolean | undefined => {
    if (ts.isParenthesizedExpression(node)) return onDesktop(node.expression);
    if (ts.isCallExpression(node)) return node.expression.getText() === 'isTauri' || undefined;
    if (ts.isPrefixUnaryExpression(node) && node.operator === ts.SyntaxKind.ExclamationToken) {
      const is = onDesktop(node.operand);
      return is === undefined ? undefined : !is;
    }
    if (ts.isIdentifier(node)) {
      const said = new Set((constants.get(node.text) ?? []).map(onDesktop));
      // Handed in by whoever shows this, it is what it is called
      return said.size ? (said.size === 1 ? [...said][0] : undefined) : /^(?:desktop|isDesktop)$/.test(node.text) || undefined;
    }
    const settles = settledBy(node);
    if (settles === undefined) return undefined;
    const sides = [(node as ts.BinaryExpression).left, (node as ts.BinaryExpression).right].map(onDesktop);
    return sides.includes(settles) ? settles : sides.includes(undefined) ? undefined : !settles;
  };
  /** Whether the desktop goes no further than this */
  const ends = (node: ts.Statement): boolean => {
    if (ts.isBlock(node)) return node.statements.some(ends);
    if (!ts.isIfStatement(node)) return ts.isReturnStatement(node) || ts.isThrowStatement(node) || ts.isBreakStatement(node) || ts.isContinueStatement(node);
    const [is, yes, no] = [onDesktop(node.expression), ends(node.thenStatement), !!node.elseStatement && ends(node.elseStatement)];
    return is === undefined ? yes && no : is ? yes : no;
  };
  /** Whether only a browser gets here: the desktop takes another branch, has left before, or does not call the function that this stands in */
  const isForBrowser = (place: ts.Node, looked: readonly ts.Node[] = []): boolean => {
    for (let at = place; !ts.isSourceFile(at); at = at.parent) {
      const up = at.parent;
      if (ts.isIfStatement(up) && at !== up.expression && onDesktop(up.expression) === (at === up.elseStatement)) return true;
      if (ts.isConditionalExpression(up) && at !== up.condition && onDesktop(up.condition) === (at === up.whenFalse)) return true;
      if (ts.isBinaryExpression(up) && at === up.right && settledBy(up) !== undefined && onDesktop(up.left) === settledBy(up)) return true;
      // A function that is declared can be called above its own place
      if ((ts.isBlock(up) || ts.isSourceFile(up) || ts.isCaseOrDefaultClause(up)) && !ts.isFunctionDeclaration(at)
        && up.statements.slice(0, up.statements.indexOf(at as ts.Statement)).some(ends)) return true;
      const own = ts.isFunctionDeclaration(at) || (ts.isVariableDeclaration(at) && at.initializer && ts.isFunctionLike(at.initializer)) ? at.name : undefined;
      if (!own || looked.includes(at) || ts.getCombinedModifierFlags(at as ts.Declaration) & ts.ModifierFlags.Export) continue;
      const uses = names.filter((name) => name !== own && name.text === own.getText());
      if (uses.length && uses.every((use) => isForBrowser(use, [...looked, at]))) return true;
    }
    return false;
  };

  /** `place`: where it is asked, if nothing else keeps the desktop from it. `both`: in a way that the desktop has as well, and not by a `fetch` of one's own */
  const ask = (written: string, method?: string, place?: ts.Node, both = false) => {
    // Something right behind a word is a query, or nothing at all: `/obsyc/windows${query ? `?${query}` : ''}`
    const address = written.split('?')[0].replace(/(?<=\w)\*$/, '');
    if (!address.startsWith('/')) return;
    const parts = address.split('/');
    const found = ADDRESSES.filter(({ method: theirs, path }) => (!method || method === theirs) && path.split('/').length === parts.length
      && path.split('/').every((part, at) => part.startsWith(':') || part === parts[at]));
    const asked = `${method ? `${method} ` : ''}${address}`;
    if (!found.length) wrong.push(`${file}: the host has nothing at ${asked}`);
    else if (place && !(both && found.some((one) => one.both)) && !isForBrowser(place)) wrong.push(`${file}: only a browser is answered at ${asked}`);
  };
  const runs = (name: string) => {
    if (/^\w+$/.test(name) && !COMMANDS.has(name)) wrong.push(`${file}: the desktop has no command ${name}`);
  };
  /** The part behind `getApiBase()`, for those who fetch an image or the like themselves */
  const behindBase = (node: ts.Node): string | null => {
    const first = ts.isTemplateExpression(node) ? node.templateSpans[0].expression : ts.isBinaryExpression(node) ? node.left : null;
    if (!first) return null;
    if (ts.isBinaryExpression(first)) return behindBase(first) === null ? null : textOf(node as ts.Expression).slice(SOMETHING.length);
    return /^getApiBase\(\)$/.test(first.getText()) ? textOf(node as ts.Expression).slice(SOMETHING.length) : null;
  };

  const declared = (node: ts.Node) => {
    if (ts.isIdentifier(node)) names.push(node);
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) constants.set(node.name.text, [...constants.get(node.name.text) ?? [], node.initializer]);
    ts.forEachChild(node, declared);
  };
  const visit = (node: ts.Node) => {
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && node.arguments.length) {
      const name = node.expression.text;
      if (CALLS_A_COMMAND.test(name)) runs(textOf(node.arguments[0]));
      else if (name === 'query' || name === 'command') {
        runs(textOf(node.arguments[0]));
        if (node.arguments[1]) ask(textOf(node.arguments[1]), METHODS[name]);
      } else if (name in METHODS) ask(textOf(node.arguments[0]), METHODS[name], node, true);
    }
    const fetched = behindBase(node);
    if (fetched !== null && behindBase(node.parent) === null) ask(fetched, undefined, node);
    ts.forEachChild(node, visit);
  };
  declared(tree);
  visit(tree);
  return wrong;
}

it('asks the host for nothing that is not there', () => {
  const files = readdirSync('src', { recursive: true, encoding: 'utf8' }).map((file) => file.replaceAll('\\', '/'))
    .filter((file) => /\.tsx?$/.test(file) && file !== 'utils/backendApi.ts');
  const asking = files.map((file) => [file, readFileSync(`src/${file}`, 'utf8')]).filter(([, source]) => ASKS.test(source));
  expect(asking.length, 'who asks the host is not looked at any more').toBeGreaterThan(50);
  expect(ADDRESSES.length).toBeGreaterThan(90);
  expect(COMMANDS.size).toBeGreaterThan(100);
  const found = asking.flatMap(([file, source]) => wrongIn(file, source));
  expect(found.filter((one) => !(one in KNOWN))).toEqual([]);
  report(Object.keys(KNOWN).filter((one) => !found.includes(one))
    .map((one) => ({ file: 'client/tests/hostAddresses.test.ts', problem: `${one}: no longer so, and its line in KNOWN can go` })));
});

it('looks at each question, and not at the file it is in', () => {
  const only = (source: string) => wrongIn('a.tsx', source).length;
  // Each of these would fail on the desktop, and only there
  for (const open of ["apiGet('/sessions');", "// The desktop has this, too: isTauri\napiGet('/sessions');", "import { isTauri } from '@/utils/paths';\napiGet('/sessions');",
    "if (isTauri()) apiGet('/sessions');", "if (!isTauri()) show();\napiGet('/sessions');", "if (isTauri() && old) return;\napiGet('/sessions');",
    "const list = isTauri() ? await apiGet('/sessions') : [];", "const load = () => apiGet('/sessions');\nif (!isTauri()) load();\nload();",
    "export const load = () => apiGet('/sessions');\nif (!isTauri()) load();", 'const url = `${getApiBase()}/sessions`;']) expect(only(open), open).toBe(1);
  for (const kept of ["if (!isTauri()) apiGet('/sessions');", "if (isTauri()) show(); else { apiGet('/sessions'); }", "const list = isTauri() ? [] : await apiGet('/sessions');",
    "if (!isTauri() && open) apiGet('/sessions');", "!isTauri() && apiGet('/sessions');", "isTauri() || apiGet('/sessions');", "if (isTauri() || !open) return;\napiGet('/sessions');",
    "if (isTauri()) { show(); return; }\nsetInterval(() => { void apiGet('/sessions'); });", "const isDesktop = isTauri();\nif (!isDesktop) apiGet('/sessions');",
    "const List = ({ desktop }) => { if (desktop) return null; apiGet('/sessions'); };", "const load = () => apiGet('/sessions');\nif (!isTauri()) load();",
    "function List() { useEffect(() => { void apiGet('/sessions'); }); }\nconst Page = () => (isTauri() ? null : <List />);", 'const url = isTauri() ? null : `${getApiBase()}/sessions`;']) expect(only(kept), kept).toBe(0);
  // The file that asks most has `isTauri` all over, and each of these questions behind it. One more that is not is seen
  const service = readFileSync('src/services/obsycService.ts', 'utf8');
  expect(wrongIn('services/obsycService.ts', service)).toEqual([]);
  expect(wrongIn('services/obsycService.ts', service + "\nexport const again = (id: string) => apiPost(`/obsyc/instances/${id}/tasks/run`, {});"))
    .toEqual(['services/obsycService.ts: only a browser is answered at post /obsyc/instances/*/tasks/run']);
});

it('says so when a word is wrong', () => {
  const wrong = (source: string) => wrongIn('a.ts', source);
  // As the pages write it
  expect(wrong("apiPost('/fertilizer-timer/clear', { id });")).toEqual([]);
  expect(wrong("apiGet<A | null>(`/obsyc/windows${query ? `?${query}` : ''}`);")).toEqual([]);
  expect(wrong("const path = '/notifications/qq/botkey/';\napiPost(path + 'poll', { sessionId });")).toEqual([]);
  expect(wrong("apiDelete('/obsyc/instances/' + encodeURIComponent(id) + '/resource' + (run ? '?run_id=' + run : ''));")).toEqual([]);
  expect(wrong("if (!isTauri()) load(`${getApiBase()}/background-image${suffix}`);")).toEqual([]);
  expect(wrong("const row = await query('read_config', '/config');")).toEqual([]);
  // One letter, the wrong method, a list the desktop is not answered from, and a command that has gone
  expect(wrong("apiGet('/fertiliser-timer');")).toEqual(['a.ts: the host has nothing at get /fertiliser-timer']);
  expect(wrong("apiGet('/redeem-codes/status');")).toHaveLength(1);
  expect(wrong("apiGet(buildFishingStatsApiPath('/fishing-stat', key));")).toHaveLength(1);
  expect(wrong("fetch(getApiBase() + '/background-images');")).toHaveLength(1);
  expect(wrong("apiGet('/sessions');")).toEqual(['a.ts: only a browser is answered at get /sessions']);
  expect(wrong("query('get_account_record', '/account-record?record=mail');")).toEqual(['a.ts: the desktop has no command get_account_record']);
  expect(wrong("invoke('obsyc_get_all_states');")).toHaveLength(1);
});

it('waits for no event that the host does not send', () => {
  const names = (file: string, sent: RegExp) => [...host(file).matchAll(sent)].map(([, name]) => name);
  // Those that say only that something was changed: to a browser over the socket, to the desktop by Tauri
  const sent = [names('../src-tauri/crates/obsyc-obsyc/src/events.rs', /#\[serde\(rename = "([\w-]+)"\)\]\n +\w+,/g), names('../src-tauri/src/lib.rs', /\.emit\("([\w-]+)", \(\)\)/g)];
  const inVain = (waited: Iterable<string>) => [...waited].filter((name) => !sent.every((side) => side.includes(name)));
  expect(inVain(journal.keys())).toEqual([]);
  // Nobody would hear of a change, on both sides or on one, and nothing would say so
  expect(inVain(['records-written', 'record-written', 'config-changed'])).toEqual(['record-written', 'config-changed']);
});
