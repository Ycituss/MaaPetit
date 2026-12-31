/**
 * A task that a page starts, from what the page sends to what it makes of the report: one case for each, by the name of its
 * wiring module, in `tests/fixtures/tasks`, and what the page does in it in `cases/tasks`. The agent is held to the same
 * cases (`tests/test_task_cases.py`) and so is the host in between (`obsyc-web/src/cases.rs`). Where the page is right
 * and the case is not, change the case: the tests of the other two then name what has to follow there.
 */
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { useCookingRecordStore } from '@/records/cooking/cookingRecordStore';
import { useBackpack } from '@/records/inventory/backpackStore';
import { useMarksStore } from '@/records/marks/handbookMarksStore';
import { useNeighborRecord } from '@/records/neighbors/neighborRecordStore';
import type { WorkbenchTask } from '@/runs';
import type { TaskPage } from './cases/pages';
import { forget } from './stubs/accountRecord';
import { playHost, watch, type Exchange, type Question } from './stubs/caseHost';

interface Case {
  entry: string;
  /** Only the queue starts it: no page sends it anything, or waits for what it says. A page that does has to say so here */
  no_page?: true;
  params?: Record<string, unknown>;
  /** The most of something that the agent takes at once */
  most?: Record<string, number>;
  /** How the page asks for the report */
  read?: Question;
  /**
   * Ways for the task to go: the report of the agent, what the host says became of it when it puts the finds into the
   * records itself, and what the page then asks the host for
   */
  runs?: { report: Record<string, unknown>; kept?: Record<string, unknown>; host?: Exchange[] }[];
}
/** What a page has of a report whose finds the host keeps. The host refuses a field in it that it does not know (`scan_reports.rs`) */
const SHOWN = ['status', 'lines'];
const CASES = Object.fromEntries(Object.entries(import.meta.glob<Case>('../../tests/fixtures/tasks/*.json', { eager: true, import: 'default' }))
  .filter(([, { no_page }]) => !no_page).map(([path, content]) => [path.split('/').pop()!.replace('.json', ''), content]));

const submitted = vi.hoisted(() => [] as Pick<WorkbenchTask, 'entry' | 'params'>[]);
/** Has the page that started it read its records again. That every open store does so when it hears of it is in `recordStores.test.ts` */
const host = vi.hoisted(() => ({ recordsWritten: undefined as (() => Promise<unknown>) | undefined }));
vi.mock('sonner', () => ({ toast: { success: vi.fn(), warning: vi.fn(), error: vi.fn() } }));
vi.mock('@/utils/randomUUID', () => ({ randomUUID: () => '01234567-89ab-cdef-0123-456789abcdef' }));
vi.mock('../src/services/obsycService', () => ({ obsycService: { getAllStates: async () => ({ instances: {} }) } }));
vi.mock('@/runs/workbenchTask', () => ({
  runWorkbenchTask: async ({ entry, params, onSubmit, onStarted, poll, onSuccess }: WorkbenchTask) => {
    submitted.push({ entry, params });
    await onSubmit?.('run-1');
    onStarted?.();
    await poll?.();
    await host.recordsWritten?.(); // before anybody hears that the task has ended (`utils.rs` in obsyc-obsyc)
    await onSuccess?.();
  },
}));

const PAGES = Object.fromEntries(Object.entries(import.meta.glob<TaskPage>('./cases/tasks/*.ts', { eager: true, import: 'default' }))
  .map(([path, page]) => [path.split('/').pop()!.replace('.ts', ''), page]));

beforeEach(() => {
  forget(useBackpack);
  forget(useCookingRecordStore);
  forget(useMarksStore);
  forget(useNeighborRecord);
});
afterEach(() => vi.unstubAllGlobals());

it('has a page for every task, and a case for every page that starts one', () => {
  expect(Object.keys(PAGES).sort(), 'client/tests/cases/tasks, for each case in tests/fixtures/tasks').toEqual(Object.keys(CASES).sort());
});

/** Started by a page of ours, and nothing holds the page and the agent to the same words. A line goes with its case */
const WITHOUT_A_CASE = {
  // The two runs of the dish shop (`foodScan`, `foodSelect`): another author's, and not open to players yet (#1542)
  Obsyc_GlennFood: ['dishShop.ts'],
  // The visit beside a star code, which goes by itself and reports nothing. What the code looks like is in `starCode.test.ts`, as in the agent's `star_visit.py`
  Obsyc_StarVisit: ['starVisitService.ts'],
  // Setting out a garden, and counting the flowers in the storage. The agent's side is none of the layered tasks
  Obsyc_FlowerPlacement: ['flowerRun.ts'],
};

/** The modules under `src` that a file imports, without their extension: by `@/` or beside it, all the same */
const importsOf = (file: string, source: string) => [...source.matchAll(/\b(?:from|import\s*\(?)\s*['"](@\/|\.)([^'"]*)['"]/g)]
  .map(([, start, rest]) => (start === '@/' ? rest : path.posix.join(path.posix.dirname(file), `.${rest}`)));

/**
 * The nodes that these pages start, by file: a flow, or a service that knows a thing of ours. `entry` may be the node itself, or a
 * constant here or in a file it is taken from
 */
function tasksStarted(sources: ReadonlyMap<string, string>): Map<string, string[]> {
  const nodeOf = (source: string, name: string) => source.match(new RegExp(`\\b${name}\\s*(?::[^=\\n]+)?=\\s*(['"\`])(\\w+)\\1`))?.[2];
  const started = new Map<string, string[]>();
  for (const [file, source] of sources) {
    const imports = importsOf(file, source);
    if (!file.startsWith('flows/') && !(file.startsWith('services/') && imports.some((module) => /^(?:catalog|records)\//.test(module)))) continue;
    const named = [...source.matchAll(/\bentry\s*[:=]\s*([A-Za-z_]\w*)\s*[,;}\n]/g)].map(([, name]) => name);
    const nodes = [
      ...[...source.matchAll(/\bentry\s*[:=]\s*(['"`])(\w+)\1/g)].map(([, , node]) => node),
      ...named.flatMap((name) => [source, ...imports.map((module) => sources.get(`${module}.ts`) ?? '')].flatMap((from) => nodeOf(from, name) ?? []).slice(0, 1)),
    ];
    for (const node of nodes) started.set(node, [...new Set([...started.get(node) ?? [], path.posix.basename(file)])]);
  }
  return started;
}

it('has a case for every task that these pages start', () => {
  const files: string[] = readdirSync('src', { recursive: true, encoding: 'utf8' });
  const client = new Map(files.filter((file) => /\.tsx?$/.test(file)).map((file) => [file.replaceAll('\\', '/'), readFileSync(`src/${file}`, 'utf8')] as const));
  const cases = new Set(Object.values(CASES).map(({ entry }) => entry));
  const without = (sources: ReadonlyMap<string, string>) => Object.fromEntries([...tasksStarted(sources)].filter(([node]) => !cases.has(node)));
  expect(without(client), 'tests/fixtures/tasks').toEqual(WITHOUT_A_CASE);
  expect([...tasksStarted(client).keys()], 'who starts these is not looked at any more').toEqual(expect.arrayContaining([...cases]));
  const adding = (source: string, more: Record<string, string> = {}, file = 'flows/mail.ts') => Object.keys(without(new Map(Object.entries({ [file]: source, ...more }))));
  const START = "const run = createReportRun({ entry: 'Obsyc_Mail' });";
  // However it is written, the page and the agent may mean two things by a word, and the player finds out
  expect(adding(START)).toEqual(['Obsyc_Mail']);
  expect(adding("const ENTRY = `Obsyc_Mail`;\nconst run = createReportRun({ entry: ENTRY, read });")).toEqual(['Obsyc_Mail']);
  expect(adding("import { MAIL } from './nodes';\nconst run = createReportRun({ entry: MAIL });", { 'flows/nodes.ts': "export const MAIL = 'Obsyc_Mail';" })).toEqual(['Obsyc_Mail']);
  // Started from a service instead, it is ours by what it knows
  const SERVICE = 'services/mailService.ts';
  expect(adding(`import { mailOf } from '@/records/mail';\n${START}`, {}, SERVICE)).toEqual(['Obsyc_Mail']);
  expect(adding(`import { mailOf } from '../records/mail';\n${START}`, {}, SERVICE)).toEqual(['Obsyc_Mail']);
  // A task that has a case, a word that only looks like it, and a task of others, who have cases of their own or none
  expect(adding("const run = createReportRun({ entry: 'Obsyc_NeighborScan' });")).toEqual([]);
  expect(adding("const last = lines.at(-1);\nconst entry = lines[0];\nif (report.entry === 'Obsyc_Mail') show();")).toEqual([]);
  expect(adding(START, {}, SERVICE)).toEqual([]);
});

const WAYS = Object.entries(CASES).flatMap(([name, { read }]) =>
  [{ name, where: 'on the desktop', desktop: true }, ...(read ? [{ name, where: 'in a browser', desktop: false }] : [])]);

it.each(WAYS)('$name $where', async ({ name, desktop }) => {
  const { entry, params = {}, most, read, runs = [{ report: {} }] } = CASES[name];
  const { open, start, shows, ignores = [], adds = [], ...page } = PAGES[name];
  host.recordsWritten = open;
  const { watched, unread, missing } = watch();
  expect(page.most).toEqual(most);
  for (const { report: { session, ...report }, kept, host: rest = [] } of runs) {
    submitted.length = 0;
    // The host goes by the session, the page by all else. A browser gets it as text, and there nobody can watch.
    const forPage = kept ? { ...Object.fromEntries(SHOWN.map((field) => [field, report[field]])), kept } : report;
    const answers = desktop ? watched(forPage) : { session, ...report, ...(kept && { kept }) };
    const played = playHost([...(read ? [{ asked: [read], answers }] : []), ...rest], desktop);
    await start(params);
    if (page.desktopOnly && !desktop) {
      expect(submitted).toEqual([]);
      continue;
    }
    expect(submitted).toEqual([{ entry, params }]);
    played.check();
    shows?.(report);
    vi.unstubAllGlobals();
  }
  if (desktop) expect({ unread: unread(), missing: missing() }).toEqual({ unread: ignores, missing: adds });
});
