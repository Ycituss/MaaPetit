import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { stderr } from 'node:process';
import { describe, expect, it, vi } from 'vitest';
import { inLayers, LAYERS } from './layers';
import { report } from './report';

/**
 * The pages stand in layers. Each uses itself and those below it: `catalog` (what the game has, the same for everybody who plays) <-
 * `records` (what is the player's own, and what is worked out from it) <- `tasks` (what a task of the queue is, which options it has, and
 * what a run is given of them) <- `runs` (how a task in the game is run, whichever it is) <- `flows` (one thing somebody wants done with
 * several of these, a file each) <- `components/items` (how a thing is shown) <- `components/options` (how an option of a task is shown and
 * filled in, on the queue as in the settings) <- `features` (pages). Pages do not use each other, and no layer
 * gets to a higher one by way of a module outside the layers. The general controls (`components/ui`) use none of them: they do not
 * know what is put into them.
 *
 * `services` is no layer. It has what runs the whole program and what asks the network, and the two lowest layers stay away from it:
 * looking at a record never takes over the game window and never asks the network.
 *
 * `catalog` answers from its arguments and the UI language alone. Apart from the module of that language, neither it nor
 * anything it loads touches the browser, React, a store or the host.
 *
 * `records` reads and writes what is recorded, on this device or for an account on the host, in the files whose names end in
 * Store or Record, and in hooks. All its other files only calculate, from what they are handed, as `catalog` does.
 *
 * Every task goes through `runs`, so it knows nobody's record. What a task has read is put into one by its flow, or by the host
 * (`obsyc-account/src/scan_reports.rs`). In the end `runs` says for whom it was, and the open pages read their records again by themselves.
 *
 * Where a new file goes is asked in `docs/zh-cn/develop/layered-framework.md`. Of a wrong answer this test sees four things. Three
 * are in a folder that sorts by kind: a file whose name says that it is about these pages and that has to do with their files,
 * one that uses the layers and is used by them alone, and a component right in `components/` that only pages show. A helper that knows
 * nothing of the game is right there, whoever uses it, and so is a service that asks the network. The fourth is an answer in `catalog`
 * that takes what a player has, has done or wants. What a page works out for itself from a record, and whether something in `records`
 * is the same for everybody, a reviewer has to see.
 *
 * The other folders of the client go one way with them (`ONE_WAY`): what works from what it is handed (`utils`, `types`, `notifications` and
 * the like), and beside it `catalog`, `records` and `tasks` <- `stores` (the settings and the state of the program) <- `services` <- what shows something.
 *
 * What is wrong inside the layers is refused: which way files use each other, what is saved or sent past its owner, what nobody can
 * open. Outside of them only the one way is. A name, or a word that looks like a second answer, may mean something else, so it is only
 * reported (`advise`). So is all else that is found in a file outside the layers: there somebody may know nothing of them, or this test may
 * be wrong about his file. To refuse that as well is for the maintainers to decide, once nothing of these pages stands in those folders
 * any more: then `refuse` and `misplaced` expect nothing at all.
 *
 * Whatever is refused has two examples in its test: an honest way of writing it differently, which passes, and a mistake that
 * would do harm. A rule for which nobody can write both only advises.
 */
/** The folders that a file of these pages is looked for in vain: those by kind, and the ones that the handbooks and the aggregator had before the layers */
const OLD_FOLDER = /^components\/(?:aggregator|handbook|living)\//;
const OTHER_FOLDER = /^(?:components(?:\/aggregator|\/handbook|\/living)?|hooks|services|stores|utils)\/[^/]+$/;
/** What these pages are about: the word that the name of such a file starts with. Alone it says too little: the album is the photo album, too */
const WORDS = new Set(('aggregator album backpack bag clothing cook cooking craft creature crop cuisine dish fertilizer flower furniture garden gift handbook ingredient '
  + 'islet listing living material neighbor recipe shopping starsea stock wish wishlist').split(' '));
/** Words that the glossary (`docs/zh-cn/develop/layered-framework.md`) has another one for */
const RETIRED = { cuisine: 'cooking', bag: 'backpack', owned: 'collected', tier: 'quality or proficiency' };
/** All of `records` that is the same whatever a task is about: whose a reading is and what became of it, whose things the pages show, and how something is kept on this device */
const OF_ANY_TASK = /^records\/(?:reading|account|device)(?:\/|$)/;
/** What asks the network, by itself or by way of the host: the site of the aggregator, in the words of its contract, and the download of pictures */
const ASKS_NETWORK = ['services/aggregatorService', 'services/aggregatorContract', 'services/livingIconService'];
/** Components outside the layers that the layers may use: general controls */
const SHARED = ['components/ui/'];

/** What may be asked by whoever answers from his arguments */
const PLAIN = ['catalog/', 'utils/', 'i18n/'];
/** The one part of that with state, not looked into: names are given in the UI language, which the browser remembers */
const UI_LANGUAGE = 'i18n/index.ts';
const PLAIN_PACKAGES = ['pinyin-pro'];
const BROWSER = /\b(?:localStorage|sessionStorage|indexedDB|(?:window|document|navigator)(?=\??\.)|fetch(?=\())/g;

/**
 * What one place decides for all of these pages, by a word that nobody who decides it himself gets around: what he looks at
 * for it, not what the owner calls its answer, which he would not know. Found in another file it is decided a second time,
 * and soon says something else: ask the owner instead. The guide lists all the owners, with what guards each; those without
 * such a word only a reviewer can hold to. A word is worth its place only as long as it leaves honest lines alone: tried
 * on all the pages of others, none of these gives wrong advice.
 */
const OWNERS: {
  /** The word shows that it is done past the owner, in what is saved or in what runs, so it is refused. Without this it may only look so, and is reported */
  certain?: true;
  decides: string;
  word: RegExp;
  files: string[];
  /** Who does this has the word and asks the owner */
  asks?: RegExp;
  /** Only here it means that: elsewhere it is the usual way to do something else */
  within?: RegExp;
}[] = [
  { certain: true, decides: 'how something is kept on this device (`createDeviceRecord`)', files: ['records/device/deviceRecord.ts'],
    word: /\b(?:localStorage|sessionStorage|indexedDB)\b/ },
  // They are in the record of each account since then, and nobody keeps these lists up any more
  { certain: true, decides: 'what becomes of the marks from before each account had its own', files: ['records/marks/oldMarksStore.ts'],
    word: /\bobsyc-(?:(?:creature|crop|flower|furniture|clothing)-owned|neighbor-met|starsea-(?:visited|chest))-v1\b/ },
  { certain: true, decides: 'how many there are of a thing', word: /\bHost(?:Inventory|Item|Level)\b/, files: ['records/inventory/inventory.ts'] },
  // Two changes sent by themselves can be saved the wrong way round
  { certain: true, decides: 'how a change to a record is sent to the host, and in which order (`createAccountRecordStore`, or `createHostRecord` for what is no account\'s)',
    word: /\b(?:command|api(?:Post|Put|Delete))(?:<[^(]*>)?\(/, asks: /\bcreateHostRecord\b/, within: /^records\//, files: ['records/account/accountRecord.ts'] },
  { certain: true, decides: 'whether what was read of a record is still known (`record`, and `lastRead` for a page that says it is not)', files: ['records/account/accountRecord.ts'],
    word: /\.told\b|\{[^{}=]*\btold\b[^{}=]*\}\s*(?:=(?!>)|:)/ },
  { certain: true, decides: 'when the record of an account is read again, and which answer counts', files: ['records/account/accountRecord.ts'],
    word: /['"](?:account-record-changed|records-written)['"]/ },
  // As each flow said it for itself, six of them by three rules: a new one that forgets it, or goes by another rule, leaves the player with somebody else's things on the page
  { certain: true, decides: 'whose things the pages show after a task (`taskEnded`)', word: /\btaskEnded\(|export \{[^}]*\btaskEnded\b/,
    files: ['records/account/shownAccount.ts', 'records/account/store.ts', 'runs/workbenchRun.ts', 'runs/reportRun.ts'] },
  // A guess taken for certain puts somebody else's things into a record, or takes away what is there. What it is good for the module of that record answers: for the album this one
  { certain: true, decides: 'what may be done with what was read, by how certain it is whose it is, stands with its record: for the album (`albumRights`) it', word: /\baccount_certain\b/,
    within: /^(?:runs|flows|components\/items|features)\//, files: ['records/album/albumRights.ts'] },
  // Not where the current one among several gets its label
  { decides: 'which account the client is at', word: /\.(?:find|findIndex|some|filter)\([^;\n]*\bis_active\b/, asks: /\bisActive\(/, files: ['records/account/accountRecord.ts'] },
  { decides: 'whether the host has an account (`isKnown`)', word: /\baccounts\??\.(?:find|findIndex|some|every|filter)\((?:[^()\n]|\([^()\n]*\))*\bkey\s*[!=]==/, files: ['records/account/accountRecord.ts'] },
  { decides: 'whether a dish is learned', word: /\brecord\??\.recipes\b/, files: ['records/recipeStatus/recipeStatus.ts', 'records/cooking/cookingRecordStore.ts'] },
  { decides: 'whether a dish is collected, and whether anybody knows', word: /\bcollected_recipes\b/,
    files: ['records/cooking/collectedRecipes.ts', 'records/cooking/cookingRecord.ts', 'records/cooking/cookingRecordStore.ts', 'records/cooking/dishMarksStore.ts'] },
  // Whoever goes by what the plan allows, and by how much there is
  { decides: 'how many servings 自动做菜 makes', files: ['records/cookingPlan/cookingPlanStock.ts'],
    word: /^(?=[\s\S]*\bmax(?:Quality|Stars)\b)(?=[\s\S]*\b(?:heldCount|heldForDish|countedLevels|knownCounts|shownItem)\b)/ },
  { decides: 'how many pieces of furniture the materials give', files: ['records/crafts/craftsFromStock.ts'],
    word: /^(?=[\s\S]*\.craft\b)(?=[\s\S]*\b(?:heldCount|heldForDish|countedLevels|knownCounts|shownItem)\b)/ },
  // Whoever looks for something on their lists, not whoever shows them. `neighborProgress` looks at what was found out. The gift
  // suggestions go through the lists by themselves: see the guide
  { decides: 'whether a neighbor likes something', files: ['catalog/giftReactions.ts', 'records/neighbors/neighborProgress.ts'],
    word: /(?:\bgifts(?:\.(?:love|like|dislike)\b|(?:\?\.)?\[)|\bObject\.(?:values|entries)\((?:\w+\.)?gifts\))[^;\n]*\.(?:some|find|findIndex|includes|filter)\(/ },
  { decides: 'whether a number is certain (`certainCount`)', word: /\b(?:known\s*[!=]==\s*(?:\w+\.)?possible|possible\s*[!=]==\s*(?:\w+\.)?known)\b/, files: ['records/inventory/inventory.ts'] },
  { certain: true, decides: 'how a task starts, stops and ends', word: /\/workbenchTask'/, files: ['runs/workbenchRun.ts'] },
  // Whoever adds the hours of a server himself, or asks whether it is six yet: on the computer it is another day for some hours of every night
  { decides: 'what the clock of a game server shows, and when a day of the game begins', files: ['catalog/gameClock.ts'],
    word: /\bSERVER_UTC_HOURS\[[^\]]*\]\s*[-+*]|[hH]ours?(?:\(\))?\s*[<>]=?\s*6\b|\bset(?:UTC)?Hours\(\s*6\b|\+\s*8\s*\*\s*(?:3_?600|60\s*\*\s*60)/ },
  // Whoever has the words for one that is over, or gives a time of the site its zone: the reminder told of a shop that the page showed as closed
  { decides: 'whether a listing of 聚合站 still stands, and since when it is there', files: ['catalog/listing.ts'], word: /['"`]sold_out['"`]|['"`]\+08:?00['"`]/ },
  { decides: 'what a star code looks like', word: /\[A-Z(?:0-9|\\d)\]\{8\}/i, files: ['catalog/starCode.ts'] },
  // Whoever has both and none of the runs that read the report by themselves: the next one would copy it, with what was left out
  { decides: 'how a page follows the report of a task, and comes back to it after a reload', files: ['runs/index.ts'],
    word: /^(?=[\s\S]*\bcreateWorkbenchRun\b)(?=[\s\S]*\breportReader\b)/, asks: /\bcreate(?:Report|Checklist)Run\b/ },
];
/** Who asks the host for what these pages need. Each command and each path in one file: a second one would have an order of its own */
const ASKS = /^(?:records|runs)\//;
/** Where the pages are listed, with their names */
const PAGES = 'components/shell/pages.tsx';
/** Who shows whichever page is open, and so loads all of them, and what can be shown of one above another */
const OPEN_PAGES = [PAGES, 'components/shell/dialogs.tsx', 'App.tsx'];
/**
 * What a flow, what shows a thing and a page leave to `records` and `services`: to keep something on this device, be it by a record of their own, and to ask the host.
 * Where a picture of the host is to be had is no question to it
 */
const KEEPS = /\b(?:localStorage|sessionStorage|indexedDB|createDeviceRecord|createWorkingCopy(?:InTurn)?|saved?Text)\b/;
const ASKS_HOST = /\b(?:fetch|invoke|api(?:Get|Put|Post|Delete))[<(]|(?<!\{ getApiBase \} from '@\/utils)\/hostClient'/;
/** One button beside an option may have the host forget something, and nobody else ever needs that question. So a control that asks is only reported */
const IS_OPTION = /^components\/options\//;

/**
 * The pages that stood elsewhere for long, and came into `features/` as they were. What they keep and ask the host for by themselves is only reported: whoever changes
 * it next puts it where it belongs. A new page is not in this list, and is held to the rule from its first day.
 */
const CAME_LATER = /^features\/(?:mini-games|settings|statistics|tasks)\//;

/** What leads to the host is this one module: it asks, hears and fetches. The first of these lies under it, and the second passes it on to those who still know that name */
const TO_THE_HOST = 'utils/hostClient';
const OTHER_NAMES = ['utils/backendApi', 'services/hostClient'];

/** In no page yet, and why */
const HELD_BACK = { 'features/cooking/DishShopPanel.tsx': 'the maintainers have not opened the dish shop to players yet (#1542)' };

/** Path under `src` -> source */
type Sources = ReadonlyMap<string, string>;

const isControl = (file: string) => file.startsWith('components/ui/');
const layerOf = (file: string) => LAYERS.findIndex((layer) => file.startsWith(`${layer}/`));
const pageOf = (file: string) => file.split('/')[1];
/** The words of a file's name: `useBagItems` is use, bag and items, and `frontierScan` has no tier in it */
const wordsOf = (file: string) =>
  (path.posix.basename(file).replace(/\.tsx?$/, '').match(/[A-Z]?[a-z]+|[A-Z]+(?![a-z])/g) ?? []).map((word) => word.toLowerCase());

/** A worker is named by the address of its file */
const importNames = (source: string) => [...source.matchAll(/\b(?:(?:from|import\s*\(?)\s*['"]([^'"]+)['"]|new URL\(\s*['"](\.[^'"]+)\.ts['"],\s*import\.meta\.url\))/g)].map(([, name, worker]) => name ?? worker);

/** The modules under `src` that a file imports, without their extension */
function importsOf(file: string, source: string): string[] {
  return importNames(source).flatMap((name) => {
    if (name.startsWith('@/')) return [name.slice(2)];
    return name.startsWith('.') ? [path.posix.join(path.posix.dirname(file), name)] : [];
  });
}

const fileOf = (sources: Sources, module: string) =>
  ['', '.ts', '.tsx', '/index.ts', '/index.tsx'].map((end) => module + end).find((file) => sources.has(file));

/** Remembers what was found out about a text. Each example below is looked at together with all the files, and those are the same every time */
function once<T>(find: (source: string) => T): (source: string) => T {
  const found = new Map<string, T>();
  return (source) => {
    if (!found.has(source)) found.set(source, find(source));
    return found.get(source)!;
  };
}

const withoutComments = once((source) => source.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, ''));

/** Where something lies now, when all that a file does is pass it on to those who still import it by its old name */
const movedTo = (source: string) => /^export (?:\*|\{[^}]*\}) from '@\/([^']+)';$/.exec(withoutComments(source).trim())?.[1];

/** Whether a service asks the network, itself or by one of those that do */
const asksNetwork = (sources: Sources, file: string) => file.startsWith('services/')
  && [file.replace(/\.ts$/, ''), ...importsOf(file, sources.get(file)!)].some((module) => ASKS_NETWORK.includes(module));

/** The questions of the guide, in short */
const WHERE = 'what the game has, the same for everybody, goes to catalog/. A task in the game, and what takes two modules or more and changes what is kept for the '
  + 'player, goes to flows/, however many pages use it. What is the player\'s own, or worked out from it, goes to records/, how a thing is shown to '
  + 'components/items/, how an option of a task is filled in to components/options/, and what is a page\'s own to features/<page>/. What a task of '
  + 'the queue is goes to tasks/, how one is run, whichever it is, to runs/, and only what asks the network to services/.';
/** What is somebody's own, by the names it has as an argument. With a word behind it it is a key: `wanted` is one of the lists of the aggregator, too. A
 * number of plants belongs to the layout that is handed in */
const SOMEBODYS = /\b(owned|collected|marked|met|visited|caught|planted(?!\??:\s*number\b)|inventory|stock|wishes|wanted|wants)\??:(?!\s*['"`])/g;

/** What to do about each file that is about these pages and was put into another folder */
function misplaced(sources: Sources): string[] {
  const users = new Map<string, string[]>();
  for (const [file, source] of sources) {
    for (const module of importsOf(file, source)) {
      const target = fileOf(sources, module);
      if (target) users.set(target, [...users.get(target) ?? [], file]);
    }
  }
  const usesLayers = (file: string) => importsOf(file, sources.get(file)!).some((module) => inLayers(`${module}/`));
  const ours = (file: string) => {
    const [first, second] = wordsOf(file);
    const named = WORDS.has(first === 'use' ? second : first);
    return OLD_FOLDER.test(file) || (named && (usesLayers(file) || !!users.get(file)?.some(inLayers)))
      || (usesLayers(file) && !!users.get(file)?.every(inLayers))
      || (file.startsWith('components/') && !!users.get(file)?.every((user) => user.startsWith('features/')));
  };
  return [...sources.keys()].filter((file) => OTHER_FOLDER.test(file) && ours(file) && !asksNetwork(sources, file)).map((file) => `${file}: ${WHERE}`);
}

/** The folders that are one module, beside those in `records/`: `index.ts` is their only opening */
const ONE_MODULE = ['tasks/', 'runs/', 'catalog/flowerLayout/'];
/** Who gets into one of them past that. An old name outside the layers, which only passes on what has moved, does not */
const pastOpening = (sources: Sources): string[] => ONE_MODULE.flatMap((folder) => [...sources]
  .filter(([file, source]) => !file.startsWith(folder) && (inLayers(file) || !movedTo(source)))
  .flatMap(([file, source]) => importsOf(file, source).map((module) => fileOf(sources, module) ?? module)
    .filter((target) => target.startsWith(folder) && target !== `${folder}index.ts`)
    .map((target) => `${file} uses ${target}: ask ${folder} for it, by its index.ts`)));

/** Who gets to the host by another name. A test that plays the host does so at the one name, and is not asked by him */
const byAnotherName = (sources: Sources): string[] => [...sources].filter(([file]) => file !== `${TO_THE_HOST}.ts` && !OTHER_NAMES.includes(file.replace(/\.ts$/, '')))
  .flatMap(([file, source]) => importsOf(file, source).filter((module) => OTHER_NAMES.includes(module))
    .map((module) => `${file}: what leads to the host is ${TO_THE_HOST}, not ${module}. It has all that this one has`));

/** What `runs` takes from the record of one task. The next task would bring its own, and who changes how a task ends would have to know them all */
const recordsInRuns = (sources: Sources): string[] => [...sources].filter(([file]) => file.startsWith('runs/')).flatMap(([file, source]) =>
  importsOf(file, source).filter((module) => module.startsWith('records/') && !OF_ANY_TASK.test(module))
    .map((module) => `${file} uses ${module}: every task goes through runs/, so it knows nobody's record. The flow (flows/) that runs the task asks that `
      + 'record, and hands in what is needed of it here. What an open page shows of it is read again without that'));

/**
 * Who shows the things of an account of his own choice, beside what the other parts of the page show. With a store for each account the marks once
 * went over to whoever signed in to the game, while the page stayed with whom the player had picked
 */
const ownAccounts = (sources: Sources): string[] => [...sources].filter(([file]) => inLayers(file)).flatMap(([file, source]) => {
  const says = withoutComments(source);
  const many = /(?:=>|\breturn)\s*createAccountRecordStore\b/.test(says);
  const past = /^(?:features|components\/items)\//.test(file) && /\.getState\(\)\.read\(|\{[^{}=]*\bread\b[^{}=]*\}\s*=\s*use[A-Z]\w*(?:\.getState)?\(/.test(says);
  return [
    ...many ? [`${file}: a record has one store, which goes along with whom the pages show. With one for each account two parts of a page speak of two`] : [],
    ...past ? [`${file}: a page shows the \`record\` of the store. Whose that is, is decided for all pages in records/account: \`showAccount\` picks another`] : [],
  ];
});

/** Which flows go by what was in a record before it could not be read any more. A page may show that and say so; what is done for the player has to be done by what is so */
const byWhatWasRead = (sources: Sources): string[] => [...sources].filter(([file, source]) => file.startsWith('flows/') && /\blastRead\b/.test(withoutComments(source)))
  .map(([file]) => `${file}: this is what was read once (\`lastRead\`), for a page that says so. A flow goes by \`record\`, which is null as long as nobody knows, or reads it (\`read\`)`);

/**
 * Who looks for himself at why a record is not there, or was not saved. What he finds is what the host or the browser said, for the log. And whoever has words of his own for
 * it says of an unreadable record that something was not saved, or that there is none: the pages had nine ways of saying it
 */
function ownWords(sources: Sources): string[] {
  const stores = [...sources.values()].flatMap((source) => [...withoutComments(source).matchAll(/\bconst (use\w+) = createAccountRecordStore\b/g)].map(([, name]) => name)).join('|');
  const [why, asked] = ['\\b(?:error|unsaved)\\b', `\\b(?:${stores})`];
  const looks = new RegExp(`\\{[^{}=]*${why}[^{}=]*\\}\\s*=\\s*${asked}(?:\\.getState)?\\(|${asked}(?:\\.getState\\(\\)|\\([^;\\n]*)\\.${why}|${asked}\\(\\(\\{[^{}]*${why}`);
  return [...sources].filter(([file, source]) => stores && inLayers(file) && !file.startsWith('records/account/') && looks.test(withoutComments(source)))
    .map(([file]) => `${file}: what there is to say of a record is said in records/account, for every page and in every language: \`useRecordNotice\`. Its \`error\` is for the log`);
}

/** The records of accounts that a file keeps, by the names the host has for them */
const recordsKept = (source: string) => [...source.matchAll(/\bcreateAccountRecordStore\b[^(]*\(\s*'([a-z_]+)'/g)].map(([, record]) => record);

/** The commands and paths by which a file asks the host, and the records of accounts, which are all asked for in one way */
const questionsOf = once((source) => [
  ...[...source.matchAll(/[`'"](\/[a-z][a-z-]+|(?:get|update|edit|read)_[a-z_]+)(?=[`'"?])/g)].map(([, question]) => question),
  ...recordsKept(source).map((record) => `the ${record} record`),
]);

/** Which of `OWNERS` it answers itself */
const answersOf = once((source) => new Set(OWNERS.filter(({ word, asks }) => word.test(source) && !asks?.test(source))));

/** The keys of texts that it names */
const keysIn = once((source) => new Set([...source.matchAll(/'(?=([\w.]+)')/g)].map(([, key]) => key)));

/** Who decides something that is decided elsewhere already: for certain, or by the look of it */
function secondAnswers(sources: Sources): { certain: string[]; likely: string[] } {
  const all = [...sources].map(([file, source]) => [file, withoutComments(source)]);
  const ours = all.filter(([file]) => inLayers(file));
  const again = (surely: boolean) => OWNERS.filter(({ certain = false }) => certain === surely).flatMap((owner) => ours
    .filter(([file, source]) => answersOf(source).has(owner) && !owner.files.includes(file) && (owner.within?.test(file) ?? true))
    .map(([file]) => `${file}: ${owner.decides} is decided in ${owner.files[0]}`));
  const above = ours.filter(([file]) => layerOf(file) >= layerOf('flows/'));
  const asking = above.filter(([, source]) => ASKS_HOST.test(source)).map(([file]) => `${file}: what the host is asked for goes to records/ or services/`);
  const asked = all.filter(([file]) => inLayers(file) || file.startsWith('services/')).map(([file, source]) => [file, questionsOf(source)] as const);
  const questions = new Set(asked.filter(([file]) => ASKS.test(file)).flatMap(([, theirs]) => theirs));
  const askers = [...questions].map((question) => [question, asked.filter(([, theirs]) => theirs.includes(question)).map(([file]) => file)] as const);
  const names = [...sources.get(PAGES)!.matchAll(/\b(?:title|shortTitle): '([^']+)'/g)].map(([, name]) => name);
  const lists = all.filter(([file, source]) => file !== PAGES && (inLayers(file) || file.startsWith('components/shell/')) && names.filter((name) => keysIn(source).has(name)).length > 2);
  const surely = [
    ...above.filter(([, source]) => KEEPS.test(source)).map(([file]) => `${file}: what is kept on this device goes to records/`),
    ...asking.filter((problem) => !IS_OPTION.test(problem)),
    ...again(true),
    ...askers.filter(([, files]) => files.length > 1).map(([question, files]) => `${files.join(' and ')}: both ask the host for ${question}. One of them does, and is asked by the others`),
  ];
  return {
    certain: surely.filter((problem) => !CAME_LATER.test(problem)),
    likely: [...surely.filter((problem) => CAME_LATER.test(problem)), ...asking.filter((problem) => IS_OPTION.test(problem)), ...again(false), ...lists.map(([file]) => `${file}: which pages there are and what they are called is in ${PAGES}`)],
  };
}

/** Type imports are gone at run time, in all three ways of writing them: they cannot bring in state */
const atRunTime = (source: string) => source.replace(/^(?:import|export) type [^;'"]*\bfrom\s*['"][^'"]+['"]/gm, '')
  .replace(/^import \{(?:\s*type \w+(?: as \w+)?,?)+\s*\} from\s*['"][^'"]+['"]/gm, '')
  .replace(/\bimport\((['"])[^'"]+\1\)(?=\.(?!(?:then|catch|finally)\b)\w)/g, '');

/** What shows something, and the hooks it does that with */
const SHOWS = 'hooks|components|features|windows';
/**
 * Which way the whole client goes, and not these pages alone. Whoever takes a small helper gets all that this one uses as well, and once a helper reads the state
 * of the program, the state can use none of the helpers any more: seven files of `stores` and `services` went round once, and twenty-six with what they
 * load later. A type is gone at run time, so it may be anybody's.
 *
 * Of the 435 commits that changed the client from 2026-12-09 to 2026-12-23 this would have refused 29, and not one of them was right: 11 used what stood in the
 * wrong folder itself. The other 18 had put something into the wrong folder, or had the store call a service.
 */
const ONE_WAY: { which: RegExp; past: RegExp; instead: string }[] = [
  { which: /^(?:utils|types|i18n|themes|assets|catalog|notifications|records|tasks)\//, past: new RegExp(`^(?:stores|services|runs|flows|${SHOWS})/`),
    instead: 'what stands here works from what it is handed, so that everybody can use it, the store as well. Have it handed in. What has to look for itself goes '
      + 'to services/, or as a React hook to hooks/' },
  { which: /^stores\//, past: new RegExp(`^(?:services|runs|flows|${SHOWS})/`),
    instead: 'the services read the state of the program, so it cannot use them. It may ask the host itself (utils/hostClient), and a service can watch it (`subscribe`)' },
  { which: /^services\//, past: new RegExp(`^(?:${SHOWS})/`),
    instead: 'a service goes on whichever page is open, or none. What it needs of a component belongs into services/ or utils/, and the component asks there' },
];
/** What still goes the other way, by file and by what it uses, and what will end it. Only what was there before the rule: a new file has no line here */
const NOT_YET: Readonly<Record<string, string>> = {
  'utils/fishingSummary.ts -> stores/accountStateStore.ts': 'fishing has not moved yet',
};

/** Who goes the wrong way, by what he uses, loaded at once or later */
const wrongWay = (sources: Sources) => new Map([...sources].flatMap(([file, source]) => {
  const rule = ONE_WAY.find(({ which }) => which.test(file));
  const used = rule ? importsOf(file, atRunTime(withoutComments(source))).map((module) => fileOf(sources, module) ?? module).filter((target) => rule.past.test(target)) : [];
  return used.map((target) => [`${file} -> ${target}`, `${file} uses ${target}: ${rule!.instead}`] as const);
}));

function problem(file: string, target: string): string | null {
  const own = layerOf(file);
  const other = layerOf(target);
  if (isControl(file)) return other >= 0 ? `${file} is a general control and uses ${target}` : null;
  if (other > own) return `${file} uses ${target} of a higher layer`;
  if (own < layerOf('runs/') && target.startsWith('services/')) return `${file} uses ${target}: looking at a record neither runs the program nor asks the network. The flow or the page does that, and hands on what comes of it`;
  if (LAYERS[own] === 'features') return other === own && pageOf(file) !== pageOf(target) ? `${file} uses ${target} of another page` : null;
  const shared = LAYERS[own] === 'catalog' ? PLAIN : ['tasks', 'runs'].includes(LAYERS[own]) ? [] : SHARED;
  const page = other < 0 && target.startsWith('components/') && !shared.some((place) => target.startsWith(place));
  return page ? `${file} uses the page component ${target}` : null;
}

/** Every file that these load, themselves included, with the shortest way there. `enter` says whose imports are followed, `read` which of them */
function loadedBy(sources: Sources, from: readonly string[], enter: (file: string) => boolean = () => true, read = atRunTime): Map<string, string> {
  const ways = new Map(from.map((file) => [file, file]));
  for (const [file, way] of ways) {
    if (!enter(file)) continue;
    for (const module of importsOf(file, read(sources.get(file)!))) {
      const next = fileOf(sources, module);
      if (next && !ways.has(next)) ways.set(next, `${way} -> ${next}`);
    }
  }
  return ways;
}

/** The ways from a layer to a higher one, and from a record to the network. The log and the store load services of the program: those a record only may not name itself */
function detours(sources: Sources): string[] {
  const kept = (file: string, own: number) => layerOf(file) > own || (own < layerOf('runs/') && ASKS_NETWORK.some((service) => file === `${service}.ts`));
  return LAYERS.flatMap((_, own) => [...loadedBy(sources, [...sources.keys()].filter((file) => layerOf(file) === own), (file) => layerOf(file) <= own)]
    .filter(([file]) => kept(file, own)).map(([, way]) => way));
}

/**
 * The ways from a page to another one that go through a file outside the pages. The entries of the pages are in `PAGES`, and what
 * opens them there knows all of them: nobody goes on from there
 */
function betweenPages(sources: Sources): string[] {
  const pages = [...new Set([...sources.keys()].filter((file) => file.startsWith('features/')).map(pageOf))];
  return pages.flatMap((page) => {
    const own = [...sources.keys()].filter((file) => file.startsWith(`features/${page}/`));
    const another = (file: string) => file.startsWith('features/') && pageOf(file) !== page;
    return [...loadedBy(sources, own, (file) => !another(file) && !OPEN_PAGES.includes(file))].filter(([file]) => another(file)).map(([, way]) => way);
  });
}

/** The files of the pages that nothing in the program uses, not even as a type */
function unopened(sources: Sources): string[] {
  const used = loadedBy(sources, ['main.tsx'], undefined, (source) => source);
  return [...sources.keys()].filter((file) => file.startsWith('features/') && !used.has(file) && !(file in HELD_BACK))
    .map((file) => `${file}: no page of the program uses it. A new page has an entry in components/shell/pages.tsx`);
}

/** What a file loads that answers from its arguments alone, and that has, or could have, state: a way there for each */
function stateBehind(sources: Sources, answers: (file: string) => boolean): string[] {
  const allowed = (file: string) => answers(file) || PLAIN.some((place) => file.startsWith(place));
  const ways = loadedBy(sources, [...sources.keys()].filter(answers), (file) => allowed(file) && file !== UI_LANGUAGE);
  return [...ways].flatMap(([file, way]) => {
    if (!allowed(file)) return [way];
    if (file === UI_LANGUAGE) return [];
    const source = atRunTime(sources.get(file)!);
    const packages = importNames(source).filter((name) => !/^(?:\.|@\/|@resource-data\/)/.test(name) && !PLAIN_PACKAGES.includes(name));
    const browser = withoutComments(source).match(BROWSER) ?? [];
    return [...new Set([...packages, ...browser])].map((name) => `${way} uses ${name}`);
  });
}

/** The module of records/ that a file is part of */
const recordOf = (file: string) => /^records\/(\w+)\//.exec(file)?.[1];

/**
 * The modules of records/ that only say what is so: what all of them rest on (`OF_ANY_TASK`), and each that keeps a record of an account, a new one from the day
 * it is there. Whoever works something out asks them. What takes two records is worked out in a module above both, as `recipeStatus` stands above `cooking`
 * and `inventory`: else whoever wants the one fact gets the other record as well, and that one can never ask it. A type is no asking: it only says
 * what is to be handed in.
 */
const factsOf = (sources: Sources): ReadonlySet<string | undefined> => new Set([...sources]
  .filter(([file, source]) => OF_ANY_TASK.test(file) || (file.startsWith('records/') && recordsKept(withoutComments(source)).length)).map(([file]) => recordOf(file)));

/** The one record that rests on another: a dish is marked as everything else in the handbooks is. Its marks are here because a task that cooks adds to them as it goes */
const RESTS_ON: Readonly<Record<string, string>> = { cooking: 'marks' };

/** What is large by itself: the names of everything that can be bought in every language, and all the goods of 格连商店 with their tags */
const LARGE = ['catalog/itemNames.ts', 'catalog/shopCatalog.ts'];

/**
 * What the workspace loads before any page is opened, and every player waits for. Whoever takes one thing there from a module that works something out gets
 * all that this one asks as well: for the summary of a task's option it was the recipes, how each of them stands, and what is known of the ingredients. And for
 * a reminder that goes off now and then it was a megabyte of names.
 */
function heavyAtTheStart(sources: Sources): string[] {
  const atOnce = (source: string) => atRunTime(source).replace(/\bimport\s*\([^)]*\)/g, '');
  const workspace = [...loadedBy(sources, ['App.tsx'].filter((file) => sources.has(file)), undefined, atOnce).keys()];
  const facts = factsOf(sources);
  /** The store, and with it what a task of the queue is, the workspace has in any case: they are no reason against whoever uses them as well */
  const besides = (file: string) => !/^(?:stores|tasks)\//.test(file);
  const large = workspace.flatMap((file) => importsOf(file, atOnce(sources.get(file)!)).flatMap((module) => {
    const target = fileOf(sources, module);
    return target && LARGE.includes(target) ? [`${file} uses ${target}: the workspace loads that before any page is opened, and it is large. Load it when there is something to show or to say (\`await import()\`)`] : [];
  }));
  // A page that is there from the start is looked at like the workspace around it
  const below = (file: string) => inLayers(file) && !file.startsWith('features/');
  return large.concat(workspace.filter((file) => !below(file)).flatMap((file) => [...new Set(importsOf(file, atOnce(sources.get(file)!)))].flatMap((module) => {
    const target = fileOf(sources, module);
    const loaded = target && below(target) ? [...loadedBy(sources, [target], besides, atOnce).keys()].map(recordOf) : [];
    const answers = [...new Set(loaded)].filter((name) => name !== undefined && !facts.has(name));
    return answers.length > 1 ? [`${file} uses ${target}: the workspace loads that before any page is opened, and with it records/${answers.join(', records/')}. Put what is needed `
      + 'there into a small module below, as records/cookingOption is below records/cookingPlan, or load it when it is needed (`import()`)'] : [];
  })));
}

/**
 * A folder in records/ is a module: one thing, and what others may ask of it. They use its openings only: `index.ts`, which works
 * something out of what it is given and has the types, and `store.ts`, which reads and saves. No two modules lean on each other,
 * not by way of a third either. Nothing lies beside the folders: of such a file nobody can say whose it is, or which way it leans.
 */
function modules(sources: Sources): { loose: string[]; past: string[]; upward: string[]; round: string[] } {
  /** The files beside the folders, each with the modules it has to do with */
  const beside = new Map([...sources.keys()].filter((file) => /^records\/[^/]+$/.test(file)).map((file) => [file, new Set<string>()]));
  const past: string[] = [];
  const upward = new Set<string>();
  const leans = new Map<string, Set<string>>();
  const facts = factsOf(sources);
  for (const [file, source] of sources) {
    const loaded = importsOf(file, atRunTime(source));
    for (const [target, asked] of importsOf(file, source).map((module) => [fileOf(sources, module), loaded.includes(module)] as const)) {
      const [from, to] = [recordOf(file), target && recordOf(target)];
      if (to) beside.get(file)?.add(to);
      if (from && target) beside.get(target)?.add(from);
      if (!target || !to || from === to) continue;
      if (!/^records\/\w+\/(?:index|store)\.ts$/.test(target)) past.push(`${file} uses ${target}: ask records/${to} for it, by its index.ts or store.ts`);
      if (from) leans.set(from, (leans.get(from) ?? new Set()).add(to));
      if (!from || !facts.has(from)) continue;
      if (!facts.has(to)) upward.add(`${file} uses records/${to}, which could then never ask records/${from}. Work out what takes `
        + 'both in a module above them, as records/giftPlan is above records/neighbors, or let whoever asks hand in what is needed');
      else if (asked && (OF_ANY_TASK.test(file) || !OF_ANY_TASK.test(target)) && RESTS_ON[from] !== to) upward.add(`${file} asks records/${to}: whoever wants what records/${from} has gets `
        + 'that record as well. Work out what takes both in a module above them, as records/recipeStatus is above records/cooking, or have it handed in, and name its type alone '
        + '(import type)');
    }
  }
  const reaches = (from: string, seen = new Set<string>()): Set<string> => {
    for (const next of leans.get(from) ?? []) if (!seen.has(next)) { seen.add(next); reaches(next, seen); }
    return seen;
  };
  const loose = [...beside].map(([file, near]) => `${file}: everything in records/ is part of a module. Put it into the folder of what it is about`
    + `${[...near].map((module, index) => `${index ? ' or' : ', here perhaps'} records/${module}/`).join('')}; something of its own gets a new folder, with an index.ts for the others`);
  return { loose, past, upward: [...upward], round: [...leans.keys()].filter((module) => reaches(module).has(module)).sort() };
}

/** What `catalog` loads that has, or could have, state */
const stateInCatalog = (sources: Sources) => stateBehind(sources, (file) => file.startsWith('catalog/'));

/** Whether a file of `records` reads and saves, by its name: a store, the record as it is kept, or a hook. All the others only calculate */
const keeps = (file: string) => /^records\/(?:(?:device|account)\/|\w+\/store\.ts$|\w+\/(?:use[A-Z]\w*|\w+(?:Store|Record))\.tsx?$)/.test(file);
const stateInCalculations = (sources: Sources) => stateBehind(sources, (file) => file.startsWith('records/') && !keeps(file))
  .map((way) => `${way}. A file of records/ whose name does not end in Store or Record only calculates: hand it what was read, and put what reads or saves into one that does`);

/** Who in `catalog` does not answer the same for everybody */
const personal = (sources: Sources): string[] => [...sources].filter(([file]) => file.startsWith('catalog/')).flatMap(([file, source]) =>
  [...new Set([...withoutComments(source).matchAll(SOMEBODYS)].map(([, name]) => name))]
    .map((name) => `${file}: what is worked out from \`${name}\` is not the same for everybody who plays, so it goes to records/`));

const client: Sources = new Map(readdirSync('src', { recursive: true, encoding: 'utf8' })
  .map((file) => file.replaceAll('\\', '/'))
  .filter((file) => /\.tsx?$/.test(file) && !file.endsWith('.d.ts'))
  .map((file) => [file, readFileSync(path.join('src', file), 'utf8')]));

/** The files outside the layers that a problem starts with: it names the one that has it, or both that do the same */
const others = (problem: string) => problem.split(/: | uses | is a /)[0].split(' and ').filter((file) => !inLayers(file));

/** Refuses each problem that only files of the layers have, and reports the others */
function refuse(problems: string[]) {
  report(problems.flatMap((problem) => others(problem).map((file) => ({ file: `client/src/${file}`, problem }))));
  expect(problems.filter((problem) => !others(problem).length)).toEqual([]);
}

/** Reports what only looks wrong, wherever it is: a name or a word may mean something else there */
const advise = (problems: string[]) => report(problems.map((problem) => ({ file: `client/src/${problem.split(':')[0]}`, problem })));

/** The client without the files that are only reported, so that an example added to it is all there is to see */
const { certain: refused, likely: hinted } = secondAnswers(client);
const reported = new Set([...[...misplaced(client), ...hinted].map((problem) => problem.split(':')[0]), ...refused.flatMap(others)]);
const tidy: Sources = new Map([...client].filter(([file]) => !reported.has(file)));

describe('client layers', () => {
  it('are used from the top down only', () => {
    const files = [...client.keys()].filter((file) => layerOf(file) >= 0);
    for (const layer of LAYERS) expect(files.some((file) => file.startsWith(`${layer}/`)), layer).toBe(true);
    // By its old name or by the new one, it is the same thing
    const now = (module: string) => { const file = fileOf(client, module); return file ? movedTo(client.get(file)!) ?? file : module; };
    const problems = [...files, ...[...client.keys()].filter(isControl)].flatMap((file) => importsOf(file, client.get(file)!)
      .map((target) => problem(file, now(target))).filter((found) => found !== null));
    refuse(problems);
    expect(['services/hostClient', 'services/workbenchTask', 'stores/configFile', 'records/device'].map(now))
      .toEqual(['utils/hostClient', 'runs/workbenchTask', 'stores/configFile.ts', 'records/device/index.ts']);
  });

  it('are refused what is wrong in them, and in another file it is only reported', () => {
    const said = vi.spyOn(stderr, 'write').mockImplementation(() => true);
    vi.stubEnv('GITHUB_ACTIONS', undefined);
    vi.stubEnv('GITHUB_STEP_SUMMARY', undefined);
    expect(() => refuse(['records/a.ts uses features/living/B of a higher layer'])).toThrow();
    expect(() => refuse(['records/a.ts and records/b.ts: both ask the host for get_umbrellas'])).toThrow();
    expect(said).not.toHaveBeenCalled();
    const elsewhere = ['components/ui/A.tsx is a general control and uses records/b', 'records/a.ts and components/B.tsx: both ask the host for get_umbrellas'];
    refuse(elsewhere);
    expect(said.mock.calls.flat()).toEqual(elsewhere.map((problem) => `Layers (advisory) ${problem}\n`));
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it('take in every new file of these pages', () => {
    advise(misplaced(client));
    const adding = (file: string, source = '', user = 'components/shell/DesktopAppShell.tsx') => misplaced(new Map([...tidy, [file, source],
      [user, `${tidy.get(user) ?? ''}\nimport '@/${file.replace(/\.tsx?$/, '')}';`]]));
    expect(adding('components/CookingTimer.tsx', "import { cuisineById } from '@/catalog/handbookCooking';")).toHaveLength(1);
    expect(adding('components/living/Shelf.tsx')).toHaveLength(1);
    expect(adding('components/aggregator/TopSellers.tsx')).toHaveLength(1);
    expect(adding('utils/listingAge.ts', "import { listedAt } from '@/catalog/listing';")).toHaveLength(1);
    expect(adding('services/aggregatorHotNames.ts', "import { aggregatorFetch } from './aggregatorService';", 'features/aggregator/GlennShop.tsx')).toEqual([]);
    expect(adding('hooks/useRecipeNotes.ts', '', 'features/cooking/CookingHandbook.tsx')).toHaveLength(1);
    expect(adding('services/wishNotes.ts', "import { x } from '@/records/wishlist/wishlist';")).toHaveLength(1);
    expect(adding('utils/whatIsMissing.ts', "import { heldCount } from '@/records/inventory/inventory';", 'features/cooking/useRecipeFilters.ts')).toHaveLength(1);
    // What asks the network is a service. A task is none: with the record that it fills it is a thing done with both, however few use it
    expect(adding('services/wishOffers.ts', "import { aggregatorFetch } from './aggregatorService';", 'flows/wishShops.ts')).toEqual([]);
    expect(adding('services/recipeWatchService.ts', "import { createScanRun } from '@/runs';")).toHaveLength(1);
    expect(adding('flows/recipeWatch.ts', "import { createScanRun } from '@/runs';\nimport { useCookingRecordStore } from '@/records/cooking/store';")).toEqual([]);
    // Neither what a scan found nor what is worked out from it asks anybody any more
    expect(adding('services/recipeWatchReport.ts', '', 'flows/cookingScan.ts')).toHaveLength(1);
    expect(adding('services/dishPrices.ts', "import type { DishStack } from '@/records/dishShop/dishShopReport';", 'features/cooking/DishShopPanel.tsx')).toHaveLength(1);
    expect(adding('features/cooking/CookingTimer.tsx')).toEqual([]);
    expect(adding('components/FishingTimer.tsx')).toEqual([]);
    // Beside forty others nobody finds it again when he changes that page. What the shell shows is nobody's page
    expect(adding('components/QueueSummary.tsx', "import { useAppStore } from '@/stores/appStore';", 'features/tasks/TaskList.tsx')[0]).toContain('features/<page>/');
    expect(adding('components/ui/QueueSummary.tsx', '', 'features/tasks/TaskList.tsx')).toEqual([]);
    // Of the photo album and the gift codes, not of the handbooks: the name says one of their words, and nothing else does
    expect(adding('components/AlbumLightbox.tsx', "import { photoDate } from '@/utils/photoAlbum';")).toEqual([]);
    expect(adding('utils/albumExport.ts', '', 'services/photoAlbumService.ts')).toEqual([]);
    expect(adding('hooks/useGiftCodes.ts', "import { useEffect } from 'react';")).toEqual([]);
    // General helpers, also those that so far only one of these pages uses
    expect(adding('utils/percent.ts', '', 'features/cooking/useRecipeFilters.ts')).toEqual([]);
    expect(adding('hooks/useDebounced.ts', "import { useEffect } from 'react';", 'features/cooking/CookingHandbook.tsx')).toEqual([]);
  });

  it('name their files with the words of the glossary', () => {
    const wrong = (file: string) => Object.entries(RETIRED).filter(([word]) => wordsOf(file).some((said) => said === word || said === `${word}s`))
      .map(([word, say]) => `${file}: say ${say}, not ${word}`);
    const named = [...client.keys()].filter(inLayers);
    expect(named).toContain('flows/backpackScan.ts');
    advise(named.flatMap(wrong));
    expect(wrong('records/bagStore.ts')).toEqual(['records/bagStore.ts: say backpack, not bag']);
    expect(['features/cooking/useOwnedDishes.ts', 'components/items/IsletTiers.tsx'].flatMap(wrong)).toHaveLength(2);
    expect(['features/neighbors/CabbageNote.tsx', 'flows/frontierScan.ts', 'catalog/drownedBell.ts'].flatMap(wrong)).toEqual([]);
  });

  it('decide a thing in one place', () => {
    const { certain, likely } = secondAnswers(client);
    refuse(certain);
    advise(likely);
    expect(questionsOf(client.get('records/account/accountRecord.ts')!)).toEqual(['/account-record', '/account-record']);
    for (const { decides, word, files } of OWNERS) {
      expect(files.filter((file) => !word.test(withoutComments(client.get(file) ?? ''))), `${decides}: not decided there any more`).toEqual([]);
    }
    const adding = (file: string, source: string) => Object.values(secondAnswers(new Map([...tidy, [file, source]]))).flat();
    expect(adding('features/cooking/dishMarks.ts', 'export const has = (record) => record.collected_recipes?.items.length;')[0])
      .toContain('decided in records/cooking/collectedRecipes.ts');
    expect(adding('features/furniture-clothing/enough.ts', "import { heldCount } from '@/records/inventory/inventory';\nexport const enough = (item) => item.craft;")).toHaveLength(1);
    expect(adding('features/neighbors/giftLack.ts', 'export const lack = (held, pieces) => (held.known === held.possible ? pieces - held.known : null);')[0]).toContain('(`certainCount`) is decided in records/inventory/inventory.ts');
    expect(adding('features/neighbors/giftLack.ts', 'export const lack = (held, pieces) => { const sure = certainCount(held); return sure === null ? null : pieces - sure; };')).toEqual([]);
    // Started past `runs` it goes on when somebody stops it, by the old name as well, and a second click starts the next one
    for (const place of ['runs', 'services']) {
      expect(adding('flows/cropScan.ts', `import { runWorkbenchTask } from '@/${place}/workbenchTask';`)[0]).toContain('decided in runs/workbenchRun.ts');
    }
    expect(adding('flows/cropScan.ts', "export const read = () => apiGet('/scan-report?report=crop-scan');")).toHaveLength(2);
    // As 「自动制作」 did it before: what is done just before a stop is missed, or done again after a reload, if one does not think of it
    expect(adding('flows/giveGifts.ts', "const run = createWorkbenchRun('gifts', show);\nconst read = reportReader('gifts');")[0]).toContain('comes back to it after a reload is decided in runs/');
    expect(adding('flows/giveGifts.ts', "const run = createChecklistRun({ read: reportReader('gifts'), list });")).toEqual([]);
    expect(adding('flows/mail.ts', "export const send = () => apiPost('/mail', {});")[0]).toContain('to records/ or services/');
    expect(adding('flows/mail.ts', "import { useMail } from '@/records/mail/store';\nexport const send = () => useMail.getState().change({ sent: true });")).toEqual([]);
    expect(adding('records/plans/planSets.ts', 'export const load = (key: string) => apiGet(`/account-record?accountKey=${key}`);')[0])
      .toContain('records/account/accountRecord.ts and records/plans/planSets.ts: both ask the host for /account-record');
    expect(adding('records/umbrellas/umbrellas.ts', "export const load = () => query('get_umbrellas', '/umbrellas');")).toEqual([]);
    expect(adding('records/umbrellas/umbrellas.ts', "export const buy = (id) => command<View>('update_umbrellas', '/umbrellas', { id });")[0]).toContain('createAccountRecordStore');
    expect(adding('records/dishHints/dishHints.ts', 'export const portions = (id, plan) => (plan.maxQuality ? heldForDish(inventory, id).known : 0);')).toHaveLength(1);
    expect(adding('components/shell/QuickPages.tsx', "const QUICK = [{ title: 'quickAssist.cropTileTitle' }, { title: 'handbook.creatures' }, { title: 'redesign.nav.assistShort' }];")[0])
      .toContain('is in components/shell/pages.tsx');
    expect(adding('records/mine/mine.ts', 'export const mine = ({ accounts, accountKey }) => accounts.find((account) => account.is_active)?.key === accountKey;')).toHaveLength(1);
    expect(adding('flows/gardenScan.ts', 'const isNew = !record.accounts.some(({ key }) => key === report.account);')[0]).toContain('(`isKnown`) is decided in records/account/accountRecord.ts');
    expect(adding('records/dishFans/dishFans.ts', 'export const fans = (dish) => neighbors.filter(({ gifts }) => Object.values(gifts).flat().some(({ name }) => name === dish));')).toHaveLength(1);
    // Refused: whoever adds up the numbers himself takes what nobody saw for none, and whoever hears of a change himself shows an older answer over a newer one
    const refusing = (file: string, source: string) => secondAnswers(new Map([...tidy, [file, source]])).certain;
    expect(refusing('records/kinds/kinds.ts', "import type { HostInventory } from '@/records/inventory';\nexport const sum = ({ items }: HostInventory) => Object.values(items).length;")).toHaveLength(1);
    expect(refusing('records/kinds/kinds.ts', "import { heldCount, type Inventory } from '@/records/inventory';\nexport const some = (inventory: Inventory | null) => heldCount(inventory, '1').known > 0;")).toEqual([]);
    expect(refusing('records/catchPlan/catchPlanStore.ts', "import { savedText } from '@/records/device';\nexport const caught = () => new Set(JSON.parse(savedText('obsyc-creature-owned-v1') ?? '[]'));")[0]).toContain('decided in records/marks/oldMarksStore.ts');
    expect(refusing('records/catchPlan/catchPlanStore.ts', "import { creatureHandbook } from '@/catalog/handbookCreatures';\nimport { useMarks } from '@/records/marks/store';\nexport const useCaught = () => useMarks(creatureHandbook);")).toEqual([]);
    expect(refusing('records/wishWatch/wishWatchStore.ts', "watchJournal('account-record-changed', () => void read());")).toHaveLength(1);
    expect(refusing('records/umbrellas/umbrellaStore.ts', "watchJournal('umbrellas-changed', () => void read());")).toEqual([]);
    // Of no account, and sent in the same order all the same. By itself, an answer from before would bring back what was just taken away
    expect(refusing('records/umbrellas/umbrellaStore.ts', "const host = createHostRecord<View>({ name, event, read, show, loadFailed });\nexport const lend = (id) => host.save(() => command<View>('lend_umbrella', '/umbrellas/lend', { id }));")).toEqual([]);
    expect(refusing('records/umbrellas/umbrellaStore.ts', "watchJournal('umbrellas-changed', () => void read());\nexport const lend = (id) => command('lend_umbrella', '/umbrellas/lend', { id });")).toHaveLength(1);
    // It was another player's game, and the page goes back to the one before: what was given is there, and he does not see it
    const gifts = "import { createReportRun, reportReader } from '@/runs';\nconst run = createReportRun<GiftReport>({ instanceId, read: reportReader('gifts') });";
    expect(refusing('flows/giveGifts.ts', `${gifts}\nimport { taskEnded } from '@/records/account/store';\nexport const start = () => run.start({ succeeded: async () => taskEnded({}) });`)[0]).toContain('whose things the pages show after a task');
    expect(refusing('flows/giveGifts.ts', `${gifts}\nexport const start = () => run.start({ succeeded: async ({ lines }) => say(lines) });`)).toEqual([]);
    // Taken for the current account's it is saved there, and is somebody else's
    expect(refusing('flows/cropSync.ts', 'export const save = (report) => (report.account_certain === false ? ask(report.account) : keep(report.account, report.crops));')[0]).toContain('decided in records/album/albumRights.ts');
    expect(refusing('flows/cropSync.ts', "import { cropRights } from '@/records/cropAlbum';\nexport const save = (report) => { const { savesTo } = cropRights(report); return savesTo ? keep(savesTo, report.crops) : ask(report); };")).toEqual([]);
    expect(refusing('records/cropAlbum/cropRights.ts', 'export const cropRights = ({ account, account_certain: certain }: Whose) => ({ savesTo: certain ? account : null });')).toEqual([]);
    // What there is of an ingredient is in one record, with one store that writes it
    expect(refusing('records/cooking/pantryStore.ts', "export const usePantry = createAccountRecordStore<{ inventory: Inventory }>('backpack', 'line');")[0])
      .toContain('records/cooking/pantryStore.ts: both ask the host for the backpack record');
    // Only a word: it may be another account, and then the line is right
    expect(refusing('records/mine/mine.ts', 'export const mine = ({ accounts, accountKey }) => accounts.find((account) => account.is_active)?.key === accountKey;')).toEqual([]);
    // What was given today is asked at 05:00 as well, when the date is another one already
    expect(adding('features/neighbors/today.ts', 'export const today = (now: Date) => (now.getHours() < 6 ? dayBefore(now) : now).toDateString();')[0]).toContain('is decided in catalog/gameClock.ts');
    expect(adding('records/purchases/today.ts', 'export const today = () => new Date(Date.now() + 8 * 3_600_000).toISOString().slice(0, 10);')).toHaveLength(1);
    expect(adding('features/neighbors/today.ts', "import { petitServerDayKey } from '@/catalog/gameClock';\nexport const today = (server) => petitServerDayKey(Date.now(), server);\nexport const seen = (at) => `${at.getHours()}:00`;")).toEqual([]);
    // One page has a listing for sale that the other calls sold
    expect(adding('records/wishlist/openShops.ts', "export const open = (items) => items.filter(({ status }) => !['closed', 'sold_out'].includes(status));")[0]).toContain('is decided in catalog/listing.ts');
    expect(adding('features/furniture-clothing/ShopAge.tsx', "export const age = (item) => Date.now() - Date.parse(item.created_at + '+08:00');")).toHaveLength(1);
    expect(adding('records/wishlist/openShops.ts', "import { isStillOpen } from '@/catalog/listing';\nexport const open = (items) => items.filter(isStillOpen);\nexport const end = { action: 'mark_consignment_sold_out' };")).toEqual([]);
    // On the servers abroad the region stands before it, and eight digits alone are a UID
    expect(adding('features/furniture-clothing/ShopLine.tsx', "export const isCode = (code) => /^[A-Z0-9]{8}$/.test(code);")[0]).toContain('is decided in catalog/starCode.ts');
    expect(adding('features/furniture-clothing/ShopLine.tsx', "import { normalizeVisitStarCode } from '@/catalog/starCode';\nexport const isCode = (code) => !!normalizeVisitStarCode(code);\nexport const isPin = (pin) => /^[0-9]{8}$/.test(pin);")).toEqual([]);
    // As others write them, and nothing is decided there
    for (const [file, honest] of [
      ['features/redeem/codes.ts', "interface View { accounts: { uid: string; is_active: boolean }[] }"],
      ['features/redeem/label.ts', "export const label = (account) => (account.is_active ? ` · ${t('current')}` : '');"],
      ['features/neighbors/Card.tsx', 'const loved = neighbor.gifts.love ?? [];'],
      ['services/statsService.ts', "export const clear = () => apiPost<number>('/harvest-stats/clear');"],
      ['records/stats/stats.ts', "export const watch = (refresh) => watchJournal('harvest-stats-changed', refresh);"],
    ]) expect(adding(file, honest), honest).toEqual([]);
    expect(adding('records/mine/mine.ts', "import { isActive } from '@/records/account';\nexport const mine = ({ accountKey, accounts }) => isActive(accountKey, accounts);")).toEqual([]);
    expect(adding('features/cooking/lastTab.ts', "export const tab = () => localStorage.getItem('tab');")[0]).toContain('goes to records/');
    // The same is advice in a page that came later
    const twoPages = secondAnswers(new Map([...tidy, ...['cooking', 'tasks'].map((page) => [`features/${page}/history.ts`, "import { query } from '@/utils/hostClient';"] as const)]));
    expect([twoPages.certain, twoPages.likely].map((problems) => problems.map((problem) => problem.split(':')[0]))).toEqual([['features/cooking/history.ts'], ['features/tasks/history.ts']]);
    expect(adding('features/cooking/note.ts', '// not localStorage')).toEqual([]);
    // The control of an option keeps nothing either: the option has its place in the queue, and what goes beyond that has one in `records`. What it asks the host is reported
    const control = (source: string) => secondAnswers(new Map([...tidy, ['components/options/LastCastPicker.tsx', source]]));
    expect(control("export const last = () => localStorage.getItem('obsyc-last-cast-v1');").certain[0]).toContain('LastCastPicker.tsx: what is kept on this device goes to records/');
    expect(control("import { savedText } from '@/records/device';\nexport const last = () => savedText('obsyc-last-cast-v1');").certain).toHaveLength(1);
    expect(control("import { apiPost } from '@/services/hostClient';\nexport const forget = () => apiPost('/fishing/last-cast/reset', {});"))
      .toEqual({ certain: [], likely: ['components/options/LastCastPicker.tsx: what the host is asked for goes to records/ or services/'] });
    expect(control("import { useCookingRecordStore } from '@/records/cooking/store';\nexport const Picker = ({ value, onChange }: FieldControlProps) => <RecipeList picked={value} onPick={onChange} />;"))
      .toEqual({ certain: [], likely: [] });
    // Where a picture of the host is to be had, whoever shows it has to say. What else leads there is a question
    expect(adding('components/items/Photo.tsx', "import { getApiBase } from '@/utils/hostClient';\nexport const url = (id) => `${getApiBase()}/background-image?name=${id}`;")).toEqual([]);
    expect(adding('components/items/Photo.tsx', "import { getApiBase, query } from '@/utils/hostClient';")).toHaveLength(1);
    // Under a key of its own a flow finds its last run again also where that one has not started, and the next flow does it once more in its own way
    expect(refusing('flows/giveGifts.ts', "import { saveText } from '@/records/device';\nexport const begin = (session) => saveText('obsyc-gifts-session-v1', session);")[0]).toContain('goes to records/');
    expect(refusing('flows/giveGifts.ts', "const run = createReportRun({ read: reportReader('gifts'), lastKey: 'obsyc-gifts-session-v1' });\nexport const again = () => run.last();")).toEqual([]);
    expect(refusing('features/neighbors/GiftDays.tsx', "import { createDeviceRecord } from '@/records/device';\nconst days = createDeviceRecord('obsyc-gift-days-v1', { read: Number });")).toHaveLength(1);
    expect(refusing('features/neighbors/GiftDays.tsx', "import { useDeviceRecord } from '@/records/device';\nimport { giftPlanOptions } from '@/records/giftPlan/store';\nconst { days } = useDeviceRecord(giftPlanOptions);")).toEqual([]);
    expect(adding('records/lastTab/lastTab.ts', "export const tab = () => localStorage.getItem('tab');")[0]).toContain('createDeviceRecord');
    expect(adding('runs/lastRun.ts', "export const keep = (session) => localStorage.setItem('last', session);")).toHaveLength(1);
    expect(adding('services/routeNotes.ts', "export const keep = () => localStorage.setItem('x', 'y');")).toEqual([]);
    expect(adding('records/lastTab/lastTab.ts', "import { createDeviceRecord } from '@/records/device';\nexport const tab = createDeviceRecord('tab', { read: String });")).toEqual([]);
  });

  it('get to the host by one name', () => {
    advise(byAnotherName(client));
    const adding = (source: string) => byAnotherName(new Map([['services/umbrellaService.ts', source]]));
    expect(adding("import { apiGet } from '@/utils/backendApi';")).toEqual([expect.stringMatching(/^services\/umbrellaService\.ts: .* is utils\/hostClient, not utils\/backendApi\./)]);
    expect(adding("import { command } from './hostClient';")).toHaveLength(1);
    expect(adding("import { apiGet, getApiBase } from '@/utils/hostClient';")).toEqual([]);
  });

  it('stand in a client that goes one way as a whole', () => {
    const found = wrongWay(client);
    expect([...found].filter(([way]) => !(way in NOT_YET)).map(([, says]) => says)).toEqual([]);
    report(Object.keys(NOT_YET).filter((way) => !found.has(way))
      .map((way) => ({ file: 'client/tests/layers.test.ts', problem: `${way} is gone: its line in NOT_YET can go, too` })));
    const adding = (file: string, source: string) => [...wrongWay(new Map([...client, [file, source]])).values()].filter((says) => says.startsWith(`${file} uses `));
    // The next who needs it below the store finds that he cannot have it, or closes a circle that only shows when the program does not start
    const reads = "import { useAppStore } from '@/stores/appStore';\nexport const flowName = () => useAppStore.getState().instances[0]?.name;";
    expect(adding('utils/flowName.ts', reads)).toEqual([expect.stringMatching(/^utils\/flowName\.ts uses stores\/appStore\.ts: .* handed in\. /)]);
    expect(adding('services/flowName.ts', reads)).toEqual([]);
    expect(adding('utils/flowName.ts', "import type { Instance } from '@/types/interface';\nexport const flowName = (instances: readonly Instance[]) => instances[0]?.name;")).toEqual([]);
    // Loaded later it goes round all the same, and a type does not
    expect(adding('utils/snapshot.ts', "export const collect = async () => (await import('@/stores/appStore')).useAppStore.getState().language;")).toHaveLength(1);
    for (const type of ["import type { AppState } from '@/stores/types';", "import { type AppState } from '@/stores/types';", "type AppState = import('@/stores/types').AppState;"]) {
      expect(adding('utils/snapshot.ts', `${type}\nexport const collect = ({ language }: AppState) => language;`), type).toEqual([]);
    }
    expect(adding('notifications/retry.ts', "import { sendExternalNotification } from '@/services/sendExternalNotification';")).toHaveLength(1);
    expect(adding('catalog/seeds.ts', "import { SeedCard } from '@/components/ui/SeedCard';")).toHaveLength(1);
    // A service reads the store, so with this the store loads itself before it is there
    expect(adding('stores/app/soundSlice.ts', "import { obsycService } from '@/services/obsycService';\nexport const setSound = (on: boolean) => obsycService.setSound(on);"))
      .toEqual([expect.stringMatching(/^stores\/app\/soundSlice\.ts uses services\/obsycService\.ts: .*utils\/hostClient/)]);
    expect(adding('stores/app/soundSlice.ts', "import { command } from '@/utils/hostClient';\nexport const setSound = (on: boolean) => command('set_sound', '/sound', { on });")).toEqual([]);
    // What a scan of the backpack waits for stood in a folder of dialogs once: whoever tidied those up stopped every task
    expect(adding('services/soundService.ts', "import { waitForSound } from '@/components/connection/soundCache';\nexport const play = () => waitForSound();")).toHaveLength(1);
    expect(adding('services/soundService.ts', "import { waitForSound } from './soundCache';\nimport { useAppStore } from '@/stores/appStore';\nimport { createReportRun } from '@/runs';")).toEqual([]);
  });

  it('have a page to open for everything in them', () => {
    expect(unopened(client)).toEqual([]);
    const adding = (files: Record<string, string>) => unopened(new Map([...client, ...Object.entries(files)]));
    // A page that nobody can open is work that no player ever sees
    expect(adding({ 'features/photos/PhotosPage.tsx': '' })).toHaveLength(1);
    // What two files of a page share may be a type alone
    const page = 'features/creatures/CreaturePage.tsx';
    expect(adding({ 'features/creatures/types.ts': 'export interface Marks { id: string }', [page]: `import type { Marks } from './types';\n${client.get(page)}` })).toEqual([]);
    // Whoever opens one to players does right, and need not know of our list
    const loaded = loadedBy(client, ['main.tsx']);
    report(Object.keys(HELD_BACK).filter((file) => !client.has(file) || loaded.has(file))
      .map((file) => ({ file: `client/src/${file}`, problem: `${file} is no longer held back: its line in HELD_BACK of client/tests/layers.test.ts can go` })));
  });

  it('do not reach a higher layer, or another page, through another module', () => {
    expect(detours(client)).toEqual([]);
    expect(betweenPages(client)).toEqual([]);
  });

  it('cut records into modules with an opening each', () => {
    const { loose, past, round } = modules(client);
    refuse(loose);
    refuse(past);
    expect(round, 'modules of records/ that lean on each other: what both need belongs below them').toEqual([]);
    const made = (files: Record<string, string>) => modules(new Map(Object.entries(files)));
    expect(made({ 'records/a/index.ts': "export { x } from './x';", 'records/a/x.ts': '', 'records/a/xStore.ts': '', 'features/p/P.tsx': "import { x } from '@/records/a/x';" }).past).toHaveLength(1);
    expect(made({ 'records/a/index.ts': '', 'records/a/store.ts': '', 'features/p/P.tsx': "import { x } from '@/records/a';\nimport { y } from '@/records/a/store';" }).past).toEqual([]);
    expect(made({ 'records/a/index.ts': "import type { Y } from '@/records/b';", 'records/b/index.ts': "import type { X } from '@/records/a';" }).round).toEqual(['a', 'b']);
    // Beside the folders it would lean on a, and a on it, and nobody would see it go round
    const seeds = "import { x } from '@/records/a';\nexport const seeds = (held: number) => held > x;";
    expect(made({ 'records/a/index.ts': '', 'records/seeds.ts': seeds }).loose).toEqual([expect.stringMatching(/^records\/seeds\.ts: .* records\/a\/;/)]);
    expect(made({ 'records/a/index.ts': '', 'records/seeds/index.ts': seeds }).loose).toEqual([]);
  });

  it('let whoever works something out ask what is recorded', () => {
    refuse(modules(client).upward);
    const facts = factsOf(client);
    for (const known of ['account', 'device', 'reading', 'inventory']) expect(facts, 'not found any more: then nothing is looked at here').toContain(known);
    for (const [from, to] of Object.entries(RESTS_ON)) {
      expect([...client].some(([file, source]) => recordOf(file) === from && importsOf(file, atRunTime(source)).some((module) => recordOf(`${module}/`) === to)), `${from} rests on ${to} no more: its line can go`).toBe(true);
    }
    // Not among the files there are: the first of these may be one of them one day
    const kept = (name: string) => [`records/${name}/${name}Store.ts`, `export const useIt = createAccountRecordStore<Row>('${name}', 'line');`] as const;
    const made = (files: Record<string, string>) => modules(new Map([
      ...['cooking', 'giftPlan', 'inventory', 'neighbors', 'recipeStatus', 'wishlist'].map((name) => [`records/${name}/index.ts`, ''] as const),
      ...['cooking', 'inventory', 'neighbors', 'wishlist'].map(kept), ...Object.entries(files),
    ]));
    const downward = { 'records/recipeStatus/giftDishes.ts': "import { foundState } from '@/records/neighbors';" };
    const upward = { 'records/neighbors/giftIdeas.ts': "import { dishesFromStock } from '@/records/recipeStatus';" };
    expect(made(downward)).toMatchObject({ upward: [], round: [] });
    // This one alone goes round nowhere. Let in, it is found only when somebody writes the one above, who does nothing wrong and is refused
    expect(made(upward)).toMatchObject({ upward: [expect.stringMatching(/^records\/neighbors\/giftIdeas\.ts uses records\/recipeStatus, /)], round: [] });
    expect(made({ ...upward, ...downward }).round).toEqual(['neighbors', 'recipeStatus']);
    // The same idea in a module above both, or with the dishes handed in
    expect(made({ 'records/giftPlan/giftIdeas.ts': `${Object.values(upward)[0]}\n${Object.values(downward)[0]}` })).toMatchObject({ upward: [], round: [] });
    expect(made({ 'records/neighbors/giftIdeas.ts': 'export const ideas = (found: FoundGifts, dishes: Iterable<string>) => [...dishes].filter((dish) => !(dish in found));' }).upward).toEqual([]);
    // What the stock is enough for stood beside what is recorded of the dishes once, and the button that ticks a dish brought the backpack along
    const enough = "import { heldForDish, type Inventory } from '@/records/inventory';\nexport const enough = (inventory: Inventory, ids: string[]) => ids.every((id) => heldForDish(inventory, id).known > 0);";
    expect(made({ 'records/cooking/enough.ts': enough }).upward).toEqual([expect.stringMatching(/^records\/cooking\/enough\.ts asks records\/inventory: .* records\/recipeStatus /)]);
    expect(made({ 'records/recipeStatus/enough.ts': enough }).upward).toEqual([]);
    expect(made({ 'records/wishlist/enough.ts': "import type { HeldCount } from '@/records/inventory';\nexport const enough = (held: HeldCount, count: number) => held.known >= count;" }))
      .toMatchObject({ upward: [], round: [] });
    // A record of the host that this test has never heard of is one from the day it is there: nobody has to think of it
    const [garden, store] = kept('garden');
    const ripe = "import { dishesFromStock } from '@/records/recipeStatus';\nexport const ripeFor = (beds: string[]) => beds.filter((bed) => dishesFromStock.has(bed));";
    expect(made({ [garden]: store, 'records/garden/ripeFor.ts': ripe }).upward).toEqual([expect.stringMatching(/^records\/garden\/ripeFor\.ts uses records\/recipeStatus, /)]);
    expect(made({ [garden]: store, 'records/garden/ripeFor.ts': enough }).upward).toEqual([expect.stringMatching(/^records\/garden\/ripeFor\.ts asks records\/inventory: /)]);
    expect(made({ [garden]: store, 'records/gardenPlan/ripeFor.ts': `${ripe}\nimport { useIt } from '@/records/garden/store';` }).upward).toEqual([]);
    // What all of them rest on asks none of them, and none of its own kind
    expect(made({ 'records/account/shown.ts': "import { heldCount } from '@/records/inventory';" }).upward).toHaveLength(1);
    expect(made({ 'records/device/index.ts': '', 'records/reading/last.ts': "import { savedText } from '@/records/device';" }).upward).toHaveLength(1);
  });

  it('show the things of one account side by side', () => {
    refuse(ownAccounts(client));
    const adding = (file: string, source: string) => ownAccounts(new Map([[file, source]]));
    const garden = "createAccountRecordStore<Garden>('garden', 'line')";
    expect(adding('records/garden/gardenStore.ts', `const chosen = new Map();\nconst newStore = () => ${garden};`)).toHaveLength(1);
    expect(adding('records/garden/gardenStore.ts', `export const useGarden = ${garden};`)).toEqual([]);
    const [own, shown] = ['const [account, setAccount] = useState(mine);\nuseEffect(() => { void useGarden.getState().read(account).then(setGarden); }, [account]);',
      'const garden = useGarden((state) => state.record);\nconst choice = useAccountChoice(garden?.accounts);'];
    expect([own, shown].map((source) => adding('features/garden/GardenPage.tsx', source).length)).toEqual([1, 0]);
    // A flow works for the account that was in the game, whoever is shown, and looks at what was there before
    expect(adding('flows/gardenScan.ts', 'const before = await useGarden.getState().read(report.account);')).toEqual([]);
    // Whose they are nobody decides from outside
    expect([...client].filter(([file, source]) => /\buseAccounts\b/.test(source) && !file.startsWith('records/account/')).map(([file]) => file)).toEqual([]);
  });

  it('go by a record only as long as it is known', () => {
    refuse(byWhatWasRead(client));
    const flow = (source: string) => byWhatWasRead(new Map([['flows/waterGarden.ts', source]]));
    expect(flow('const dry = driest(lastRead(useGarden.getState())?.beds ?? {});')).toHaveLength(1);
    for (const honest of ['const { record } = useGarden.getState();\nif (record) water(driest(record.beds));', 'water(driest((await useGarden.getState().read(null)).beds)); // not lastRead']) expect(flow(honest)).toEqual([]);
    // Past the name that says what it is, nobody sees that it is old
    const again = (source: string) => secondAnswers(new Map([...tidy, ['features/garden/GardenPage.tsx', source]])).certain;
    expect(again('const beds = useGarden((state) => state.told?.beds);')[0]).toContain('`lastRead`');
    expect(again('const { error, ...state } = useGarden();\nconst beds = lastRead(state)?.beds;')).toEqual([]);
  });

  it('say of a record that is not known what is said of all of them', () => {
    refuse(ownWords(client));
    const page = (source: string) => ownWords(new Map([
      ['records/garden/gardenStore.ts', "export const useGarden = createAccountRecordStore<Garden>('garden', 'line');"], ['features/garden/GardenPage.tsx', source]]));
    // The player reads `API GET /account-record?record=garden failed (500)`, and not whether it is the garden or the wishes beside it
    for (const own of ["const { error, ...state } = useGarden();\nconst line = error && t('garden.loadFailed', { error });", 'const why = useGarden((state) => state.error ?? state.unsaved);',
      'const why = useGarden(({ unsaved }) => unsaved);']) expect(page(own), own).toEqual([expect.stringMatching(/^features\/garden\/GardenPage\.tsx: .*`useRecordNotice`/)]);
    expect(page('const notice = useRecordNotice(useGarden);\nconst beds = useGarden(lastRead)?.beds;')).toEqual([]);
    // Of a task the page that runs it says itself why it failed
    expect(page('const { error } = useGardenRun();\nconst garden = useGarden((state) => state.record);')).toEqual([]);
  });

  it('leave to the pages what only they need, when the workspace starts', () => {
    refuse(heavyAtTheStart(client));
    const made = (app: string, files: Record<string, string> = {}) => heavyAtTheStart(new Map(Object.entries({
      'App.tsx': "import { TaskList } from '@/features/tasks/TaskList';", 'features/tasks/TaskList.tsx': app, 'records/cookingOption/index.ts': '',
      'records/cookingPlan/index.ts': "import { ingredientsFor } from '@/records/recipeStatus';\nimport { heldForDish } from '@/records/inventory';",
      'records/recipeStatus/index.ts': '', 'records/inventory/index.ts': "export const useBackpack = createAccountRecordStore<Backpack>('backpack', 'message');",
      'records/marks/store.ts': "import { savedText } from '@/records/device';\nexport const useMarks = createAccountRecordStore<Marks>('marks', 'line');", 'records/device/index.ts': '', ...files,
    })));
    expect(made("import { cookingOptionKind } from '@/records/cookingPlan';")).toEqual([expect.stringMatching(/^features\/tasks\/TaskList\.tsx uses records\/cookingPlan\/index\.ts: .* records\/cookingPlan, records\/recipeStatus\. /)]);
    // The small one, one that only says what is recorded, a type, and what comes with the page that needs it
    expect(made("import { cookingOptionKind } from '@/records/cookingOption';\nimport { marked } from '@/records/marks/store';")).toEqual([]);
    expect(made("import type { AutoCookPlan } from '@/records/cookingPlan';\nconst Editor = lazy(() => import('@/records/cookingPlan'));")).toEqual([]);
    // What the store brings along is there already, whoever asks it
    expect(made("import { useBirthdays } from '@/flows/birthdays';", {
      'flows/birthdays.ts': "import { useAppStore } from '@/stores/appStore';\nimport { useBirthdayDays } from '@/records/birthdays/store';", 'records/birthdays/store.ts': '',
      'stores/appStore.ts': "import { appliesHere } from '@/tasks';", 'tasks/index.ts': "import { cookingOptionKind } from '@/records/cookingOption';",
    })).toEqual([]);
    // A reminder that says a name when it goes off, which most players never set: at once every player waits for it, by itself nobody does
    const reminding = (source: string) => made("import { useBirthdays } from '@/flows/birthdays';", { 'flows/birthdays.ts': source, 'catalog/itemNames.ts': '' });
    expect(reminding("import { gameItemName } from '@/catalog/itemNames';\nconst say = (gift) => gameItemName(gift, language);")).toEqual([expect.stringMatching(/^flows\/birthdays\.ts uses catalog\/itemNames\.ts: .* before any page is opened/)]);
    expect(reminding("const say = async (gift) => (await import('@/catalog/itemNames')).gameItemName(gift, language);")).toEqual([]);
  });

  it('run a task without knowing whose record it is about', () => {
    refuse(recordsInRuns(client));
    const made = (source: string) => recordsInRuns(new Map([['runs/scanRun.ts', source]]));
    expect(made("import { loadBackpack } from '@/records/inventory/store';\nconst ended = () => loadBackpack();")).toHaveLength(1);
    // Whose a reading is, what became of it, and that this account is shown, is the same for every scan
    expect(made("import { taskEnded } from '@/records/account/store';\nimport type { Kept } from '@/records/reading';\nimport { saveText } from '@/records/device';\nconst ended = (kept: Kept) => kept.outcome === 'saved' && taskEnded(kept);")).toEqual([]);
  });

  it('ask a folder that is one module by its one opening', () => {
    refuse(pastOpening(client));
    for (const folder of ONE_MODULE) expect(client.has(`${folder}index.ts`), folder).toBe(true);
    const past = (file: string, source: string) => pastOpening(new Map([['runs/index.ts', "export { createScanRun } from './scanRun';"], ['runs/scanRun.ts', ''], ['tasks/index.ts', ''], ['tasks/scope.ts', ''], [file, source]]));
    expect(past('flows/crops.ts', "import { createScanRun } from '@/runs';")).toEqual([]);
    expect(past('flows/crops.ts', "import { createScanRun } from '@/runs/scanRun';")).toEqual(['flows/crops.ts uses runs/scanRun.ts: ask runs/ for it, by its index.ts']);
    // Those of others who import it by its old name are not told to change that; whoever works in the layers goes the way of the others there
    const passedOn = "/** Moved */\nexport { createScanRun } from '@/runs/scanRun';";
    expect([past('services/scanRun.ts', passedOn), past('flows/scanRun.ts', passedOn)].map(({ length }) => length)).toEqual([0, 1]);
    expect(past('stores/app/flows.ts', "import { isTaskCompatible } from '@/tasks/scope';")).toEqual(['stores/app/flows.ts uses tasks/scope.ts: ask tasks/ for it, by its index.ts']);
    expect(past('stores/app/flows.ts', "import { isTaskCompatible } from '@/tasks';")).toEqual([]);
    // What one of the searches finds is not the answer yet: the others may have a better one, so two pages would show two layouts for the same flowers
    const plant = (source: string) => pastOpening(new Map([['catalog/flowerLayout/index.ts', "export { solveFlowerPlan } from './flowerSolver';"],
      ['catalog/flowerLayout/flowerFromScratch.ts', ''], ['features/flowers/Bed.tsx', source]]));
    expect(plant("import { solveFlowerPlan } from '@/catalog/flowerLayout';")).toEqual([]);
    expect(plant("import { solveMultiRecipeFlowerLayout } from '@/catalog/flowerLayout/flowerFromScratch';")).toEqual([expect.stringContaining('ask catalog/flowerLayout/ for it')]);
  });

  it('keep item data free of state', () => {
    expect(stateInCatalog(client)).toEqual([]);
    // `utils` is open to it, but not the calls to the host, which lie there for `records`
    const asking = "import { query } from '@/utils/hostClient';";
    expect(stateInCatalog(new Map([...client, ['catalog/a.ts', asking]]))).toContain('catalog/a.ts -> utils/hostClient.ts uses @tauri-apps/api/core');
  });

  it('keep apart what calculates in records and what reads and saves', () => {
    expect(stateInCalculations(client)).toEqual([]);
    const adding = (source: string, file = 'records/dishHints/dishHints.ts') => stateInCalculations(new Map([...client, [file, source]]));
    // Handed in, however it is written: a value, a question to ask, the shape of a record
    for (const honest of [
      "import type { Wishes } from '@/records/wishlist';\nexport const wanted = (wishes: Wishes) => Object.keys(wishes).length;",
      "import { heldCount, type Inventory } from '@/records/inventory';\nexport const enough = (inventory: Inventory | null, held = (id: string) => heldCount(inventory, id)) => held('1').known > 0;",
      "import i18n from '@/i18n';\nexport const title = (count: number) => i18n.t('common.save', { count });",
    ]) expect(adding(honest), honest).toEqual([]);
    // Whoever looks at the record of the moment gives another answer once the account changes, and nobody who asked hears of it
    expect(adding("import { useBackpack } from '@/records/inventory/store';\nexport const enough = () => useBackpack.getState().record !== null;")[0])
      .toMatch(/^records\/dishHints\/dishHints\.ts -> records\/inventory\/store\.ts\. A file of records\/ .* only calculates/);
    expect(adding("import { loadBackpack } from '@/records/inventory/store';")).toHaveLength(1);
    expect(adding("import { query } from '@/utils/hostClient';")[0]).toContain('only calculates');
    expect(adding("export const last = () => sessionStorage.getItem('dish');")[0]).toContain('uses sessionStorage');
    expect(adding("import { create } from 'zustand';\nexport const useHints = create(() => ({}));")[0]).toContain('uses zustand');
    expect(adding("import { create } from 'zustand';\nexport const useHints = create(() => ({}));", 'records/dishHints/dishHintsStore.ts')).toEqual([]);
  });

  it('keep item data the same for everybody', () => {
    advise(personal(client));
    const adding = (source: string) => personal(new Map([['catalog/a.ts', source]]));
    expect(adding('export const missing = (kind: string, collected: ReadonlySet<string>) => [];')[0]).toContain('goes to records/');
    expect(adding('export function enough({ stock, recipe }: { stock?: Stock; recipe: Recipe }) {}')).toHaveLength(1);
    expect(adding('export const ripe = (planted: ReadonlyMap<string, Date>) => [];')).toHaveLength(1);
    expect(adding('export interface Score { planted: number }')).toEqual([]);
    expect(adding("// owned: by the player\nexport const birdHandbook = { marksKey: 'obsyc-bird-owned-v1' };")).toEqual([]);
    expect(adding("export const LISTS = { shop: 'shop_items', wanted: 'wanted_items' };")).toEqual([]);
  });

  it('notices the usual mistakes', () => {
    expect(importsOf('records/a.ts', "import { A } from '@/catalog/x';\nconst b = await import('../features/living/B');"))
      .toEqual(['catalog/x', 'features/living/B']);
    expect(problem('catalog/a.ts', 'records/b')).toBeTruthy();
    expect(problem('catalog/a.ts', 'components/ui/Modal')).toBeTruthy();
    expect(problem('components/items/A.tsx', 'features/living/B')).toBeTruthy();
    expect(problem('features/living/A.tsx', 'features/cooking/B')).toBeTruthy();
    expect(problem('records/a.ts', 'features/tasks/TaskList')).toBeTruthy();
    expect(problem('records/a.ts', 'runs/index')).toBeTruthy();
    expect(problem('records/a.ts', 'services/aggregatorService')).toBeTruthy();
    expect(problem('records/a.ts', 'utils/hostClient')).toBeNull();
    expect(problem('catalog/a.ts', 'services/aggregatorService')).toBeTruthy();
    expect(problem('records/a.ts', 'flows/b')).toBeTruthy();
    expect(problem('runs/a.ts', 'features/cooking/B')).toBeTruthy();
    expect(problem('runs/a.ts', 'components/items/B')).toBeTruthy();
    expect(problem('runs/a.ts', 'features/tasks/TaskList')).toBeTruthy();
    expect(problem('runs/a.ts', 'flows/b')).toBeTruthy();
    expect(problem('runs/a.ts', 'records/b')).toBeNull();
    expect(problem('runs/a.ts', 'services/obsycService')).toBeNull();
    expect(problem('runs/a.ts', 'services/callbackCache')).toBeNull();
    expect(problem('runs/a.ts', 'components/ui/Modal')).toBeTruthy();
    expect(problem('runs/a.ts', 'tasks/index')).toBeNull();
    expect(problem('records/a.ts', 'tasks/index')).toBeTruthy();
    expect(problem('tasks/a.ts', 'runs/index')).toBeTruthy();
    expect(problem('tasks/a.ts', 'components/ui/Modal')).toBeTruthy();
    expect(problem('tasks/a.ts', 'records/cookingOption/index')).toBeNull();
    expect(problem('flows/a.ts', 'components/items/B')).toBeTruthy();
    expect(problem('flows/a.ts', 'features/tasks/TaskList')).toBeTruthy();
    expect(problem('flows/a.ts', 'runs/index')).toBeNull();
    expect(problem('flows/a.ts', 'services/shopOffersService')).toBeNull();
    expect(problem('flows/a.ts', 'records/b')).toBeNull();
    expect(problem('components/items/A.tsx', 'flows/b')).toBeNull();
    expect(problem('components/items/A.tsx', 'runs/index')).toBeNull();
    // A control shows a dish by its card. The card of a dish knows of no option
    expect(problem('components/options/A.tsx', 'components/items/B')).toBeNull();
    expect(problem('components/items/A.tsx', 'components/options/B')).toBeTruthy();
    expect(problem('features/settings/A.tsx', 'components/options/B')).toBeNull();
    expect(problem('components/options/A.tsx', 'features/settings/B')).toBeTruthy();
    expect(problem('features/living/A.tsx', 'components/items/B')).toBeNull();
    expect(problem('components/items/A.tsx', 'components/ui/Modal')).toBeNull();
    expect(problem('components/ui/A.tsx', 'components/items/B')).toBeTruthy();
    expect(problem('components/ui/A.tsx', 'runs/index')).toBeTruthy();
    expect(problem('components/ui/A.tsx', 'stores/appStore')).toBeNull();
  });

  it('notices a detour, whichever way it is imported', () => {
    const through = (line: string) => detours(new Map([
      ['records/a.ts', "import { b } from '@/utils/b';"], ['utils/b.ts', line], ['components/items/index.ts', ''], ['features/living/C.tsx', ''],
      ['runs/index.ts', ''], ['flows/album.ts', "import { createScanRun } from '@/runs';"], ['stores/configFile.ts', ''], ['services/aggregatorService.ts', ''],
      ['services/routeStudioService.ts', "import { createWorkbenchRun } from '@/runs';"],
    ]));
    expect(through("import { C } from '@/features/living/C';")).toEqual(['records/a.ts -> utils/b.ts -> features/living/C.tsx']);
    expect(through("import { startAlbum } from '@/flows/album';")).toEqual(['records/a.ts -> utils/b.ts -> flows/album.ts']);
    expect(through("import { createScanRun } from '@/runs';")).toEqual(['records/a.ts -> utils/b.ts -> runs/index.ts']);
    // By way of a service of the program, too. That one itself is no harm, but the network is
    expect(through("import { runRoute } from '@/services/routeStudioService';")).toEqual(['records/a.ts -> utils/b.ts -> services/routeStudioService.ts -> runs/index.ts']);
    expect(through("import { loadConfig } from '@/stores/configFile';")).toEqual([]);
    expect(through("import { aggregatorFetch } from '@/services/aggregatorService';")).toEqual(['records/a.ts -> utils/b.ts -> services/aggregatorService.ts']);
    expect(through("export * from '../features/living/C';")).toHaveLength(1);
    expect(through("const load = () => import('@/features/living/C');")).toHaveLength(1);
    expect(through("import '@/components/items';")).toHaveLength(1);
    expect(through("import type { Props } from '@/features/living/C';")).toEqual([]);
  });

  it('notices a page that gets to another one through a file outside, and says the shortest way', () => {
    const through = (files: Record<string, string>) => betweenPages(new Map(Object.entries({
      'features/cooking/Stove.tsx': "import { b } from '@/utils/b';", 'utils/b.ts': '', 'utils/c.ts': '',
      'features/neighbors/Gifts.tsx': '', 'features/neighbors/NeighborPage.tsx': '', 'components/shell/pages.tsx': "import '@/features/neighbors/NeighborPage';", ...files,
    })));
    // Whoever changes or takes out the neighbors' page breaks the stove's, and nothing in either folder says so
    expect(through({ 'utils/b.ts': "export { gifts } from '@/features/neighbors/Gifts';" })).toEqual(['features/cooking/Stove.tsx -> utils/b.ts -> features/neighbors/Gifts.tsx']);
    expect(through({ 'utils/b.ts': "import './c';\nconst load = () => import('./d');", 'utils/c.ts': "import '@/features/neighbors/Gifts';", 'utils/d.ts': "import './c';" }))
      .toEqual(['features/cooking/Stove.tsx -> utils/b.ts -> utils/c.ts -> features/neighbors/Gifts.tsx']);
    // Two pages may use the same file, name each other's types there, and have the shell open the other one
    expect(through({ 'utils/b.ts': "import type { Props } from '@/features/neighbors/Gifts';", 'features/neighbors/Gifts.tsx': "import { b } from '@/utils/b';" })).toEqual([]);
    expect(through({ 'utils/b.ts': "import { openPage } from '@/components/shell/pages';" })).toEqual([]);
    // Shown above one's own page it comes from the shell as well. A file with it anywhere else would be the next way round
    const dialog = "const Gifts = () => import('@/features/neighbors/Gifts');";
    expect(through({ 'utils/b.ts': "import { Gifts } from '@/components/shell/dialogs';", 'components/shell/dialogs.tsx': dialog })).toEqual([]);
    expect(through({ 'utils/b.ts': "import { Gifts } from '@/components/giftDialog';", 'components/giftDialog.tsx': dialog })).toHaveLength(1);
  });

  it('notices state in item data, also in what it loads', () => {
    const using = (catalog: string, util = '') => stateInCatalog(new Map([
      ['catalog/a.ts', catalog], ['utils/b.ts', util], ['stores/appStore.ts', ''], ['services/c.ts', ''], ['i18n/index.ts', 'localStorage'],
    ]));
    expect(using("export const owned = () => localStorage.getItem('key');")).toEqual(['catalog/a.ts uses localStorage']);
    expect(using("import { useState } from 'react';")).toEqual(['catalog/a.ts uses react']);
    expect(using("import { create } from 'zustand';")).toHaveLength(1);
    expect(using("import { useAppStore } from '@/stores/appStore';")).toEqual(['catalog/a.ts -> stores/appStore.ts']);
    expect(using("import { b } from '@/utils/b';", 'export const b = sessionStorage;')).toEqual(['catalog/a.ts -> utils/b.ts uses sessionStorage']);
    expect(using("import { b } from '@/utils/b';", "export { c } from '../services/c';")).toEqual(['catalog/a.ts -> utils/b.ts -> services/c.ts']);
    expect(using("import { b } from '@/utils/b';", "export const b = () => fetch('/api');")).toEqual(['catalog/a.ts -> utils/b.ts uses fetch']);
    expect(using("import type { Stock } from '@/utils/b';\nimport i18n from '@/i18n'; // not localStorage", 'localStorage')).toEqual([]);
    expect(using("export const seat = { en: 'Window seat', path: Array.from('window') };")).toEqual([]);
  });
});
