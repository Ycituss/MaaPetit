import { win32 } from 'node:path';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { getScreenshotFolders, parseScreenshotTime, protectedScreenshotDirs } from '@/services/screenshotAlbum';
import {
  exportLocalPhotos, loadPhotoPreviewUrl, loadSavedPhotoAlbumPrefs, openExportDirectory,
  savePhotoAlbumPref, scanScreenshotAlbum,
} from '@/services/photoAlbumService';
import { formatPhotoDateOnly, isForbiddenExportTarget, sortPhotoEntries } from '@/utils/photoAlbum';
import { migrateAutoCookTask } from '@/tasks/autoCookMigration';
import { defaultScreenshotFolders } from '@/utils/screenshotFolder';
import type { SelectedTask } from '@/types/interface';

const fs = vi.hoisted(() => ({
  exists: vi.fn(), readDir: vi.fn(), readFile: vi.fn(), stat: vi.fn(), mkdir: vi.fn(),
  writeFile: vi.fn(), remove: vi.fn(),
}));
const invoke = vi.hoisted(() => vi.fn());
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('@tauri-apps/plugin-fs', () => fs);
vi.mock('@tauri-apps/api/path', () => ({ homeDir: async () => 'C:\\User', resolve: win32.resolve }));
vi.mock('@/utils/paths', () => ({ isTauri: () => true, getDataPath: async () => 'C:\\Data', openDirectory: vi.fn() }));

const labels = { cook: 'Cook', coastal: 'Coast', pond: 'Pond', sixPonds: 'Six ponds', custom: 'Custom', default: 'Default', legacy: 'Legacy' };
const directory = win32.resolve('C:/Data', defaultScreenshotFolders.fishing);
const capture = '20261203-235959-123456-1234abcd.PNG';
const file = (name: string) => ({ name, isFile: true });
const jpeg = new Uint8Array([255, 216, 255, 222]);
const options = {
  uid: null, uidDir: directory, sourceDir: 'D:\\Games\\Planet', outputDir: 'D:\\Export',
  incremental: true, createUidSubfolder: true, quality: 'compressed' as const,
};

function fishingTask(id: string, path: string, enabled = true): SelectedTask {
  const prefix = id === 'pond' ? 'InlandLakeFishing' : 'CoastalFishing';
  return {
    id, taskName: id === 'pond' ? 'fishing_inland_lake' : 'fishing_coastal', enabled: true, expanded: false,
    optionValues: {
      [prefix + '_RadiantScreenshotDir']: { type: 'input', values: { directory: path } },
      [prefix + '_AutoRadiantScreenshot']: { type: 'switch', value: enabled },
    },
  };
}

beforeEach(() => {
  vi.resetAllMocks();
  fs.exists.mockResolvedValue(false);
  invoke.mockResolvedValue(true);
  fs.readDir.mockResolvedValue([file(capture)]);
  fs.stat.mockResolvedValue({ mtime: new Date(2026, 11, 4) });
  fs.readFile.mockResolvedValue(jpeg);
  vi.stubGlobal('createImageBitmap', vi.fn().mockResolvedValue({ close: vi.fn() }));
});
afterEach(() => vi.unstubAllGlobals());

it('follows the preferred task across edits, prioritizes enabled captures, and merges duplicate paths', async () => {
  const selectedTasks = [fishingTask('coast', 'fish', false), fishingTask('pond', 'C:/DATA/Fish')];
  const first = await getScreenshotFolders('fishing', { selectedTasks }, '', '', labels);
  expect(first.options).toHaveLength(3);
  expect(fs.readDir).toHaveBeenCalledTimes(3);
  expect(first.active).toMatchObject({ key: 'task:pond', labels: ['Coast', 'Pond'] });
  selectedTasks[1] = fishingTask('pond', '~/new');
  const next = await getScreenshotFolders('fishing', { selectedTasks }, first.active.key, 'D:\\other', labels);
  expect(next.active.path).toBe('C:\\User\\new');
  expect(next.options).toHaveLength(5);
  selectedTasks.pop();
  expect((await getScreenshotFolders('fishing', { selectedTasks }, first.active.key, '', labels)).active.path).toBe('C:\\Data\\fish');
  expect((await getScreenshotFolders('fishing', null, first.active.key, '', labels)).active.path).toBe(directory);
  expect((await getScreenshotFolders('fishing', null, 'custom', 'D:\\other', labels)).active.path).toBe('D:\\other');
  expect(fs.mkdir).not.toHaveBeenCalled();
});

it('discovers and protects custom six-pond screenshot folders alongside ordinary pond captures', async () => {
  const six: SelectedTask = {
    id: 'six', taskName: 'six_fishing', enabled: true, expanded: false,
    optionValues: {
      SixFishing_RadiantScreenshotDir: { type: 'input', values: { directory: 'six' } },
      SixFishing_AutoRadiantScreenshot: { type: 'switch', value: true },
    },
  };
  const instance = { selectedTasks: [fishingTask('pond', 'pond', false), six] };
  const { active } = await getScreenshotFolders('fishing', instance, '', '', labels);
  expect(active).toMatchObject({ key: 'task:six', path: 'C:\\Data\\six', labels: ['Six ponds'] });
  expect(await protectedScreenshotDirs([instance], [])).toContain('C:\\Data\\six');
});

it('retains the Miracle Feast directory and switch when an older cooking task is migrated', async () => {
  const cook: SelectedTask = {
    id: 'a', taskName: 'auto_cook', enabled: true, expanded: false,
    optionValues: {
      AutoCook_MiracleFeastScreenshotDir: { type: 'input', values: { directory: 'Recipes' } },
    },
  };
  const legacy: SelectedTask = {
    id: 'b', taskName: 'auto_cook_next', enabled: true, expanded: false,
    optionValues: {
      AutoCookNext_MiracleFeastScreenshot: { type: 'switch', value: true },
      AutoCookNext_MiracleFeastScreenshotDir: { type: 'input', values: { directory: 'D:\\Meals' } },
    },
  };
  const instance = { selectedTasks: [fishingTask('coast', 'C:\\Fish'), cook, migrateAutoCookTask(legacy)] };
  const { active, options } = await getScreenshotFolders('feast', instance, '', '', labels);
  expect(active).toMatchObject({ key: 'task:b', path: 'D:\\Meals' });
  expect(options.map((item) => item.path)).toEqual(expect.arrayContaining([
    'C:\\Data\\Recipes', 'D:\\Meals', 'C:\\Data\\config\\cooking_screenshots\\miracle_feast',
    'C:\\Data\\screenshots\\cooking\\miracle_feast',
  ]));
  expect((await getScreenshotFolders('fishing', instance, '', '', labels)).active.path).toBe('C:\\Fish');
  expect((await getScreenshotFolders('feast', null, '', '', labels)).active.path)
    .toBe(win32.resolve('C:/Data', defaultScreenshotFolders.feast));
});

it.each([
  ['fishing', 'config/fishing_screenshots', 'screenshots/fishing'],
  ['feast', 'config/cooking_screenshots/miracle_feast', 'screenshots/cooking/miracle_feast'],
] as const)('discovers both %s paths and hides empty or missing folders on each scan', async (source, oldDir, newDir) => {
  const oldPath = win32.resolve('C:/Data', oldDir);
  const newPath = win32.resolve('C:/Data', newDir);
  const populated = new Set([oldPath]);
  fs.readDir.mockImplementation(async (path) => {
    if (path === 'D:\\missing') throw new Error('ENOENT');
    return populated.has(path) ? [file('photo.WebP')] : [];
  });
  const scan = () => getScreenshotFolders(source, null, 'custom', 'D:\\missing', labels);
  expect((await scan()).options.map((item) => item.path)).toEqual([oldPath]);
  populated.add(newPath);
  const both = await scan();
  expect(both.options).toHaveLength(2);
  expect(both.active.path).toBe(win32.resolve('C:/Data', defaultScreenshotFolders[source]));
  populated.delete(oldPath);
  expect((await scan()).active.path).toBe(newPath);
  populated.clear();
  expect((await scan()).options).toEqual([]);
  expect(await protectedScreenshotDirs([], [])).toEqual(expect.arrayContaining([oldPath, newPath]));
  expect(fs.mkdir).not.toHaveBeenCalled();
  expect(fs.stat).not.toHaveBeenCalled();
});

it('skips unavailable tasks and restores a preferred task when its first image arrives', async () => {
  const instance = { selectedTasks: [fishingTask('coast', 'A'), fishingTask('pond', 'B', false)] };
  const scan = () => getScreenshotFolders('fishing', instance, 'task:coast', 'D:/denied', labels);
  fs.readDir.mockImplementation(async (path) => {
    if (path === 'D:\\denied') throw new Error('access denied');
    if (path === 'C:\\Data\\B') return [file('b.jpg')];
    return [file('log.txt'), { ...file('link.png'), isSymlink: true }];
  });
  const first = await scan();
  expect(first.hasPreference).toBe(true);
  expect(first.options.map((item) => item.key)).toEqual(['task:pond']);
  expect(first.active.key).toBe('task:pond');
  fs.readDir.mockResolvedValue([file(capture)]);
  expect((await scan()).active.key).toBe('task:coast');
});

it('restores the source, manual folder and task preference independently from the game directory', () => {
  const prefs = new Map<string, string>();
  vi.stubGlobal('localStorage', { getItem: prefs.get.bind(prefs), setItem: prefs.set.bind(prefs) });
  expect(loadSavedPhotoAlbumPrefs().source).toBe('game');
  savePhotoAlbumPref('gameDir', 'D:\\game');
  savePhotoAlbumPref('source', 'fishing');
  expect(loadSavedPhotoAlbumPrefs().source).toBe('fishing');
  savePhotoAlbumPref('source', 'feast');
  savePhotoAlbumPref('feastFolder', 'custom');
  savePhotoAlbumPref('feastCustomDir', 'D:/Meals');
  savePhotoAlbumPref('customDir', directory);
  savePhotoAlbumPref('fishingFolder', 'task:pond');
  expect(loadSavedPhotoAlbumPrefs()).toMatchObject({
    gameDir: 'D:\\game', source: 'feast', feastFolder: 'custom', feastCustomDir: 'D:/Meals',
    customDir: directory, fishingFolder: 'task:pond',
  });
});

it('uses local capture dates, falls back to mtime and keeps same-stem images separate', async () => {
  fs.readDir.mockResolvedValueOnce([
    ...[capture, 'fish.jpg', 'fish.PNG', 'b.WebP', 'c.JPEG', 'file.txt', 'x.cache'].map(file),
    { name: 'sub.png', isDirectory: true }, { ...file('link.png'), isSymlink: true },
  ]);
  const { entries } = await scanScreenshotAlbum(directory);
  expect(entries).toHaveLength(5);
  expect(fs.stat).toHaveBeenCalledTimes(4);
  expect(parseScreenshotTime(capture)).toBe(new Date(2026, 11, 3, 23, 59, 59, 123).getTime());
  expect(parseScreenshotTime('20260230-235959-123456-1234abcd.png')).toBeNull();
  expect(sortPhotoEntries(entries, 'oldest')[0].id).toBe(capture);
  expect(sortPhotoEntries(entries, 'newest')[4].id).toBe(capture);
  expect(entries.filter((e) => formatPhotoDateOnly(e.timestampMs) === '2026-12-04')).toHaveLength(4);
  expect(fs.readFile).not.toHaveBeenCalled();
});

it('distinguishes missing, empty, unsupported and unreadable folders without creating them', async () => {
  fs.readDir.mockRejectedValueOnce(new Error('系统找不到指定的路径。 (os error 3)'));
  fs.readDir.mockResolvedValueOnce([]);
  await expect(scanScreenshotAlbum(directory)).rejects.toThrow('PHOTO_ALBUM_FOLDER_MISSING');
  expect((await scanScreenshotAlbum(directory)).entries).toEqual([]);
  fs.readDir.mockResolvedValueOnce([file('x.txt')]).mockRejectedValueOnce(new Error('access denied'));
  await expect(scanScreenshotAlbum(directory)).rejects.toThrow('PHOTO_ALBUM_NO_IMAGES');
  await expect(scanScreenshotAlbum(directory)).rejects.toThrow('access denied');
  expect(fs.mkdir).not.toHaveBeenCalled();
});

it('aborts stale metadata scans and sees newly created files on rescan', async () => {
  const controller = new AbortController();
  fs.readDir.mockResolvedValueOnce(Array.from({ length: 36 }, (_, i) => file(i + '.jpg')));
  fs.stat.mockImplementationOnce(async () => { controller.abort(); return { mtime: null }; });
  await expect(scanScreenshotAlbum(directory, controller.signal)).rejects.toThrow();
  expect(fs.stat.mock.calls.length).toBeLessThan(36);
  fs.readDir.mockResolvedValueOnce([file(capture)]);
  expect((await scanScreenshotAlbum(directory)).entries[0].id).toBe(capture);
});

it('exports original bytes with the exact name, skips existing and damaged images and continues', async () => {
  fs.readDir.mockResolvedValueOnce(['seen.png', 'bad.png', 'broken.jpg', '鱼.JPEG'].map(file));
  fs.exists.mockResolvedValueOnce(true);
  const { entries } = await scanScreenshotAlbum(directory);
  fs.readFile.mockResolvedValueOnce(new Uint8Array(32));
  vi.mocked(createImageBitmap).mockRejectedValueOnce(new Error('truncated'));
  const result = await exportLocalPhotos({ ...options, entries });
  expect(result).toMatchObject({ skipped: 1, failed: 2, exported: 1, targetDir: options.outputDir });
  expect(fs.writeFile).toHaveBeenCalledWith(expect.any(String), jpeg, { createNew: true });
  expect(invoke).toHaveBeenCalledWith('publish_album_photo', expect.objectContaining({
    directory: options.outputDir, token: expect.stringMatching(/^[a-f0-9]{32}$/),
    name: '鱼.JPEG', incremental: true,
  }));
  expect(win32.basename(fs.writeFile.mock.calls[0][0])).toMatch(/^obsyc-[a-f0-9]{32}\.tmp$/);
  fs.readFile.mockResolvedValueOnce(new Uint8Array(32));
  expect(await loadPhotoPreviewUrl(directory, 'bad.png', null)).toBeNull();
  const controller = new AbortController();
  controller.abort();
  expect((await exportLocalPhotos({ ...options, entries, signal: controller.signal })).cancelled).toBe(true);
  expect(fs.writeFile).toHaveBeenCalledTimes(1);
});

it.each([directory, directory + '\\sub', directory.toUpperCase() + '/other/..',
  'D:/Games/Planet/new', 'D:/Games/PetitPlanet Game', 'D:/other/shots/test'])('blocks creation and export inside %s', async (outputDir) => {
  const guards = { ...options, screenshotDirs: ['D:/other/shots'] };
  expect(isForbiddenExportTarget(outputDir, guards)).toBe(true);
  await expect(openExportDirectory(outputDir, guards)).rejects.toThrow('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  await expect(exportLocalPhotos({ ...guards, outputDir, entries: [] })).rejects.toThrow('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  expect(fs.mkdir).not.toHaveBeenCalled();
});

it('keeps each instance’s folder selection and falls back to legacy settings', () => {
  const prefs = new Map<string, string>();
  vi.stubGlobal('localStorage', { getItem: prefs.get.bind(prefs), setItem: prefs.set.bind(prefs) });
  savePhotoAlbumPref('fishingFolder', 'default');
  savePhotoAlbumPref('fishingFolder', 'task:coast', 'first');
  savePhotoAlbumPref('feastFolder', 'task:meal', 'second');
  expect(loadSavedPhotoAlbumPrefs('second')).toMatchObject({ fishingFolder: 'default', feastFolder: 'task:meal' });
  savePhotoAlbumPref('fishingFolder', '', 'second');
  expect(loadSavedPhotoAlbumPrefs('second').fishingFolder).toBe('');
  expect(loadSavedPhotoAlbumPrefs('first')).toMatchObject({ fishingFolder: 'task:coast', feastFolder: '' });
});

it('uses fresh paths from all instances and tolerates malformed saved directory values', async () => {
  const malformed = fishingTask('pond', '');
  Object.assign(malformed.optionValues!.InlandLakeFishing_RadiantScreenshotDir, { values: { directory: 1 } });
  const first = { selectedTasks: [malformed] };
  const second = { selectedTasks: [fishingTask('coast', 'Old')] };
  expect((await getScreenshotFolders('fishing', first, '', '', labels)).active.path).toBe(directory);
  const guards = () => protectedScreenshotDirs([first, second], ['~/Custom']);
  expect(await guards()).toContain('C:\\Data\\Old');
  second.selectedTasks[0] = fishingTask('coast', 'New');
  const latest = await guards();
  expect(latest).toEqual(expect.arrayContaining([directory, 'C:\\User\\Custom', 'C:\\Data\\New']));
  expect(latest).not.toContain('C:\\Data\\Old');
});

it('checks native aliases before creating a destination and before opening it', async () => {
  invoke.mockRejectedValue('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  await expect(openExportDirectory(options.outputDir, options)).rejects.toBe('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  await expect(exportLocalPhotos({ ...options, entries: [] })).rejects.toBe('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  expect(invoke).toHaveBeenCalledWith('check_album_destination', {
    directory: options.outputDir, protected: expect.arrayContaining([directory, options.sourceDir]),
  });
  expect(fs.mkdir).not.toHaveBeenCalled();
});

it('reports a concurrent destination creation as skipped and cleans up failed publication', async () => {
  fs.readDir.mockResolvedValueOnce([file('fish.png'), file('meal.png')]);
  const { entries } = await scanScreenshotAlbum(directory);
  invoke.mockResolvedValueOnce(undefined).mockResolvedValueOnce(false).mockRejectedValueOnce('disk error');
  const result = await exportLocalPhotos({ ...options, entries });
  expect(result).toMatchObject({ skipped: 1, failed: 1, exported: 0, totalBytes: 0 });
  expect(fs.remove).toHaveBeenCalledWith(fs.writeFile.mock.calls[1][0]);
});
