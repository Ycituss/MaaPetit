import { buildAiAssistantPaths } from '@/features/settings/AiAssistantSection';
import { describe, expect, it } from 'vitest';
import { filterSettings, searchable, type SettingsIndex } from '../src/features/settings/searchIndex';

const index: SettingsIndex = new Map([
  ['appearance', { page: searchable('外观'), entries: [{ key: 'theme', text: searchable('主题') }] }],
  ['engine', { page: searchable('游戏画面'), entries: [{ key: 'hdr', text: searchable('HDR 亮度') }] }],
  ['update', { page: searchable('更新与网络'), entries: [
    { key: 'settings.cards.downloadAcceleration', text: searchable('下载加速与镜像源') },
    { key: 'extraSettings.customMirrorsTitle', text: searchable('自定义 GitHub 镜像站') },
  ] }],
  ['storage', { page: searchable('数据与隐私'), entries: [
    { key: 'settings.cards.logsManagement', text: searchable('日志导出与清理') },
    { key: 'settings.cards.cacheCleanup', text: searchable('缓存与运行时空间清理') },
    { key: 'debug.exportLogs', text: searchable('导出日志') },
    { key: 'debug.clearCache', text: searchable('清理缓存') },
  ] }],
]);

describe('live settings search', () => {
  it.each(['zhuti', 'zt', '主题'])('matches %s', query => {
    expect(filterSettings(index, query)).toEqual(new Map([['appearance', new Set(['theme'])]]));
  });

  it('matches normalized terms across a page and its controls', () => {
    expect(filterSettings(index, '游戏  ｈＤＲ')).toEqual(new Map([['engine', new Set(['hdr'])]]));
    expect(filterSettings(index, '游戏 主题').size).toBe(0);
  });

  it('keeps section-only matches distinct from missing sections', () => {
    expect(filterSettings(index, '隐私')).toEqual(new Map([['storage', new Set()]]));
  });

  it('prefers the mirror editor over its heading when both match', () => {
    expect(filterSettings(index, '镜像').get('update')).toEqual(new Set(['extraSettings.customMirrorsTitle']));
    expect(filterSettings(index, '加速').get('update')).toEqual(new Set(['settings.cards.downloadAcceleration']));
  });

  it('does not expand unrelated rows when a heading and a control both match', () => {
    expect(filterSettings(index, '日志').get('storage')).toEqual(new Set(['debug.exportLogs']));
    expect(filterSettings(index, '运行时').get('storage')).toEqual(new Set(['settings.cards.cacheCleanup']));
  });
});

describe('buildAiAssistantPaths (Issue #209)', () => {
  it('generates Windows paths for Windows basePath', () => {
    const res = buildAiAssistantPaths('D:/Apps/Obsyc/', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)');
    expect(res.isPosix).toBe(false);
    expect(res.python).toBe('D:\\Apps\\Obsyc\\python\\python.exe');
    expect(res.skillPath).toBe('D:\\Apps\\Obsyc\\ai\\skills\\obsyc-setup');
  });

  it('generates POSIX paths for Linux basePath', () => {
    const res = buildAiAssistantPaths('/home/user/Obsyc/', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(res.isPosix).toBe(true);
    expect(res.python).toBe('/home/user/Obsyc/python/bin/python3');
    expect(res.skillPath).toBe('/home/user/Obsyc/ai/skills/obsyc-setup');
  });

  it('preserves valid backslashes in POSIX directory names', () => {
    const res = buildAiAssistantPaths('/home/u/Obsyc\\Petit/', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(res.isPosix).toBe(true);
    expect(res.python).toBe('/home/u/Obsyc\\Petit/python/bin/python3');
    expect(res.skillPath).toBe('/home/u/Obsyc\\Petit/ai/skills/obsyc-setup');

    const trailing = buildAiAssistantPaths('/home/u/dir\\', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(trailing.python).toBe('/home/u/dir\\/python/bin/python3');
  });
});
