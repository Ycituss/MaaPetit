import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  detectPlatform,
  isLinuxOS,
  isWaylandSession,
  isWindowsOS,
} from '@/utils/paths';

const originalNavigator = globalThis.navigator;

function stubNavigator(platform: string, userAgent: string) {
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { platform, userAgent },
  });
}

afterEach(() => {
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: originalNavigator,
  });
  delete (globalThis as unknown as { window?: unknown }).window;
  vi.resetModules();
});

describe('detectPlatform', () => {
  it('prefers the backend-reported OS over the viewer user agent', () => {
    // 远程 Web UI：浏览器跑在 Windows，后端在 Linux —— 必须以后端为准。
    stubNavigator('Win32', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)');
    expect(detectPlatform('linux')).toBe('linux');
    expect(detectPlatform('windows')).toBe('windows');
    expect(detectPlatform('macos')).toBe('macos');
  });

  it('falls back to the viewer platform when the backend OS is unknown', () => {
    stubNavigator('Linux x86_64', 'Mozilla/5.0 (X11; Linux x86_64)');
    expect(detectPlatform()).toBe('linux');
    expect(detectPlatform('')).toBe('linux');

    stubNavigator('Win32', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)');
    expect(detectPlatform()).toBe('windows');

    stubNavigator('MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X)');
    expect(detectPlatform()).toBe('macos');
  });

  it('maps macOS spellings consistently', () => {
    expect(detectPlatform('macos')).toBe('macos');
    expect(detectPlatform('darwin')).toBe('macos');
    expect(detectPlatform('macOS')).toBe('macos');
  });

  it('reports unknown rather than guessing', () => {
    stubNavigator('', '');
    expect(detectPlatform()).toBe('unknown');
    expect(detectPlatform('freebsd')).toBe('unknown');
  });
});

describe('platform helpers', () => {
  it('answers the Linux/Windows question from the same source', () => {
    expect(isLinuxOS('linux')).toBe(true);
    expect(isWindowsOS('linux')).toBe(false);
    expect(isWindowsOS('windows')).toBe(true);
    expect(isLinuxOS('windows')).toBe(false);
  });

  it('treats macOS as neither Linux nor Windows', () => {
    expect(isLinuxOS('macos')).toBe(false);
    expect(isWindowsOS('macos')).toBe(false);
  });
});

describe('isWaylandSession', () => {
  it('returns false when nothing was injected (never over-report unsupported)', () => {
    expect(isWaylandSession()).toBe(false);
  });

  it('reads the backend-injected session marker', () => {
    (globalThis as unknown as { window: unknown }).window = {
      __OBSYC_SESSION__: { type: 'wayland' },
    };
    expect(isWaylandSession()).toBe(true);

    (globalThis as unknown as { window: unknown }).window = {
      __OBSYC_SESSION__: { type: 'x11' },
    };
    expect(isWaylandSession()).toBe(false);
  });

  it('is case insensitive about the injected value', () => {
    (globalThis as unknown as { window: unknown }).window = {
      __OBSYC_SESSION__: { type: 'Wayland' },
    };
    expect(isWaylandSession()).toBe(true);
  });
});
