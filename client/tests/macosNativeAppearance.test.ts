import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const read = (relativePath: string) =>
  readFileSync(new URL(relativePath, import.meta.url), 'utf8');

const nativeAppearanceSource = read('../src/utils/nativeAppearance.ts');
const windowPreferences = read('../src/hooks/app/useWindowPreferences.ts');
const startup = read('../src/hooks/app/useAppStartup.ts');
const capabilities = read('../src-tauri/capabilities/default.json');
const rustShell = read('../src-tauri/src/lib.rs');
const css = read('../src/obsyc.css');
const themes = read('../src/themes/index.ts');

const setTheme = vi.fn<(theme: 'light' | 'dark' | null) => Promise<void>>();
let platform = 'macos';

vi.mock('@tauri-apps/api/window', () => ({
  getCurrentWindow: () => ({ setTheme }),
}));
vi.mock('../src/utils/paths', () => ({
  isTauri: () => true,
  detectPlatform: () => platform,
}));
vi.mock('../src/utils/logger', () => ({
  loggers: { app: { warn: () => {} } },
}));

/**
 * A controllable stand-in for the WebView media query. `reported` models the fact that
 * forcing `NSApplication.appearance` also changes what the WebView reports, which is what
 * makes a naive cache go stale.
 */
function installMediaQuery(initialDark: boolean) {
  const listeners = new Set<(event: MediaQueryListEvent) => void>();
  const state = {
    /** What the user's OS reports. */
    system: initialDark,
    /** What the WebView currently reports; diverges while an appearance is forced. */
    reported: initialDark,
  };
  const media = {
    get matches() {
      return state.reported;
    },
    media: '(prefers-color-scheme: dark)',
    addEventListener: (_: string, handler: (event: MediaQueryListEvent) => void) => {
      listeners.add(handler);
    },
    removeEventListener: (_: string, handler: (event: MediaQueryListEvent) => void) => {
      listeners.delete(handler);
    },
  };
  vi.stubGlobal('window', { matchMedia: () => media });
  return {
    state,
    listeners,
    /** The OS flips its appearance while the app has an override in place. */
    systemChangesTo(dark: boolean) {
      state.system = dark;
      // A forced appearance keeps reporting the forced value, so no change event fires.
      if (state.reported === dark) return;
      state.reported = dark;
      const event = { matches: dark } as MediaQueryListEvent;
      for (const listener of [...listeners]) listener(event);
    },
    /** The override is lifted; the WebView reports the OS again. */
    releaseOverride() {
      state.reported = state.system;
    },
    forceTo(dark: boolean) {
      state.reported = dark;
    },
  };
}

const load = async () => {
  vi.resetModules();
  return import('../src/utils/nativeAppearance');
};

beforeEach(() => {
  platform = 'macos';
  setTheme.mockReset();
  setTheme.mockResolvedValue(undefined);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/**
 * macOS paints the window backdrop with `NSVisualEffectView`, whose material follows
 * `NSApplication.appearance` rather than the DOM `dark` class. Building the window with
 * `Effect::Sidebar` and never setting that appearance left the vibrancy on the system
 * appearance, so the 10px shell frame and pane gaps introduced by the island layout showed a
 * backdrop that ignored the in-app theme switch.
 */
describe('macOS native window appearance', () => {
  it('keeps the vibrancy that the fix has to follow', () => {
    // #1822 proposed dropping macOS vibrancy in favour of a borderless self-drawn window.
    // The macOS route kept vibrancy, so this sync stays meaningful; if that decision ever
    // reverses, this sync, the CSS fallback and these assertions have to go together.
    expect(rustShell).toContain('Effect::Sidebar');
    expect(rustShell).toContain("dataset.systemBackdrop = 'vibrancy'");
  });

  it('syncs the window appearance from the resolved app theme', () => {
    expect(nativeAppearanceSource).toContain('getCurrentWindow().setTheme(mode)');
    // macOS only: Windows Mica and Linux GTK compositing already follow the theme.
    expect(nativeAppearanceSource).toContain("detectPlatform() !== 'macos'");
    expect(windowPreferences).toContain('syncNativeWindowAppearance(');
    // Applied before the window is shown, so the first frame is already correct.
    expect(startup).toContain('syncNativeWindowAppearance(');
  });

  it('grants the webview permission the sync needs', () => {
    expect(capabilities).toContain('core:window:allow-set-theme');
  });

  it('asks the platform for the appearance the app is actually showing', async () => {
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    expect(setTheme).toHaveBeenLastCalledWith('dark');
    // The forced appearance is what the WebView now reports.
    media.forceTo(true);
    expect(media.state.reported).toBe(true);
  });

  it('releases the appearance instead of forcing it for the follow-system theme', async () => {
    installMediaQuery(true);
    const { syncNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    await syncNativeWindowAppearance(null);
    expect(setTheme).toHaveBeenLastCalledWith(null);
  });

  it('does not touch the platform outside macOS', async () => {
    platform = 'windows';
    installMediaQuery(false);
    const { syncNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    expect(setTheme).not.toHaveBeenCalled();
  });
});

describe('system appearance reporting under an active override', () => {
  it('keeps reporting the pre-override system appearance while forcing', async () => {
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance, systemAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    media.forceTo(true);
    // The settings preview must not read back the appearance the app just forced.
    expect(systemAppearance()).toBe('light');
  });

  it('recovers a system change that happened while the appearance was forced', async () => {
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance, releaseNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    media.forceTo(true);

    // The user switches the OS to dark while the app is pinned to dark. The WebView keeps
    // reporting dark, so no media-query change event is delivered.
    media.systemChangesTo(true);

    // The WebView only starts reporting the OS again once `setTheme(null)` lands, so the
    // release must await the IPC before re-querying. Triggering the hand-back inside the mock
    // reproduces that ordering; releasing it earlier would hide a premature read.
    setTheme.mockImplementationOnce(async (theme) => {
      if (theme === null) media.releaseOverride();
    });

    // Releasing must re-query instead of trusting the stale snapshot, or the app would stay
    // on the old appearance forever because no event ever arrives.
    await expect(releaseNativeWindowAppearance()).resolves.toBe('dark');
    expect(setTheme).toHaveBeenLastCalledWith(null);
  });

  it('does not read the media query before the hand-back lands', async () => {
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance, releaseNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    media.forceTo(true);
    media.systemChangesTo(true);

    // Nothing lifts the override here, so the WebView keeps reporting the forced dark value.
    // A release that reads too early would report that stale value as the system appearance.
    setTheme.mockImplementationOnce(async () => {});

    await expect(releaseNativeWindowAppearance()).resolves.toBe('dark');
  });

  it('reports the fresh system appearance after releasing', async () => {
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance, releaseNativeWindowAppearance, systemAppearance } =
      await load();
    await syncNativeWindowAppearance('light');
    media.forceTo(false);
    media.systemChangesTo(true);
    setTheme.mockImplementationOnce(async (theme) => {
      if (theme === null) media.releaseOverride();
    });
    await releaseNativeWindowAppearance();
    expect(systemAppearance()).toBe('dark');
  });

  it('retries after a failed sync instead of treating it as applied', async () => {
    installMediaQuery(false);
    const { syncNativeWindowAppearance } = await load();
    setTheme.mockRejectedValueOnce(new Error('ipc unavailable'));
    await syncNativeWindowAppearance('dark');
    expect(setTheme).toHaveBeenCalledTimes(1);

    // A later call with the same target must reach the platform again.
    setTheme.mockResolvedValue(undefined);
    await syncNativeWindowAppearance('dark');
    expect(setTheme).toHaveBeenCalledTimes(2);
  });

  it('does not call the platform again for a repeated target', async () => {
    installMediaQuery(false);
    const { syncNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    await syncNativeWindowAppearance('dark');
    expect(setTheme).toHaveBeenCalledTimes(1);
  });

  it('leaves the last requested appearance in effect across rapid switches', async () => {
    installMediaQuery(false);
    const { syncNativeWindowAppearance } = await load();
    await syncNativeWindowAppearance('dark');
    await syncNativeWindowAppearance('light');
    await syncNativeWindowAppearance(null);
    await syncNativeWindowAppearance('dark');
    expect(setTheme.mock.calls.map(([theme]) => theme)).toEqual(['dark', 'light', null, 'dark']);
    expect(setTheme).toHaveBeenLastCalledWith('dark');
  });
});

describe('theme resolution uses the un-forced system appearance', () => {
  it('resolves follow-system through systemAppearance rather than the media query', () => {
    expect(themes).toContain('systemAppearance()');
    expect(themes).not.toMatch(
      /export function resolveThemeMode[\s\S]{0,240}?matchMedia\('\(prefers-color-scheme: dark\)'\)/,
    );
  });
});

describe('legibility fallback under the system backdrop', () => {
  it('gates the opposite-appearance tint behind the sync-failure flag', () => {
    // The real system material is the normal path: once `setTheme` succeeds the WebView
    // reports the app's own appearance, so both agree and no tint is applied. Only a failed
    // sync can leave the vibrancy on the opposite appearance.
    //
    // The flag sits on `<html>` while `data-window-platform` sits on the shell root `<div>`,
    // so the selector must match them as ancestor and descendant; matching both on one
    // element never hits and would silently disable the fallback.
    expect(css).toMatch(
      /@media\s*\(prefers-color-scheme:\s*light\)\s*\{\s*html\.dark\[data-mp-appearance-fallback\]\s+\[data-window-platform="macos"\]\s*\{[^}]*--mp-chrome-tint:\s*84%;/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*html:not\(\.dark\)\[data-mp-appearance-fallback\]\s+\[data-window-platform="macos"\]\s*\{[^}]*--mp-chrome-tint:\s*84%;/s,
    );
    // The backdrop tint added in #1866 shares the same gate.
    expect(css).toMatch(
      /@media\s*\(prefers-color-scheme:\s*light\)\s*\{\s*html\.dark\[data-mp-appearance-fallback\]\s+\[data-window-platform="macos"\]\s*\{[^}]*--mp-backdrop-tint:\s*84%;/s,
    );
    // The flag must not be required on the platform element itself.
    expect(css).not.toContain('[data-window-platform="macos"][data-mp-appearance-fallback]');
    // Ungated macOS tint rules would override the real material unconditionally.
    expect(css).not.toMatch(
      /@media\s*\(prefers-color-scheme:\s*light\)\s*\{\s*html\.dark\s+\[data-window-platform="macos"\]\s*\{/s,
    );
  });

  it('raises the fallback only after a failed sync and clears it on success', async () => {
    installMediaQuery(false);
    const doc = { documentElement: { dataset: {} as Record<string, string | undefined> } };
    vi.stubGlobal('document', doc);
    const { syncNativeWindowAppearance } = await load();

    setTheme.mockRejectedValueOnce(new Error('ipc unavailable'));
    await syncNativeWindowAppearance('dark');
    expect(doc.documentElement.dataset.mpAppearanceFallback).toBe('');

    setTheme.mockResolvedValue(undefined);
    await syncNativeWindowAppearance('light');
    expect(doc.documentElement.dataset.mpAppearanceFallback).toBeUndefined();
  });

  it('notifies appearance subscribers when a release lands', async () => {
    // No media-query change event is guaranteed here, so a release has to push the new value
    // to subscribers or the settings preview would stay on the stale appearance.
    const media = installMediaQuery(false);
    const { syncNativeWindowAppearance, releaseNativeWindowAppearance, subscribeSystemAppearance } =
      await load();
    await syncNativeWindowAppearance('dark');
    media.forceTo(true);
    media.systemChangesTo(true);

    const seen: string[] = [];
    const unsubscribe = subscribeSystemAppearance(() => {
      seen.push('pushed');
    });
    setTheme.mockImplementationOnce(async (theme) => {
      if (theme === null) media.releaseOverride();
    });
    await releaseNativeWindowAppearance();
    expect(seen).toHaveLength(1);

    unsubscribe();
    setTheme.mockResolvedValue(undefined);
    await syncNativeWindowAppearance('dark');
    await releaseNativeWindowAppearance();
    expect(seen).toHaveLength(1);
  });
});
