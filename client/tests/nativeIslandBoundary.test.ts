import { readFileSync, readdirSync } from 'node:fs';
import { expect, it } from 'vitest';

it('keeps WebView island components and the hybrid handoff out of the client', () => {
  const files = readdirSync('src', { recursive: true, encoding: 'utf8' });
  const legacy = files.filter(file => /(?:^|[/\\])(?:FishingDynamicIsland|DebugIsland|ReferenceIsland|useNativeCapsule|islandGlass|useIslandMotion|islandIdle|debugIslandText)\.(?:tsx?|css)$/.test(file));
  expect(legacy).toEqual([]);
  for (const name of ['FishingOverlayApp', 'DebugOverlayApp', 'DebugOverlaySyncBridge']) {
    const source = readFileSync(`src/components/${name}.tsx`, 'utf8');
    expect(source).not.toMatch(/island-webview-handoff|native_capsule|__OBSYC_REPLAY__|debug-island-mode/);
  }
});
