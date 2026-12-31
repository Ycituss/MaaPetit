import { invoke } from '@tauri-apps/api/core';
import { useLayoutEffect } from 'react';

type Source = 'island' | 'stats' | 'resident';
type Stage = 'read' | 'coalesced' | 'unchanged' | 'recovery' | 'timeout' | 'commit' | 'frame' | 'fish' | 'insect' | 'shore';

// Injected by the desktop host only when explicitly enabled at process start.
export const tracing = (globalThis as { __OBSYC_ISLAND_TRACE__?: boolean }).__OBSYC_ISLAND_TRACE__ === true;

export function mark(source: Source, stage: Stage, session?: string, revision?: number) {
  if (!tracing) return;
  const atUs = Math.round((performance.timeOrigin + performance.now()) * 1000);
  void invoke('island_trace_mark', { source, stage, session: session ?? null, revision: revision ?? 0, atUs })
    .catch(() => { /* Measurements must not change the rendering path. */ });
}

// The first animation callback is a frame opportunity, not proof of GPU presentation.
export function useIslandTrace(source: Source, scene?: string, session?: string, revision?: number) {
  useLayoutEffect(() => {
    if (scene === 'fish' || scene === 'insect' || scene === 'shore') mark(source, scene);
  }, [source, scene]);
  useLayoutEffect(() => {
    if (!tracing || !scene || !session || !revision) return;
    mark(source, 'commit', session, revision);
    const frame = requestAnimationFrame(() => mark(source, 'frame', session, revision));
    return () => cancelAnimationFrame(frame);
  }, [source, scene, session, revision]);
}
