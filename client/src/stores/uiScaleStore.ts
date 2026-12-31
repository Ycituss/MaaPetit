import { create } from 'zustand';
import { isTauri } from '@/utils/paths';

export const UI_SCALE_MIN = 50;
export const UI_SCALE_MAX = 200;
export const UI_SCALE_STEP = 5;
const STORAGE_KEY = 'obsyc.mainWindowScale';

interface UiScaleState {
  percent: number;
  error: 'uiScaleFailed' | 'uiScaleNotSaved' | null;
  apply: (percent: number) => Promise<void>;
}

// Keep this device preference out of shared project settings and remote Web clients.
export const useUiScaleStore = create<UiScaleState>((set, get) => {
  // Serialize native calls so a quick reset cannot be overtaken by a pending zoom.
  let pending = Promise.resolve();
  return {
    percent: 100,
    error: null,
    apply(percent) {
      if (
        !isTauri() ||
        !Number.isInteger(percent) ||
        percent < UI_SCALE_MIN ||
        percent > UI_SCALE_MAX ||
        percent % UI_SCALE_STEP !== 0
      ) {
        return Promise.resolve();
      }
      pending = pending.then(async () => {
        if (get().percent !== percent) {
          try {
            const { getCurrentWebview } = await import('@tauri-apps/api/webview');
            await getCurrentWebview().setZoom(percent / 100);
          } catch {
            set({ error: 'uiScaleFailed' });
            return;
          }
        }
        try {
          if (localStorage.getItem(STORAGE_KEY) !== String(percent)) {
            localStorage.setItem(STORAGE_KEY, String(percent));
          }
          set({ percent, error: null });
        } catch {
          set({ percent, error: 'uiScaleNotSaved' });
        }
      });
      return pending;
    },
  };
});

export async function restoreUiScale() {
  let saved: string | null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch {
    return;
  }
  const percent = Number(saved);
  if (percent !== 100 && saved === String(percent)) {
    await useUiScaleStore.getState().apply(percent);
  }
}
