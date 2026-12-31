/**
 * Detect the game window's display profile and store it as an app setting.
 *
 * Detection happens only when the app connects to a game window and once at the
 * start of each automation flow. The agent then reads `GameDisplayProfile` from
 * the generated pipeline override, so recognition steps never rewrite config.
 */
import { useAppStore } from '@/stores/appStore';
import { loggers } from '@/utils/logger';
import { obsycService } from './obsycService';

const log = loggers.config;

export const DISPLAY_PROFILE_OPTION = 'GameDisplayProfile';

export type DisplayProfileCase =
  | 'Windowed16x9'
  | 'Fullscreen16x10'
  | 'Ultrawide';

/** Mirrors `game_view.py`: 16:9 reference, 16:10 variant, 21:9 band, 32:9 rejected. */
const REFERENCE_ASPECT = 1280 / 720;
const RATIO_TOLERANCE = 0.04;
const FULLSCREEN_RATIO_DEV = 16 / 10 / REFERENCE_ASPECT;
const ULTRAWIDE_MIN_ASPECT = 1.95;
const ULTRAWIDE_MAX_ASPECT = 2.62;

export function displayProfileFromFrameSize(
  width: number,
  height: number,
): DisplayProfileCase | null {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  const aspect = width / height;
  if (aspect >= ULTRAWIDE_MIN_ASPECT && aspect <= ULTRAWIDE_MAX_ASPECT) {
    return 'Ultrawide';
  }
  const dev = aspect / REFERENCE_ASPECT;
  if (Math.abs(dev - 1) <= RATIO_TOLERANCE) {
    return 'Windowed16x9';
  }
  // Mirror game_view.py: accept only the 16:10 tolerance window. An unbounded
  // lower check would classify 4:3 or portrait windows as 16:10 fullscreen.
  if (Math.abs(dev - FULLSCREEN_RATIO_DEV) <= RATIO_TOLERANCE) {
    return 'Fullscreen16x10';
  }
  return null;
}

function profileLabel(profile: DisplayProfileCase): string {
  if (profile === 'Ultrawide') return '21:9 超宽屏';
  if (profile === 'Fullscreen16x10') return '16:10 全屏';
  return '16:9 窗口';
}

/**
 * Take one fresh capture, classify it, and write the result into app settings.
 *
 * Returns the profile actually applied (or `null` when the frame could not be
 * classified). Never throws: an unavailable screenshot must not block a task.
 */
export async function syncDisplayProfile(
  instanceId: string,
  onFrameSize?: (size: string) => void,
): Promise<DisplayProfileCase | null> {
  try {
    const size = await obsycService.captureFrameSize(instanceId);
    if (!size) return null;
    if (size.width > 0 && size.height > 0) onFrameSize?.(`${size.width}×${size.height}`);
    const profile = displayProfileFromFrameSize(size.width, size.height);
    if (!profile) {
      log.warn(`画面尺寸 ${size.width}×${size.height} 不在支持的显示配置内，保留当前设置。`);
      return null;
    }

    const state = useAppStore.getState();
    const current = state.globalOptionValues[DISPLAY_PROFILE_OPTION];
    const currentCase = current?.type === 'select' ? current.caseName : undefined;
    if (currentCase === profile) return profile;

    state.setGlobalOptionValue(DISPLAY_PROFILE_OPTION, { type: 'select', caseName: profile });
    log.info(
      `已按游戏画面 ${size.width}×${size.height} 自动设置显示配置为「${profileLabel(profile)}」。`,
    );
    return profile;
  } catch (error) {
    log.warn('自动识别游戏画面配置失败:', error);
    return null;
  }
}
