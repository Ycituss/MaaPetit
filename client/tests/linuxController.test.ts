import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  findWlrootsSockets: vi.fn(),
  findGamescopeInstances: vi.fn(),
  findWin32Windows: vi.fn(),
}));

vi.mock('@/services/obsycService', () => ({ obsycService: mocks }));

import type { ControllerItem } from '@/types/interface';
import {
  buildLinuxControllerConfig,
  connectPreferredController,
  defaultUinputScreenSize,
  discoverLinuxControllerConfig,
  getLinuxDiscoveryNeeds,
  resolvePreferredController,
} from '@/services/controller';

const gamescope: ControllerItem = {
  name: 'petit_linux_gamescope',
  type: 'Linux',
  display_short_side: 720,
  linux: {
    screencap: 'PipeWire',
    pipewire_source: 'Gamescope',
    input: 'Libei',
    use_win32_vk_code: true,
  },
};

const portal: ControllerItem = {
  name: 'petit_linux_portal',
  type: 'Linux',
  display_short_side: 720,
  linux: {
    screencap: 'PipeWire',
    pipewire_source: 'Portal',
    input: 'UInput',
    use_win32_vk_code: true,
  },
};

const win32: ControllerItem = {
  name: 'petit_windows',
  type: 'Win32',
  display_short_side: 720,
  win32: { class_regex: 'UnityWndClass', window_regex: 'Petit' },
};

describe('resolvePreferredController', () => {
  it('prefers the selected controller', () => {
    expect(resolvePreferredController([win32, gamescope, portal], portal.name)).toBe(portal);
  });

  it('falls back to Win32 and then the first Linux controller', () => {
    expect(resolvePreferredController([gamescope, win32], 'missing')).toBe(win32);
    expect(resolvePreferredController([gamescope, portal], undefined)).toBe(gamescope);
    expect(resolvePreferredController([{ name: 'adb', type: 'Adb' }], undefined)).toBeUndefined();
  });
});

describe('getLinuxDiscoveryNeeds', () => {
  it('requires gamescope node and EIS socket for Gamescope + Libei', () => {
    expect(getLinuxDiscoveryNeeds(gamescope)).toEqual({
      needWlrSocket: false,
      needGamescopeNode: true,
      needEisSocket: true,
      isPortal: false,
    });
  });

  it('requires no discovery for Portal + UInput', () => {
    expect(getLinuxDiscoveryNeeds(portal)).toEqual({
      needWlrSocket: false,
      needGamescopeNode: false,
      needEisSocket: false,
      isPortal: true,
    });
  });
});

describe('discoverLinuxControllerConfig', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('builds a gamescope config from discovered instances', async () => {
    mocks.findGamescopeInstances.mockResolvedValue([
      { display_no: 0, pipewire_node_id: 42, eis_socket_path: '/run/eis-0' },
    ]);
    const found = await discoverLinuxControllerConfig(gamescope, undefined, {
      portal: 'Portal',
      linux: 'Linux',
    });
    expect(found).not.toBeNull();
    expect(found!.config).toMatchObject({
      type: 'Linux',
      pipewire_source: 'Gamescope',
      pw_node_id: 42,
      eis_socket_path: '/run/eis-0',
      use_win32_vk_code: true,
    });
    expect(found!.deviceName).toBe('gamescope-0');
    expect(mocks.findWlrootsSockets).not.toHaveBeenCalled();
  });

  it('honours the saved gamescope display and returns null when missing', async () => {
    mocks.findGamescopeInstances.mockResolvedValue([
      { display_no: 1, pipewire_node_id: 7, eis_socket_path: '/run/eis-1' },
    ]);
    const found = await discoverLinuxControllerConfig(
      gamescope,
      { gamescopeDisplayNo: 1 },
      { portal: 'Portal', linux: 'Linux' },
    );
    expect(found!.config.pw_node_id).toBe(7);

    mocks.findGamescopeInstances.mockResolvedValue([]);
    expect(
      await discoverLinuxControllerConfig(gamescope, undefined, {
        portal: 'Portal',
        linux: 'Linux',
      }),
    ).toBeNull();
  });

  it('builds a Portal config without device discovery', async () => {
    const found = await discoverLinuxControllerConfig(portal, undefined, {
      portal: 'Portal',
      linux: 'Linux',
    });
    expect(found!.config).toMatchObject({
      type: 'Linux',
      pipewire_source: 'Portal',
      use_win32_vk_code: true,
    });
    expect(found!.deviceName).toBe('Portal + /dev/uinput');
    expect(mocks.findGamescopeInstances).not.toHaveBeenCalled();
    expect(mocks.findWlrootsSockets).not.toHaveBeenCalled();
  });
});

describe('UInput screen dimensions', () => {
  it('defaults to the desktop resolution in Tauri when none was saved', () => {
    vi.stubGlobal('window', {
      __TAURI__: {},
      screen: { width: 1536, height: 960 },
      devicePixelRatio: 2,
    });
    try {
      expect(defaultUinputScreenSize()).toEqual({ width: 3072, height: 1920 });
      expect(buildLinuxControllerConfig(portal, {}).uinput_screen_width).toBe(3072);
      expect(buildLinuxControllerConfig(portal, {}).uinput_screen_height).toBe(1920);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('skips the browser resolution fallback outside Tauri (WebUI)', () => {
    vi.stubGlobal('window', { screen: { width: 1536, height: 960 }, devicePixelRatio: 2 });
    try {
      expect(defaultUinputScreenSize()).toEqual({});
      expect(buildLinuxControllerConfig(portal, {}).uinput_screen_width).toBeUndefined();
      expect(buildLinuxControllerConfig(portal, {}).uinput_screen_height).toBeUndefined();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('keeps explicit dimensions and ignores the fallback for non-UInput controllers', () => {
    vi.stubGlobal('window', {
      __TAURI__: {},
      screen: { width: 1536, height: 960 },
      devicePixelRatio: 2,
    });
    try {
      const config = buildLinuxControllerConfig(portal, {
        uinputScreenWidth: 1920,
        uinputScreenHeight: 1080,
      });
      expect(config.uinput_screen_width).toBe(1920);
      expect(config.uinput_screen_height).toBe(1080);
      expect(buildLinuxControllerConfig(gamescope, {}).uinput_screen_width).toBeUndefined();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('connectPreferredController', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('keeps the Win32 window discovery path', async () => {
    mocks.findWin32Windows.mockResolvedValue([
      { handle: 9, class_name: 'UnityWndClass', window_name: '星布谷地' },
    ]);
    const connection = await connectPreferredController(win32, undefined, undefined, { quiet: true });
    expect(connection).toEqual({
      config: expect.objectContaining({ type: 'Win32', handle: 9 }),
      deviceName: '星布谷地',
      targetType: 'window',
    });
    expect(mocks.findWin32Windows).toHaveBeenCalledWith('UnityWndClass', 'Petit', true);
  });

  it('returns null without a matching window', async () => {
    mocks.findWin32Windows.mockResolvedValue([]);
    expect(await connectPreferredController(win32, undefined)).toBeNull();
  });

  it('uses Linux discovery for Linux controllers', async () => {
    mocks.findGamescopeInstances.mockResolvedValue([
      { display_no: 0, pipewire_node_id: 5, eis_socket_path: '/run/eis-0' },
    ]);
    const connection = await connectPreferredController(gamescope, undefined);
    expect(connection).toEqual({
      config: expect.objectContaining({ type: 'Linux', pw_node_id: 5 }),
      deviceName: 'gamescope-0',
      targetType: 'device',
    });
  });
});
