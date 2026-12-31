import type { ControllerItem, ControllerType, SavedDeviceInfo } from '@/types/interface';
import type { AdbDevice, ControllerConfig, GamescopeInstance } from '@/types/obsyc';
import { obsycService } from '@/services/obsycService';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import {
  LinuxInputMethod,
  LinuxScreencapMethod,
  parseLinuxInputMethod,
  parseLinuxScreencapMethod,
  parseMacOSInputMethod,
  parseMacOSScreencapMethod,
  parseWin32InputMethod,
  parseWin32ScreencapMethod,
} from '@/types/obsyc';

export type DesktopWindowControllerType = Extract<ControllerType, 'Win32' | 'MacOS' | 'Gamepad'>;

/**
 * 选择快捷服务使用的控制器：优先当前实例所选，其次 Win32，最后首个 Linux。
 *
 * interfaceLoader 已按后端 OS 过滤控制器，因此 Linux 上不会回退到 Win32。
 */
export function resolvePreferredController(
  controllers: readonly ControllerItem[],
  preferredName?: string,
): ControllerItem | undefined {
  return (
    controllers.find((item) => item.name === preferredName) ??
    controllers.find((item) => item.type === 'Win32') ??
    controllers.find((item) => item.type === 'MacOS') ??
    controllers.find((item) => item.type === 'Linux')
  );
}

/** 使用 ObsycToolkit 桌面窗口发现流程的控制器类型。 */
export function isDesktopWindowControllerType(
  type: ControllerType | undefined,
): type is DesktopWindowControllerType {
  return type === 'Win32' || type === 'MacOS' || type === 'Gamepad';
}

/**
 * 返回 ObsycToolkit 窗口发现所需的筛选条件。
 * PI V2 的 macOS 控制器只有 title_regex，不支持 Win32 的 class_regex。
 */
export function getDesktopWindowFilters(controller: ControllerItem | undefined): {
  classRegex?: string;
  titleRegex?: string;
} {
  if (controller?.type === 'MacOS') {
    return {
      classRegex: undefined,
      titleRegex: controller.macos?.title_regex,
    };
  }

  if (controller?.type === 'Win32') {
    return {
      classRegex: controller.win32?.class_regex,
      titleRegex: controller.win32?.window_regex,
    };
  }

  if (controller?.type === 'Gamepad') {
    return {
      classRegex: controller.gamepad?.class_regex,
      titleRegex: controller.gamepad?.window_regex,
    };
  }

  return {};
}

/** ADB 地址优先，兼容旧配置按名称匹配。 */
export function findMatchingAdbDevice(
  devices: readonly AdbDevice[],
  savedDevice: Pick<SavedDeviceInfo, 'adbDeviceAddress' | 'adbDeviceName'> | undefined,
  requireUnique = false,
): AdbDevice | undefined {
  const address = savedDevice?.adbDeviceAddress;
  // 名称保持原有的大小写和空白匹配语义，避免旧配置行为变化。
  const name = savedDevice?.adbDeviceName;
  const selectMatch = (matches: AdbDevice[]) =>
    matches.length > 0 && (!requireUnique || matches.length === 1) ? matches[0] : undefined;
  const addressMatches = address ? devices.filter((device) => device.address === address) : [];
  const addressMatch = selectMatch(addressMatches);
  if (addressMatch) return addressMatch;
  if (addressMatches.length > 1) {
    const namedMatches = name ? addressMatches.filter((device) => device.name === name) : [];
    return selectMatch(namedMatches) || (requireUnique ? undefined : addressMatches[0]);
  }

  const nameMatches = name ? devices.filter((device) => device.name === name) : [];
  return selectMatch(nameMatches);
}

/** 构建共享桌面窗口选择流程对应的运行时控制器配置。 */
export function buildDesktopWindowControllerConfig(
  controller: ControllerItem | undefined,
  handle: number,
  hdrOptions?: { mode?: 'auto' | 'force' | 'off'; brightness?: number },
): ControllerConfig | null {
  if (controller?.type === 'Win32') {
    return {
      type: 'Win32',
      handle,
      screencap_method: parseWin32ScreencapMethod(controller.win32?.screencap || ''),
      screencap_fallbacks: controller.win32?.screencap_fallbacks?.map(parseWin32ScreencapMethod),
      mouse_method: parseWin32InputMethod(controller.win32?.mouse || ''),
      keyboard_method: parseWin32InputMethod(controller.win32?.keyboard || ''),
      display_short_side: controller.display_short_side,
      ...(hdrOptions?.mode !== undefined ? { hdr_mode: hdrOptions.mode } : {}),
      ...(hdrOptions?.brightness !== undefined ? { hdr_brightness: hdrOptions.brightness } : {}),
    };
  }

  if (controller?.type === 'MacOS') {
    return {
      type: 'MacOS',
      handle,
      screencap_method: parseMacOSScreencapMethod(controller.macos?.screencap || ''),
      input_method: parseMacOSInputMethod(controller.macos?.input || ''),
      display_short_side: controller.display_short_side,
    };
  }

  if (controller?.type === 'Gamepad') {
    return {
      type: 'Gamepad',
      handle,
      display_short_side: controller.display_short_side,
    };
  }

  return null;
}

const WORKSTATION_UNLOCK_REQUIREMENT: Record<ControllerType, boolean> = {
  Adb: false,
  Win32: true,
  MacOS: false,
  WlRoots: false,
  Linux: false,
  PlayCover: false,
  Gamepad: true,
};

/** Whether the controller depends on the interactive Windows desktop. */
export function requiresUnlockedWorkstation(controllerType: ControllerType): boolean {
  // Fail closed for unexpected runtime values loaded from interface.json.
  return WORKSTATION_UNLOCK_REQUIREMENT[controllerType] ?? true;
}

/** Linux 控制器发现需求描述。 */
export interface LinuxDiscoveryNeeds {
  /** 截图或输入使用 Wlr 时需要 wayland socket */
  needWlrSocket: boolean;
  /** 截图 PipeWire + Gamescope 源时需要 gamescope 节点 */
  needGamescopeNode: boolean;
  /** 输入 Libei 时需要 EIS socket */
  needEisSocket: boolean;
  /** 截图 PipeWire + Portal 源：无需前端发现，连接时后端打开门户 */
  isPortal: boolean;
}

/**
 * 计算 Linux 控制器在运行时需要发现哪些设备。
 */
export function getLinuxDiscoveryNeeds(
  controller: ControllerItem | undefined,
): LinuxDiscoveryNeeds {
  const linux = controller?.linux;
  const screencap = parseLinuxScreencapMethod(linux?.screencap);
  const input = parseLinuxInputMethod(linux?.input);
  const pipewireSource = linux?.pipewire_source ?? 'Gamescope';

  return {
    needWlrSocket: screencap === LinuxScreencapMethod.Wlr || input === LinuxInputMethod.Wlr,
    needGamescopeNode:
      screencap === LinuxScreencapMethod.PipeWire && pipewireSource === 'Gamescope',
    needEisSocket: input === LinuxInputMethod.Libei,
    isPortal: screencap === LinuxScreencapMethod.PipeWire && pipewireSource === 'Portal',
  };
}

/** 计算 Linux 控制器设备名称的输入（与 SavedDeviceInfo 的 Linux 字段兼容）。 */
export interface LinuxDeviceNameSource {
  wlrSocketPath?: string;
  gamescopeDisplayNo?: number;
}

/**
 * 计算 Linux 控制器的设备显示名：有什么设备输出什么设备，多设备用 ` + ` 拼接、同源去重。
 *
 * 映射规则：
 * - 截图 wlr → `wayland-<n>`；pipewire(gamescope) → `gamescope-<n>`；pipewire(portal) → 传入的 portal 标签
 * - 输入 wlr → `wayland-<n>`；libei → `gamescope-<n>`（EIS 所属的 gamescope 实例）；uinput → `/dev/uinput`
 *
 * 仅按当前配置实际需要的设备取字段：不依赖 gamescope 的配置（如 Portal+Uinput）会忽略
 * 残留的 savedDevice.gamescopeDisplayNo，避免显示过期的 `gamescope-<n>`。
 */
export function getLinuxDeviceName(
  controller: ControllerItem | undefined,
  source: LinuxDeviceNameSource,
  labels: { portal: string; linux: string } = { portal: 'portal', linux: 'Linux' },
): string {
  if (controller?.type !== 'Linux') return labels.linux;

  const linux = controller.linux;
  const screencap = parseLinuxScreencapMethod(linux?.screencap);
  const input = parseLinuxInputMethod(linux?.input);
  const pipewireSource = linux?.pipewire_source ?? 'Gamescope';
  const { wlrSocketPath, gamescopeDisplayNo } = source;
  const tokens: string[] = [];

  // 截图设备（在前）
  if (screencap === LinuxScreencapMethod.Wlr) {
    if (wlrSocketPath) tokens.push(linuxWaylandToken(wlrSocketPath));
  } else if (screencap === LinuxScreencapMethod.PipeWire) {
    if (pipewireSource === 'Portal') {
      tokens.push(labels.portal);
    } else if (gamescopeDisplayNo !== undefined) {
      tokens.push(`gamescope-${gamescopeDisplayNo}`);
    }
  }

  // 输入设备（在后）
  if (input === LinuxInputMethod.Wlr) {
    if (wlrSocketPath) tokens.push(linuxWaylandToken(wlrSocketPath));
  } else if (input === LinuxInputMethod.Libei) {
    if (gamescopeDisplayNo !== undefined) tokens.push(`gamescope-${gamescopeDisplayNo}`);
  } else if (input === LinuxInputMethod.UInput) {
    tokens.push(UINPUT_DEVICE);
  }

  // 同源去重（gamescope 同时服务截图和 libei 输入时只显示一次）
  const unique = Array.from(new Set(tokens));
  return unique.length > 0 ? unique.join(' + ') : labels.linux;
}

/** 设备命名时 uinput 的字面路径。 */
const UINPUT_DEVICE = '/dev/uinput';

/**
 * UInput 需要非零屏幕尺寸才能初始化。仅在本地 Tauri 桌面端且未保存过尺寸时，
 * 用当前桌面分辨率兜底（远程 WebUI 浏览器的屏幕尺寸不代表 Linux 宿主机），
 * 避免后端收到 `0x0` 后只报 `Invalid screen dimensions`。若使用分数缩放，仍以用户手填为准。
 */
export function defaultUinputScreenSize(): { width?: number; height?: number } {
  if (!isTauri() || typeof window === 'undefined' || !window.screen) return {};
  const { width, height } = window.screen;
  if (!(width > 0) || !(height > 0)) return {};
  const ratio = window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
  return { width: Math.round(width * ratio), height: Math.round(height * ratio) };
}

/**
 * 将 wlr/wayland socket 路径/名称规范化为 `wayland-<n>` 显示名。
 *
 * 支持三种常见形态：`wayland-1`、`/run/user/1000/wayland-0`、`wayland-1.sock`。
 * 解析不出尾号时回退为 basename。
 */
export function linuxWaylandToken(wlrSocketPath: string): string {
  const base = wlrSocketPath.split('/').pop() ?? wlrSocketPath;
  const cleaned = base
    .replace(/\.sock$/, '')
    .replace(/\.lock$/, '')
    .replace(/\.\d+$/, '');
  const m = cleaned.match(/(\d+)$/);
  return m ? `wayland-${m[1]}` : base;
}

/**
 * 构建 Linux 控制器运行时配置。
 *
 * portal 截图时无需传入 pw 节点信息：后端会在 connect 时打开 ScreenCast 门户并填充 FD/节点。
 */
export function buildLinuxControllerConfig(
  controller: ControllerItem | undefined,
  discovery: {
    wlrSocketPath?: string;
    pwNodeId?: number;
    eisSocketPath?: string;
    uinputScreenWidth?: number;
    uinputScreenHeight?: number;
  },
): ControllerConfig {
  const linux = controller?.linux;
  const inputMethod = parseLinuxInputMethod(linux?.input);
  const uinputDefault =
    inputMethod === LinuxInputMethod.UInput ? defaultUinputScreenSize() : {};

  return {
    type: 'Linux',
    screencap_method: parseLinuxScreencapMethod(linux?.screencap),
    input_method: inputMethod,
    pipewire_source: linux?.pipewire_source ?? 'Gamescope',
    wlr_socket_path: discovery.wlrSocketPath,
    pw_node_id: discovery.pwNodeId,
    eis_socket_path: discovery.eisSocketPath,
    uinput_screen_width: discovery.uinputScreenWidth ?? uinputDefault.width,
    uinput_screen_height: discovery.uinputScreenHeight ?? uinputDefault.height,
    use_win32_vk_code: linux?.use_win32_vk_code ?? false,
    display_short_side: controller?.display_short_side,
  };
}

export interface PreferredControllerConnection {
  config: ControllerConfig;
  deviceName: string;
  targetType: 'window' | 'device';
}

/**
 * 按控制器类型完成快捷服务（钓鱼 / 路线 / 常驻辅助）的连接发现。
 *
 * Win32 保持原有窗口发现流程；Linux 复用 gamescope / wlr / Portal 设备发现。
 * 未找到可用设备时返回 `null`，由调用方决定提示与重试策略。
 */
export async function connectPreferredController(
  controller: ControllerItem,
  savedDevice: SavedDeviceInfo | undefined,
  hdrOptions?: { mode?: 'auto' | 'force' | 'off'; brightness?: number },
  options?: { quiet?: boolean },
): Promise<PreferredControllerConnection | null> {
  if (isDesktopWindowControllerType(controller.type)) {
    const { classRegex, titleRegex } = getDesktopWindowFilters(controller);
    const windows = await obsycService.findWin32Windows(classRegex, titleRegex, options?.quiet);
    if (!windows[0]) return null;
    const config = buildDesktopWindowControllerConfig(controller, windows[0].handle, hdrOptions);
    if (!config) return null;
    return {
      config,
      deviceName: windows[0].window_name || windows[0].class_name,
      targetType: 'window',
    };
  }

  if (controller.type === 'Linux') {
    const found = await discoverLinuxControllerConfig(
      controller,
      savedDevice,
      { portal: 'Portal', linux: 'Linux' },
      options?.quiet,
    );
    return found ? { ...found, targetType: 'device' } : null;
  }

  return null;
}

const linuxLog = loggers.task;

/**
 * 发现 Linux 控制器所需的全部设备并构建运行时配置。
 * savedDevice 存在时按保存值精确匹配，否则自动选择第一个。
 */
export async function discoverLinuxControllerConfig(
  controller: ControllerItem,
  savedDevice: SavedDeviceInfo | undefined,
  labels: { portal: string; linux: string },
  quiet = false,
): Promise<{ config: ControllerConfig; deviceName: string } | null> {
  const needs = getLinuxDiscoveryNeeds(controller);

  let wlrPath: string | undefined;
  let gamescopeInstance: GamescopeInstance | undefined;

  if (needs.needWlrSocket) {
    const sockets = await obsycService.findWlrootsSockets(quiet);
    const matched = savedDevice?.wlrSocketPath
      ? sockets.find((socket) => socket === savedDevice.wlrSocketPath)
      : sockets[0];
    if (!matched) {
      if (!quiet) {
        linuxLog.warn(
          `未找到 WlRoots socket${savedDevice?.wlrSocketPath ? ` (${savedDevice.wlrSocketPath})` : ''}`,
        );
      }
      return null;
    }
    wlrPath = matched;
  }
  if (needs.needGamescopeNode || needs.needEisSocket) {
    const instances = await obsycService.findGamescopeInstances(quiet);
    const eligible = instances.filter((instance) => {
      if (needs.needGamescopeNode && instance.pipewire_node_id === 0) return false;
      if (needs.needEisSocket && !instance.eis_socket_path) return false;
      return true;
    });
    const matched =
      savedDevice?.gamescopeDisplayNo !== undefined
        ? eligible.find((instance) => instance.display_no === savedDevice.gamescopeDisplayNo)
        : eligible[0];
    if (!matched) {
      if (!quiet) {
        linuxLog.warn(
          `未找到 gamescope 实例${savedDevice?.gamescopeDisplayNo !== undefined ? ` (gamescope-${savedDevice.gamescopeDisplayNo})` : ''}`,
        );
      }
      return null;
    }
    gamescopeInstance = matched;
  }

  const config = buildLinuxControllerConfig(controller, {
    wlrSocketPath: wlrPath,
    pwNodeId: gamescopeInstance?.pipewire_node_id,
    eisSocketPath: gamescopeInstance?.eis_socket_path || undefined,
    uinputScreenWidth: savedDevice?.uinputScreenWidth,
    uinputScreenHeight: savedDevice?.uinputScreenHeight,
  });

  const deviceName = getLinuxDeviceName(
    controller,
    {
      wlrSocketPath: wlrPath,
      gamescopeDisplayNo: gamescopeInstance?.display_no,
    },
    labels,
  );

  return { config, deviceName };
}
