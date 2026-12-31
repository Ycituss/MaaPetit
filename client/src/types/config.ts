// MXU 配置文件结构 (mxu.json)

import type { ActionConfig, OptionValue } from './interface';
import type { AccentColor, CustomAccent } from '@/themes/types';
import type { AggregatorSource } from '@/catalog/aggregatorSource';
import type { GameServer } from '@/catalog/gameClock';

export const DEFAULT_MAX_LOGS_PER_INSTANCE = 500;

// 定时执行策略
export interface SchedulePolicy {
  id: string;
  name: string; // 策略名称
  enabled: boolean; // 是否启用
  weekdays: number[]; // 重复日期 (0-6, 0=周日)
  times: string[]; // 开始时间点 ("HH:mm"，已排序去重)
  endTimes?: Record<string, string>; // 开始时间 → 结束时间，较早的结束时间指次日
}

// 保存的任务配置
export interface SavedTask {
  id: string;
  taskName: string; // 对应 interface 中的 task.name
  customName?: string; // 用户自定义名称
  enabled: boolean;
  /** 各控制器独立的勾选状态（旧配置中不存在时按 enabled 初始化） */
  enabledByController?: Record<string, boolean>;
  optionValues: Record<string, OptionValue>;
  /** 任务卡片是否展开；缺省 = 收起，向后兼容 */
  expanded?: boolean;
  /** 各选项的子选项折叠状态（optionKey → 是否折叠）；缺省 = 展开，向后兼容 */
  collapsedOptions?: Record<string, boolean>;
}

// 保存的设备信息
export interface SavedDeviceInfo {
  // ADB 设备：保存设备名称
  adbDeviceName?: string;
  // ADB 设备：保存设备地址（新配置优先，旧配置仍可按名称匹配）
  adbDeviceAddress?: string;
  // Win32/MacOS/Gamepad：保存窗口名称
  windowName?: string;
  // WlRoots：保存 Wayland socket 路径
  wlrSocketPath?: string;
  // PlayCover：保存地址
  playcoverAddress?: string;
  /** Win32 连接窗口对应的进程可执行文件路径 */
  connectedProgramPath?: string;
}

/** 旧版单个前置程序配置（不含 id，用于向后兼容读取） */
export interface LegacyActionConfig {
  enabled: boolean;
  program: string;
  args: string;
  waitForExit: boolean;
  skipIfRunning: boolean;
  useCmd: boolean;
}

// 保存的实例配置
export interface SavedInstance {
  id: string;
  name: string;
  controllerId?: string;
  resourceId?: string;
  // 保存的控制器和资源名称
  controllerName?: string;
  resourceName?: string;
  // 保存的设备信息，用于自动重连
  savedDevice?: SavedDeviceInfo;
  tasks: SavedTask[];
  // 定时执行策略列表
  schedulePolicies?: SchedulePolicy[];
  preActions?: ActionConfig[];
  /** @deprecated 旧版单前置程序字段，仅用于向后兼容读取 */
  preAction?: LegacyActionConfig;
}

// 窗口大小配置
export interface WindowSize {
  width: number;
  height: number;
}

// 窗口位置配置
export interface WindowPosition {
  x: number;
  y: number;
}

// 最近关闭的实例记录
export interface RecentlyClosedInstance {
  id: string; // 原实例 ID
  name: string; // 实例名称
  closedAt: number; // 关闭时间戳
  controllerId?: string;
  resourceId?: string;
  controllerName?: string;
  resourceName?: string;
  savedDevice?: SavedDeviceInfo;
  tasks: SavedTask[]; // 保存的任务配置
  schedulePolicies?: SchedulePolicy[]; // 定时执行策略
  preActions?: ActionConfig[];
  /** @deprecated 旧版单前置程序字段，仅用于向后兼容读取 */
  preAction?: LegacyActionConfig;
}

// MirrorChyan 更新频道
export type UpdateChannel = 'stable' | 'beta';

// The servers of the game and their clocks are in the catalog. They are passed on here to those who import them by this name.
export { parseGameServer, toServerDate, type GameServer } from '@/catalog/gameClock';

// MirrorChyan 设置
//
// 这里只保留非敏感元数据：完整 CDK / GitHub PAT 由 Rust `CredentialService`
// 存入操作系统凭据库（Windows Credential Manager / macOS Keychain /
// Linux Secret Service），不会出现在配置文件、备份或导出包中。
export interface MirrorChyanSettings {
  channel: UpdateChannel; // 更新频道：stable(正式版) / beta(公测版)
  autoUpdate?: boolean;
  autoCheckIntervalMinutes?: number;
  /** CDK 是否已写入系统凭据库（只用于 UI 状态展示） */
  cdkConfigured?: boolean;
  /** CDK 末四位（仅用于界面提示，不可还原完整 CDK） */
  cdkLast4?: string;
  /** GitHub PAT 是否已写入系统凭据库 */
  githubPatConfigured?: boolean;
  /** GitHub PAT 末四位（仅用于界面提示） */
  githubPatLast4?: string;
  /** 凭据存储类型；当前仅支持操作系统凭据库 */
  credentialStorage?: 'os';
  /** 凭据存储格式版本，便于后续迁移 */
  credentialVersion?: number;
  /** 用户自定义的 GitHub 镜像前缀列表（持久化在用户配置中，更新软件不会被覆盖） */
  customMirrors?: string[];
  /** 关闭并发测速与 GitHub 直连，仅按顺序使用用户填写的自定义镜像站 */
  customMirrorsOnly?: boolean;
}

// 代理设置
export interface ProxySettings {
  url: string; // 代理地址，格式：http://host:port 或 socks5://host:port
}

// 调试信息悬浮窗配置（完全独立于钓鱼数据悬浮窗）
export type DebugOverlayPosition =
  | 'top-left'
  | 'top-center'
  | 'top-right'
  | 'bottom-left'
  | 'bottom-center'
  | 'bottom-right'
  | 'custom';

export type DebugOverlayShowMode = 'always' | 'whenRunning';

export const debugModes = ['auto', 'hover', 'summary', 'full'] as const;
export type DebugMode = typeof debugModes[number];
export function isDebugMode(value: unknown): value is DebugMode {
  return debugModes.some(mode => mode === value);
}

export interface DebugOverlaySettings {
  placementMode?: FishingOverlayPlacementMode;
  desktopPosition?: DebugOverlayPosition;
  desktopCustomX?: number;
  desktopCustomY?: number;
  islandMode?: DebugMode;
  island?: boolean;
  enabled: boolean;
  showMode: DebugOverlayShowMode;
  position: DebugOverlayPosition;
  customX?: number;
  customY?: number;
  collapsed: boolean;
  clickThroughLocked: boolean;
  antiCapture: boolean;
  /** 背景不透明度百分比（35–100，默认 86） */
  opacity: number;
  /** 是否显示 detail=True 的详细调试日志 */
  showDetailLogs: boolean;
  /** 悬浮窗内最多展示的日志行数（20–200，默认 60） */
  maxLogLines: number;
}

export const defaultDebugOverlaySettings: DebugOverlaySettings = {
  island: false,
  placementMode: 'game',
  desktopPosition: 'top-center',
  islandMode: 'full',
  enabled: false,
  showMode: 'always',
  position: 'top-left',
  collapsed: false,
  clickThroughLocked: false,
  antiCapture: true,
  opacity: 86,
  showDetailLogs: true,
  maxLogLines: 60,
};

const VALID_DEBUG_OVERLAY_POSITIONS: readonly DebugOverlayPosition[] = [
  'top-left',
  'top-center',
  'top-right',
  'bottom-left',
  'bottom-center',
  'bottom-right',
  'custom',
];

export function normalizeDebugOverlaySettings(
  raw?: Partial<DebugOverlaySettings> | null,
): DebugOverlaySettings {
  const pos = VALID_DEBUG_OVERLAY_POSITIONS.includes(raw?.position as DebugOverlayPosition)
    ? (raw!.position as DebugOverlayPosition)
    : defaultDebugOverlaySettings.position;
  const showMode: DebugOverlayShowMode =
    raw?.showMode === 'whenRunning' || raw?.showMode === 'always'
      ? raw.showMode
      : defaultDebugOverlaySettings.showMode;
  const opacity =
    typeof raw?.opacity === 'number' && Number.isFinite(raw.opacity)
      ? Math.max(35, Math.min(100, Math.round(raw.opacity)))
      : defaultDebugOverlaySettings.opacity;
  const maxLogLines =
    typeof raw?.maxLogLines === 'number' && Number.isFinite(raw.maxLogLines)
      ? Math.max(20, Math.min(200, Math.round(raw.maxLogLines)))
      : defaultDebugOverlaySettings.maxLogLines;
  const customX =
    typeof raw?.customX === 'number' && Number.isFinite(raw.customX)
      ? Math.round(raw.customX)
      : undefined;
  const customY =
    typeof raw?.customY === 'number' && Number.isFinite(raw.customY)
      ? Math.round(raw.customY)
      : undefined;
  return {
    enabled: Boolean(raw?.enabled),
    showMode,
    placementMode: raw?.placementMode === 'desktop' ? 'desktop' : 'game',
    desktopPosition: raw?.desktopPosition && VALID_DEBUG_OVERLAY_POSITIONS.includes(raw.desktopPosition)
      && (raw.desktopPosition !== 'custom' || (Number.isFinite(raw.desktopCustomX) && Number.isFinite(raw.desktopCustomY)))
      ? raw.desktopPosition : 'top-center',
    desktopCustomX: Number.isFinite(raw?.desktopCustomX) ? Math.round(raw!.desktopCustomX!) : undefined,
    desktopCustomY: Number.isFinite(raw?.desktopCustomY) ? Math.round(raw!.desktopCustomY!) : undefined,
    island: raw?.island === true,
    islandMode: isDebugMode(raw?.islandMode) ? raw.islandMode
      : raw?.collapsed ? 'summary' : 'full',
    position: pos,
    customX,
    customY,
    collapsed: Boolean(raw?.collapsed),
    clickThroughLocked: Boolean(raw?.clickThroughLocked),
    antiCapture: raw?.antiCapture !== false,
    opacity,
    showDetailLogs:
      typeof raw?.showDetailLogs === 'boolean'
        ? raw.showDetailLogs
        : defaultDebugOverlaySettings.showDetailLogs,
    maxLogLines,
  };
}

// 快捷键设置
export interface HotkeySettings {
  /** 开始任务快捷键（例如：F10） */
  startTasks: string;
  /** 结束任务快捷键（例如：F11） */
  stopTasks: string;
  /** 开关常驻自动对话快捷键（例如：F9） */
  toggleDialogue?: string;
  /** 全局快捷键（窗口失焦时也生效） */
  globalEnabled?: boolean;
}

// 外部通知渠道配置（移植自 OBSYC 的外部通知设置模型：多渠道列表 + 投递条件）
// 运行时为明文；落盘由 Rust 使用系统凭据库中的密钥加密。
export interface CustomWebhookNotificationConfig {
  id: string;
  /** Automatic delivery is enabled when omitted. */
  enabled?: boolean;
  type: 'customWebhook';
  url: string;
  /** 每行一个 "名称: 值" 形式的请求头，可为空 */
  headers: string;
  /** 请求体模板，支持 {title} / {content} / {time} 占位符 */
  body: string;
}

/**
 * QQ 官方机器人通过扫码或 BotKey 私聊配对获得同一组 C2C 通知凭据。
 */
export interface QqBotNotificationConfig {
  id: string;
  /** Automatic delivery is enabled when omitted. */
  enabled?: boolean;
  type: 'qqBot';
  format?: 'plain' | 'markdown';
  appId: string;
  /** 机器人 ClientSecret（落盘加密） */
  appSecret: string;
  /** 与当前机器人对应的私聊接收人 OpenID */
  userOpenid: string;
}

/**
 * Server酱 Max：SendKey 格式为 scx-<uid>-...，专属推送地址由 UID 自动解析，
 * 不需要也不允许在界面填写自定义 URL。SendKey 落盘加密，摘要仅显示配置状态。
 */
export interface ServerChanMaxNotificationConfig {
  id: string;
  /** Automatic delivery is enabled when omitted. */
  enabled?: boolean;
  type: 'serverChanMax';
  /** Server酱 Max SendKey（落盘加密） */
  sendKey: string;
}

export interface TelegramNotificationConfig {
  id: string;
  enabled: boolean;
  type: 'telegram';
  botToken: string;
  chatId: string;
  messageThreadId: string;
}

export type BarkNotificationLevel = 'active' | 'timeSensitive' | 'passive' | 'critical';

/**
 * Bark：固定使用官方推送接口 https://api.day.app/push，Device Key 落盘加密，
 * 支持可选分组与通知级别。
 */
export interface BarkNotificationConfig {
  id: string;
  enabled: boolean;
  type: 'bark';
  deviceKey: string;
  group: string;
  level: BarkNotificationLevel;
}

export type ExternalNotificationConfig =
  | TelegramNotificationConfig
  | BarkNotificationConfig
  | CustomWebhookNotificationConfig
  | QqBotNotificationConfig
  | ServerChanMaxNotificationConfig;

// 外部通知投递条件
export interface ExternalNotificationDeliverySettings {
  enable: boolean; // 总开关
  sendWhenComplete: boolean; // 运行结束且未记录失败证据时发送
  sendWhenStopped: boolean;
  sendWhenError: boolean; // 有任务失败时发送
  /** 是否允许通过 QQ/微信 机器人私聊发送只读查询指令；缺省关闭（需主动开启） */
  botCommands?: boolean;
  /** 是否允许通过 Bot 私聊远程启动/停止自动流；需同时开启 botCommands，缺省关闭 */
  botControl?: boolean;
  /** 旧版指令控制开关键，仅兼容读取 */
  qqCommands?: boolean;
  /** Include coastal radiant catches in external notifications. Missing legacy values default to true. */
  sendOnRadiantCatch?: boolean;
  radiantWhale?: boolean;
  detailLevel: 'compact' | 'detailed';
  includeFishingStats: boolean;
}

// 外部通知设置
export interface ExternalNotificationSettings {
  delivery: ExternalNotificationDeliverySettings;
  configs: ExternalNotificationConfig[];
}

export const defaultExternalNotificationSettings = {
  delivery: {
    enable: false,
    sendWhenComplete: true,
    sendWhenStopped: false,
    sendWhenError: true,
    sendOnRadiantCatch: true,
    radiantWhale: false,
    botCommands: false,
    botControl: false,
    detailLevel: 'detailed',
    includeFishingStats: true,
  },
  configs: [] as ExternalNotificationConfig[],
} satisfies ExternalNotificationSettings;

/** Windows HDR 画面兼容采集模式（仅影响助手内部采集，不修改系统或游戏 HDR）。 */
export type HdrCaptureMode = 'auto' | 'force' | 'off';

export function normalizeHdrCaptureMode(raw: unknown): HdrCaptureMode {
  return raw === 'force' || raw === 'off' ? raw : 'auto';
}

export function clampHdrBrightness(raw: unknown): number {
  const num = typeof raw === 'number' && Number.isFinite(raw) ? Math.round(raw) : 100;
  return Math.max(50, Math.min(150, num));
}

/** 钓鱼悬浮窗位置预设（custom 表示用户自由拖动后的自定义偏移） */
export type FishingOverlayPosition =
  | 'top-right'
  | 'top-left'
  | 'bottom-right'
  | 'bottom-left'
  | 'top-center'
  | 'bottom-center'
  | 'custom';

/** 钓鱼悬浮窗放置区域：跟随游戏画面内 / 独立放置于电脑桌面（不遮挡游戏画面） */
export type FishingOverlayPlacementMode = 'game' | 'desktop';

/** 钓鱼悬浮窗显示时机 */
export type IslandScene = 'fish' | 'insect' | 'shore';
export type IslandSceneMode = 'auto' | IslandScene;

export type FishingOverlayShowMode = 'fishing' | 'always';

/** 钓鱼悬浮窗 UI 样式：原版数据面板 / 灵动岛（极光液态玻璃） */
export type FishingOverlayUiMode = 'classic' | 'dynamic-island';

/** 灵动岛磨砂玻璃主题 */
export type FishingIslandTheme = 'dark' | 'light' | 'aurora' | 'system';

/** 灵动岛收缩与唤醒方式 */
export type FishingIslandCollapseMode = 'pinned-header' | 'auto-dot' | 'hover-only' | 'never';

/** 钓鱼数据悬浮窗设置 */
export interface FishingOverlaySettings {
  /** 是否启用屏幕钓鱼数据悬浮窗（默认关闭） */
  enabled: boolean;
  /** 显示时机：仅钓鱼挂机时显示 / 游戏运行时常驻 */
  showMode: FishingOverlayShowMode;
  /** 放置区域：跟随游戏画面 / 电脑桌面自由放置（不显示在游戏画面上） */
  placementMode: FishingOverlayPlacementMode;
  /** 停靠位置预设或自由拖动自定义位置 */
  position: FishingOverlayPosition;
  /** 游戏画面模式下相对游戏窗口客户区左上角的逻辑像素 X 偏移 */
  customX?: number;
  /** 游戏画面模式下相对游戏窗口客户区左上角的逻辑像素 Y 偏移 */
  customY?: number;
  /** 电脑桌面模式下自由拖动后的绝对屏幕物理像素 X 坐标（支持多屏） */
  desktopCustomX?: number;
  /** 电脑桌面模式下自由拖动后的绝对屏幕物理像素 Y 坐标（支持多屏） */
  desktopCustomY?: number;
  /** 是否收起为单行紧凑条 */
  collapsed: boolean;
  /** 鼠标穿透锁定：true 全窗穿透（按住 Alt 悬停抬头临时解锁）；false 智能抬头交互 */
  clickThroughLocked: boolean;
  antiCapture: boolean;
  /** 背景不透明度百分比（45-95，默认 84） */
  opacity: number;
  /** UI 样式：原版保留不变，通过下拉框切换灵动岛 */
  uiMode: FishingOverlayUiMode;
  /** 灵动岛磨砂玻璃主题 */
  islandScene: IslandSceneMode;
  islandTheme: FishingIslandTheme;
  /** 灵动岛收缩/唤醒方式 */
  islandCollapseMode: FishingIslandCollapseMode;
  /** 无操作自动收缩为灵动点的时长（秒，5–120，默认 15） */
  islandAutoCollapseSec: number;
  /** 游戏启动自动化钓鱼时自动展开灵动岛全图（默认关闭） */
  islandAutoExpandOnFishing: boolean;
  /** 收缩为点时钓获金/紫/焕彩鱼短暂弹出微通知（默认开启） */
  islandRareCatchToast: boolean;
}

export const defaultFishingOverlaySettings: FishingOverlaySettings = {
  enabled: false,
  showMode: 'fishing',
  placementMode: 'game',
  position: 'top-right',
  collapsed: false,
  clickThroughLocked: false,
  antiCapture: true,
  opacity: 84,
  uiMode: 'dynamic-island',
  islandScene: 'auto',
  islandTheme: 'dark',
  islandCollapseMode: 'pinned-header',
  islandAutoCollapseSec: 15,
  islandAutoExpandOnFishing: false,
  islandRareCatchToast: true,
};

const VALID_OVERLAY_POSITIONS: readonly FishingOverlayPosition[] = [
  'top-right',
  'top-left',
  'bottom-right',
  'bottom-left',
  'top-center',
  'bottom-center',
  'custom',
];

const VALID_ISLAND_THEMES = ['dark', 'light', 'aurora', 'system'] as const;
const VALID_ISLAND_COLLAPSE_MODES = ['pinned-header', 'auto-dot', 'hover-only', 'never'] as const;

export function normalizeFishingOverlaySettings(
  raw?: Partial<FishingOverlaySettings> | null,
): FishingOverlaySettings {
  if (!raw || typeof raw !== 'object') {
    return { ...defaultFishingOverlaySettings };
  }
  const hasLegacyConfig = Object.keys(raw).length > 0;
  const uiMode: FishingOverlaySettings['uiMode'] =
    raw.uiMode === 'classic' || raw.uiMode === 'dynamic-island'
      ? raw.uiMode
      : hasLegacyConfig
        ? 'classic'
        : defaultFishingOverlaySettings.uiMode;
  const position = VALID_OVERLAY_POSITIONS.includes(raw.position as FishingOverlayPosition)
    ? (raw.position as FishingOverlayPosition)
    : defaultFishingOverlaySettings.position;
  const showMode = raw.showMode === 'always' ? 'always' : 'fishing';
  const placementMode: FishingOverlaySettings['placementMode'] =
    raw.placementMode === 'desktop' ? 'desktop' : 'game';
  const rawOpacity = Number(raw.opacity);
  const opacity = Number.isFinite(rawOpacity)
    ? Math.max(45, Math.min(95, Math.round(rawOpacity)))
    : defaultFishingOverlaySettings.opacity;
  const customX =
    typeof raw.customX === 'number' && Number.isFinite(raw.customX) ? Math.round(raw.customX) : undefined;
  const customY =
    typeof raw.customY === 'number' && Number.isFinite(raw.customY) ? Math.round(raw.customY) : undefined;
  const desktopCustomX =
    typeof raw.desktopCustomX === 'number' && Number.isFinite(raw.desktopCustomX)
      ? Math.round(raw.desktopCustomX)
      : undefined;
  const desktopCustomY =
    typeof raw.desktopCustomY === 'number' && Number.isFinite(raw.desktopCustomY)
      ? Math.round(raw.desktopCustomY)
      : undefined;
  const islandTheme = (VALID_ISLAND_THEMES as readonly string[]).includes(raw.islandTheme ?? '')
    ? (raw.islandTheme as FishingOverlaySettings['islandTheme'])
    : defaultFishingOverlaySettings.islandTheme;
  const islandCollapseMode = (VALID_ISLAND_COLLAPSE_MODES as readonly string[]).includes(
    raw.islandCollapseMode ?? '',
  )
    ? (raw.islandCollapseMode as FishingOverlaySettings['islandCollapseMode'])
    : defaultFishingOverlaySettings.islandCollapseMode;
  const rawAutoCollapse = Number(raw.islandAutoCollapseSec);
  const islandAutoCollapseSec = Number.isFinite(rawAutoCollapse)
    ? Math.max(5, Math.min(120, Math.round(rawAutoCollapse)))
    : defaultFishingOverlaySettings.islandAutoCollapseSec;

  return {
    enabled: Boolean(raw.enabled),
    showMode,
    placementMode,
    position,
    ...(customX !== undefined ? { customX } : {}),
    ...(customY !== undefined ? { customY } : {}),
    ...(desktopCustomX !== undefined ? { desktopCustomX } : {}),
    ...(desktopCustomY !== undefined ? { desktopCustomY } : {}),
    collapsed: Boolean(raw.collapsed),
    clickThroughLocked: Boolean(raw.clickThroughLocked),
    antiCapture: raw.antiCapture !== false,
    opacity,
    uiMode,
    islandScene: raw.islandScene === 'fish' || raw.islandScene === 'insect' || raw.islandScene === 'shore'
      ? raw.islandScene : 'auto',
    islandTheme,
    islandCollapseMode,
    islandAutoCollapseSec,
    islandAutoExpandOnFishing: raw.islandAutoExpandOnFishing === true,
    islandRareCatchToast: raw.islandRareCatchToast !== false,
  };
}

/** 置顶仅在当前会话生效，点击穿透与手动不透明度是本机偏好。 */
export interface WindowPinSettings {
  enabled: boolean;
  clickThrough: boolean;
  /** 用户手动设置的百分比（40–100）。未设置时跟随穿透开关。 */
  opacity?: number;
}

export const defaultWindowPinSettings: WindowPinSettings = {
  enabled: false,
  clickThrough: false,
};

export function normalizeWindowPinSettings(raw?: Partial<WindowPinSettings> | null): WindowPinSettings {
  if (!raw || typeof raw !== 'object') {
    return { ...defaultWindowPinSettings };
  }
  const rawOpacity = raw.opacity;
  const opacity = typeof rawOpacity === 'number' && Number.isFinite(rawOpacity)
    ? Math.max(40, Math.min(100, Math.round(rawOpacity)))
    : undefined;

  return {
    enabled: Boolean(raw.enabled),
    opacity,
    clickThrough:
      raw.clickThrough === undefined
        ? defaultWindowPinSettings.clickThrough
        : Boolean(raw.clickThrough),
  };
}

export function pinnedOpacity({ opacity, clickThrough }: WindowPinSettings): number {
  return opacity ?? (clickThrough ? 80 : 100);
}

/**
 * 应用设置：每一项叫什么、是什么意思。文件里没有时算什么，读出来怎么用，写在 `stores/settings.ts` 的两张清单里。
 * 加一项就两边各加一行，漏了一边类型检查会说。
 */
export interface AppSettings {
  /** 常驻辅助打开了哪些功能，和星愿订单提醒的选项 */
  exploration?: import('./exploration').ExplorationSettings;
  /** 辅助功能开关状态；游戏关闭时保留，重新连接后自动运行 */
  explorationEnabled?: boolean;
  theme: 'light' | 'dark' | 'system';
  accentColor?: AccentColor; // 强调色
  language: 'system' | 'zh-CN' | 'zh-TW' | 'en-US' | 'ja-JP' | 'ko-KR' | 'vi-VN';
  backgroundImage?: string; // 背景图片路径
  backgroundOpacity?: number; // 背景图片不透明度 (0-100)
  winterSnowEnabled?: boolean;
  backgroundBlur?: number;
  /** 删除等危险操作是否需要二次确认 */
  confirmBeforeDelete?: boolean;
  /** 是否按游戏 UID 分账号隔离钓鱼与收获统计（默认 true；关闭后统一写入默认记录，不再识别 UID） */
  multiAccountStats?: boolean;
  /** 每个实例最多保留的日志条数（超出自动丢弃最旧的） */
  maxLogsPerInstance?: number;
  autoClearLogsOnLaunch?: boolean;
  logRetentionDays?: number;
  /** 区分旧版默认 0 与用户主动选择的保留策略，用于一次性迁移到默认 7 天 */
  logRetentionConfigured?: boolean;
  lastLogCleanupAt?: number;
  lastCacheCleanupAt?: number;
  windowSize?: WindowSize; // 窗口大小
  windowPosition?: WindowPosition; // 窗口位置
  /** 更新设置。完整 CDK / PAT 只存在于操作系统凭据库，这里仅保留非敏感元数据 */
  mirrorChyan?: MirrorChyanSettings;
  proxy?: ProxySettings; // 代理设置
  showOptionPreview?: boolean; // 是否在任务列表显示选项预览
  /** 是否启用界面轻动效（默认 true；系统减少动态效果优先） */
  interfaceMotionEnabled?: boolean;
  sidePanelExpanded?: boolean; // 右侧面板是否展开（连接+截图）
  connectionPanelExpanded?: boolean; // 连接设置卡片是否展开
  welcomeShownHash?: string; // 已显示过的 welcome 内容 hash，用于判断内容变化时重新弹窗
  rightPanelWidth?: number; // 右侧面板宽度
  rightPanelCollapsed?: boolean; // 右侧面板是否折叠
  addTaskPanelHeight?: number; // 添加任务面板高度
  devMode?: boolean; // 开发模式：显示开发者任务并允许 F5 刷新 UI
  onboardingCompleted?: boolean; // 新用户引导是否已完成
  setupVersion?: number; // 已完成的首次设置和使用须知版本
  preflightAcks?: string[]; // 运行前检查中选择不再提示的项目
  externalNotification?: ExternalNotificationSettings; // 外部通知设置（多渠道 + 投递条件）
  hotkeys?: HotkeySettings; // 快捷键设置
  minimap?: import('./minimap').MinimapSettings; // 独立透明悬浮小地图
  tcpCompatMode?: boolean; // 通信兼容模式，强制使用 TCP 而非 IPC
  webServerEnabled?: boolean; // Web 服务器是否启用（默认 false，重启生效）
  allowLanHttp?: boolean; // 已确认通过明文 HTTP 允许局域网访问（绑定 0.0.0.0，重启生效）
  webServerPort?: number; // Web 服务器监听端口（默认 12701，重启生效）
  publicOrigin?: string; // 反向代理 / 隧道场景下的可信公网 Origin（如 https://obsyc.example.com；显式 "" 关闭且不回退环境变量，字段缺失才回退；重启生效）
  minimizeToTray?: boolean; // 关闭时最小化到托盘（默认 false）
  /** 没有任务时断开游戏窗口，开始任务时再连接（默认 true）：一直捕获画面会让游戏在显示鼠标的界面掉帧 */
  releaseWindowWhenIdle?: boolean;
  /** Windows 连接时跳过 FramePool，规避部分设备的鼠标残影。 */
  win32CaptureCompatibility?: boolean;
  autoStartInstanceId?: string; // 启动后自动执行的实例 ID（为空或 undefined 表示不自动执行）
  autoRunOnLaunch?: boolean; // 非开机自启动的手动启动场景下，是否也自动执行选定的实例（默认 false）
  autoStartRemovedInstanceName?: string; // 被删除的自动执行配置名称（用于提示用户）
  /** 前置动作轮询设备就绪后、连接前的额外延迟秒数（默认 5，仅通过编辑 mxu.json 修改） */
  preActionConnectDelaySec?: number;
  /** 是否开启错误与崩溃诊断上报（帮助改进软件），默认 true；调试 / 开发版本强制关闭 */
  helpImproveSoftware?: boolean;
  /** 是否开启匿名功能与性能统计上报（帮助改进软件），默认 true；调试 / 开发版本强制关闭 */
  helpImproveUsageTelemetry?: boolean;
  /** Windows HDR 画面兼容模式：自动识别 / 强制浮点采集 / 关闭（默认 auto） */
  hdrCaptureMode?: HdrCaptureMode;
  /** Windows HDR 色调映射亮度补偿百分比（50-150，默认 100） */
  hdrBrightness?: number;
  /** 钓鱼数据悬浮窗设置（屏幕半透明 HUD） */
  fishingOverlay?: FishingOverlaySettings;
  /** 记住用户对点击穿透的选择，默认关闭 */
  windowPinClickThrough?: boolean;
  /** 仅记录手动选择的不透明度，不保存自动值。 */
  windowPinOpacity?: number;
  /** 是否开启视觉场景采样上报（钓鱼与白线路线，自动遮罩 UID），默认 true；调试 / 开发版本强制关闭 */
  helpImproveCoastalSamples?: boolean;
  /** 独立调试信息悬浮窗配置（默认关闭） */
  debugOverlay?: DebugOverlaySettings;
  /** Legacy import only. */
  aggregatorSource?: AggregatorSource;
  /** 玩的是哪个区服：游戏里的一天从什么时候开始，社区市场看哪边的数据，都跟着它 */
  gameServer?: GameServer;
}

// MXU 配置文件完整结构
export interface MxuConfig {
  version: string;
  instances: SavedInstance[];
  settings: AppSettings;
  /** 全局任务设置值：用于 interface.global_option 对应的 option */
  globalOptionValues?: Record<string, OptionValue>;
  recentlyClosed?: RecentlyClosedInstance[]; // 最近关闭的实例列表（最多30条）
  interfaceTaskSnapshot?: string[]; // 保存时 interface.json 中的任务名列表快照，用于检测新增任务
  newTaskNames?: string[]; // 用户尚未查看的新增任务名称列表
  /** 自定义强调色列表 */
  customAccents?: CustomAccent[];
  /** 最后激活的实例 ID */
  lastActiveInstanceId?: string;
  /** 是否已完成预设初始化（首次启动自动创建预设 tab） */
  presetInitialized?: boolean;
  /** Obsyc 默认页签布局版本，用于一次性更新默认预设。 */
  nikkiPresetVersion?: number;
}

// 默认窗口大小
export const defaultWindowSize: WindowSize = {
  width: 1280,
  height: 800,
};

// 默认 MirrorChyan 设置
export const defaultMirrorChyanSettings: MirrorChyanSettings = {
  channel: 'stable',
  autoUpdate: true,
  autoCheckIntervalMinutes: 30,
};

export const AUTO_UPDATE_INTERVALS = [15, 30, 60, 360] as const;
export function normalizeAutoUpdateInterval(minutes: number | undefined): number {
  return AUTO_UPDATE_INTERVALS.includes(minutes as typeof AUTO_UPDATE_INTERVALS[number]) ? minutes! : 30;
}

// 添加任务面板高度约束
export const addTaskPanelHeightMin = 100;
export const addTaskPanelHeightMax = 600;
export const defaultAddTaskPanelHeight = 192;
export const addTaskPanelResizeStep = 24;

export function clampAddTaskPanelHeight(value: number): number {
  return Math.max(addTaskPanelHeightMin, Math.min(addTaskPanelHeightMax, value));
}

export function normalizeAddTaskPanelHeight(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return defaultAddTaskPanelHeight;
  }
  return clampAddTaskPanelHeight(value);
}

// 默认强调色
export const defaultAccentColor: AccentColor = 'quece';

// 默认快捷键设置
export const defaultHotkeySettings: HotkeySettings = {
  startTasks: 'F10',
  stopTasks: 'F11',
  toggleDialogue: 'F9',
};

// 默认配置。没写的设置算什么，见 stores/settings.ts
export const defaultConfig: MxuConfig = {
  version: '1.0',
  instances: [],
  settings: { theme: 'system', language: 'system', mirrorChyan: defaultMirrorChyanSettings },
};

/**
 * 判断任意值是否是结构上可用的 MxuConfig。
 *
 * `parseJsonc` 解析失败时不抛异常而是返回 undefined，若不校验就会把 undefined
 * 当成配置一路传下去，直到访问 `config.instances` 时才炸。所有读盘路径都必须先过这里。
 */
export function isValidMxuConfig(value: unknown): value is MxuConfig {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const candidate = value as Partial<MxuConfig>;
  return (
    typeof candidate.version === 'string' &&
    Array.isArray(candidate.instances) &&
    typeof candidate.settings === 'object' &&
    candidate.settings !== null &&
    !Array.isArray(candidate.settings)
  );
}
