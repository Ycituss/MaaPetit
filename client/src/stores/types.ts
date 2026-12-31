import type { PageView } from '@/components/shell/pages';
import type { ChannelDeliveryResult } from '@/notifications/delivery';
import type {
  ProjectInterface,
  Instance,
  OptionValue,
  SavedDeviceInfo,
  ActionConfig,
} from '@/types/interface';
import type {
  MxuConfig,
  WindowSize,
  WindowPosition,
  UpdateChannel,
  GameServer,
  ProxySettings,
  RecentlyClosedInstance,
  HotkeySettings,
  ExternalNotificationConfig,
  ExternalNotificationDeliverySettings,
  FishingOverlaySettings,
  WindowPinSettings,
  DebugOverlaySettings,
} from '@/types/config';
import type {
  ConnectionStatus,
  TaskStatus,
  AdbDevice,
  Win32Window,
  GamescopeInstance,
} from '@/types/obsyc';
import type { AccentColor, CustomAccent } from '@/themes';
import type { CredentialStatus } from './credentials';
import type { Settings } from './settings';
import type { LockedSecretEntry, SecretLockStatus } from '@/utils/lockedSecrets';

/** 单个任务的运行状态 */
export type TaskRunStatus = 'idle' | 'pending' | 'running' | 'succeeded' | 'failed';

/** 日志条目类型 */
export type LogType = 'info' | 'success' | 'warning' | 'error' | 'agent' | 'focus';

/** 日志条目 */
export interface LogEntry {
  /** 异步消息到达时同页签的最后一条日志，仅供本次会话核对反馈范围。 */
  feedbackOrigin?: { afterId: string; taskId?: number };
  /** 仅本次会话保留，避免重新启动后把复用的框架编号关联到旧日志。 */
  taskEvent?: {
    kind: 'started' | 'succeeded' | 'failed' | 'unassigned';
    display?: string;
    phase?: import('@/utils/taskFailureFeedback').FailureFeedback['phase'];
    sourceInstanceId?: string;
    taskId?: number;
    name?: string;
    error?: string;
  };
  id: string;
  timestamp: Date;
  type: LogType;
  message: string;
  /** 可选的富文本 HTML 内容（用于 focus 消息） */
  html?: string;
}

// 定时执行状态信息
export interface ScheduleExecutionInfo {
  policyName: string;
  startTime: number; // timestamp
}

export interface ImportConfigOptions {
  /** 外部配置同步（如收到其他客户端触发的 config-changed）时保留本端当前选中的 Tab 与瞬态面板状态 */
  preserveLocalState?: boolean;
}

// 更新信息类型
export interface FullUpdatePackage {
  url: string;
  filename: string;
  size: number;
}

export interface GitHubFetchError {
  code:
    | 'rate_limited'
    | 'unauthorized'
    | 'forbidden'
    | 'not_found'
    | 'http'
    | 'network'
    | 'invalid_response'
    | 'no_releases'
    | 'all_sources_failed';
  reset_at?: number;
  status?: number;
  message?: string;
}

export interface UpdateInfo {
  hasUpdate: boolean;
  versionName: string;
  releaseNote: string;
  downloadUrl?: string;
  updateType?: 'incremental' | 'full';
  channel?: string;
  fileSize?: number;
  sha256?: string;
  filename?: string;
  downloadSource?: 'mirrorchyan' | 'github';
  fullPackage?: FullUpdatePackage;
  // MirrorChyan API 错误信息
  errorCode?: number;
  errorMessage?: string;
  // GitHub 免费线路失败的结构化原因（用于区分限流、Token 无效等）
  githubError?: GitHubFetchError;
}

// 下载进度类型
export interface DownloadProgress {
  sourceName?: string;
  downloadedSize: number;
  totalSize: number;
  speed: number;
  progress: number; // 0-100
}

// 下载状态类型
export type DownloadStatus = 'idle' | 'downloading' | 'completed' | 'failed';

// 安装状态类型
export type InstallStatus = 'idle' | 'installing' | 'completed' | 'failed';

// 更新完成信息（重启后显示）
export interface JustUpdatedInfo {
  previousVersion: string;
  newVersion: string;
  releaseNote: string;
  channel?: string;
}

// 全局快捷键注册失败信息
export interface GlobalHotkeyError {
  /** 注册失败的快捷键组合（如 Ctrl+F12） */
  combo: string;
  /** 是否为按键被其他程序占用导致的冲突 */
  conflict: boolean;
  /** 原始错误信息 */
  message: string;
}

export type { ChannelDeliveryResult, DeliveryStatus, DeliveryPhase, SegmentState } from '@/notifications/delivery';
export type DeliverySource = 'run' | 'test' | 'radiant';

export interface DeliveryHistory {
  generation: number;
  manual: ReadonlyMap<string, {
    generation: number;
    started: number;
    result: ChannelDeliveryResult | null;
  }>;
  latest: { at: number; source: DeliverySource; results: ChannelDeliveryResult[] } | null;
}

/** 改这几个设置的函数不叫它们的名字，例如 `setBackgroundEffects` 一次改两个 */
type ChangedByAnotherName = keyof Pick<
  Settings,
  'backgroundOpacity' | 'backgroundBlur' | 'logRetentionConfigured' | 'preflightAcks' | 'autoStartRemovedInstanceName' | 'explorationSettings' | 'mirrorChyanSettings'
>;
/** 改了就行、别的什么都不用做的设置：下面没有给它写专门的函数，也就是没有哪个叫 `set`、`update` 或 `toggle` 加上它的名字 */
type PlainSetting = Exclude<
  { [Name in keyof Settings]-?: Extract<keyof AppState, `${'set' | 'update' | 'toggle'}${Capitalize<Name>}${string}`> extends never ? Name : never }[keyof Settings],
  ChangedByAnotherName
>;

export interface AppState extends Settings {
  /** 改一个设置，什么别的都不用做时用它。改了还要通知主机、换主题之类的，下面各有专门的函数，这里不收 */
  changeSetting: <Name extends PlainSetting>(name: Name, value: Settings[Name]) => void;

  // 配置持久化保护（防止启动早期空状态覆盖用户配置）
  configPersistenceReady: boolean;
  setConfigPersistenceReady: (ready: boolean) => void;

  // 多账户/便携目录降级模式：当前账户无法解密的 enc:v2: 敏感项元数据
  lockedSecrets: LockedSecretEntry[];
  secretStoreError: string | null;
  setLockedSecretStatus: (status: SecretLockStatus) => void;
  /** 保存成功后按上传快照的下标重映射旧版无 id 通知渠道的合成键 */
  applyLegacyChannelIdRemap: (remap: ReadonlyMap<string, string>) => void;
  resetLockedConfigSecrets: () => Promise<boolean>;

  // 主题和语言
  setInterfaceMotionEnabled: (enabled: boolean) => void;
  setGameServer: (server: GameServer) => void;
  customAccents: CustomAccent[];
  setTheme: (theme: Settings['theme']) => void;
  setAccentColor: (accent: AccentColor) => void;
  setLanguage: (lang: Settings['language']) => void;
  setBackgroundImage: (path?: string) => void;
  setBackgroundEffects: (opacity: number, blur: number) => void;
  setWinterSnowEnabled: (enabled: boolean) => void;
  setMaxLogsPerInstance: (value: number) => void;
  setAutoClearLogsOnLaunch: (enabled: boolean) => void;
  setLogRetentionDays: (days: number) => void;
  setLastLogCleanupAt: (timestamp: number) => void;
  setLastCacheCleanupAt: (timestamp: number) => void;
  setHelpImproveSoftware: (enabled: boolean) => void;
  setHelpImproveUsageTelemetry: (enabled: boolean) => void;
  setHelpImproveCoastalSamples: (enabled: boolean) => void;
  /** 一键开启或关闭全部「帮助改进软件」遥测与采样开关 */
  setAllHelpImprove: (enabled: boolean) => void;
  addCustomAccent: (accent: CustomAccent) => void;
  updateCustomAccent: (id: string, accent: CustomAccent) => void;
  removeCustomAccent: (id: string) => void;
  reorderCustomAccents: (oldIndex: number, newIndex: number) => void;

  // 当前页面
  currentPage: PageView;
  setCurrentPage: (page: PageView) => void;

  /** 进入设置页后需要自动滚动到的分区 id（如 'update'），由 SettingsPage 消费后清空 */
  settingsTargetSection: string | { failure: import('@/utils/taskFailureFeedback').FailureFeedback } | null;
  setSettingsTargetSection: (section: string | null) => void;

  // 调试选项（不落盘，每次启动默认关闭）
  saveDraw: boolean;
  setSaveDraw: (enabled: boolean) => void;

  // Interface 数据
  projectInterface: ProjectInterface | null;
  interfaceTranslations: Record<string, Record<string, string>>;
  basePath: string; // exe 所在目录（资源路径）
  dataPath: string; // 数据目录（macOS: ~/Library/Application Support/MXU/，其他平台同 basePath）
  setProjectInterface: (pi: ProjectInterface) => void;
  setInterfaceTranslations: (lang: string, translations: Record<string, string>) => void;
  setBasePath: (path: string) => void;
  setDataPath: (path: string) => void;

  // 多开实例
  instances: Instance[];
  activeInstanceId: string | null;
  nextInstanceNumber: number;
  createInstance: (name?: string, exactName?: boolean, options?: { blank?: boolean }) => string;
  removeInstance: (id: string) => void;
  setActiveInstance: (id: string) => void;
  updateInstance: (id: string, updates: Partial<Instance>) => void;
  renameInstance: (id: string, newName: string) => void;
  reorderInstances: (oldIndex: number, newIndex: number) => void;

  // 获取活动实例
  getActiveInstance: () => Instance | null;

  // 任务操作
  addTaskToInstance: (
    instanceId: string,
    task: { name: string; option?: string[]; description?: string },
    options?: { prepend?: boolean },
  ) => void;
  /** v2.3.0: 应用预设配置到实例 */
  applyPreset: (instanceId: string, presetName: string) => void;
  /** v2.3.0: 跳过预设选择（本次会话内该实例不再显示预设选择界面） */
  skipPreset: (instanceId: string) => void;
  /** v2.3.0: 记录本次会话中已跳过预设选择的实例 ID 集合（不持久化） */
  skippedPresetInstanceIds: Set<string>;
  /** v2.3.0: 是否已完成预设初始化（首次启动自动建立预设 tab） */
  presetInitialized: boolean;
  nikkiPresetVersion: number;
  setPresetInitialized: (value: boolean) => void;
  /** 添加 MXU 特殊任务到实例 */
  addMxuSpecialTask: (
    instanceId: string,
    taskName: string,
    initialValues?: Record<string, string>,
    taskOptions?: {
      enabled?: boolean;
      expanded?: boolean;
      customName?: string;
      /** 覆盖 switch 选项的初始值（key 为选项 key，value 为 boolean） */
      switchOverrides?: Record<string, boolean>;
    },
  ) => string;
  removeTaskFromInstance: (instanceId: string, taskId: string) => void;
  reorderTasks: (instanceId: string, oldIndex: number, newIndex: number) => void;
  toggleTaskEnabled: (instanceId: string, taskId: string) => void;
  setTaskRunOnce: (instanceId: string, taskId: string, runOnce: boolean) => void;
  clearAllTaskRunOnce: (instanceId: string) => void;
  toggleTaskExpanded: (instanceId: string, taskId: string) => void;
  toggleOptionCollapsed: (instanceId: string, taskId: string, optionKey: string) => void;
  setTaskOptionValue: (
    instanceId: string,
    taskId: string,
    optionKey: string,
    value: OptionValue,
  ) => void;
  /** 全局任务设置值（对应 interface.global_option），跨实例/配置共享 */
  globalOptionValues: Record<string, OptionValue>;
  setGlobalOptionValue: (optionKey: string, value: OptionValue) => void;
  selectAllTasks: (instanceId: string, enabled: boolean) => void;
  collapseAllTasks: (instanceId: string, expanded: boolean) => void;
  renameTask: (instanceId: string, taskId: string, newName: string) => void;

  // 任务右键菜单操作
  duplicateTask: (instanceId: string, taskId: string) => void;
  moveTaskUp: (instanceId: string, taskId: string) => void;
  moveTaskDown: (instanceId: string, taskId: string) => void;
  moveTaskToTop: (instanceId: string, taskId: string) => void;
  moveTaskToBottom: (instanceId: string, taskId: string) => void;

  // 实例右键菜单操作
  duplicateInstance: (instanceId: string) => string;

  // 全局 UI 状态
  showAddTaskPanel: boolean;
  setShowAddTaskPanel: (show: boolean) => void;

  // 最近添加的任务 ID（用于自动滚动和展开）
  lastAddedTaskId: string | null;
  clearLastAddedTaskId: () => void;

  // 正在播放入场动画的任务 ID 列表
  animatingTaskIds: string[];
  removeAnimatingTaskId: (taskId: string) => void;

  // 标签页动画状态
  animatingTabIds: string[];
  closingTabIds: string[];
  removeAnimatingTabId: (tabId: string) => void;
  startTabCloseAnimation: (tabId: string) => void;

  // 新增任务名称列表
  newTaskNames: string[];
  removeNewTaskName: (name: string) => void;

  // 国际化文本解析
  resolveI18nText: (text: string | undefined, lang: string) => string;

  // 配置导入
  importConfig: (config: MxuConfig, options?: ImportConfigOptions) => string[];

  // ObsycFramework 状态
  obsycInitialized: boolean;
  obsycVersion: string | null;
  setObsycInitialized: (initialized: boolean, version?: string) => void;

  // 实例运行时状态
  instanceConnectionStatus: Record<string, ConnectionStatus>;
  instanceResourceLoaded: Record<string, boolean>;
  instanceCurrentTaskId: Record<string, number | null>;
  instanceTaskStatus: Record<string, TaskStatus | null>;

  /**
   * 设置连接状态。从「已连接」变为「未连接」时默认清空该实例的日志和任务结果；
   * 只断开游戏窗口（实例和资源都还在）时传 keepRuntimeState 保留它们。
   */
  setInstanceConnectionStatus: (
    instanceId: string,
    status: ConnectionStatus,
    options?: { keepRuntimeState?: boolean },
  ) => void;
  setInstanceResourceLoaded: (instanceId: string, loaded: boolean) => void;
  setInstanceCurrentTaskId: (instanceId: string, taskId: number | null) => void;
  setInstanceTaskStatus: (instanceId: string, status: TaskStatus | null) => void;

  // 选中的控制器和资源
  selectedController: Record<string, string>;
  selectedResource: Record<string, string>;
  setSelectedController: (instanceId: string, controllerName: string) => void;
  setSelectedResource: (instanceId: string, resourceName: string) => void;

  // 设备信息保存
  setInstanceSavedDevice: (instanceId: string, savedDevice: SavedDeviceInfo) => void;

  addPreAction: (
    instanceId: string,
    action: ActionConfig,
    dedup?: { field: 'program'; value: string },
  ) => boolean;
  updatePreAction: (instanceId: string, actionId: string, updates: Partial<ActionConfig>) => void;
  removePreAction: (instanceId: string, actionId: string) => void;
  reorderPreActions: (instanceId: string, oldIndex: number, newIndex: number) => void;
  renamePreAction: (instanceId: string, actionId: string, name: string) => void;
  duplicatePreAction: (instanceId: string, actionId: string) => void;

  // 设备列表缓存
  cachedAdbDevices: AdbDevice[];
  cachedWin32Windows: Win32Window[];
  cachedWlrootsSockets: string[];
  cachedGamescopeInstances: GamescopeInstance[];
  setCachedAdbDevices: (devices: AdbDevice[]) => void;
  setCachedWin32Windows: (windows: Win32Window[]) => void;
  setCachedWlrootsSockets: (sockets: string[]) => void;
  setCachedGamescopeInstances: (instances: GamescopeInstance[]) => void;

  // 从后端恢复 OBSYC 运行时状态
  restoreBackendStates: (
    states: {
      instances: Record<
        string,
        {
          connected: boolean;
          resourceLoaded: boolean;
          taskerInited: boolean;
          isRunning: boolean;
          activeRun?: import('@/services/obsycService').ActiveRun;
          taskRunState: {
            statuses: Record<string, string>;
            mappings: Record<string, string>;
            pendingTaskIds: number[];
            currentTaskIndex: number;
            overallStatus: string | null;
          };
        }
      >;
      cachedAdbDevices: AdbDevice[];
      cachedWin32Windows: Win32Window[];
      cachedWlrootsSockets: string[];
      cachedGamescopeInstances: GamescopeInstance[];
    },
    options?: { skipRunningState?: boolean; skipRunningFor?: ReadonlySet<string> },
  ) => void;

  // 右侧面板折叠状态
  toggleSidePanelExpanded: () => void;

  // 右侧面板宽度和折叠状态
  setRightPanelWidth: (width: number) => void;
  setRightPanelCollapsed: (collapsed: boolean) => void;

  // 添加任务面板高度
  setAddTaskPanelHeight: (height: number) => void;

  // 卡片展开状态
  setConnectionPanelExpanded: (expanded: boolean) => void;

  // 窗口大小
  setWindowSize: (size: WindowSize) => void;

  // 窗口位置
  setWindowPosition: (position: WindowPosition | undefined) => void;

  // MirrorChyan 更新设置
  // 完整 CDK / PAT 只存在于操作系统凭据库，前端仅保留非敏感元数据。
  /** 最近一次凭据状态查询结果（含存储可用性、末四位等） */
  credentialStatus: CredentialStatus | null;
  refreshCredentialStatus: () => Promise<void>;
  saveMirrorChyanCdk: (cdk: string) => Promise<void>;
  clearMirrorChyanCdk: () => Promise<void>;
  saveMirrorChyanGithubPat: (githubPat: string) => Promise<void>;
  clearMirrorChyanGithubPat: () => Promise<void>;
  setMirrorChyanChannel: (channel: UpdateChannel) => void;
  setMirrorChyanAutoUpdate: (enabled: boolean) => void;
  setMirrorChyanAutoCheckInterval: (minutes: number) => void;
  setMirrorChyanCustomMirrors: (mirrors: string[]) => void;
  setMirrorChyanCustomMirrorsOnly: (only: boolean) => void;

  // 代理设置
  setProxySettings: (settings: ProxySettings | undefined) => void;

  // 快捷键设置
  setHotkeys: (hotkeys: HotkeySettings) => void;

  // 独立透明悬浮小地图配置
  updateMinimapSettings: (patch: Partial<import('@/types/minimap').MinimapSettings>) => void;

  // 全局快捷键注册失败信息（不落盘，仅本次运行）
  globalHotkeyError: GlobalHotkeyError | null;
  setGlobalHotkeyError: (err: GlobalHotkeyError | null) => void;

  // Welcome 弹窗显示记录
  setWelcomeShownHash: (hash: string) => void;

  // 开发模式
  setDevMode: (devMode: boolean) => void;

  // 独立调试信息悬浮窗
  setDebugOverlay: (patch: Partial<DebugOverlaySettings>) => void;

  // 常驻辅助
  setExplorationEnabledPreference: (enabled: boolean) => void;
  setExplorationFeature: (key: import('@/types/exploration').ExplorationFeature | 'starOrderMuted', enabled: boolean) => void;
  setStarOrderOptions: (value: import('@/types/exploration').StarOrderOptions) => void;

  // Web 服务器
  setWebServerEnabled: (enabled: boolean) => void;
  setAllowLanAccess: (enabled: boolean) => void;
  setWebServerPort: (port: number) => void;

  /** 反向代理 / 隧道场景下的可信公网 Origin（留空关闭，重启生效） */
  publicOrigin: string;
  setPublicOrigin: (origin: string) => void;

  /** 配置文件是否显式包含 publicOrigin 字段；区分「显式清空关闭」与「未配置可回退环境变量」 */
  publicOriginConfigured: boolean;

  /** 后端真实 OS（运行时从后端获取，'' = 未知；用于控制器平台过滤、更新资产匹配等，不持久化） */
  backendOS: string;
  backendArch: string;
  setBackendOS: (os: string, arch: string) => void;

  // 托盘设置
  setMinimizeToTray: (enabled: boolean) => void;

  // 多账号统计隔离
  setMultiAccountStats: (enabled: boolean) => void;

  // Windows HDR 画面兼容设置
  setHdrCaptureMode: (mode: 'auto' | 'force' | 'off') => void;
  setHdrBrightness: (brightness: number) => void;

  // 钓鱼数据悬浮窗
  fishingOverlayPreview: boolean;
  fishingOverlayPreviewResetNonce: number;
  setFishingOverlay: (patch: Partial<FishingOverlaySettings>) => void;
  setFishingOverlayPreview: (preview: boolean) => void;
  bumpFishingOverlayPreviewReset: () => void;
  resetFishingOverlayPosition: () => void;

  // 主窗口置顶（Pin）与置顶态透明度
  setWindowPin: (patch: Partial<WindowPinSettings>) => void;

  // 是否为开机自启动模式（无人值守，跳过阻塞式弹窗）
  isAutoStartMode: boolean;
  setIsAutoStartMode: (mode: boolean) => void;

  // 启动后自动执行的实例 ID
  setAutoStartInstanceId: (id: string | undefined) => void;

  // 手动启动时是否也自动执行
  setAutoRunOnLaunch: (enabled: boolean) => void;

  // 新用户引导
  setOnboardingCompleted: (completed: boolean) => void;

  // 首次设置与运行前检查
  setSetupVersion: (version: number) => void;
  acknowledgePreflight: (id: string) => void;

  // 外部通知（多渠道 + 投递条件）
  setExternalNotificationDelivery: (patch: Partial<ExternalNotificationDeliverySettings>) => void;
  addExternalNotificationConfig: (config: ExternalNotificationConfig) => boolean;
  updateExternalNotificationConfig: (id: string, config: ExternalNotificationConfig) => void;
  removeExternalNotificationConfig: (id: string, index?: number) => void;
  /** 最近一次发送结果（内存态，不落盘） */
  notificationDeliveryHistory: DeliveryHistory;
  beginNotificationDispatch: (targets: readonly Pick<ChannelDeliveryResult, 'id' | 'type'>[], source: DeliverySource) => number;
  finishNotificationDispatch: (generation: number, results: ChannelDeliveryResult[], source: DeliverySource) => void;

  // 更新检查状态
  updateInfo: UpdateInfo | null;
  updateCheckLoading: boolean;
  showUpdateDialog: boolean;
  setUpdateInfo: (info: UpdateInfo | null) => void;
  setUpdateCheckLoading: (loading: boolean) => void;
  setShowUpdateDialog: (show: boolean) => void;

  // 下载状态
  downloadStatus: DownloadStatus;
  downloadProgress: DownloadProgress | null;
  downloadSavePath: string | null;
  downloadError: string | null;
  /** 下载速度持续低于阈值的起始时间戳，速度回升或下载结束时置为 null */
  slowDownloadSince: number | null;
  setDownloadStatus: (status: DownloadStatus) => void;
  setDownloadProgress: (progress: DownloadProgress | null) => void;
  setDownloadSavePath: (path: string | null) => void;
  setDownloadError: (error: string | null) => void;
  resetDownloadState: () => void;

  // 安装状态
  showInstallConfirmModal: boolean;
  installStatus: InstallStatus;
  installError: string | null;
  installFallbackDir: string | null;
  justUpdatedInfo: JustUpdatedInfo | null;
  /** 自动安装待执行标记（由 tryAutoInstallUpdate 设置，InstallConfirmModal 消费） */
  autoInstallPending: boolean;
  setShowInstallConfirmModal: (show: boolean) => void;
  setInstallStatus: (status: InstallStatus) => void;
  setInstallError: (error: string | null) => void;
  setInstallFallbackDir: (dir: string | null) => void;
  setJustUpdatedInfo: (info: JustUpdatedInfo | null) => void;
  setAutoInstallPending: (pending: boolean) => void;
  resetInstallState: () => void;

  // 最近关闭的实例
  recentlyClosed: RecentlyClosedInstance[];
  reopenRecentlyClosed: (id: string) => string | null;
  removeFromRecentlyClosed: (id: string) => void;
  clearRecentlyClosed: () => void;

  // 任务运行状态（只读缓存，由 restoreBackendStates 从后端填充）
  instanceTaskRunStatus: Record<string, Record<string, TaskRunStatus>>;
  obsycTaskIdMapping: Record<string, Record<number, string>>;
  instancePendingTaskIds: Record<string, number[]>;
  instanceCurrentTaskIndex: Record<string, number>;
  /** 通过 selectedTaskId 反查 obsycTaskId（用于 pipeline override） */
  findObsycTaskIdBySelectedTaskId: (instanceId: string, selectedTaskId: string) => number | null;
  /** 清空指定实例的本地任务运行状态缓存 */
  clearTaskRunStatus: (instanceId: string) => void;

  // 定时执行状态
  scheduleExecutions: Record<string, ScheduleExecutionInfo>;
  clearScheduleExecution: (instanceId: string) => void;

  // 日志管理
  instanceLogs: Record<string, LogEntry[]>;
  addLog: (instanceId: string, log: Omit<LogEntry, 'id' | 'timestamp'>) => void;
  clearLogs: (instanceId: string) => void;
  clearControllerRuntimeState: (instanceId: string) => void;

  // 回调 ID 与名称的映射
  ctrlIdToName: Record<number, string>;
  ctrlIdToType: Record<number, 'device' | 'window'>;
  instanceCtrlIds: Record<string, number[]>;
  resIdToName: Record<number, string>;
  resBatchInfo: Record<number, { isFirst: boolean; isLast: boolean }>;
  taskIdToName: Record<number, string>;
  entryToTaskName: Record<string, string>;
  registerCtrlIdName: (
    instanceId: string,
    ctrlId: number,
    name: string,
    type: 'device' | 'window',
  ) => void;
  registerResIdName: (resId: number, name: string) => void;
  registerResBatch: (resIds: number[]) => void;
  registerTaskIdName: (taskId: number, name: string) => void;
  registerEntryTaskName: (entry: string, name: string) => void;
  getCtrlName: (ctrlId: number) => string | undefined;
  getCtrlType: (ctrlId: number) => 'device' | 'window' | undefined;
  getResName: (resId: number) => string | undefined;
  getResBatchInfo: (resId: number) => { isFirst: boolean; isLast: boolean } | undefined;
}
