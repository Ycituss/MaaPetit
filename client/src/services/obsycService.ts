// ObsycFramework 服务层
// 封装 Tauri 命令调用，提供前端友好的 API

import { Win32ScreencapMethod } from '@/types/obsyc';
import { invoke } from '@tauri-apps/api/core';
import { listen, UnlistenFn } from '@tauri-apps/api/event';
import type {
  AdbDevice,
  Win32Window,
  GamescopeInstance,
  ControllerConfig,
  AgentConfig,
  TaskConfig,
  ControllerTelemetryInfo,
  InstanceRuntimeInfo,
  ReleaseControllerOutcome,
} from '@/types/obsyc';
import { MXU_LAUNCH_ENTRY, MXU_NOTIFY_ENTRY, MXU_WEBHOOK_ENTRY, redactSecretsInText } from '@/tasks';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import i18n from '@/i18n';
import { apiDelete, apiGet, apiPost, apiPut, getApiBase } from '@/utils/hostClient';
import * as wsService from '@/services/wsService';
import { useAppStore } from '@/stores/appStore';

const log = loggers.obsyc;
// 这些入口的参数可能包含命令行、通知正文或带凭据的 URL，只记录入口。
const privateQueueEntries = new Set([MXU_LAUNCH_ENTRY, MXU_NOTIFY_ENTRY, MXU_WEBHOOK_ENTRY]);

export interface MacOSPermissions {
  screen_capture: boolean;
  accessibility: boolean;
}

function localizeControllerError(error: unknown): unknown {
  const message = error instanceof Error ? error.message : String(error);
  if (message.includes('MACOS_PERMISSIONS_REQUIRED')) {
    return new Error(i18n.t('controller.macosPermissionsRequired'));
  }
  if (message.includes('MACOS_UNSUPPORTED_PLATFORM')) {
    return new Error(i18n.t('controller.macosUnsupportedPlatform'));
  }
  if (message.includes('MACOS_OBSYCFW_VERSION_REQUIRED')) {
    return new Error(i18n.t('controller.macosVersionRequired'));
  }
  if (message.includes('MACOS_VERSION_DETECTION_FAILED')) {
    return new Error(i18n.t('controller.macosSystemVersionDetectionFailed'));
  }
  if (message.includes('MACOS_VERSION_REQUIRED')) {
    return new Error(i18n.t('controller.macosSystemVersionRequired'));
  }
  if (message.includes('LINUX_OBSYCFW_VERSION_REQUIRED')) {
    return new Error(i18n.t('controller.linuxVersionRequired'));
  }
  return error;
}

/**
 * 从后端获取最新缓存截图，转换为 base64 data URL（浏览器专用）
 *
 * 后端截图循环（ScreenshotService）负责驱动 post_screencap，此处仅读取缓存。
 */
async function fetchScreenshotDataUrl(instanceId: string): Promise<string> {
  const resp = await fetch(`${getApiBase()}/obsyc/instances/${instanceId}/screenshot`, { method: 'POST' });
  if (!resp.ok) return '';
  const ct = resp.headers.get('content-type') ?? '';
  if (ct.includes('image/')) {
    const blob = await resp.blob();
    return new Promise<string>((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = () => resolve('');
      reader.readAsDataURL(blob);
    });
  }
  // fallback: JSON { dataUrl: string }
  const json = (await resp.json()) as { dataUrl?: string };
  return json.dataUrl ?? '';
}

function syncObsycVersionToStore(version: string): void {
  try {
    useAppStore.getState().setObsycInitialized(true, version);
  } catch (err) {
    log.debug('同步 ObsycFramework 版本到 store 失败:', err);
  }
}

/** ObsycFramework 回调事件载荷 */
export interface ObsycCallbackEvent {
  instance_id?: string;
  /** 消息类型，如 "Resource.Loading.Succeeded", "Controller.Action.Succeeded", "Tasker.Task.Succeeded" */
  message: string;
  /** 详细数据 JSON 字符串 */
  details: string;
}

/** 回调消息详情（通用字段） */
export interface ObsycCallbackDetails {
  screencap_method?: string;
  screencap_fallback?: boolean;
  error?: string;
  res_id?: number;
  ctrl_id?: number;
  task_id?: number;
  path?: string;
  type?: string;
  hash?: string;
  uuid?: string;
  action?: string;
  param?: unknown;
  entry?: string;
  name?: string;
}

/** ObsycFramework 服务 */
type StopOutcome = 'requested' | 'alreadyStopping' | 'noLongerActive';

export type ActiveRun = {
  id: string;
  startedAt: number;
  trigger: 'manual' | 'startup' | 'schedule';
  policy: string | null;
};

export const obsycService = {
  async getMacOSPermissions(): Promise<MacOSPermissions> {
    return apiGet<MacOSPermissions>('/obsyc/macos-permissions');
  },

  async requestMacOSPermissions(settings?: 'ScreenCapture' | 'Accessibility'): Promise<MacOSPermissions> {
    return isTauri()
      ? invoke<MacOSPermissions>('obsyc_request_macos_permissions', { settings: settings ?? null })
      : apiPost<MacOSPermissions>('/obsyc/macos-permissions', { settings: settings ?? null });
  },
  /**
   * 初始化 ObsycFramework
   * @param libDir ObsycFramework 库目录（可选，默认从 exe 目录/obsycfw 加载）
   * @returns 版本号
   */
  async init(libDir?: string): Promise<string> {
    log.info('初始化 ObsycFramework, libDir:', libDir || '(默认)');

    if (!isTauri()) {
      // 浏览器模式：查询后端是否已初始化，直接复用 Tauri WebView 的初始化结果
      const result = await apiGet<{ initialized: boolean; version: string | null }>(
        '/obsyc/initialized',
      );
      const version = result.version ?? '';
      if (result.initialized) {
        syncObsycVersionToStore(version || 'unknown');
        log.info('ObsycFramework 已初始化 (HTTP)，版本:', version || '(未知)');
      } else {
        log.warn('ObsycFramework 后端尚未初始化');
      }
      return version;
    }

    const version = await invoke<string>('obsyc_init', { libDir: libDir || null });
    syncObsycVersionToStore(version);
    log.info('ObsycFramework 版本:', version);
    return version;
  },

  /**
   * 获取 ObsycFramework 版本
   */
  async getVersion(): Promise<string> {
    log.debug('获取 ObsycFramework 版本...');
    if (!isTauri()) {
      const result = await apiGet<{ initialized: boolean; version: string | null }>(
        '/obsyc/initialized',
      );
      const version = result.version ?? '';
      if (version) syncObsycVersionToStore(version);
      return version;
    }
    const version = await invoke<string>('obsyc_get_version');
    syncObsycVersionToStore(version);
    log.info('ObsycFramework 版本:', version);
    return version;
  },

  /**
   * 检查 ObsycFramework 版本是否满足最小要求
   */
  async checkVersion(): Promise<{ current: string; minimum: string; is_compatible: boolean }> {
    log.debug('检查 ObsycFramework 版本...');
    if (!isTauri()) {
      // 浏览器模式：从已初始化信息推断版本（后端已完成版本校验）
      const result = await apiGet<{ initialized: boolean; version: string | null }>(
        '/obsyc/initialized',
      );
      return {
        current: result.version ?? '',
        minimum: '',
        is_compatible: result.initialized,
      };
    }
    const result = await invoke<{ current: string; minimum: string; is_compatible: boolean }>(
      'obsyc_check_version',
    );
    log.info('版本检查结果:', result);
    return result;
  },

  /**
   * 查找 ADB 设备
   */
  async findAdbDevices(): Promise<AdbDevice[]> {
    log.info('搜索 ADB 设备...');
    const devices = await apiGet<AdbDevice[]>('/obsyc/devices');
    log.info('找到 ADB 设备:', devices.length, '个');
    devices.forEach((device, i) => {
      log.debug(
        `  设备[${i}]: name=${device.name}, address=${device.address}, adb_path=${device.adb_path}`,
      );
    });
    return devices;
  },

  /**
   * 查找桌面窗口（Win32/macOS）
   * @param classRegex 窗口类名正则表达式（仅 Win32/Gamepad，可选）
   * @param windowRegex 窗口标题正则表达式（可选）
   */
  async findWin32Windows(classRegex?: string, windowRegex?: string, quiet = false): Promise<Win32Window[]> {
    try {
      if (!quiet) {
        log.info(
          '搜索桌面窗口, classRegex:',
          classRegex || '(无)',
          ', windowRegex:',
          windowRegex || '(无)',
        );
      }
      const params = new URLSearchParams();
      if (classRegex) params.set('class_regex', classRegex);
      if (windowRegex) params.set('window_regex', windowRegex);
      const query = params.toString();
      const windows = await apiGet<Win32Window[]>(`/obsyc/windows${query ? `?${query}` : ''}`);
      if (!quiet) log.info('找到桌面窗口:', windows.length, '个');
      windows.forEach((win, i) => {
        log.debug(
          `  窗口[${i}]: handle=${win.handle}, class=${win.class_name}, name=${win.window_name}`,
        );
      });
      return windows;
    } catch (err) {
      log.error('搜索桌面窗口失败:', err);
      throw localizeControllerError(err);
    }
  },

  /** 窗口匹配失败后单独查询原因，保留正常搜索的连接缓存。 */
  async diagnoseWin32WindowSearch(classRegex?: string, windowRegex?: string): Promise<string> {
    if (!classRegex || !windowRegex) return 'controller.noWindowsHint';
    try {
      const reason = await apiGet<string>('/obsyc/windows?' + new URLSearchParams({
        class_regex: classRegex,
        window_regex: windowRegex,
        diagnostics: 'true',
      }).toString());
      return 'controller.' + reason;
    } catch {
      return 'controller.noWindowsHint';
    }
  },

  /**
   * 查找 WlRoots 可用的 Wayland socket
   */
  async findWlrootsSockets(quiet = false): Promise<string[]> {
    if (!quiet) log.info('搜索 WlRoots socket...');
    const sockets = await apiGet<string[]>('/obsyc/wlroots-sockets');
    if (!quiet) {
      log.info('找到 WlRoots socket:', sockets.length, '个');
      sockets.forEach((socket, i) => {
        log.debug(`  socket[${i}]: ${socket}`);
      });
    }
    return sockets;
  },

  /**
   * 查找 gamescope 实例（同一 display 上的截图节点 + libei 输入 socket）
   */
  async findGamescopeInstances(quiet = false): Promise<GamescopeInstance[]> {
    if (!quiet) log.info('搜索 gamescope 实例...');
    const instances = await apiGet<GamescopeInstance[]>('/obsyc/gamescope-instances');
    if (!quiet) {
      log.info('找到 gamescope 实例:', instances.length, '个');
      instances.forEach((inst, i) => {
        log.debug(
          `  实例[${i}]: display_no=${inst.display_no}, pipewire_node_id=${inst.pipewire_node_id}, eis_socket_path=${inst.eis_socket_path}`,
        );
      });
    }
    return instances;
  },

  /**
   * 创建实例
   * @param instanceId 实例 ID
   */
  async createInstance(instanceId: string): Promise<void> {
    log.info('创建实例:', instanceId);
    await apiPut(`/obsyc/instances/${encodeURIComponent(instanceId)}`, {});
    log.info('创建实例成功:', instanceId);
  },

  /**
   * 销毁实例
   * @param instanceId 实例 ID
   */
  async destroyInstance(instanceId: string): Promise<void> {
    log.info('销毁实例:', instanceId);
    await apiDelete(`/obsyc/instances/${encodeURIComponent(instanceId)}`);
    log.info('销毁实例成功:', instanceId);
  },

  /**
   * 只断开游戏窗口，保留实例、已加载的资源、运行日志和任务结果
   * @param instanceId 实例 ID
   */
  async releaseController(instanceId: string): Promise<ReleaseControllerOutcome> {
    const { outcome } = await apiPost<{ outcome: ReleaseControllerOutcome }>(
      `/obsyc/instances/${encodeURIComponent(instanceId)}/disconnect`,
      {},
    );
    log.info('游戏窗口释放结果:', instanceId, outcome);
    return outcome;
  },

  /**
   * 开始任务期间占用游戏窗口，避免桌面端在中途空闲断开
   * @param instanceId 实例 ID
   * @returns 释放占用的函数（可重复调用）
   */
  async holdWindow(instanceId: string): Promise<() => Promise<void>> {
    const hold = `/obsyc/instances/${encodeURIComponent(instanceId)}/window-hold`;
    const { holdId } = await apiPost<{ holdId: number }>(hold, {});
    let released = false;
    return async () => {
      if (released) return;
      released = true;
      await apiDelete(`${hold}/${holdId}`);
    };
  },

  /**
   * 连接控制器（异步，通过回调通知完成状态）
   * @param instanceId 实例 ID
   * @param requested 控制器配置
   * @returns 连接请求 ID，通过监听 obsyc-callback 事件获取完成状态
   */
  async connectController(instanceId: string, requested: ControllerConfig, runId?: string): Promise<number> {
    // 所有入口在新连接时读取同一设置，不修改已保存的控制器配置或运行中的连接。
    const compatible = requested.type === 'Win32' && useAppStore.getState().win32CaptureCompatibility === true;
    const config = compatible ? {
      ...requested,
      screencap_method: Number(Win32ScreencapMethod.DXGI_DesktopDup_Window),
      screencap_fallbacks: [Number(Win32ScreencapMethod.ScreenDC), Number(Win32ScreencapMethod.PrintWindow)],
    } : requested;
    if (config.type === 'Win32') {
      log.info('Win32 截图方式及回退顺序:', instanceId, {
        compatible, primary: config.screencap_method, fallbacks: config.screencap_fallbacks,
      });
    }
    log.info('连接控制器, 实例:', instanceId, '类型:', config.type);
    log.debug('控制器配置:', config);

    try {
      if (!isTauri()) {
        log.info('浏览器环境，调用 HTTP API 连接控制器');
        const result = await apiPost<{ connId: number }>(
          `/obsyc/instances/${instanceId}/connect` + (runId ? '?run_id=' + encodeURIComponent(runId) : ''),
          config,
        );
        return result.connId;
      }

      const ctrlId = await invoke<number>('obsyc_connect_controller', {
        runId,
        instanceId,
        config,
      });
      log.info('控制器连接请求已发送, ctrlId:', ctrlId);
      return ctrlId;
    } catch (err) {
      log.error('控制器连接请求失败:', err);
      throw localizeControllerError(err);
    }
  },

  /**
   * 加载资源（异步，通过回调通知完成状态）
   * @param instanceId 实例 ID
   * @param paths 资源路径列表
   * @returns 资源加载请求 ID 列表，通过监听 obsyc-callback 事件获取完成状态
   */
  async loadResource(instanceId: string, paths: string[], runId?: string): Promise<number[]> {
    log.info('加载资源, 实例:', instanceId, ', 路径数:', paths.length);
    paths.forEach((path, i) => {
      log.debug(`  路径[${i}]: ${path}`);
    });
    if (!isTauri()) {
      const result = await apiPost<{ resIds: number[] }>(
        `/obsyc/instances/${instanceId}/resource/load`,
        { paths, run_id: runId },
      );
      const resIds = result.resIds ?? [];
      log.info('资源加载请求已发送 (HTTP), resIds:', resIds);
      return resIds;
    }
    const resIds = await invoke<number[]>('obsyc_load_resource', { instanceId, paths, runId });
    log.info('资源加载请求已发送, resIds:', resIds);
    return resIds;
  },

  /**
   * 销毁资源（用于切换资源时重新创建）
   * @param instanceId 实例 ID
   */
  async destroyResource(instanceId: string, runId?: string): Promise<void> {
    log.info('销毁资源, 实例:', instanceId);
    await apiDelete(`/obsyc/instances/${encodeURIComponent(instanceId)}/resource` + (runId ? '?run_id=' + encodeURIComponent(runId) : ''));
    log.info('销毁资源成功:', instanceId);
  },

  /**
   * 运行任务
   * @param instanceId 实例 ID
   * @param entry 任务入口
   * @param pipelineOverride Pipeline 覆盖 JSON
   * @param selectedTaskId 对应的前端任务 ID（用于后端跟踪任务状态）
   * @returns 任务 ID
   */
  async runTask(
    instanceId: string,
    runId: string,
    entry: string,
    pipelineOverride: string = '{}',
    selectedTaskId?: string,
  ): Promise<number> {
    log.info(
      '运行任务, 实例:',
      instanceId,
      ', 入口:',
      entry,
      ', override length:',
      pipelineOverride.length,
    );
    const task = { entry, pipeline_override: pipelineOverride, selected_task_id: selectedTaskId };
    if (!isTauri()) {
      const result = await apiPost<{ taskIds: number[] }>(
        `/obsyc/instances/${instanceId}/tasks/run`,
        { run_id: runId, tasks: [task] },
      );
      const taskId = result.taskIds[0] ?? 0;
      log.info('任务已提交 (HTTP), taskId:', taskId);
      return taskId;
    }
    const taskId = await invoke<number>('obsyc_run_task', {
      runId,
      instanceId,
      task,
    });
    log.info('任务已提交, taskId:', taskId);
    return taskId;
  },

  /** Only the browser which began preparation renews its reservation. */
  keepPreparationAlive(instanceId: string, runId: string) {
    if (isTauri()) return;
    const timer = window.setInterval(() => {
      void apiPost('/obsyc/instances/' + encodeURIComponent(instanceId) + '/tasks/renew', { run_id: runId })
        .catch(error => log.warn('续期任务准备失败', error));
    }, 20_000);
    return () => window.clearInterval(timer);
  },

  async prepareSaved(instanceId: string, runId: string, revision: number, selected: string[]): Promise<void> {
    if (isTauri()) {
      return invoke('obsyc_prepare_saved', { instanceId, runId, revision, selected });
    }
    await apiPost<number>(`/obsyc/instances/${encodeURIComponent(instanceId)}/prepare`,
      { kind: 'saved', run: runId, revision, selected });
  },

  async beginManual(instanceId: string, desktopStartup?: boolean): Promise<string> {
    if (isTauri()) return invoke<string>('obsyc_begin_manual', { instanceId, desktopStartup });
    if (desktopStartup) throw new Error('Desktop startup requires the desktop host');
    return apiPost<string>(`/obsyc/instances/${encodeURIComponent(instanceId)}/tasks/begin`, {});
  },

  async stopTask(
    instanceId: string,
    runId: string,
    reason?: 'preparationFailed' | 'preparationCancelled' | 'explorationRestart',
  ): Promise<StopOutcome> {
    return apiPost<StopOutcome>(`/obsyc/instances/${encodeURIComponent(instanceId)}/tasks/stop`, { run_id: runId, reason });
  },

  /**
   * 覆盖已提交任务的 Pipeline 配置（用于运行中修改尚未执行的任务选项）
   * @param instanceId 实例 ID
   * @param taskId OBSYC 任务 ID
   * @param pipelineOverride Pipeline 覆盖 JSON
   * @returns 是否成功
   */
  async overridePipeline(
    instanceId: string,
    taskId: number,
    pipelineOverride: string,
  ): Promise<boolean> {
    log.info(
      '覆盖 Pipeline, 实例:',
      instanceId,
      ', taskId:',
      taskId,
      ', override length:',
      pipelineOverride.length,
    );
    const success = isTauri()
      ? await invoke<boolean>('obsyc_override_pipeline', {
          instanceId,
          taskId,
          pipelineOverride,
        })
      : (
          await apiPost<{ success: boolean }>(
            `/obsyc/instances/${instanceId}/tasks/${taskId}/pipeline`,
            {
              pipelineOverride,
            },
          )
        ).success;
    log.info('覆盖 Pipeline 结果:', success);
    return success;
  },

  /**
   * 检查是否正在运行
   * @param instanceId 实例 ID
   */
  async isRunning(instanceId: string): Promise<boolean> {
    if (!isTauri()) {
      const states = await apiGet<{
        instances?: Record<string, { is_running?: boolean }>;
      }>('/obsyc/state');
      return Boolean(states.instances?.[instanceId]?.is_running);
    }
    const running = await invoke<boolean>('obsyc_is_running', { instanceId });
    return running;
  },

  /**
   * 获取缓存的截图
   * @param instanceId 实例 ID
   * @returns base64 编码的图像 data URL
   */
  async getCachedImage(instanceId: string): Promise<string> {
    if (!isTauri()) {
      // 浏览器模式：后端截图循环已在运行，直接读取最新缓存
      return fetchScreenshotDataUrl(instanceId).catch(() => '');
    }
    return await invoke<string>('obsyc_get_cached_image', { instanceId });
  },

  /**
   * 抓取一帧并返回原始画面宽高，用于自动识别游戏画面比例。
   */
  async captureFrameSize(instanceId: string): Promise<{ width: number; height: number } | null> {
    try {
      if (isTauri()) {
        const [width, height] = await invoke<[number, number]>('obsyc_capture_frame_size', { instanceId });
        return { width, height };
      }
      // 浏览器模式：后端截图循环已维护缓存，直接读取 PNG 头。
      const resp = await fetch(`${getApiBase()}/obsyc/instances/${instanceId}/screenshot`, { method: 'POST' });
      if (!resp.ok) return null;
      const buffer = await resp.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      if (bytes.length < 24) return null;
      const signature = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
      if (!signature.every((value, index) => bytes[index] === value)) return null;
      const view = new DataView(buffer);
      return { width: view.getUint32(16), height: view.getUint32(20) };
    } catch (error) {
      log.warn('读取游戏画面尺寸失败:', error);
      return null;
    }
  },

  /**
   * 启动任务（支持 Agent）
   * @param instanceId 实例 ID
   * @param tasks 任务列表
   * @param agentConfigs Agent 配置列表（可选，支持多个 Agent）
   * @param cwd 工作目录（Agent 子进程的 CWD）
   * @param tcpCompatMode 通信兼容模式（强制使用 TCP）
   * @param piEnvs PI v2.5.0 环境变量（Agent 子进程注入）
   * @param controllerInfo 当前 controller 的名称与类型（仅用于遥测埋点）
   * @returns 任务 ID 列表
   */
  async startTasks(
    instanceId: string,
    tasks: TaskConfig[],
    agentConfigs?: AgentConfig[],
    cwd?: string,
    tcpCompatMode?: boolean,
    piEnvs?: Record<string, string>,
    controllerInfo?: ControllerTelemetryInfo,
    logRedactSecrets?: string[],
    runId?: string,
    savedRevision?: number,
  ): Promise<number[]> {
    if (document.documentElement.dataset.obsycStarting === 'yes')
      throw new Error('已有任务正在启动，请稍候。');
    document.documentElement.dataset.obsycStarting = 'yes';
    try {
      const state = await this.getAllStates();
      if (!state) throw new Error('无法确认任务运行状态，请稍后重试。');
      // pendingTaskIds 保留整轮执行历史，结束/停止后仍可能非空。
      // 是否还在执行以 ObsycTaskerRunning 的实时结果为准。
      if (Object.values(state.instances).some(item => item.isRunning && (!runId || item.activeRun?.id !== runId)))
        throw new Error('请先停止正在运行的任务组，再启动日常或辅助功能。');
    log.info('启动任务, 实例:', instanceId, ', 任务数:', tasks.length, ', cwd:', cwd || '.');
    tasks.forEach((task, i) => {
      if (privateQueueEntries.has(task.entry)) {
        log.debug(`  任务[${i}]: entry=${task.entry}`);
        return;
      }
      const override =
        logRedactSecrets && logRedactSecrets.length > 0
          ? redactSecretsInText(task.pipeline_override, logRedactSecrets)
          : task.pipeline_override;
      log.debug(`  任务[${i}]: entry=${task.entry}, pipelineOverride=${override}`);
    });
    if (agentConfigs && agentConfigs.length > 0) {
      log.info(
        'Agent 配置:',
        JSON.stringify(agentConfigs),
        ', 数量:',
        agentConfigs.length,
        ', tcpCompatMode:',
        tcpCompatMode,
      );
    }
    if (!isTauri()) {
      const result = await apiPost<{ taskIds: number[] }>(
        `/obsyc/instances/${instanceId}/tasks/start`,
        {
          tasks,
          run_id: runId,
          saved_revision: savedRevision,
          agent_configs: agentConfigs && agentConfigs.length > 0 ? agentConfigs : null,
          cwd: cwd || null,
          tcp_compat_mode: tcpCompatMode || false,
          pi_envs: agentConfigs && agentConfigs.length > 0 && piEnvs ? piEnvs : null,
          controller_info: controllerInfo ?? null,
        },
      );
      log.info('任务已提交 (HTTP), taskIds:', result.taskIds);
      return result.taskIds;
    }
    const hasAgent = (agentConfigs?.length ?? 0) > 0;
    const taskIds = await invoke<number[]>('obsyc_start_tasks', {
      instanceId,
      tasks,
      runId,
      savedRevision,
      agentConfigs: hasAgent ? agentConfigs : null,
      cwd: cwd || '.',
      tcpCompatMode: tcpCompatMode || false,
      piEnvs: hasAgent && piEnvs ? piEnvs : null,
      controllerInfo: controllerInfo ?? null,
    });
    log.info('任务已提交, taskIds:', taskIds);
    return taskIds;
    } finally { delete document.documentElement.dataset.obsycStarting; }
  },

  /**
   * 监听 ObsycFramework 回调事件
   * @param callback 回调函数，接收消息类型和详情
   * @returns 取消监听的函数
   *
   * 常见消息类型：
   * - Resource.Loading.Starting/Succeeded/Failed - 资源加载状态，details 包含 res_id
   * - Controller.Action.Starting/Succeeded/Failed - 控制器动作状态，details 包含 ctrl_id
   * - Tasker.Task.Starting/Succeeded/Failed - 任务执行状态，details 包含 task_id
   * - Node.Recognition.Starting/Succeeded/Failed - 节点识别状态
   * - Node.Action.Starting/Succeeded/Failed - 节点动作状态
   */
  async onCallback(
    callback: (message: string, details: ObsycCallbackDetails, instanceId?: string) => void,
  ): Promise<UnlistenFn> {
    if (!isTauri()) {
      // 浏览器环境：通过 WebSocket 接收 obsyc-callback 事件
      return wsService.onObsycCallback((message, details, instanceId) => {
        try {
          const parsedDetails = JSON.parse(details) as ObsycCallbackDetails;
          callback(message, parsedDetails, instanceId);
        } catch {
          log.warn('Failed to parse WS callback details:', details);
          callback(message, {}, instanceId);
        }
      });
    }

    return await listen<ObsycCallbackEvent>('obsyc-callback', (event) => {
      const { message, details, instance_id: instanceId } = event.payload;

      try {
        const parsedDetails = JSON.parse(details) as ObsycCallbackDetails;
        callback(message, parsedDetails, instanceId);
      } catch {
        log.warn('Failed to parse callback details:', details);
        callback(message, {}, instanceId);
      }
    });
  },

  /**
   * 获取单个实例的运行时状态（通过 Obsyc API 实时查询）
   * @param instanceId 实例 ID
   */
  async getInstanceState(instanceId: string): Promise<InstanceRuntimeInfo | null> {
    if (!isTauri()) {
      try {
        const allStates = await this.getAllStates();
        if (!allStates) return null;
        const state = allStates.instances[instanceId];
        if (!state) return null;
        return {
          connectionStatus: state.connected ? 'Connected' : 'Disconnected',
          resourceLoaded: state.resourceLoaded,
          isRunning: state.isRunning,
          currentTaskId: null,
        };
      } catch {
        return null;
      }
    }
    try {
      const state = await invoke<{
        connected: boolean;
        resource_loaded: boolean;
        tasker_inited: boolean;
        is_running: boolean;
      }>('obsyc_get_instance_state', { instanceId });
      return {
        connectionStatus: state.connected ? 'Connected' : 'Disconnected',
        resourceLoaded: state.resource_loaded,
        isRunning: state.is_running,
        currentTaskId: null,
      };
    } catch {
      return null;
    }
  },

  /**
   * 获取所有实例的状态快照（通过 Obsyc API 实时查询，用于启动时恢复状态）
   */
  async getAllStates(): Promise<{
    instances: Record<
      string,
      {
        connected: boolean;
        resourceLoaded: boolean;
        taskerInited: boolean;
        isRunning: boolean;
        activeRun?: ActiveRun;
        /** Under which its task reports, from when it has started until the run is over */
        session?: string;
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
  } | null> {
    try {
      type RawTaskRunState = {
        statuses: Record<string, string>;
        mappings: Record<string, string>;
        pending_task_ids: number[];
        current_task_index: number;
        overall_status: string | null;
      };
      type RawInstanceState = {
        connected: boolean;
        resource_loaded: boolean;
        tasker_inited: boolean;
        is_running: boolean;
        active_run?: ActiveRun | null;
        session?: string | null;
        task_run_state: RawTaskRunState;
      };
      type RawAllStates = {
        instances: Record<string, RawInstanceState>;
        cached_adb_devices: AdbDevice[];
        cached_win32_windows: Win32Window[];
        cached_wlroots_sockets: string[];
        cached_gamescope_instances: GamescopeInstance[];
      };

      const states = await apiGet<RawAllStates>('/obsyc/state');

      // 转换字段名（snake_case -> camelCase）
      const instances: Record<
        string,
        {
          connected: boolean;
          resourceLoaded: boolean;
          taskerInited: boolean;
          isRunning: boolean;
        activeRun?: ActiveRun;
          session?: string;
          taskRunState: {
            statuses: Record<string, string>;
            mappings: Record<string, string>;
            pendingTaskIds: number[];
            currentTaskIndex: number;
            overallStatus: string | null;
          };
        }
      > = {};

      for (const [id, state] of Object.entries(states.instances)) {
        const trs = state.task_run_state ?? {};
        instances[id] = {
          connected: state.connected,
          resourceLoaded: state.resource_loaded,
          taskerInited: state.tasker_inited,
          isRunning: state.is_running,
          activeRun: state.active_run ?? undefined,
          session: state.session ?? undefined,
          taskRunState: {
            statuses: trs.statuses ?? {},
            mappings: trs.mappings ?? {},
            pendingTaskIds: trs.pending_task_ids ?? [],
            currentTaskIndex: trs.current_task_index ?? 0,
            overallStatus: trs.overall_status ?? null,
          },
        };
      }

      return {
        instances,
        cachedAdbDevices: states.cached_adb_devices,
        cachedWin32Windows: states.cached_win32_windows,
        cachedWlrootsSockets: states.cached_wlroots_sockets,
        cachedGamescopeInstances: states.cached_gamescope_instances,
      };
    } catch (err) {
      log.error('获取所有状态失败:', err);
      return null;
    }
  },

  /**
   * 检查当前进程是否以管理员权限运行
   */
  async isElevated(): Promise<boolean> {
    try {
      const resp = await apiGet<{ elevated: boolean }>('/system/is-elevated');
      return resp.elevated;
    } catch {
      return false;
    }
  },

  /**
   * 检查宿主是否处于锁屏状态。
   */
  async isWorkstationLocked(): Promise<boolean> {
    try {
      return await apiGet<boolean>('/system/locked');
    } catch (err) {
      log.warn('检测锁屏状态失败，按未锁屏处理:', err);
      return false;
    }
  },

  /**
   * 以管理员权限重启应用
   * @returns 如果成功启动新进程会退出当前进程，否则返回错误信息
   */
  async restartAsAdmin(): Promise<void> {
    if (!isTauri()) {
      throw new Error('请在运行 Obsyc 的电脑上以管理员权限重启');
    }
    await invoke('restart_as_admin');
  },

  /**
   * Run pre-action
   * @param program 程序路径
   * @param args 附加参数
   * @param cwd 工作目录（可选）
   * @param waitForExit 是否等待进程退出（默认 true）
   * @param useCmd 是否通过 cmd /c 启动（仅 Windows，默认 false）
   * @returns 程序退出码（不等待时返回 0）
   */
  async runAction(
    instanceId: string,
    runId: string,
    program: string,
    args: string,
    cwd?: string,
    waitForExit: boolean = true,
    useCmd: boolean = false,
  ): Promise<number> {
    if (!isTauri()) {
      if (!program.startsWith('registered:')) throw new Error('前置程序需在宿主登记');
      return apiPost<number>(`/obsyc/instances/${encodeURIComponent(instanceId)}/prepare`,
        { run: runId, kind: 'action', id: program.slice('registered:'.length) });
    }
    log.info('执行动作:', program, '等待:', waitForExit, '使用cmd:', useCmd);
    try {
      const exitCode = await invoke<number>('run_action', {
        instanceId, runId,
        program,
        args,
        cwd: cwd || null,
        waitForExit,
        useCmd,
      });
      log.info('动作执行完成, 退出码:', exitCode);
      return exitCode;
    } catch (err) {
      log.error('动作执行失败:', err);
      throw err;
    }
  },

  /**
   * 执行 PI v2.7.0 pretask 外部程序（连接 Controller 前调用）。
   * args 以数组形式直传后端，保留 option 序列化生成的 JSON 参数。
   */
  async runPretask(
    instanceId: string,
    runId: string,
    program: string,
    args: string[],
    cwd?: string,
    cancelOnStop = false,
    taskId?: string,
  ): Promise<number> {
    if (!isTauri()) {
      if (!args.includes('obsyc.agent.start_game')) throw new Error('未知预任务');
      const options = JSON.parse(args[args.length - 1]);
      return apiPost<number>(`/obsyc/instances/${encodeURIComponent(instanceId)}/prepare`, {
        run: runId,
        kind: 'startGame',
        timeout: Number(options.StartGameTimeout?.seconds ?? 900),
        ...(taskId ? { taskId } : {}),
      });
    }
    log.info('执行预任务:', program);
    const exitCode = await invoke<number>('run_pretask', {
      instanceId, runId,
      program,
      args,
      cwd: cwd || null,
      cancelOnStop,
    });
    log.info('预任务执行完成, 退出码:', exitCode);
    return exitCode;
  },

  /**
   * 检查指定程序是否正在运行（通过完整路径比较）
   * @param program 程序的绝对路径
   * @returns 是否正在运行
   */
  async isProcessRunning(program: string): Promise<boolean> {
    if (!isTauri()) {
      return false;
    }
    try {
      const running = await invoke<boolean>('is_process_running', { program });
      log.info('进程检查:', program, '运行中:', running);
      return running;
    } catch (err) {
      log.error('进程检查失败:', err);
      return false;
    }
  },

  /**
   * 根据窗口句柄获取对应进程的可执行文件路径（仅 Windows）
   */
  async getProcessPathFromHwnd(hwnd: number): Promise<string> {
    if (!isTauri()) {
      return '';
    }
    try {
      return await invoke<string>('get_process_path_from_hwnd', { hwnd });
    } catch (err) {
      log.warn('获取窗口进程路径失败:', err);
      return '';
    }
  },
};

export default obsycService;
