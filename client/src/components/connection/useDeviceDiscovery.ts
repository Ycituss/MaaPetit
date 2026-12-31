import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { obsycService } from '@/services/obsycService';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import type { AdbDevice, GamescopeInstance, Win32Window } from '@/types/obsyc';
import type { ControllerItem } from '@/types/interface';
import {
  getDesktopWindowFilters,
  findMatchingAdbDevice,
  getLinuxDiscoveryNeeds,
  isDesktopWindowControllerType,
} from '@/services/controller';
import { autoReconnectAttempted } from '@/services/callbackCache';
import { isEligibleGamescopeInstance, isLinuxReady } from './connectionLogic';

type Store = ReturnType<typeof useAppStore.getState>;
interface DiscoveryOptions {
  instanceId: string;
  activeInstance: Store['instances'][number] | undefined;
  currentController: ControllerItem | undefined;
  currentControllerName: string | undefined;
  storedConnectionStatus: Store['instanceConnectionStatus'][string] | undefined;
  isConnected: boolean;
  isConnecting: boolean;
  isSearching: boolean;
  setIsSearching: (value: boolean) => void;
  setDeviceError: (value: string | null) => void;
  setShowDeviceDropdown: (value: boolean) => void;
  setSelectedGamescopeInstance: (instance: GamescopeInstance | null) => void;
  setSelectedWlrootsSocket: (socket: string | null) => void;
  isActiveInstance: (id: string) => boolean;
  handleConnect: () => void;
  handleSelectAdbDevice: (device: AdbDevice) => void;
  handleSelectWindow: (window: Win32Window) => void;
  handleSelectWlrootsSocket: (socket: string) => void;
  connectLinuxDevice: (instance: GamescopeInstance | null, socket: string | null) => void;
}

// 初始化 ObsycFramework
export const ensureObsycInitialized = async () => {
  try {
    await obsycService.getVersion();
    return true;
  } catch {
    // 未初始化，使用默认路径初始化（exe 目录下的 obsycfw）
    await obsycService.init();
    return true;
  }
};

export function useDeviceDiscovery({
  instanceId,
  activeInstance,
  currentController,
  currentControllerName,
  storedConnectionStatus,
  isConnected,
  isConnecting,
  isSearching,
  setIsSearching,
  setDeviceError,
  setShowDeviceDropdown,
  setSelectedGamescopeInstance,
  setSelectedWlrootsSocket,
  isActiveInstance,
  handleConnect,
  handleSelectAdbDevice,
  handleSelectWindow,
  handleSelectWlrootsSocket,
  connectLinuxDevice,
}: DiscoveryOptions) {
  const { t } = useTranslation();
  const {
    setCachedAdbDevices,
    setCachedWin32Windows,
    setCachedWlrootsSockets,
    setCachedGamescopeInstances,
    addLog,
  } = useAppStore(
    useShallow((state) => ({
      setCachedAdbDevices: state.setCachedAdbDevices,
      setCachedWin32Windows: state.setCachedWin32Windows,
      setCachedWlrootsSockets: state.setCachedWlrootsSockets,
      setCachedGamescopeInstances: state.setCachedGamescopeInstances,
      addLog: state.addLog,
    })),
  );
  const controllerType = currentController?.type;
  const isDesktopWindowController = isDesktopWindowControllerType(controllerType);
  const { classRegex: desktopWindowClassRegex, titleRegex: desktopWindowTitleRegex } =
    getDesktopWindowFilters(currentController);
  const linuxNeeds = controllerType === 'Linux' ? getLinuxDiscoveryNeeds(currentController) : null;

  // 判断是否需要搜索设备（PlayCover 不需要搜索）
  const needsDeviceSearch =
    controllerType === 'Adb' ||
    isDesktopWindowController ||
    controllerType === 'WlRoots' ||
    controllerType === 'Linux';

  // 记录上一次的控制器名称，用于检测切换
  const prevControllerNameRef = useRef<string | undefined>(currentControllerName);

  // 当控制器切换时自动触发设备搜索
  useEffect(() => {
    const prevName = prevControllerNameRef.current;
    prevControllerNameRef.current = currentControllerName;

    // 检测是否发生了切换（排除初始化和实例切换的情况）
    if (prevName !== undefined && prevName !== currentControllerName && needsDeviceSearch) {
      handleSearch();
    }
  }, [currentControllerName]); // eslint-disable-line react-hooks/exhaustive-deps

  // 应用启动/实例切换时自动重连之前保存的设备
  useEffect(() => {
    if (!instanceId || !activeInstance || !currentController) return;

    // 如果已连接或正在连接/搜索，不触发自动重连
    if (isConnected || isConnecting || isSearching) return;

    // 后端已报告连接成功（如 WebUI 刷新后 restoreBackendStates 恢复），跳过重连
    if (storedConnectionStatus === 'Connected') return;

    // 如果该实例已经尝试过自动重连，不再重复
    if (autoReconnectAttempted.has(instanceId)) return;

    const savedDevice = activeInstance.savedDevice;
    const hasHistoricalDevice =
      savedDevice &&
      ((controllerType === 'Adb' && savedDevice.adbDeviceName) ||
        (isDesktopWindowController && savedDevice.windowName) ||
        (controllerType === 'WlRoots' && savedDevice.wlrSocketPath) ||
        (controllerType === 'Linux' &&
          ((savedDevice.gamescopeDisplayNo !== undefined &&
            (linuxNeeds?.needGamescopeNode || linuxNeeds?.needEisSocket)) ||
            (savedDevice.wlrSocketPath && linuxNeeds?.needWlrSocket))) ||
        (controllerType === 'PlayCover' && savedDevice.playcoverAddress));

    if (hasHistoricalDevice && needsDeviceSearch) {
      // 标记该实例已尝试过自动重连
      autoReconnectAttempted.add(instanceId);
      // 触发搜索并自动连接（handleSearch 内部已有匹配+自动连接逻辑）
      handleSearch();
    } else if (hasHistoricalDevice && controllerType === 'PlayCover') {
      // PlayCover 不需要搜索，直接连接
      autoReconnectAttempted.add(instanceId);
      handleConnect();
    }
  }, [instanceId, activeInstance, currentController, isConnected, isConnecting, isSearching]); // eslint-disable-line react-hooks/exhaustive-deps

  // 搜索设备
  const handleSearch = async () => {
    if (!currentController) return;

    setIsSearching(true);
    setDeviceError(null);

    try {
      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      const savedDevice = activeInstance?.savedDevice;

      if (controllerType === 'Adb') {
        const devices = await obsycService.findAdbDevices();
        setCachedAdbDevices(devices);
        // 搜索期间已切换到其他实例：不再为旧实例自动选择/连接，也不改动新实例的界面
        if (!isActiveInstance(instanceId)) return;

        // 自动连接策略：
        // 1. 如果有保存的设备信息且能唯一匹配 → 自动连接该设备
        // 2. 如果没有保存的设备信息（首次使用）且扫描到设备 → 自动连接第一个
        // 3. 如果有保存的设备但匹配不到 → 显示下拉框让用户选择
        let autoSelected: AdbDevice | null = null;
        if (savedDevice?.adbDeviceName) {
          autoSelected = findMatchingAdbDevice(devices, savedDevice, true) || null;
        } else if (devices.length > 0) {
          // 没有保存设备时自动选择第一个
          autoSelected = devices[0];
          // 给出首次自动匹配提示
          if (instanceId) {
            addLog(instanceId, {
              type: 'info',
              message: t('taskList.autoConnect.autoSelectedDevice', {
                name: autoSelected.name || autoSelected.address,
              }),
            });
          }
        }

        if (autoSelected) {
          handleSelectAdbDevice(autoSelected);
        } else if (devices.length > 0) {
          // 有保存设备但匹配失败，显示下拉框让用户选择
          setShowDeviceDropdown(true);
        }
      } else if (isDesktopWindowController) {
        const windows = await obsycService.findWin32Windows(
          desktopWindowClassRegex,
          desktopWindowTitleRegex,
        );
        setCachedWin32Windows(windows);
        if (!isActiveInstance(instanceId)) return;

        // 自动连接策略（与 Adb 一致；若仅发现 1 个匹配游戏窗口则直接回退选中，避免标题细微变化误报未找到）
        let autoSelected: Win32Window | null = null;
        if (savedDevice?.windowName) {
          const matched = windows.filter((w) => w.window_name === savedDevice.windowName);
          if (matched.length === 1) {
            autoSelected = matched[0];
          } else if (matched.length === 0 && windows.length === 1) {
            autoSelected = windows[0];
          }
        } else if (windows.length > 0) {
          // 没有保存窗口时自动选择第一个
          autoSelected = windows[0];
          // 给出首次自动匹配提示
          if (instanceId) {
            addLog(instanceId, {
              type: 'info',
              message: t('taskList.autoConnect.autoSelectedWindow', {
                name: autoSelected.window_name || autoSelected.class_name,
              }),
            });
          }
        }

        if (autoSelected) {
          handleSelectWindow(autoSelected);
        } else if (windows.length > 0) {
          // 有保存窗口但匹配失败，显示下拉框让用户选择
          setShowDeviceDropdown(true);
        } else {
          const hint = await obsycService.diagnoseWin32WindowSearch(
            desktopWindowClassRegex,
            desktopWindowTitleRegex,
          );
          if (isActiveInstance(instanceId)) setDeviceError(t(hint));
        }
      } else if (controllerType === 'WlRoots') {
        const sockets = await obsycService.findWlrootsSockets();
        setCachedWlrootsSockets(sockets);
        if (!isActiveInstance(instanceId)) return;

        let autoSelected: string | null = null;
        if (savedDevice?.wlrSocketPath) {
          const matched = sockets.filter((s) => s === savedDevice.wlrSocketPath);
          if (matched.length === 1) {
            autoSelected = matched[0];
          }
        } else if (sockets.length > 0) {
          // 没有保存连接时自动选择第一个
          autoSelected = sockets[0];
          // 给出首次自动匹配提示
          if (instanceId) {
            addLog(instanceId, {
              type: 'info',
              message: t('taskList.autoConnect.autoSelectedDevice', {
                name: autoSelected,
              }),
            });
          }
        }

        if (autoSelected) {
          handleSelectWlrootsSocket(autoSelected);
        } else if (sockets.length > 0) {
          // 有保存连接但匹配失败，显示下拉框让用户选择
          setShowDeviceDropdown(true);
        }
      } else if (controllerType === 'Linux' && linuxNeeds) {
        // 发现所需的全部设备（按当前配置的截图/输入方法）
        let wlrSockets: string[] = [];
        let instances: GamescopeInstance[] = [];

        if (linuxNeeds.needWlrSocket) {
          wlrSockets = await obsycService.findWlrootsSockets();
          setCachedWlrootsSockets(wlrSockets);
        }
        if (linuxNeeds.needGamescopeNode || linuxNeeds.needEisSocket) {
          instances = await obsycService.findGamescopeInstances();
          setCachedGamescopeInstances(instances);
        }
        if (!isActiveInstance(instanceId)) return;

        // 按需过滤：仅保留提供所需字段的实例（截图需 node id，输入需 EIS socket）
        const eligibleInstances = instances.filter((inst) =>
          isEligibleGamescopeInstance(inst, linuxNeeds),
        );

        // 自动选择：优先匹配保存的 display 号，否则选第一个符合条件实例
        let autoInstance: GamescopeInstance | null = null;
        let autoWlr: string | null = null;

        if (linuxNeeds.needGamescopeNode || linuxNeeds.needEisSocket) {
          if (savedDevice?.gamescopeDisplayNo !== undefined) {
            const matched = eligibleInstances.filter(
              (i) => i.display_no === savedDevice.gamescopeDisplayNo,
            );
            if (matched.length === 1) autoInstance = matched[0];
          } else if (eligibleInstances.length > 0) {
            autoInstance = eligibleInstances[0];
          }
        }
        if (linuxNeeds.needWlrSocket) {
          if (savedDevice?.wlrSocketPath) {
            const matched = wlrSockets.filter((s) => s === savedDevice.wlrSocketPath);
            if (matched.length === 1) autoWlr = matched[0];
          } else if (wlrSockets.length > 0) {
            autoWlr = wlrSockets[0];
          }
        }

        setSelectedGamescopeInstance(autoInstance);
        setSelectedWlrootsSocket(autoWlr);

        if (isLinuxReady(linuxNeeds, autoInstance, autoWlr)) {
          void connectLinuxDevice(autoInstance, autoWlr);
        } else {
          setShowDeviceDropdown(true);
        }
      }
    } catch (err) {
      if (isActiveInstance(instanceId)) {
        setDeviceError(err instanceof Error ? err.message : t('controller.connectionFailed'));
      }
    } finally {
      if (isActiveInstance(instanceId)) setIsSearching(false);
    }
  };

  // 点击历史设备条目时，触发搜索并自动匹配连接
  const handleSearchAndConnectHistorical = async () => {
    if (!currentController) return;

    setIsSearching(true);
    setDeviceError(null);
    setShowDeviceDropdown(false);

    try {
      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      const savedDevice = activeInstance?.savedDevice;

      if (controllerType === 'Adb') {
        const devices = await obsycService.findAdbDevices();
        setCachedAdbDevices(devices);
        if (!isActiveInstance(instanceId)) return;

        // 尝试匹配保存的设备信息
        if (savedDevice?.adbDeviceName) {
          const matched = findMatchingAdbDevice(devices, savedDevice);
          if (matched) {
            // 找到匹配的，自动连接
            setIsSearching(false);
            handleSelectAdbDevice(matched);
            return;
          }
          // 没找到匹配的，显示错误提示
          setDeviceError(t('controller.savedDeviceNotFound'));
        }

        // 显示搜索结果供用户选择
        if (devices.length > 0) {
          setShowDeviceDropdown(true);
        }
      } else if (isDesktopWindowController) {
        const windows = await obsycService.findWin32Windows(
          desktopWindowClassRegex,
          desktopWindowTitleRegex,
        );
        setCachedWin32Windows(windows);
        if (!isActiveInstance(instanceId)) return;

        // 尝试匹配保存的窗口名称；若当前仅存在唯一匹配游戏窗口则直接连接
        if (savedDevice?.windowName) {
          const matched =
            windows.find((w) => w.window_name === savedDevice.windowName) ??
            (windows.length === 1 ? windows[0] : undefined);
          if (matched) {
            // 找到匹配的，自动连接
            setIsSearching(false);
            handleSelectWindow(matched);
            return;
          }
          if (windows.length > 0) setDeviceError(t('controller.savedWindowNotFound'));
        }

        // 显示搜索结果供用户选择
        if (windows.length > 0) {
          setShowDeviceDropdown(true);
        } else {
          const hint = await obsycService.diagnoseWin32WindowSearch(
            desktopWindowClassRegex,
            desktopWindowTitleRegex,
          );
          if (isActiveInstance(instanceId)) setDeviceError(t(hint));
        }
      } else if (controllerType === 'WlRoots') {
        const sockets = await obsycService.findWlrootsSockets();
        setCachedWlrootsSockets(sockets);
        if (!isActiveInstance(instanceId)) return;

        // 尝试匹配保存的窗口名称
        if (savedDevice?.wlrSocketPath) {
          const matched = sockets.find((s) => s === savedDevice.wlrSocketPath);
          if (matched) {
            // 找到匹配的，自动连接
            setIsSearching(false);
            handleSelectWlrootsSocket(matched);
            return;
          }
          // 没找到匹配的，显示错误提示
          setDeviceError(t('controller.savedDeviceNotFound'));
        }

        // 显示搜索结果供用户选择
        if (sockets.length > 0) {
          setShowDeviceDropdown(true);
        }
      } else if (controllerType === 'Linux' && linuxNeeds) {
        // Linux：复用 handleSearch 的发现+匹配+自动连接逻辑
        setIsSearching(false);
        await handleSearch();
        return;
      }
    } catch (err) {
      if (isActiveInstance(instanceId)) {
        setDeviceError(err instanceof Error ? err.message : t('controller.connectionFailed'));
      }
    } finally {
      if (isActiveInstance(instanceId)) setIsSearching(false);
    }
  };

  return { needsDeviceSearch, handleSearch, handleSearchAndConnectHistorical };
}
