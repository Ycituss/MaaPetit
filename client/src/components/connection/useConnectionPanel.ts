import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { obsycService } from '@/services/obsycService';
import { queueWindowWork } from '@/services/explorationService';
import { syncDisplayProfile } from '@/services/displayProfileService';
import { useAppStore } from '@/stores/appStore';
import { isControllerAllowed } from '@/tasks';
import { useShallow } from 'zustand/react/shallow';
import { resolveI18nText } from '@/services/contentResolver';
import { LinuxInputMethod, parseLinuxInputMethod } from '@/types/obsyc';
import type { AdbDevice, Win32Window, GamescopeInstance, ControllerConfig } from '@/types/obsyc';
import type { ControllerItem, ResourceItem } from '@/types/interface';
import { computeResourcePaths } from '@/utils/resourcePath';
import {
  buildDesktopWindowControllerConfig,
  buildLinuxControllerConfig,
  defaultUinputScreenSize,
  findMatchingAdbDevice,
  getLinuxDeviceName,
  getLinuxDiscoveryNeeds,
  isDesktopWindowControllerType,
} from '@/services/controller';
import { getInterfaceLangKey } from '@/i18n';
import {
  isResourceDirty,
  releaseResourceSafely,
  useResourceDirty,
  verifyAndFinalizeResourceLoad,
} from '@/utils/resourceLoadGuard';
import {
  startGlobalCallbackListener,
  waitForCtrlResult,
  waitForResResult,
} from '@/services/callbackCache';
import { useDeviceDiscovery, ensureObsycInitialized } from './useDeviceDiscovery';
import { isEligibleGamescopeInstance, isLinuxReady, parseUinputDimension } from './connectionLogic';

class DestroyInstanceError extends Error {
  constructor(cause: unknown, fallback: string) {
    super(cause instanceof Error ? cause.message : fallback);
    this.name = 'DestroyInstanceError';
  }
}

export function useConnectionPanel(headless: boolean, portalTarget?: HTMLElement | null) {
  const { t } = useTranslation();
  const {
    projectInterface,
    basePath,
    language,
    interfaceTranslations,
    activeInstanceId,
    instances,
    cachedAdbDevices,
    cachedWin32Windows,
    cachedWlrootsSockets,
    cachedGamescopeInstances,
    selectedController,
    selectedResource,
    setSelectedController,
    setSelectedResource,
    instanceConnectionStatus,
    instanceResourceLoaded,
    setInstanceConnectionStatus,
    setInstanceResourceLoaded,
    setInstanceSavedDevice,
    connectionPanelExpanded,
    setConnectionPanelExpanded,
    registerCtrlIdName,
    registerResIdName,
    registerResBatch,
    addLog,
    releaseWindowWhenIdle,
  } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      basePath: state.basePath,
      language: state.language,
      interfaceTranslations: state.interfaceTranslations,
      activeInstanceId: state.activeInstanceId,
      instances: state.instances,
      cachedAdbDevices: state.cachedAdbDevices,
      cachedWin32Windows: state.cachedWin32Windows,
      cachedWlrootsSockets: state.cachedWlrootsSockets,
      cachedGamescopeInstances: state.cachedGamescopeInstances,
      selectedController: state.selectedController,
      selectedResource: state.selectedResource,
      setSelectedController: state.setSelectedController,
      setSelectedResource: state.setSelectedResource,
      instanceConnectionStatus: state.instanceConnectionStatus,
      instanceResourceLoaded: state.instanceResourceLoaded,
      setInstanceConnectionStatus: state.setInstanceConnectionStatus,
      setInstanceResourceLoaded: state.setInstanceResourceLoaded,
      setInstanceSavedDevice: state.setInstanceSavedDevice,
      connectionPanelExpanded: state.connectionPanelExpanded,
      setConnectionPanelExpanded: state.setConnectionPanelExpanded,
      registerCtrlIdName: state.registerCtrlIdName,
      registerResIdName: state.registerResIdName,
      registerResBatch: state.registerResBatch,
      addLog: state.addLog,
      releaseWindowWhenIdle: state.releaseWindowWhenIdle,
    })),
  );

  // 获取当前活动实例
  const activeInstance = instances.find((i) => i.id === activeInstanceId);

  // 获取当前实例的连接和资源状态（从 store）
  const storedConnectionStatus = activeInstanceId
    ? instanceConnectionStatus[activeInstanceId]
    : undefined;
  const storedResourceLoaded = activeInstanceId ? instanceResourceLoaded[activeInstanceId] : false;

  // 设备相关状态
  const [isSearching, setIsSearching] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [isDisconnecting, setIsDisconnecting] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [deviceError, setDeviceError] = useState<string | null>(null);
  const [selectedAdbDevice, setSelectedAdbDevice] = useState<AdbDevice | null>(null);
  const [selectedWindow, setSelectedWindow] = useState<Win32Window | null>(null);
  const [selectedWlrootsSocket, setSelectedWlrootsSocket] = useState<string | null>(null);
  const [selectedGamescopeInstance, setSelectedGamescopeInstance] =
    useState<GamescopeInstance | null>(null);
  // uinput 输入的物理屏幕分辨率（宽/高）
  const [uinputScreenWidth, setUinputScreenWidth] = useState<string>(() => {
    const saved = activeInstance?.savedDevice?.uinputScreenWidth;
    return saved?.toString() ?? defaultUinputScreenSize().width?.toString() ?? '';
  });
  const [uinputScreenHeight, setUinputScreenHeight] = useState<string>(() => {
    const saved = activeInstance?.savedDevice?.uinputScreenHeight;
    return saved?.toString() ?? defaultUinputScreenSize().height?.toString() ?? '';
  });
  const [showDeviceDropdown, setShowDeviceDropdown] = useState(false);
  // PlayCover 地址从保存的配置初始化
  const [playcoverAddress, setPlaycoverAddress] = useState(
    activeInstance?.savedDevice?.playcoverAddress || '127.0.0.1:1717',
  );

  // 资源相关状态
  const [isLoadingResource, setIsLoadingResource] = useState(false);
  const [isResourceLoaded, setIsResourceLoaded] = useState(false);
  const resourceDirty = useResourceDirty(activeInstanceId || '');
  const [resourceError, setResourceError] = useState<string | null>(null);
  const [showResourceDropdown, setShowResourceDropdown] = useState(false);

  // 记录已加载的资源名称，避免重复加载
  const lastLoadedResourceRef = useRef<string | null>(null);

  // 下拉框触发按钮和菜单的 ref
  const deviceDropdownRef = useRef<HTMLButtonElement>(null);
  const deviceMenuRef = useRef<HTMLDivElement>(null);
  const resourceDropdownRef = useRef<HTMLButtonElement>(null);
  const resourceMenuRef = useRef<HTMLDivElement>(null);
  const [deviceDropdownPos, setDeviceDropdownPos] = useState<{
    top: number;
    left: number;
    width: number;
  } | null>(null);
  const [resourceDropdownPos, setResourceDropdownPos] = useState<{
    top: number;
    left: number;
    width: number;
  } | null>(null);

  // 计算下拉框位置（向下展开）
  const calcDropdownPosition = useCallback((ref: React.RefObject<HTMLButtonElement | null>) => {
    if (!ref.current) return null;
    const rect = ref.current.getBoundingClientRect();
    return {
      top: rect.bottom + 4,
      left: rect.left,
      width: rect.width,
    };
  }, []);

  // 计算下拉框位置（向上展开）
  const calcDropdownPositionUp = useCallback((ref: React.RefObject<HTMLButtonElement | null>) => {
    if (!ref.current) return null;
    const rect = ref.current.getBoundingClientRect();
    return {
      top: rect.top,
      left: rect.left,
      width: rect.width,
    };
  }, []);

  const langKey = getInterfaceLangKey(language);
  const translations = interfaceTranslations[langKey];

  // 启动全局回调监听器（只启动一次）
  useEffect(() => {
    void startGlobalCallbackListener().catch(() => {});
  }, []);

  // 点击外部、焦点移出或按 Escape / Tab / 方向键操作下拉框（捕获阶段消费 Escape，避免直接关闭父级连接 Sheet）
  useEffect(() => {
    if (!showDeviceDropdown && !showResourceDropdown) return;

    const isInsideDevice = (node: Node | null) =>
      Boolean(node && (deviceDropdownRef.current?.contains(node) || deviceMenuRef.current?.contains(node)));
    const isInsideResource = (node: Node | null) =>
      Boolean(node && (resourceDropdownRef.current?.contains(node) || resourceMenuRef.current?.contains(node)));

    const handleClickOutside = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (showDeviceDropdown && !isInsideDevice(target)) {
        setShowDeviceDropdown(false);
      }
      if (showResourceDropdown && !isInsideResource(target)) {
        setShowResourceDropdown(false);
      }
    };

    const handleFocusIn = (e: FocusEvent) => {
      const target = e.target as Node | null;
      if (showDeviceDropdown && !isInsideDevice(target)) {
        setShowDeviceDropdown(false);
      }
      if (showResourceDropdown && !isInsideResource(target)) {
        setShowResourceDropdown(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229) return;

      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (showDeviceDropdown) {
          setShowDeviceDropdown(false);
          deviceDropdownRef.current?.focus();
        } else if (showResourceDropdown) {
          setShowResourceDropdown(false);
          resourceDropdownRef.current?.focus();
        }
        return;
      }

      if (e.key === 'Tab') {
        if (showDeviceDropdown) setShowDeviceDropdown(false);
        if (showResourceDropdown) setShowResourceDropdown(false);
        return;
      }

      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        const activeNode = (document.activeElement as Node | null) ?? (e.target as Node | null);
        const menuEl =
          showDeviceDropdown && isInsideDevice(activeNode)
            ? deviceMenuRef.current
            : showResourceDropdown && isInsideResource(activeNode)
              ? resourceMenuRef.current
              : null;
        if (!menuEl) return;
        const buttons = Array.from(menuEl.querySelectorAll<HTMLButtonElement>('button:not([disabled])'));
        if (buttons.length === 0) return;
        e.preventDefault();
        const active = document.activeElement as HTMLButtonElement | null;
        const currentIdx = active ? buttons.indexOf(active) : -1;
        const nextIdx =
          e.key === 'ArrowDown'
            ? currentIdx < 0 || currentIdx >= buttons.length - 1
              ? 0
              : currentIdx + 1
            : currentIdx <= 0
              ? buttons.length - 1
              : currentIdx - 1;
        buttons[nextIdx]?.focus();
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('focusin', handleFocusIn);
    document.addEventListener('keydown', handleKeyDown, true);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('focusin', handleFocusIn);
      document.removeEventListener('keydown', handleKeyDown, true);
    };
  }, [showDeviceDropdown, showResourceDropdown]);

  // 获取当前实例 ID
  const instanceId = activeInstanceId || '';

  // 连接/加载/搜索等异步操作期间用户可能切换到其他实例。本面板的本地 UI 状态
  // 属于当前显示的实例，旧操作完成后不能再写入，否则会把旧实例的结果显示到新实例上；
  // 写入 store 的按实例状态不受影响，仍记录到发起操作的实例。
  const isActiveInstance = (id: string) => (useAppStore.getState().activeInstanceId || '') === id;

  // 合并更新已保存设备信息：只覆盖本次变化的字段，保留其他控制器/设备的已保存信息
  const updateSavedDevice = (
    id: string,
    patch: Partial<NonNullable<NonNullable<typeof activeInstance>['savedDevice']>>,
  ) => {
    const inst = useAppStore.getState().instances.find((i) => i.id === id);
    setInstanceSavedDevice(id, { ...inst?.savedDevice, ...patch });
  };

  // 任务运行中时禁止切换控制器
  const isRunning = activeInstance?.isRunning || false;

  // 获取控制器列表（已在 interfaceLoader 解析阶段按平台过滤）
  const controllers = projectInterface?.controller || [];
  const currentControllerName = selectedController[instanceId] || controllers[0]?.name;
  const currentController =
    controllers.find((c) => c.name === currentControllerName) || controllers[0];
  const controllerType = currentController?.type;
  const isDesktopWindowController = isDesktopWindowControllerType(controllerType);
  const linuxNeeds = controllerType === 'Linux' ? getLinuxDiscoveryNeeds(currentController) : null;
  const isUinputInput =
    controllerType === 'Linux' &&
    parseLinuxInputMethod(currentController?.linux?.input) === LinuxInputMethod.UInput;

  // 获取资源列表
  const allResources = projectInterface?.resource || [];

  // 检查资源是否与当前控制器兼容
  const getResourceCompatibility = useCallback(
    (resource: ResourceItem) => {
      const isControllerIncompatible = !isControllerAllowed(
        resource,
        currentControllerName,
        'allow',
      );

      return {
        isIncompatible: isControllerIncompatible,
        reason: isControllerIncompatible ? t('resource.incompatibleController') : '',
      };
    },
    [currentControllerName, t],
  );

  // 获取兼容的资源列表（用于默认选择）
  const compatibleResources = useMemo(() => {
    return allResources.filter((r) => !getResourceCompatibility(r).isIncompatible);
  }, [allResources, getResourceCompatibility]);

  const currentResourceName = selectedResource[instanceId] || compatibleResources[0]?.name;
  const currentResource =
    allResources.find((r) => r.name === currentResourceName) || compatibleResources[0];

  // 当设备和资源都准备好时自动折叠
  useEffect(() => {
    if (isConnected && isResourceLoaded) {
      setConnectionPanelExpanded(false);
    }
  }, [isConnected, isResourceLoaded, setConnectionPanelExpanded]);

  // 当实例切换时，重置和恢复状态
  useEffect(() => {
    // 从 store 恢复连接状态
    const isInstanceConnected = storedConnectionStatus === 'Connected';
    const isInstanceResourceLoaded = storedResourceLoaded;

    setIsConnected(isInstanceConnected);
    setIsResourceLoaded(isInstanceResourceLoaded);

    // 重置临时状态
    setIsSearching(false);
    setIsConnecting(false);
    setIsLoadingResource(false);
    setDeviceError(null);
    setResourceError(null);
    setShowDeviceDropdown(false);
    setShowResourceDropdown(false);

    // 从缓存的设备列表中恢复选中的设备
    const savedDevice = activeInstance?.savedDevice;
    if (savedDevice?.adbDeviceName && cachedAdbDevices.length > 0) {
      // 从缓存中找到匹配的 ADB 设备
      const matchedDevice = findMatchingAdbDevice(cachedAdbDevices, savedDevice);
      setSelectedAdbDevice(matchedDevice || null);
    } else {
      setSelectedAdbDevice(null);
    }

    if (savedDevice?.windowName && cachedWin32Windows.length > 0) {
      // 从缓存中找到匹配的窗口
      const matchedWindow = cachedWin32Windows.find(
        (w) => w.window_name === savedDevice.windowName,
      );
      setSelectedWindow(matchedWindow || null);
    } else {
      setSelectedWindow(null);
    }

    if (savedDevice?.wlrSocketPath && cachedWlrootsSockets.length > 0) {
      // 从缓存中找到匹配的 WlRoots socket
      const matchedSocket = cachedWlrootsSockets.find((s) => s === savedDevice.wlrSocketPath);
      setSelectedWlrootsSocket(matchedSocket || null);
    } else {
      setSelectedWlrootsSocket(null);
    }

    if (savedDevice?.gamescopeDisplayNo !== undefined && cachedGamescopeInstances.length > 0) {
      // 从缓存中找到匹配的 gamescope 实例（按 display 号匹配，节点 id 会随会话变化）
      const matchedInstance = cachedGamescopeInstances.find(
        (i) => i.display_no === savedDevice.gamescopeDisplayNo,
      );
      setSelectedGamescopeInstance(matchedInstance || null);
    } else {
      setSelectedGamescopeInstance(null);
    }

    // 恢复 PlayCover 地址
    if (savedDevice?.playcoverAddress) {
      setPlaycoverAddress(savedDevice.playcoverAddress);
    } else {
      setPlaycoverAddress('127.0.0.1:1717');
    }

    // 如果已连接但未展开，自动折叠
    if (isInstanceConnected && isInstanceResourceLoaded) {
      setConnectionPanelExpanded(false);
    } else {
      setConnectionPanelExpanded(true);
    }
  }, [activeInstanceId]); // eslint-disable-line react-hooks/exhaustive-deps

  // 监听 store 中连接状态变化（当 Toolbar 自动连接时同步状态）
  useEffect(() => {
    const isInstanceConnected = storedConnectionStatus === 'Connected';
    // 只在状态从非连接变为已连接时更新，避免覆盖正在连接中的状态
    if (isInstanceConnected && !isConnecting) {
      setIsConnected(true);
      setIsConnecting(false);
    } else if (storedConnectionStatus === 'Disconnected' && !isConnecting) {
      setIsConnected(false);
    }
  }, [storedConnectionStatus, isConnecting]);

  // 监听 store 中资源加载状态变化
  useEffect(() => {
    // 只在状态从未加载变为已加载时更新，避免覆盖正在加载中的状态
    if (storedResourceLoaded && !isLoadingResource) {
      setIsResourceLoaded(true);
      setIsLoadingResource(false);
      // 同步更新 lastLoadedResourceRef，避免重复加载
      if (currentResourceName) {
        lastLoadedResourceRef.current = currentResourceName;
      }
    } else if (!storedResourceLoaded && !isLoadingResource) {
      setIsResourceLoaded(false);
      lastLoadedResourceRef.current = null;
    }
  }, [storedResourceLoaded, isLoadingResource, currentResourceName]);

  // 连接控制器的内部实现（使用缓存机制解决竞态问题）
  const connectControllerInternal = async (
    config: ControllerConfig,
    deviceName: string,
    targetType: 'device' | 'window',
  ) => {
    await startGlobalCallbackListener();
    const ctrlId = await obsycService.connectController(instanceId, config);

    // 注册 ctrl_id 与设备/窗口名及类型的映射，用于日志显示
    registerCtrlIdName(instanceId, ctrlId, deviceName || '', targetType);

    // 等待连接结果（先查缓存，没有则轮询等待）
    const result = await waitForCtrlResult(ctrlId);
    const stillActive = isActiveInstance(instanceId);

    if (result === 'succeeded') {
      // 连接到游戏窗口后立即识别画面比例，并把结果写回应用设置。
      await syncDisplayProfile(instanceId);
      if (stillActive) {
        setIsConnected(true);
        setIsConnecting(false);
      }
      setInstanceConnectionStatus(instanceId, 'Connected');
      const controllerDisplayName = currentController
        ? getControllerDisplayName(currentController)
        : '';
      const desc = currentController
        ? resolveI18nText(currentController.description, translations)
        : '';
      const logMessage = desc
        ? t('controller.connectedLog', { name: controllerDisplayName }) + '\n' + desc
        : t('controller.connectedLog', { name: controllerDisplayName });
      addLog(instanceId, { type: 'info', message: logMessage });
    } else {
      if (stillActive) {
        setDeviceError(t('controller.connectionFailed'));
        setIsConnected(false);
        setIsConnecting(false);
      }
      setInstanceConnectionStatus(instanceId, 'Disconnected');
    }
  };

  // 连接失败的统一处理：store 状态记录到发起连接的实例，本地 UI 仅在仍显示该实例时更新
  const handleConnectError = (id: string, err: unknown) => {
    if (err instanceof DestroyInstanceError) {
      setInstanceConnectionStatus(id, isConnected ? 'Connected' : 'Disconnected');
      if (isActiveInstance(id)) {
        setDeviceError(err.message);
        setIsConnecting(false);
      }
      return;
    }
    setInstanceConnectionStatus(id, 'Disconnected');
    if (!isActiveInstance(id)) return;
    setDeviceError(err instanceof Error ? err.message : t('controller.connectionFailed'));
    setIsConnected(false);
    setIsConnecting(false);
  };

  // 切换设备前断开旧连接（销毁失败时标记 dirty 并抛错中止后续重连，不伪造已断开/未加载状态）
  const disconnectBeforeReconnect = async (id: string) => {
    if (!isConnected) return;
    try {
      await releaseResourceSafely(id, (targetId) => obsycService.destroyInstance(targetId));
    } catch (err) {
      throw new DestroyInstanceError(err, t('controller.connectionFailed'));
    }
    if (isActiveInstance(id)) {
      setIsConnected(false);
      setIsResourceLoaded(false);
      lastLoadedResourceRef.current = null;
    }
    setInstanceResourceLoaded(id, false);
  };

  // 只断开游戏窗口，日志、任务结果和已加载的资源都保留。
  // 和空闲断开、开始任务排同一个队列；有任务在运行或正在开始时后端会拒绝。返回是否已断开。
  const releaseWindow = async (): Promise<boolean> => {
    const outcome = await queueWindowWork(() => obsycService.releaseController(instanceId));
    if (outcome === 'busy') {
      if (isActiveInstance(instanceId)) setDeviceError(t('controller.disconnectBusy'));
      return false;
    }
    setInstanceConnectionStatus(instanceId, 'Disconnected', { keepRuntimeState: true });
    if (isActiveInstance(instanceId)) setIsConnected(false);
    return true;
  };

  // 手动断开：任务没在跑时才显示按钮
  const handleDisconnect = async () => {
    setIsDisconnecting(true);
    setDeviceError(null);
    try {
      await releaseWindow();
    } catch (err) {
      if (isActiveInstance(instanceId)) {
        setDeviceError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setIsDisconnecting(false);
    }
  };

  // 开了「空闲时断开游戏窗口」时，Win32 只在开始任务时连接：扫描和点选窗口都只记住窗口。
  const connectOnTaskStartOnly = controllerType === 'Win32' && releaseWindowWhenIdle;

  const rememberWindow = async (win: Win32Window) => {
    setShowDeviceDropdown(false);
    setDeviceError(null);
    // 已连接其他窗口时先断开，避免任务使用旧窗口
    if (isConnected && selectedWindow?.handle !== win.handle) {
      try {
        if (!(await releaseWindow())) return;
      } catch (err) {
        if (isActiveInstance(instanceId)) {
          setDeviceError(err instanceof Error ? err.message : String(err));
        }
        return;
      }
    }
    if (isActiveInstance(instanceId)) {
      setSelectedWindow(win);
    }
    const prevSaved = useAppStore.getState().instances.find((i) => i.id === instanceId)
      ?.savedDevice;
    updateSavedDevice(instanceId, {
      windowName: win.window_name,
      ...(prevSaved?.windowName !== win.window_name && { connectedProgramPath: undefined }),
    });
    void fetchAndStoreProcessPath(win.handle);
  };

  // 连接设备
  const handleConnect = async () => {
    if (!currentController) return;

    setIsConnecting(true);
    setInstanceConnectionStatus(instanceId, 'Connecting');
    setDeviceError(null);

    try {
      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      await obsycService.createInstance(instanceId).catch(() => {});

      let config: ControllerConfig;
      let deviceName = '';
      let targetType: 'device' | 'window' = 'device';

      if (controllerType === 'Adb' && selectedAdbDevice) {
        config = {
          type: 'Adb',
          adb_path: selectedAdbDevice.adb_path,
          address: selectedAdbDevice.address,
          screencap_methods: selectedAdbDevice.screencap_methods,
          input_methods: selectedAdbDevice.input_methods,
          config: selectedAdbDevice.config,
          display_short_side: currentController?.display_short_side,
        };
        deviceName = selectedAdbDevice.name || selectedAdbDevice.address;
        targetType = 'device';
      } else if (isDesktopWindowController && selectedWindow) {
        const { hdrCaptureMode, hdrBrightness } = useAppStore.getState();
        const desktopConfig = buildDesktopWindowControllerConfig(
          currentController,
          selectedWindow.handle,
          { mode: hdrCaptureMode, brightness: hdrBrightness },
        );
        if (!desktopConfig) {
          throw new Error(t('controller.selectWindow'));
        }
        config = desktopConfig;
        deviceName = selectedWindow.window_name || selectedWindow.class_name;
        targetType = 'window';
      } else if (controllerType === 'WlRoots' && selectedWlrootsSocket) {
        config = {
          type: 'WlRoots',
          wlr_socket_path: selectedWlrootsSocket,
          use_win32_vk_code: currentController?.wlroots?.use_win32_vk_code ?? false,
        };
        deviceName = selectedWlrootsSocket;
        targetType = 'device';
      } else if (controllerType === 'PlayCover') {
        // 保存 PlayCover 地址到实例配置
        updateSavedDevice(instanceId, { playcoverAddress });
        config = {
          type: 'PlayCover',
          address: playcoverAddress,
          uuid: currentController?.playcover?.uuid || 'obsyc.playcover',
          display_short_side: currentController?.display_short_side,
        };
        deviceName = playcoverAddress;
        targetType = 'device';
      } else {
        throw new Error(
          isDesktopWindowController ? t('controller.selectWindow') : t('controller.selectDevice'),
        );
      }

      await connectControllerInternal(config, deviceName, targetType);
    } catch (err) {
      handleConnectError(instanceId, err);
    }
  };

  // 加载资源（使用缓存机制解决竞态问题）
  const loadResourceInternal = async (resource: ResourceItem) => {
    // 本地 UI 状态（含 lastLoadedResourceRef）仅在仍显示发起加载的实例时更新
    // （切换资源时本函数在 await 之后才被调用，开头的写入同样需要判断）
    const updateLocalUi = (apply: () => void) => {
      if (isActiveInstance(instanceId)) apply();
    };

    updateLocalUi(() => {
      setIsLoadingResource(true);
      setResourceError(null);
    });

    try {
      await obsycService.createInstance(instanceId).catch(() => {});
      await startGlobalCallbackListener();
      // 计算完整的资源路径（包括 controller.attach_resource_path）
      const resourcePaths = computeResourcePaths(resource, currentController, basePath);

      const resIds = await obsycService.loadResource(instanceId, resourcePaths);

      // 注册 res_id 与资源名的映射，用于日志显示
      const resourceDisplayName = resolveI18nText(resource.label, translations) || resource.name;
      registerResBatch(resIds);
      resIds.forEach((resId) => {
        registerResIdName(resId, resourceDisplayName);
      });

      // 统一校验所有路径提交数量与回调结果，失败时确认释放或在无法确认时标记待清理
      const loadOutcome = await verifyAndFinalizeResourceLoad({
        instanceId,
        requestedPathCount: resourcePaths.length,
        resIds,
        waitForResult: (resId) => waitForResResult(resId),
        destroyResource: (id) => obsycService.destroyResource(id),
      });

      if (!loadOutcome.ok) {
        setInstanceResourceLoaded(instanceId, false);
        updateLocalUi(() => {
          setResourceError(t('resource.loadFailed'));
          setIsResourceLoaded(false);
          setIsLoadingResource(false);
          lastLoadedResourceRef.current = loadOutcome.dirty ? resource.name : null;
        });
      } else {
        setInstanceResourceLoaded(instanceId, true);
        updateLocalUi(() => {
          lastLoadedResourceRef.current = resource.name;
          setIsResourceLoaded(true);
          setIsLoadingResource(false);
        });
      }
    } catch (err) {
      setInstanceResourceLoaded(instanceId, false);
      updateLocalUi(() => {
        setResourceError(err instanceof Error ? err.message : t('resource.loadFailed'));
        setIsResourceLoaded(false);
        setIsLoadingResource(false);
        lastLoadedResourceRef.current = null;
      });
    }
  };

  // 切换资源：销毁旧资源后加载新资源
  const switchResource = async (newResource: ResourceItem) => {
    setIsLoadingResource(true);
    setResourceError(null);
    setIsResourceLoaded(false);
    setInstanceResourceLoaded(instanceId, false);

    try {
      // 销毁旧的资源（失败时标记 dirty 并终止，保留旧引用防止继续混载）
      await releaseResourceSafely(instanceId, (id) => obsycService.destroyResource(id));

      // 加载新资源
      await loadResourceInternal(newResource);
    } catch (err) {
      if (!isActiveInstance(instanceId)) return;
      setResourceError(err instanceof Error ? err.message : t('resource.switchFailed'));
      setIsLoadingResource(false);
    }
  };

  // 处理资源选择（自动加载）
  const handleResourceSelect = async (resource: ResourceItem) => {
    setShowResourceDropdown(false);

    // 检查是否正在运行任务
    const isRunning = activeInstance?.isRunning || false;
    if (isRunning) {
      // 任务运行中不允许切换资源
      setResourceError(t('resource.cannotSwitchWhileRunning'));
      return;
    }

    // 复核资源包与当前控制器的兼容性，防止绕过禁选项
    const { isIncompatible, reason } = getResourceCompatibility(resource);
    if (isIncompatible) {
      setResourceError(reason || t('resource.incompatibleController'));
      return;
    }

    // 如果选择的是同一个资源且已加载，不做任何操作
    if (resource.name === lastLoadedResourceRef.current && isResourceLoaded) {
      setSelectedResource(instanceId, resource.name);
      return;
    }

    // 后端残留未释放的部分资源时阻止继续选包，避免新旧资源包混用
    if (isResourceDirty(instanceId)) {
      setResourceError(t('resource.webuiHotSwitchUnsupported'));
      return;
    }

    // 更新选中状态
    setSelectedResource(instanceId, resource.name);

    // 如果之前已加载过资源，需要先销毁再加载
    if (isResourceLoaded || lastLoadedResourceRef.current !== null) {
      await switchResource(resource);
    } else {
      // 首次加载
      await loadResourceInternal(resource);
    }
  };

  // 获取选中设备的显示文本
  const getSelectedDeviceText = () => {
    const savedDevice = activeInstance?.savedDevice;

    if (controllerType === 'Adb') {
      if (selectedAdbDevice) {
        return `${selectedAdbDevice.name} (${selectedAdbDevice.address})`;
      }
      // 缓存为空但有历史设备名称
      if (savedDevice?.adbDeviceName) {
        return savedDevice.adbDeviceName;
      }
      return t('controller.selectDevice');
    }
    if (isDesktopWindowController) {
      if (selectedWindow) {
        return selectedWindow.window_name || selectedWindow.class_name;
      }
      // 缓存为空但有历史窗口名称
      if (savedDevice?.windowName) {
        return savedDevice.windowName;
      }
      return t('controller.selectWindow');
    }
    if (controllerType === 'WlRoots') {
      if (selectedWlrootsSocket) {
        return selectedWlrootsSocket;
      }
      // 缓存为空但有历史窗口名称
      if (savedDevice?.wlrSocketPath) {
        return savedDevice.wlrSocketPath;
      }
      return t('controller.selectDevice');
    }
    if (controllerType === 'Linux') {
      const parts: string[] = [];
      if (linuxNeeds?.needGamescopeNode || linuxNeeds?.needEisSocket) {
        const displayNo = selectedGamescopeInstance?.display_no ?? savedDevice?.gamescopeDisplayNo;
        parts.push(displayNo !== undefined ? `gamescope-${displayNo}` : '');
      }
      if (linuxNeeds?.needWlrSocket) {
        parts.push(selectedWlrootsSocket || savedDevice?.wlrSocketPath || '');
      }
      if (linuxNeeds?.isPortal) {
        parts.push(t('controller.portal'));
      }
      const filtered = parts.filter(Boolean);
      return filtered.length > 0 ? filtered.join(' + ') : t('controller.selectDevice');
    }
    return t('controller.selectDevice');
  };

  // 选择 ADB 设备并自动连接（如已连接会先断开旧连接，销毁失败时不改写原设备选择与 savedDevice）
  const handleSelectAdbDevice = async (device: AdbDevice) => {
    setShowDeviceDropdown(false);
    setIsConnecting(true);
    setInstanceConnectionStatus(instanceId, 'Connecting');
    setDeviceError(null);

    try {
      // 先确认断开旧连接，再更新候选设备状态
      await disconnectBeforeReconnect(instanceId);

      if (isActiveInstance(instanceId)) {
        setSelectedAdbDevice(device);
      }
      updateSavedDevice(instanceId, {
        adbDeviceName: device.name,
        adbDeviceAddress: device.address,
      });

      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      await obsycService.createInstance(instanceId).catch(() => {});

      const config: ControllerConfig = {
        type: 'Adb',
        adb_path: device.adb_path,
        address: device.address,
        screencap_methods: device.screencap_methods,
        input_methods: device.input_methods,
        config: device.config,
        display_short_side: currentController?.display_short_side,
      };

      await connectControllerInternal(config, device.name || device.address, 'device');
    } catch (err) {
      handleConnectError(instanceId, err);
    }
  };

  // 连接成功后保存窗口进程路径，供手动添加程序任务时填充默认值。
  const fetchAndStoreProcessPath = async (hwnd: number) => {
    try {
      const programPath = await obsycService.getProcessPathFromHwnd(hwnd);
      if (!programPath) return;

      updateSavedDevice(instanceId, { connectedProgramPath: programPath });
    } catch {
      // best-effort, 静默忽略
    }
  };

  // 选择 Win32 窗口并自动连接（如已连接会先断开旧连接，销毁失败时不改写原窗口与进程路径）
  const handleSelectWindow = async (win: Win32Window) => {
    if (connectOnTaskStartOnly) {
      await rememberWindow(win);
      return;
    }
    setShowDeviceDropdown(false);
    setIsConnecting(true);
    setInstanceConnectionStatus(instanceId, 'Connecting');
    setDeviceError(null);

    try {
      // 先确认断开旧连接，再更新候选窗口和 savedDevice
      await disconnectBeforeReconnect(instanceId);

      if (isActiveInstance(instanceId)) {
        setSelectedWindow(win);
      }
      const prevSaved = useAppStore.getState().instances.find((i) => i.id === instanceId)
        ?.savedDevice;
      updateSavedDevice(instanceId, {
        windowName: win.window_name,
        ...(prevSaved?.windowName !== win.window_name && { connectedProgramPath: undefined }),
      });

      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      await obsycService.createInstance(instanceId).catch(() => {});

      const { hdrCaptureMode, hdrBrightness } = useAppStore.getState();
      const config = buildDesktopWindowControllerConfig(currentController, win.handle, {
        mode: hdrCaptureMode,
        brightness: hdrBrightness,
      });
      if (!config) {
        throw new Error(t('controller.selectWindow'));
      }

      await connectControllerInternal(config, win.window_name || win.class_name, 'window');

      // 仅 Windows 窗口句柄支持进程路径查询。
      if (controllerType === 'Win32' || controllerType === 'Gamepad') {
        void fetchAndStoreProcessPath(win.handle);
      }
    } catch (err) {
      handleConnectError(instanceId, err);
    }
  };

  // 选择 WlRoots socket 并自动连接（如已连接会先断开旧连接，销毁失败时不改写原 socket）
  const handleSelectWlrootsSocket = async (socketPath: string) => {
    setShowDeviceDropdown(false);
    setIsConnecting(true);
    setInstanceConnectionStatus(instanceId, 'Connecting');
    setDeviceError(null);

    try {
      // 先确认断开旧连接，再更新候选 socket 和 savedDevice
      await disconnectBeforeReconnect(instanceId);

      if (isActiveInstance(instanceId)) {
        setSelectedWlrootsSocket(socketPath);
      }
      updateSavedDevice(instanceId, { wlrSocketPath: socketPath });

      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      await obsycService.createInstance(instanceId).catch(() => {});

      const config: ControllerConfig = {
        type: 'WlRoots',
        wlr_socket_path: socketPath,
        use_win32_vk_code: currentController?.wlroots?.use_win32_vk_code ?? false,
      };

      await connectControllerInternal(config, socketPath, 'device');
    } catch (err) {
      handleConnectError(instanceId, err);
    }
  };

  // === Linux 控制器连接逻辑 ===

  const isLinuxReadyWith = (instance: GamescopeInstance | null, wlr: string | null) =>
    isLinuxReady(linuxNeeds, instance, wlr);

  // Linux：执行连接（断开旧连接、初始化、创建实例、构建配置并连接）
  const connectLinuxDevice = async (
    instance: GamescopeInstance | null,
    wlr: string | null,
    onDisconnected?: () => void,
  ) => {
    setIsConnecting(true);
    setInstanceConnectionStatus(instanceId, 'Connecting');
    setDeviceError(null);

    try {
      await disconnectBeforeReconnect(instanceId);
      onDisconnected?.();

      const initialized = await ensureObsycInitialized();
      if (!initialized) {
        throw new Error(t('obsyc.initFailed'));
      }

      await obsycService.createInstance(instanceId).catch(() => {});

      const parsedWidth = parseUinputDimension(uinputScreenWidth);
      const parsedHeight = parseUinputDimension(uinputScreenHeight);
      if (isUinputInput && (!parsedWidth || !parsedHeight)) {
        throw new Error(t('controller.uinputSizeRequired'));
      }

      const config = buildLinuxControllerConfig(currentController, {
        wlrSocketPath: wlr ?? undefined,
        pwNodeId: instance?.pipewire_node_id,
        eisSocketPath: instance?.eis_socket_path || undefined,
        uinputScreenWidth: parsedWidth,
        uinputScreenHeight: parsedHeight,
      });

      saveLinuxDeviceInfo({
        uinputScreenWidth: parsedWidth,
        uinputScreenHeight: parsedHeight,
      });

      const deviceName = getLinuxDeviceName(
        currentController,
        {
          wlrSocketPath: wlr ?? undefined,
          gamescopeDisplayNo: instance?.display_no,
        },
        { portal: t('controller.portal'), linux: t('controller.linux') },
      );
      await connectControllerInternal(config, deviceName, 'device');
    } catch (err) {
      handleConnectError(instanceId, err);
    }
  };

  // 合并保存 Linux 设备信息（保留其它已保存字段）
  const saveLinuxDeviceInfo = (
    patch: Partial<NonNullable<NonNullable<typeof activeInstance>['savedDevice']>>,
  ) => updateSavedDevice(instanceId, patch);

  const handleSelectLinuxGamescopeInstance = (instance: GamescopeInstance) => {
    setShowDeviceDropdown(false);
    const commitSelection = () => {
      if (isActiveInstance(instanceId)) {
        setSelectedGamescopeInstance(instance);
      }
      saveLinuxDeviceInfo({ gamescopeDisplayNo: instance.display_no });
    };

    if (isLinuxReadyWith(instance, selectedWlrootsSocket)) {
      void connectLinuxDevice(instance, selectedWlrootsSocket, commitSelection);
    } else {
      commitSelection();
      // 还有其它设备需要选择，重新打开下拉框
      setShowDeviceDropdown(true);
    }
  };

  const handleSelectLinuxWlrSocket = (path: string) => {
    setShowDeviceDropdown(false);
    const commitSelection = () => {
      if (isActiveInstance(instanceId)) {
        setSelectedWlrootsSocket(path);
      }
      saveLinuxDeviceInfo({ wlrSocketPath: path });
    };

    if (isLinuxReadyWith(selectedGamescopeInstance, path)) {
      void connectLinuxDevice(selectedGamescopeInstance, path, commitSelection);
    } else {
      commitSelection();
      setShowDeviceDropdown(true);
    }
  };

  const { needsDeviceSearch, handleSearch, handleSearchAndConnectHistorical } = useDeviceDiscovery({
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
  });

  // 获取设备列表
  const getDeviceList = () => {
    const savedDevice = activeInstance?.savedDevice;

    if (controllerType === 'Adb') {
      // 如果缓存中有设备，使用缓存列表
      if (cachedAdbDevices.length > 0) {
        return cachedAdbDevices.map((device) => ({
          id: `${device.adb_path}:${device.address}`,
          name: device.name,
          description: device.address,
          selected: selectedAdbDevice?.address === device.address,
          onClick: () => handleSelectAdbDevice(device),
          isHistorical: false,
        }));
      }

      // 缓存为空但有历史设备名称，显示历史设备条目
      if (savedDevice?.adbDeviceName) {
        return [
          {
            id: 'historical-device',
            name: savedDevice.adbDeviceName,
            description: t('controller.lastSelected'),
            selected: true,
            onClick: handleSearchAndConnectHistorical,
            isHistorical: true,
          },
        ];
      }

      return [];
    }
    if (isDesktopWindowController) {
      // 如果缓存中有窗口，使用缓存列表
      if (cachedWin32Windows.length > 0) {
        return cachedWin32Windows.map((window) => ({
          id: String(window.handle),
          name: window.window_name || t('taskRuntime.untitledWindow'),
          description: window.class_name,
          selected: selectedWindow?.handle === window.handle,
          onClick: () => handleSelectWindow(window),
          isHistorical: false,
        }));
      }

      // 缓存为空但有历史窗口名称，显示历史窗口条目
      if (savedDevice?.windowName) {
        return [
          {
            id: 'historical-window',
            name: savedDevice.windowName,
            description: t('controller.lastSelected'),
            selected: true,
            onClick: handleSearchAndConnectHistorical,
            isHistorical: true,
          },
        ];
      }

      return [];
    }
    if (controllerType === 'WlRoots') {
      // 如果缓存中有窗口，使用缓存列表
      if (cachedWlrootsSockets.length > 0) {
        return cachedWlrootsSockets.map((socket) => ({
          id: `wlr:${socket}`,
          name: socket,
          description: socket,
          selected: selectedWlrootsSocket === socket,
          onClick: () => handleSelectWlrootsSocket(socket),
          isHistorical: false,
        }));
      }

      // 缓存为空但有历史窗口名称，显示历史窗口条目
      if (savedDevice?.wlrSocketPath) {
        return [
          {
            id: 'historical-wlroots-socket',
            name: savedDevice.wlrSocketPath,
            description: t('controller.lastSelected'),
            selected: true,
            onClick: handleSearchAndConnectHistorical,
            isHistorical: true,
          },
        ];
      }

      return [];
    }
    if (controllerType === 'Linux' && linuxNeeds) {
      // 展示所有已发现的选择项（含当前选中项），保证下拉不为空
      const instanceItems =
        linuxNeeds.needGamescopeNode || linuxNeeds.needEisSocket
          ? cachedGamescopeInstances
              .filter((inst) => isEligibleGamescopeInstance(inst, linuxNeeds))
              .map((inst) => ({
                id: `gamescope:${inst.display_no}`,
                name: `gamescope-${inst.display_no}`,
                description: [
                  inst.pipewire_node_id ? `node ${inst.pipewire_node_id}` : '',
                  inst.eis_socket_path,
                ]
                  .filter(Boolean)
                  .join(' · '),
                selected: selectedGamescopeInstance?.display_no === inst.display_no,
                onClick: () => handleSelectLinuxGamescopeInstance(inst),
                isHistorical: false,
              }))
          : [];
      const wlrItems = linuxNeeds.needWlrSocket
        ? cachedWlrootsSockets.map((socket) => ({
            id: `wlr:${socket}`,
            name: socket,
            description: socket,
            selected: selectedWlrootsSocket === socket,
            onClick: () => handleSelectLinuxWlrSocket(socket),
            isHistorical: false,
          }))
        : [];
      return [...instanceItems, ...wlrItems];
    }
    return [];
  };

  // 判断是否可以连接
  const canConnect = () => {
    if (controllerType === 'Adb') return !!selectedAdbDevice;
    if (isDesktopWindowController) return !!selectedWindow;
    if (controllerType === 'WlRoots') return !!selectedWlrootsSocket;
    if (controllerType === 'Linux') {
      return isLinuxReadyWith(selectedGamescopeInstance, selectedWlrootsSocket);
    }
    if (controllerType === 'PlayCover') return playcoverAddress.trim().length > 0;
    return false;
  };

  // 获取资源显示名称
  const getResourceDisplayName = (resource: ResourceItem) => {
    return resolveI18nText(resource.label, translations) || resource.name;
  };

  // 获取控制器显示名称
  const getControllerDisplayName = (controller: ControllerItem) => {
    return resolveI18nText(controller.label, translations) || controller.name;
  };

  const deviceList = getDeviceList();
  const liveWindows = isDesktopWindowController ? deviceList.filter((item) => !item.isHistorical) : [];

  const handleControllerSelect = async (controller: ControllerItem) => {
    // 点击当前已选中的控制器，不做任何操作
    if (currentControllerName === controller.name) return;

    // 切换控制器：先确认销毁旧实例（失败则标记 dirty、显示错误并终止切换，不调用 createInstance）
    try {
      await releaseResourceSafely(instanceId, (id) =>
        obsycService.destroyInstance(id),
      );
    } catch (err) {
      if (isActiveInstance(instanceId)) {
        setDeviceError(
          err instanceof Error ? err.message : t('controller.connectionFailed'),
        );
      }
      return;
    }
    await obsycService.createInstance(instanceId).catch(() => {});

    setSelectedController(instanceId, controller.name);
    setInstanceConnectionStatus(instanceId, 'Disconnected');
    // 等待期间已切换到其他实例时，不改动新实例的本地界面状态
    const stillActive = isActiveInstance(instanceId);
    if (stillActive) {
      setIsConnected(false);
      setSelectedAdbDevice(null);
      setSelectedWindow(null);
      setSelectedWlrootsSocket(null);
      setSelectedGamescopeInstance(null);
    }

    // 检查当前资源是否支持新控制器，如果不支持则切换到第一个可用资源
    const newControllerResources = allResources.filter((r) =>
      isControllerAllowed(r, controller.name, 'allow'),
    );

    const currentResourceSupported = newControllerResources.some(
      (r) => r.name === currentResourceName,
    );

    if (!currentResourceSupported && newControllerResources.length > 0) {
      // 当前资源不支持新控制器，切换到第一个可用资源
      setSelectedResource(instanceId, newControllerResources[0].name);
    }
    // 资源切换后需要重新加载；资源不变时新实例也需要重新绑定资源
    setInstanceResourceLoaded(instanceId, false);
    if (stillActive) {
      setIsResourceLoaded(false);
      lastLoadedResourceRef.current = null;
    }
  };

  useEffect(() => {
    if (headless && !portalTarget) {
      setShowDeviceDropdown(false);
      setShowResourceDropdown(false);
    }
  }, [headless, portalTarget]);

  return {
    visible: !!projectInterface && controllers.length > 0 && !(headless && !portalTarget),
    controllerType,
    isRunning,
    isConnecting,
    handleSearch,
    connectionPanelExpanded,
    setConnectionPanelExpanded,
    isUinputInput,
    isDesktopWindowController,
    needsDeviceSearch,
    deviceError,
    resourceError,
    controllerPicker: {
      controllers,
      controllerType,
      translations,
      currentControllerName,
      handleControllerSelect,
      getControllerDisplayName,
      isConnecting,
      isSearching,
      isRunning,
    },
    uinputFields: {
      isConnected,
      isConnecting,
      isRunning,
      uinputScreenWidth,
      setUinputScreenWidth,
      uinputScreenHeight,
      setUinputScreenHeight,
    },
    playCoverForm: {
      isConnected,
      isConnecting,
      isRunning,
      playcoverAddress,
      setPlaycoverAddress,
      handleConnect,
      canConnect,
    },
    desktopWindowForm: {
      isConnected,
      isConnecting,
      isRunning,
      isDisconnecting,
      handleDisconnect,
      handleSearch,
      isSearching,
      liveWindows,
      deviceError,
    },
    advancedSettings: {
      allResources,
      currentResourceName,
      isLoadingResource,
      isRunning,
      resourceDirty,
      getResourceCompatibility,
      getResourceDisplayName,
      handleResourceSelect,
    },
    devicePicker: {
      isConnected,
      isConnecting,
      isRunning,
      deviceDropdownRef,
      showDeviceDropdown,
      setShowResourceDropdown,
      setDeviceDropdownPos,
      calcDropdownPosition,
      setShowDeviceDropdown,
      canConnect,
      getSelectedDeviceText,
      deviceDropdownPos,
      deviceMenuRef,
      deviceList,
      isSearching,
      isDesktopWindowController,
      handleSearch,
    },
    resourcePicker: {
      allResources,
      currentResourceName,
      isLoadingResource,
      isRunning,
      resourceDirty,
      getResourceCompatibility,
      getResourceDisplayName,
      handleResourceSelect,
      currentResource,
      resourceDropdownRef,
      showResourceDropdown,
      setShowDeviceDropdown,
      setResourceDropdownPos,
      calcDropdownPositionUp,
      setShowResourceDropdown,
      isResourceLoaded,
      resourceDropdownPos,
      resourceMenuRef,
      translations,
    },
    statusIndicator: {
      isConnecting,
      isConnected,
      isResourceLoaded,
      currentResource,
      getResourceDisplayName,
      currentController,
      getControllerDisplayName,
      activeInstance,
      controllerType,
      linuxNeeds,
    },
  };
}

export type ConnectionPanelModel = ReturnType<typeof useConnectionPanel>;
