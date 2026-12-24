import { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { WifiOff, Loader2, RefreshCwOff } from 'lucide-react';
import { isTauri } from '@/utils/paths';
import * as wsService from '@/services/wsService';

/**
 * 连接断开顶栏提示（仅 WebUI 模式生效）
 *
 * 当 WebSocket 与后端的连接中断时，在页面顶部显示不可关闭的提示栏。
 * 连接恢复后自动消失。
 */
export function ConnectionLostOverlay() {
  const { t } = useTranslation();
  const [disconnected, setDisconnected] = useState(false);
  const [proxyUpgradeBlocked, setProxyUpgradeBlocked] = useState(false);

  useEffect(() => {
    if (isTauri()) return;

    const unlistenStatus = wsService.onConnectionStatus((connected) => {
      setDisconnected(!connected);
    });
    const unlistenProxy = wsService.onProxyUpgradeBlocked(setProxyUpgradeBlocked);

    return () => {
      unlistenStatus();
      unlistenProxy();
    };
  }, []);

  if (isTauri() || !disconnected) return null;

  // HTTP API reachable but the reverse proxy dropped the WebSocket upgrade: keep business
  // operations unobstructed and show only a low-key badge instead of the red disconnect bar.
  if (proxyUpgradeBlocked) {
    return (
      <div
        role="status"
        className="fixed bottom-3 right-3 z-50 flex items-center gap-1.5 rounded-full border border-border bg-bg-tertiary/90 px-2.5 py-1 text-xs text-text-secondary shadow-sm backdrop-blur-sm select-none pointer-events-none"
      >
        <RefreshCwOff className="w-3 h-3 shrink-0" aria-hidden />
        <span>{t('connectionLost.realtimeUnavailable')}</span>
      </div>
    );
  }

  return (
    <div className="flex items-center justify-center gap-1.5 sm:gap-2 bg-red-500/90 text-white px-3 sm:px-4 py-1.5 text-xs shadow-sm shrink-0 select-none animate-in slide-in-from-top duration-200 min-w-0">
      <WifiOff className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" />
      <span className="font-medium whitespace-nowrap shrink-0">{t('connectionLost.title')}</span>
      <span className="text-white/80 shrink-0" aria-hidden="true">—</span>
      <span className="text-white/85 min-w-0 truncate">{t('connectionLost.message')}</span>
      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 ml-0.5" />
    </div>
  );
}
