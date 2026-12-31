import { useState, useCallback } from 'react';
import { isTauri } from '@/utils/paths';
import { flushFileLogs, loggers } from '@/utils/logger';
import {
  toExportClientContext,
  toWebLogExport,
} from '@/utils/diagnosticContext';
import { collectRuntimeDiagnosticContext } from '@/services/runtimeDiagnostics';
import { useAppStore } from '@/stores/appStore';
import { useIntegrityStore } from '@/stores/integrityStore';

export type ExportStatus = 'idle' | 'exporting' | 'success' | 'error';

export interface ExportLogsState {
  show: boolean;
  status: ExportStatus;
  zipPath?: string;
  error?: string;
}

// 两个导出入口复用同一份桌面诊断包。是否打开所在目录由调用方决定。
export async function exportDiagnosticLogs() {
  const { projectInterface } = useAppStore.getState();
  // 先刷盘，保证导出包包含本次会话最新的前端日志。
  await flushFileLogs(1500);
  const clientContext = toExportClientContext(await collectRuntimeDiagnosticContext());
  const { invoke } = await import('@tauri-apps/api/core');
  const zipPath = await invoke<string>('export_logs', {
    projectName: projectInterface?.name,
    projectVersion: projectInterface?.version,
    clientContext,
  });
  void useIntegrityStore.getState().refresh();
  return zipPath;
}

export function useExportLogs() {
  const [exportModal, setExportModal] = useState<ExportLogsState>({
    show: false,
    status: 'idle',
  });

  const handleExportLogs = useCallback(async () => {
    if (!isTauri()) {
      const { instanceLogs } = useAppStore.getState();
      const link = document.createElement('a');
      link.download = 'Obsyc-logs.json';
      const data = JSON.stringify(toWebLogExport(instanceLogs), null, 2);
      link.href = URL.createObjectURL(new Blob([data], { type: 'application/json' }));
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      return;
    }

    setExportModal({ show: true, status: 'exporting' });
    try {
      const zipPath = await exportDiagnosticLogs();
      loggers.ui.info('日志已导出');

      setExportModal({ show: true, status: 'success', zipPath });

      // 打开所在目录并选中文件
      const { revealItemInDir } = await import('@tauri-apps/plugin-opener');
      await revealItemInDir(zipPath).catch(() => loggers.ui.warn('无法打开导出目录'));
    } catch (err) {
      loggers.ui.error('导出日志失败');
      setExportModal({
        show: true,
        status: 'error',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }, []);

  const closeExportModal = useCallback(() => {
    setExportModal({ show: false, status: 'idle' });
  }, []);

  const openExportedFile = useCallback(async () => {
    if (!exportModal.zipPath) return;
    try {
      const { revealItemInDir } = await import('@tauri-apps/plugin-opener');
      await revealItemInDir(exportModal.zipPath);
    } catch {
      loggers.ui.error('打开导出文件失败');
    }
  }, [exportModal.zipPath]);

  return {
    exportModal,
    handleExportLogs,
    closeExportModal,
    openExportedFile,
  };
}
