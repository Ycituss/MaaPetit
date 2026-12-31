import { TitleBar } from './TitleBar';
import { useState, useCallback, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, Loader2, CheckCircle, XCircle } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCacheDir, joinPath } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import { formatSize, formatSpeed } from './UpdateInfoCard';

const log = loggers.app;
const VCREDIST_MANUAL_URL = 'https://aka.ms/vc14/vc_redist.x64.exe';

// 根据架构获取最新 v14 VC++ 运行库下载地址和文件名（对应 MSVC 2015–2026）
function getVCRedistInfo(architecture: string): { url: string; filename: string } {
  switch (architecture) {
    case 'x86':
      return {
        url: 'https://aka.ms/vc14/vc_redist.x86.exe',
        filename: 'vc_redist.x86.exe',
      };
    case 'aarch64':
      return {
        url: 'https://aka.ms/vc14/vc_redist.arm64.exe',
        filename: 'vc_redist.arm64.exe',
      };
    case 'x86_64':
    default:
      return {
        url: 'https://aka.ms/vc14/vc_redist.x64.exe',
        filename: 'vc_redist.x64.exe',
      };
  }
}

interface DownloadProgress {
  downloaded_size: number;
  total_size: number;
  speed: number;
  progress: number;
  session_id: number;
}

type Status = 'downloading' | 'download_failed' | 'installing' | 'retrying' | 'success' | 'failed';

interface VCRedistModalProps {
  show: boolean;
  onClose: () => void;
}

export function VCRedistModal({ show, onClose }: VCRedistModalProps) {
  const { t } = useTranslation();
  const [status, setStatus] = useState<Status>('downloading');
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [filename, setFilename] = useState('vc_redist.x64.exe');
  const [manualUrl, setManualUrl] = useState(VCREDIST_MANUAL_URL);
  const [error, setError] = useState<string | null>(null);

  const currentSessionId = useRef<number | null>(null);
  const hasStarted = useRef(false);
  const isRunningRef = useRef(false);

  // 自动执行流程
  const runAutoProcess = useCallback(async () => {
    if (isRunningRef.current) return;
    isRunningRef.current = true;
    try {
      // 1. 下载
      setStatus('downloading');
      setDownloadProgress(null);
      setError(null);

      // 获取系统架构并选择对应的下载地址
      const architecture = await invoke<string>('get_arch');
      const { url: vcredistUrl, filename: vcredistFilename } = getVCRedistInfo(architecture);
      setFilename(vcredistFilename);
      setManualUrl(vcredistUrl);
      log.info(`系统架构: ${architecture}, 下载: ${vcredistFilename}`);

      const cacheDir = await getCacheDir();
      const downloadPath = joinPath(cacheDir, vcredistFilename);

      log.info(`开始下载 VC++ 运行库: ${vcredistUrl} -> ${downloadPath}`);

      const sessionId = await invoke<number>('download_file', {
        url: vcredistUrl,
        savePath: downloadPath,
        totalSize: null,
      });

      currentSessionId.current = sessionId;
      log.info('VC++ 运行库下载完成');

      // 2. 运行安装程序并等待
      setStatus('installing');
      log.info(`运行安装程序: ${downloadPath}`);

      const exitCode = await invoke<number>('run_and_wait', { filePath: downloadPath });
      log.info(`安装程序退出，退出码: ${exitCode}`);

      // 3. 重试加载 DLL
      setStatus('retrying');
      log.info('尝试重新加载 ObsycFramework...');

      try {
        const version = await invoke<string>('retry_load_obsyc_library');
        log.info(`ObsycFramework 加载成功，版本: ${version}`);
        setStatus('success');
      } catch (retryErr) {
        log.warn('重新加载 ObsycFramework 失败:', retryErr);
        setStatus('failed');
        setError(t('vcredist.stillFailed', '安装完成，但加载仍然失败。请重启电脑后再试。'));
      }
    } catch (err) {
      log.error('VC++ 运行库安装流程失败:', err);
      setStatus('download_failed');
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      isRunningRef.current = false;
    }
  }, [t]);

  const statusRef = useRef(status);
  statusRef.current = status;

  // 监听下载进度
  useEffect(() => {
    if (!show) return;

    let disposed = false;
    let unlisten: (() => void) | null = null;

    const setupListener = async () => {
      try {
        const fn = await listen<DownloadProgress>('download-progress', (event) => {
          if (disposed) return;
          if (
            currentSessionId.current !== null &&
            event.payload.session_id !== currentSessionId.current
          ) {
            return;
          }
          if (currentSessionId.current === null && statusRef.current === 'downloading') {
            currentSessionId.current = event.payload.session_id;
          }
          setDownloadProgress(event.payload);
        });
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      } catch {
        // Ignore in non-Tauri preview
      }
    };

    void setupListener();

    return () => {
      disposed = true;
      if (unlisten) {
        try {
          unlisten();
        } catch {
          // Ignore unlisten errors in mock/non-Tauri environments
        }
      }
    };
  }, [show]);

  // 弹窗显示时自动开始流程
  useEffect(() => {
    if (show && !hasStarted.current) {
      hasStarted.current = true;
      void runAutoProcess();
    }
  }, [show, runAutoProcess]);

  // 重置状态当关闭时
  useEffect(() => {
    if (!show) {
      hasStarted.current = false;
      currentSessionId.current = null;
    }
  }, [show]);

  if (!show) return null;

  const isProcessing = status === 'downloading' || status === 'installing' || status === 'retrying';
  const canClose = !isProcessing;
  const pct = downloadProgress ? Math.max(0, Math.min(100, Math.round(downloadProgress.progress))) : null;

  const handleManualDownload = () => {
    void import('@tauri-apps/plugin-opener')
      .then(({ openUrl }) => openUrl(manualUrl))
      .catch(() => {
        window.open(manualUrl, '_blank', 'noopener,noreferrer');
      });
  };

  return (
    <div
      data-mp-blocking-modal="true"
      className="mp-startup-screen fixed inset-0 z-50 flex items-center justify-center bg-bg-panel p-6 sm:p-10"
    >
      <TitleBar canClose={canClose} />
      <div className="w-full max-w-[480px] max-h-full overflow-y-auto flex flex-col gap-4">
        <span className="text-xs font-semibold text-error">{t('vcredist.missingBadge')}</span>
        <h1 className="text-2xl font-semibold leading-8 text-text-primary">
          {t('vcredist.title', '缺少运行库或版本过旧')}
        </h1>
        <p className="text-sm leading-[22px] text-text-secondary">
          {t(
            'vcredist.description',
            'ObsycFramework 需要最新版本的 Microsoft Visual C++ 运行库才能正常工作。',
          )}
        </p>

        {/* 下载中 / 安装中 / 重试加载 */}
        {status === 'downloading' && (
          <div className="space-y-2 max-w-[460px]">
            <div className="flex items-center justify-between gap-2 text-xs text-text-secondary tabular-nums">
              <span className="inline-flex items-center gap-1.5">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-accent shrink-0" />
                <span>
                  {t('vcredist.downloadingFile', { filename })}
                  {downloadProgress
                    ? ` · ${formatSize(downloadProgress.downloaded_size)} / ${formatSize(downloadProgress.total_size)} (${formatSpeed(downloadProgress.speed)})`
                    : ''}
                </span>
              </span>
              {pct !== null && <span className="font-semibold text-text-primary">{pct}%</span>}
            </div>
            <div className="h-1.5 rounded-full bg-bg-secondary border border-border overflow-hidden">
              <div
                className="h-full bg-accent rounded-full transition-all duration-300"
                style={{ width: `${pct ?? 18}%` }}
              />
            </div>
            <p className="text-xs text-text-muted">
              {t('vcredist.downloadBlockedHint')}
            </p>
          </div>
        )}

        {status === 'installing' && (
          <div className="flex items-center gap-2 text-sm text-text-primary">
            <Loader2 className="w-4 h-4 animate-spin text-accent shrink-0" />
            <span>
              {t('vcredist.waitingInstall', '正在等待安装完成，请在弹出的安装程序中完成安装...')}
            </span>
          </div>
        )}

        {status === 'retrying' && (
          <div className="flex items-center gap-2 text-sm text-text-primary">
            <Loader2 className="w-4 h-4 animate-spin text-accent shrink-0" />
            <span>{t('vcredist.retrying', '正在重新加载...')}</span>
          </div>
        )}

        {/* 下载失败 */}
        {status === 'download_failed' && (
          <div className="space-y-2 max-w-[460px]">
            <div className="flex items-center gap-2 rounded-md border border-error/25 bg-error/10 px-3 py-2.5 text-error text-sm">
              <XCircle className="w-4 h-4 shrink-0" />
              <span>{t('vcredist.downloadFailed', '下载失败')}</span>
            </div>
            {error && <p className="text-xs text-text-muted break-all">{error}</p>}
            <p className="text-xs text-text-muted">
              {t('vcredist.downloadBlockedHint')}
            </p>
          </div>
        )}

        {/* 成功 */}
        {status === 'success' && (
          <div className="flex items-center gap-2 rounded-md border border-success/25 bg-success/10 px-3 py-2.5 text-success text-sm">
            <CheckCircle className="w-4 h-4 shrink-0" />
            <span>{t('vcredist.success', '运行库安装成功！')}</span>
          </div>
        )}

        {/* 最终失败 */}
        {status === 'failed' && (
          <div className="space-y-2 max-w-[460px]">
            <div className="flex items-center gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2.5 text-warning text-sm">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
            <p className="text-xs text-text-muted">
              {t('vcredist.restartHint', '如果问题仍然存在，请重启电脑后再试。')}
            </p>
          </div>
        )}

        {/* 操作按钮 */}
        <div className="flex flex-wrap items-center gap-3 pt-2">
          {status === 'download_failed' && (
            <button
              type="button"
              onClick={() => {
                hasStarted.current = false;
                void runAutoProcess();
              }}
              className="mp-btn"
            >
              {t('vcredist.retry', '重试')}
            </button>
          )}
          {(status === 'downloading' || status === 'download_failed') && (
            <button
              type="button"
              onClick={handleManualDownload}
              className="mp-btn mp-btn-ghost"
            >
              {t('vcredist.manualDownload', '手动下载')}
            </button>
          )}
          {canClose && status === 'download_failed' && (
            <button type="button" onClick={onClose} className="mp-btn mp-btn-ghost">
              {t('common.close', '关闭')}
            </button>
          )}
          {(status === 'success' || status === 'failed') && (
            <button type="button" onClick={onClose} className="mp-btn mp-btn-primary">
              {t('common.confirm', '确定')}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
