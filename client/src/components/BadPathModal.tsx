import { TitleBar } from './TitleBar';
import { useTranslation } from 'react-i18next';
import { Download } from 'lucide-react';
import { exit } from '@tauri-apps/plugin-process';
import { useAppStore } from '@/stores/appStore';
import { flushFileLogs } from '@/utils/logger';

export type BadPathType = 'root' | 'temp' | 'patch' | 'incomplete';

const RELEASES_URL = 'https://github.com/Ycituss/Obsyc/releases';

interface BadPathModalProps {
  show: boolean;
  type: BadPathType;
}

export function BadPathModal({ show, type }: BadPathModalProps) {
  const { t } = useTranslation();
  const basePath = useAppStore((s) => s.basePath);

  const handleExit = async () => {
    await flushFileLogs(1500);
    await exit(0);
  };

  const handleOpenReleases = () => {
    void import('@tauri-apps/plugin-opener')
      .then(({ openUrl }) => openUrl(RELEASES_URL))
      .catch(() => {
        window.open(RELEASES_URL, '_blank', 'noopener,noreferrer');
      });
  };

  if (!show) return null;

  const isLinux =
    typeof navigator !== 'undefined' &&
    /linux/i.test(navigator.userAgent) &&
    !/windows|win32|win64/i.test(navigator.userAgent);
  const isPackageIssue = type === 'patch' || type === 'incomplete';
  const showWindowsPackageGuide = isPackageIssue && !(type === 'incomplete' && isLinux);

  const kickerTitle =
    type === 'patch'
      ? t('badPath.patchHeader', '下载成了增量更新包')
      : type === 'incomplete'
        ? t('badPath.incompleteHeader', '运行文件不完整')
        : t('badPath.title', '程序路径异常');

  const mainTitle =
    type === 'root'
      ? t('badPath.rootTitle', '别把程序放在磁盘根目录啦！')
      : type === 'temp'
        ? t('badPath.tempTitle', '请先解压压缩包再运行')
        : type === 'patch'
          ? t('badPath.patchTitle', '当前目录是增量更新包，无法直接运行')
          : t('badPath.incompleteTitle', '缺少核心框架或运行环境文件');

  const mainDescription =
    type === 'root'
      ? t(
          'badPath.rootDescription',
          '程序放在 C盘、D盘 这种根目录下会出问题的。找个文件夹放进去再用吧，比如「D:\\我的软件\\」之类的。',
        )
      : type === 'temp'
        ? t(
            'badPath.tempDescription',
            '程序现在在临时目录里跑着呢，一关掉可能就没了。先把压缩包解压到一个文件夹里，再打开里面的程序吧。',
          )
        : type === 'patch'
          ? t(
              'badPath.patchDescription',
              '增量包（.patch.zip）只包含版本差异文件，缺少核心框架和 Python 运行环境，直接解压会出现无法连接游戏窗口等问题。请重新下载完整包并完整解压后再运行。',
            )
          : type === 'incomplete' && isLinux
            ? t(
                'badPath.linuxIncompleteDescription',
                '未在程序目录找到 ObsycFramework 动态库（obsycfw/libObsycFramework.so）。请重新下载并完整解压 Linux 发行包，或将 Linux 版 ObsycFramework 动态库放入 obsycfw 目录后重试。',
              )
            : t(
                'badPath.incompleteDescription',
                '未在程序目录找到完整的核心框架（obsycfw）或内置 Python 运行环境，可能是只解压了一部分、单独拖出了主程序，或被安全软件误删隔离。请重新下载完整包解压到独立文件夹。',
              );

  return (
    <div
      data-mp-blocking-modal="true"
      className="mp-startup-screen fixed inset-0 z-50 flex items-center justify-center bg-bg-primary p-6 sm:p-10"
    >
      <TitleBar />
      <div className="w-full max-w-[480px] max-h-full overflow-y-auto flex flex-col gap-4">
        <span className="text-xs font-semibold text-error">{kickerTitle}</span>
        <h1 className="text-2xl font-semibold leading-8 text-text-primary">{mainTitle}</h1>
        <p className="text-sm leading-[22px] text-text-secondary">{mainDescription}</p>

        {basePath && (
          <div className="rounded-md border border-border bg-bg-panel px-3 py-2.5 font-mono text-reading text-text-primary break-all">
            {basePath}
          </div>
        )}

        {showWindowsPackageGuide ? (
          <div className="rounded-md border border-border bg-bg-panel px-3.5 py-3 space-y-1.5 text-xs">
            <p className="font-medium text-text-primary">
              {t('badPath.packageGuideTitle', '请认准正确的文件名：')}
            </p>
            <p className="text-text-secondary">
              {t('badPath.packageFullLine', '✅ 完整包：Obsyc-vX.X.X-win-x86_64.zip（首次或重装请下这个）')}
            </p>
            <p className="text-text-muted">
              {t('badPath.packagePatchLine', '❌ 增量包：*-from-v*.patch.zip（仅供软件内自动更新，无需手动下载）')}
            </p>
          </div>
        ) : !isPackageIssue ? (
          <p className="text-xs leading-5 text-text-muted">
            {t(
              'badPath.hint',
              '小提示：建议解压到一个专门的文件夹，比如「D:\\Obsyc」，别放桌面或者下载文件夹，那样更方便管理。',
            )}
          </p>
        ) : null}

        <div className="flex flex-wrap items-center gap-3 pt-2">
          {showWindowsPackageGuide && (
            <button
              type="button"
              onClick={handleOpenReleases}
              className="mp-btn mp-btn-primary"
            >
              <Download className="w-4 h-4" />
              <span>{t('badPath.downloadFull', '前往下载完整包')}</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleExit}
            className={showWindowsPackageGuide ? 'mp-btn' : 'mp-btn mp-btn-primary'}
          >
            {t('badPath.exit', '退出程序')}
          </button>
        </div>
      </div>
    </div>
  );
}
