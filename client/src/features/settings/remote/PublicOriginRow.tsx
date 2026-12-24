import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { TriangleAlert } from 'lucide-react';
import { Tooltip } from '@/components/ui/Tooltip';
import { isTauri } from '@/utils/paths';
import type { WebServerInfo } from '@/utils/pairingUrl';

/**
 * 规范化反向代理的可信公网 Origin；仅允许 http(s)://host[:port]，不接受路径/查询/凭据/通配符/回环地址。
 * 与后端一致采用标准浏览器 Origin 语义（尾点域名保持不同，绝不折叠）；
 * 空输入与后端停用态统一返回 null，避免 "" / null 两种「关闭」表示造成误判待重启。
 */
export function normalizePublicOrigin(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.includes('*')) return null;
  try {
    const url = new URL(trimmed);
    const host = url.hostname;
    if (!['http:', 'https:'].includes(url.protocol)) return null;
    if (!host || host.includes('*') || url.username || url.password) return null;
    // Strip a single DNS root dot only for loopback/special-use host classification.
    // The returned Origin stays exact: public `example.com` != `example.com.`.
    const hostKey = host.replace(/\.$/, '');
    if (
      hostKey === 'localhost' ||
      hostKey.endsWith('.localhost') ||
      hostKey === '[::1]' ||
      hostKey.startsWith('127.')
    ) return null;
    if (url.pathname !== '/' || url.search || url.hash) return null;
    return url.origin;
  } catch {
    return null;
  }
}

/** 仅返回后端实际生效的公网 Origin；编辑中的配置未重启前不显示为当前地址。 */
export function getRuntimePublicAddress(info: WebServerInfo | null): string | null {
  return normalizePublicOrigin(info?.effectivePublicOrigin ?? '');
}

export function isPublicOriginPendingRestart(opts: {
  configured: string;
  originConfigured: boolean;
  invalid: boolean;
  runtimeAddress: string | null;
  info: WebServerInfo | null;
}): boolean {
  return Boolean(
    opts.originConfigured &&
      !opts.invalid &&
      opts.info &&
      (normalizePublicOrigin(opts.configured) !== opts.runtimeAddress),
  );
}

export interface PublicOriginRowProps {
  visible: boolean;
  info: WebServerInfo | null;
  publicOrigin: string;
  publicAddress: string | null;
  configuredPublicAddress: string | null;
  pendingRestart: boolean;
  onChange: (origin: string) => void;
  onRestartPrompt: () => void;
}

/** Trusted public origin editor, validation, env-var disclosure and restart hint. */
export function PublicOriginRow({
  visible,
  info,
  publicOrigin,
  publicAddress,
  configuredPublicAddress,
  pendingRestart,
  onChange,
  onRestartPrompt,
}: PublicOriginRowProps) {
  const { t } = useTranslation();
  const [originInput, setOriginInput] = useState(publicOrigin);
  const [originInvalid, setOriginInvalid] = useState(false);

  useEffect(() => {
    setOriginInput(publicOrigin);
    setOriginInvalid(false);
  }, [publicOrigin]);

  const handleOriginBlur = useCallback(() => {
    const trimmed = originInput.trim();
    const normalized = normalizePublicOrigin(trimmed);
    // 空输入代表显式关闭；非空但解析失败才是非法地址。
    if (trimmed && normalized === null) {
      setOriginInvalid(true);
      setOriginInput(publicOrigin);
      return;
    }
    const next = normalized ?? '';
    setOriginInvalid(false);
    setOriginInput(next);
    if (next !== publicOrigin) {
      onChange(next);
      if (isTauri()) onRestartPrompt();
    }
  }, [originInput, publicOrigin, onChange, onRestartPrompt]);

  // 仅由环境变量生效时，输入框与配置都为空，直接提供「显式关闭」入口写入 "" 标记。
  const handleDisableEnvOrigin = useCallback(() => {
    setOriginInput('');
    setOriginInvalid(false);
    onChange('');
    onRestartPrompt();
  }, [onChange, onRestartPrompt]);

  return (
    <div hidden={!visible} className="mp-set-row">
      <div className="flex flex-wrap items-center gap-2">
        <div className="mp-set-row-label">
          {t('webserver.publicOrigin')}
          <Tooltip content={`${t('webserver.publicOriginHint')} ${t('webserver.publicOriginWarning')}`}>
            <button
              type="button"
              aria-label={t('webserver.publicOriginHint')}
              className="inline-flex cursor-help items-center justify-center rounded p-1 text-warning focus-visible:ring-2 focus-visible:ring-accent"
            >
              <TriangleAlert size={16} aria-hidden />
            </button>
          </Tooltip>
        </div>
        {originInvalid && (
          <span className="mp-pill mp-pill-neutral text-error">
            {t('webserver.publicOriginInvalid')}
          </span>
        )}
        {info?.publicOriginSource === 'env' && (
          <>
            <span className="mp-pill mp-pill-neutral text-text-secondary">
              {t('webserver.publicOriginFromEnv')}
            </span>
            <button
              type="button"
              onClick={handleDisableEnvOrigin}
              className="mp-btn mp-btn-sm"
            >
              {t('webserver.publicOriginDisableEnv')}
            </button>
          </>
        )}
        {pendingRestart && (
          <Tooltip content={t('webserver.publicOriginPendingRestartHint', {
            configured: configuredPublicAddress || t('webserver.publicOriginDisabled'),
            running: publicAddress || t('webserver.publicOriginDisabled'),
          })}>
            <span className="mp-pill mp-pill-neutral text-[var(--mp-warn-btn-text)] bg-[var(--mp-warn-btn-bg)]">
              {t('webserver.publicOriginPendingRestart')}
            </span>
          </Tooltip>
        )}
      </div>
      <div className="flex items-center gap-2">
        <input
          type="text"
          inputMode="url"
          spellCheck={false}
          value={originInput}
          placeholder={t('webserver.publicOriginPlaceholder')}
          aria-label={t('webserver.publicOrigin')}
          onChange={(e) => { setOriginInput(e.target.value); setOriginInvalid(false); }}
          onBlur={handleOriginBlur}
          onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }}
          className="mp-input mp-control-sm w-56 font-mono text-xs"
        />
      </div>
    </div>
  );
}
