import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Check, Loader2, ShieldAlert } from 'lucide-react';
import { obsycService, type MacOSPermissions } from '@/services/obsycService';

const POLL_BACKOFF_MS = [2000, 5000, 10000, 30000] as const;

type MacOSErrorKind =
  | 'unsupported'
  | 'systemVersion'
  | 'systemVersionDetect'
  | 'obsycfwVersion'
  | 'permissions'
  | 'unknown';

function classifyMacOSError(raw: unknown): { kind: MacOSErrorKind; permanent: boolean } {
  const text = String(raw ?? '');
  if (text.includes('MACOS_UNSUPPORTED_PLATFORM')) {
    return { kind: 'unsupported', permanent: true };
  }
  if (text.includes('MACOS_VERSION_DETECTION_FAILED')) {
    return { kind: 'systemVersionDetect', permanent: true };
  }
  if (text.includes('MACOS_OBSYCFW_VERSION_REQUIRED')) {
    return { kind: 'obsycfwVersion', permanent: true };
  }
  if (text.includes('MACOS_VERSION_REQUIRED')) {
    return { kind: 'systemVersion', permanent: true };
  }
  if (text.includes('MACOS_PERMISSIONS_REQUIRED')) {
    return { kind: 'permissions', permanent: false };
  }
  return { kind: 'unknown', permanent: false };
}

export function MacOSPermissionNotice({ disabled, onReady }: {
  disabled: boolean;
  onReady: () => void;
}) {
  const { t } = useTranslation();
  const [permissions, setPermissions] = useState<MacOSPermissions | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorKind, setErrorKind] = useState<MacOSErrorKind | null>(null);
  const [permanentError, setPermanentError] = useState(false);
  const [requested, setRequested] = useState(false);
  const failureCountRef = useRef(0);

  const refresh = useCallback(async (): Promise<'ok' | 'retry' | 'permanent'> => {
    try {
      setPermissions(await obsycService.getMacOSPermissions());
      setErrorKind(null);
      setPermanentError(false);
      failureCountRef.current = 0;
      return 'ok';
    } catch (e) {
      const classified = classifyMacOSError(e);
      setErrorKind(classified.kind);
      setPermanentError(classified.permanent);
      failureCountRef.current = Math.min(failureCountRef.current + 1, POLL_BACKOFF_MS.length - 1);
      return classified.permanent ? 'permanent' : 'retry';
    }
  }, []);

  const granted = !!permissions?.screen_capture && !!permissions?.accessibility;
  useEffect(() => {
    if (granted || permanentError) return;
    let cancelled = false;
    let timer: number | undefined;

    const scheduleNext = () => {
      if (cancelled) return;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
      const delay = POLL_BACKOFF_MS[Math.min(failureCountRef.current, POLL_BACKOFF_MS.length - 1)];
      timer = window.setTimeout(() => {
        void runPoll();
      }, delay);
    };

    const runPoll = async () => {
      const status = await refresh();
      if (status !== 'permanent') {
        scheduleNext();
      }
    };

    const handleFocus = () => {
      if (permanentError) return;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
      failureCountRef.current = 0;
      void runPoll();
    };

    void runPoll();
    window.addEventListener('focus', handleFocus);
    return () => {
      cancelled = true;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
      window.removeEventListener('focus', handleFocus);
    };
  }, [refresh, granted, permanentError]);

  useEffect(() => {
    if (requested && granted && !disabled) {
      setRequested(false);
      onReady();
    }
  }, [requested, granted, disabled, onReady]);

  const request = async (settings?: 'ScreenCapture' | 'Accessibility') => {
    setBusy(true);
    setErrorKind(null);
    setPermanentError(false);
    failureCountRef.current = 0;
    setRequested(true);
    try {
      setPermissions(await obsycService.requestMacOSPermissions(settings));
    } catch (e) {
      const classified = classifyMacOSError(e);
      setErrorKind(classified.kind);
      setPermanentError(classified.permanent);
    } finally {
      setBusy(false);
    }
  };

  if (granted) return null;
  if (!permissions && !errorKind) return null;

  const localizedError = (() => {
    switch (errorKind) {
      case 'unsupported':
        return t('controller.macosUnsupportedPlatform');
      case 'systemVersion':
        return t('controller.macosSystemVersionRequired');
      case 'systemVersionDetect':
        return t('controller.macosSystemVersionDetectionFailed');
      case 'obsycfwVersion':
        return t('controller.macosVersionRequired');
      case 'permissions':
      case 'unknown':
        return t('controller.macosPermissionsRequired');
      default:
        return null;
    }
  })();

  return (
    <div className="mx-3 mb-2 space-y-2 rounded-lg bg-warning/10 p-2.5 text-xs" role="status">
      <p className="flex items-center gap-2 text-warning">
        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
        {t('controller.macosPermissionsHint')}
      </p>
      <div className="flex flex-wrap items-center gap-2">
        {([
          ['ScreenCapture', 'screen_capture', 'macosScreenCapture'],
          ['Accessibility', 'accessibility', 'macosAccessibility'],
        ] as const).map(([settings, key, label]) => (
          <button key={key} disabled={busy || disabled || permanentError || permissions?.[key]}
            onClick={() => void request(settings)}
            className="flex items-center gap-1 rounded border border-border px-2 py-1 disabled:opacity-50 hover:bg-bg-hover">
            {permissions?.[key] && <Check className="h-3 w-3" />}
            {t(`controller.${label}`)}
          </button>
        ))}
        <button disabled={busy || disabled || permanentError} onClick={() => void request()}
          className="mp-btn mp-btn-xs mp-btn-primary">
          {busy && <Loader2 className="h-3 w-3 animate-spin" />}
          {t('controller.macosGrantPermissions')}
        </button>
      </div>
      {localizedError && <p className="text-error">{localizedError}</p>}
    </div>
  );
}
