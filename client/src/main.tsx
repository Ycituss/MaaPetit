import React, { useEffect, useRef, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import { isTauri } from './utils/paths';
import { restoreUiScale } from './stores/uiScaleStore';
import {
  applyHeartbeatReady,
  applyPairSubmitOutcome,
  clearInviteState,
  consumePairingCodeFromLocation,
  createInitialInviteState,
  receiveHashInvite,
  type PairSubmitOutcome,
  type PairingInviteState,
} from './utils/pairingUrl';
import { classifyWebHeartbeat } from './utils/webHeartbeat';
import { applyTheme, registerCustomAccent, resolveThemeMode } from './themes';
import { loadWebUIAppearance } from './services/appearanceStorage';
import ReactDOM from 'react-dom/client';
import { AppTooltipProvider } from './components/ui/Tooltip';
import '@fontsource-variable/noto-sans-sc';
import { FishingOverlayApp } from './components/FishingOverlayApp';
import MinimapOverlay from './windows/MinimapOverlay';
import { DebugOverlayApp } from './components/DebugOverlayApp';
import { installTextTooltip } from './utils/textTooltip';
import { installTabBarWheelScroll } from './utils/tabBarWheelScroll';
import { installControlMotion } from './utils/controlMotion';
import i18n from './i18n';
import { useTranslation } from 'react-i18next';
import './index.css';
import './maapetit.css';

// The overlay WebViews share this entry but never mount the desktop workspace.
// Keep its page modules and their data out of the overlay startup graph.
const App = React.lazy(() => import('./App'));

const windowParam = new URLSearchParams(window.location.search).get('window');
const isFishingOverlay = windowParam === 'fishing-overlay';
const isMinimapWindow = windowParam === 'minimap';
const isDebugOverlay = windowParam === 'debug-overlay';

const isBrowserMainEntry = !isTauri() && !isFishingOverlay && !isMinimapWindow && !isDebugOverlay;

function applyBrowserBootstrapTheme(): boolean {
  const saved = loadWebUIAppearance();
  if (saved?.customAccents?.length) {
    for (const custom of saved.customAccents) {
      registerCustomAccent(custom);
    }
  }
  const preference = saved?.theme ?? 'system';
  const accent = saved?.accentColor ?? 'quece';
  const mode = preference === 'system'
    ? (typeof window.matchMedia === 'function' ? resolveThemeMode('system') : 'light')
    : resolveThemeMode(preference);
  applyTheme(mode, accent);
  return preference === 'system';
}

// Initialize browser theme and extract `#pair=<code>` once before React mounts
// (prevents unstyled first paint and survives StrictMode double-mount).
const browserFollowsSystemTheme = isBrowserMainEntry ? applyBrowserBootstrapTheme() : false;
if (isMinimapWindow) applyTheme('dark', 'quece');
let initialPairingInvite: string | null = isBrowserMainEntry
  ? consumePairingCodeFromLocation(window.location, window.history)
  : null;

class MinimapErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('[minimap] overlay render crashed:', error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="w-screen h-screen flex flex-col items-center justify-center gap-2 bg-slate-950/90 text-slate-100 p-4 text-xs rounded-xl border border-red-500/40">
          <div className="font-semibold text-red-300">{i18n.t('minimap.renderError')}</div>
          <div className="text-slate-300 text-center break-all max-w-full">
            {this.state.error.message}
          </div>
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="px-3 py-1 rounded bg-sky-600 hover:bg-sky-500 text-white"
          >
            {i18n.t('minimap.retryRender')}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

if (isFishingOverlay) {
  document.documentElement.classList.add('maapetit-overlay-window');
  document.body.classList.add('maapetit-overlay-window');
} else if (isMinimapWindow) {
  document.documentElement.classList.add('minimap-transparent');
} else if (!isDebugOverlay) {
  if (isTauri()) void restoreUiScale();
  // Fixed-size overlay windows cannot draw DOM tooltips outside their bounds.
  const removeTextTooltip = installTextTooltip();
  import.meta.hot?.dispose(removeTextTooltip);
  installTabBarWheelScroll();
  const removeControlMotion = installControlMotion();
  import.meta.hot?.dispose(removeControlMotion);
}

function BrowserSession() {
  const { t } = useTranslation();
  const [status, setStatus] = useState<'checking' | 'login' | 'ready' | 'forbidden' | 'error'>('checking');
  const [connecting, setConnecting] = useState(false);
  const [retry, setRetry] = useState(0);
  const [invite, setInvite] = useState<PairingInviteState>(() => createInitialInviteState(initialPairingInvite));
  const statusRef = useRef(status);
  statusRef.current = status;
  const inviteRef = useRef(invite);
  inviteRef.current = invite;
  const connectingRef = useRef(false);

  const dropInvite = () => {
    initialPairingInvite = null;
    setInvite((prev) => clearInviteState(prev));
  };

  useEffect(() => {
    if (status === 'ready' || !browserFollowsSystemTheme) return;
    const media = typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-color-scheme: dark)')
      : null;
    if (!media) return;
    const syncTheme = () => { applyBrowserBootstrapTheme(); };
    media.addEventListener?.('change', syncTheme);
    return () => media.removeEventListener?.('change', syncTheme);
  }, [status]);

  useEffect(() => {
    const onHashChange = () => {
      const next = consumePairingCodeFromLocation(window.location, window.history);
      if (!next) return;
      initialPairingInvite = null;
      setInvite((prev) => receiveHashInvite(prev, next, statusRef.current === 'ready'));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    let disposed = false;
    let checking = false;
    const check = async () => {
      if (checking) return;
      checking = true;
      try {
        const response = await fetch('/api/heartbeat', { cache: 'no-store', signal: AbortSignal.timeout(10000) });
        if (disposed) return;
        const heartbeatStatus = classifyWebHeartbeat(
          response.status,
          response.ok,
          response.headers.get('content-type'),
        );
        if (heartbeatStatus === 'login') setStatus('login');
        else if (heartbeatStatus === 'ready') {
          initialPairingInvite = null;
          setInvite((prev) => applyHeartbeatReady(prev));
          setStatus('ready');
        }
        else setStatus(previous => previous === 'ready' ? previous : heartbeatStatus);
      } catch { if (!disposed) setStatus(previous => previous === 'ready' ? previous : 'error'); }
      finally { checking = false; }
    };
    void check();
    const timer = window.setInterval(check, 30000);
    window.addEventListener('online', check);
    return () => { disposed = true; window.clearInterval(timer); window.removeEventListener('online', check); };
  }, [retry]);

  async function submitPairing(rawCode: string, fromInvite: boolean) {
    if (connectingRef.current) return;
    connectingRef.current = true;
    let reloading = false;
    const submittedVersion = inviteRef.current.version;
    setConnecting(true);
    setInvite((prev) => prev.version === submittedVersion ? { ...prev, errorKey: null } : prev);
    try {
      const response = await fetch('/api/session/pair', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(rawCode.trim()), signal: AbortSignal.timeout(15000),
      });
      if (response.status === 204) {
        // 配对已登记，但反代可能吞掉 Set-Cookie；先确认浏览器确实拿到会话再刷新。
        let sessionReady = false;
        try {
          const probe = await fetch('/api/heartbeat', { cache: 'no-store', signal: AbortSignal.timeout(10000) });
          sessionReady = probe.status === 200;
        } catch {
          sessionReady = false;
        }
        if (!sessionReady) {
          setInvite((prev) => applyPairSubmitOutcome(prev, {
            submittedVersion,
            fromInvite,
            sessionReady: false,
            outcome: 'cookieMissing',
          }));
          return;
        }
        reloading = true;
        initialPairingInvite = null;
        setInvite((prev) => applyPairSubmitOutcome(prev, {
          submittedVersion,
          fromInvite,
          sessionReady: statusRef.current === 'ready',
          outcome: 'success',
        }));
        // Switch away from `'login'` before reload so clearing `invite.code` never flashes the manual form.
        setStatus('checking');
        window.location.reload();
        return;
      }
      const outcome: PairSubmitOutcome = response.status === 401
        ? 'invalidCode'
        : response.status === 500
          ? 'saveError'
          : 'unavailable';
      if (fromInvite && outcome === 'invalidCode' && inviteRef.current.version === submittedVersion) {
        initialPairingInvite = null;
      }
      setInvite((prev) => applyPairSubmitOutcome(prev, {
        submittedVersion,
        fromInvite,
        sessionReady: statusRef.current === 'ready',
        outcome,
      }));
    } catch {
      setInvite((prev) => applyPairSubmitOutcome(prev, {
        submittedVersion,
        fromInvite,
        sessionReady: statusRef.current === 'ready',
        outcome: 'unavailable',
      }));
    } finally {
      if (!reloading) {
        connectingRef.current = false;
        setConnecting(false);
      }
    }
  }

  const errorText = invite.errorKey ? t(`webserver.${invite.errorKey}`) : '';

  if (status === 'ready') return <App />;
  if (status === 'checking') return <main className="grid min-h-screen place-items-center bg-bg-primary text-text-secondary">{t('common.loading')}</main>;
  return (
    <main className="grid min-h-screen place-items-center bg-bg-primary p-4 text-text-primary">
      <div className="mp-card w-full max-w-sm space-y-4 rounded-2xl p-6">
        <h1 className="text-xl font-bold text-text-primary">MaaPetit Web</h1>
        {status === 'error' || status === 'forbidden' ? <>
          <p role="alert" className="rounded-lg bg-error/10 p-3 text-xs leading-5 text-red-700 dark:text-error">
            {t(status === 'forbidden' ? 'webserver.originForbidden' : 'webserver.unavailable')}
          </p>
          <button type="button" className="mp-btn mp-btn-primary mp-control-lg w-full" onClick={() => { setStatus('checking'); setRetry(n => n + 1); }}>
            {t('webserver.retry')}
          </button>
        </> : invite.code ? (
          <div className="space-y-4">
            <div className="space-y-2 rounded-xl bg-[var(--mp-accent-soft)] px-4 py-3">
              <p className="inline-flex items-center gap-2 text-sm font-semibold text-text-primary">
                <ShieldCheck size={16} className="shrink-0 text-accent" aria-hidden />
                {t('webserver.inviteDetected')}
              </p>
              <p className="text-xs leading-5 text-text-secondary">{t('webserver.inviteHint')}</p>
              <code className="block break-all font-mono text-reading font-semibold tabular-nums text-text-primary">
                {window.location.host}
              </code>
            </div>
            <p className="text-xs leading-5 text-text-secondary">{t('webserver.trustHint')}</p>
            {errorText && (
              <p role="alert" className="rounded-lg bg-error/10 p-3 text-xs leading-5 text-red-700 dark:text-error">
                {errorText}
              </p>
            )}
            <div className="space-y-2">
              <button
                type="button"
                disabled={connecting}
                className="mp-btn mp-btn-primary mp-control-lg w-full"
                onClick={() => void submitPairing(invite.code!, true)}
              >
                {t(connecting ? 'common.loading' : 'webserver.connect')}
              </button>
              <button
                type="button"
                disabled={connecting}
                className="mp-btn mp-btn-ghost w-full"
                onClick={dropInvite}
              >
                {t('webserver.enterManually')}
              </button>
            </div>
          </div>
        ) : (
          <form className="space-y-4" onSubmit={async event => {
            event.preventDefault();
            const code = new FormData(event.currentTarget).get('code');
            await submitPairing(String(code ?? ''), false);
          }}>
            {errorText && (
              <p role="alert" className="rounded-lg bg-error/10 p-3 text-xs leading-5 text-red-700 dark:text-error">
                {errorText}
              </p>
            )}
            <div className="space-y-2">
              <label className="block text-reading font-medium text-text-primary" htmlFor="code">
                {t('webserver.pairPrompt')}
              </label>
              <input
                className="mp-input mp-control-lg w-full"
                id="code"
                name="code"
                required
                type="password"
                autoComplete="one-time-code"
              />
            </div>
            <p className="text-xs leading-5 text-text-secondary">{t('webserver.trustHint')}</p>
            <button disabled={connecting} className="mp-btn mp-btn-primary mp-control-lg w-full">
              {t(connecting ? 'common.loading' : 'webserver.connect')}
            </button>
          </form>
        )}
      </div>
    </main>
  );
}

class AppErrorBoundary extends React.Component<React.PropsWithChildren> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <main role="alert" className="grid h-screen place-content-center gap-4 bg-bg-primary text-text-primary">
        <h1>{i18n.t('common.error')}</h1>
        <button className="mp-btn mp-btn-primary" onClick={() => window.location.reload()}>
          {i18n.t('common.retry')}
        </button>
      </main>
    );
  }
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    {isFishingOverlay ? (
      <FishingOverlayApp />
    ) : isMinimapWindow ? (
      <MinimapErrorBoundary>
        <MinimapOverlay />
      </MinimapErrorBoundary>
    ) : isDebugOverlay ? (
      <DebugOverlayApp />
    ) : (
      <AppTooltipProvider delayDuration={300}>
        <AppErrorBoundary>
          <React.Suspense fallback={null}>
            {isTauri() ? <App /> : <BrowserSession />}
          </React.Suspense>
        </AppErrorBoundary>
      </AppTooltipProvider>
    )}
  </React.StrictMode>,
);
