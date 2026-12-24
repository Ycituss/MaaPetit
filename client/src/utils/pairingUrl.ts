export interface WebServerInfo {
  running: boolean;
  port: number | null;
  allowLanAccess: boolean;
  lanAddresses: { ip: string; name: string }[];
  /** Effective trusted public origin currently enforced by the backend. */
  effectivePublicOrigin?: string | null;
  /** Source of the effective public origin: config, env or none. */
  publicOriginSource?: 'config' | 'env' | 'none';
}

export interface LanPairingTarget {
  ip: string;
  port: number;
  address: string;
  name: string;
}

export interface QrPanelState {
  open: boolean;
  status: 'idle' | 'loading' | 'ready' | 'error';
  url: string | null;
  image: string | null;
}

export interface PairingInviteState {
  code: string | null;
  version: number;
  errorKey: 'invalidCode' | 'saveError' | 'unavailable' | 'cookieMissing' | null;
}

export type PairSubmitOutcome = 'success' | 'invalidCode' | 'saveError' | 'unavailable' | 'cookieMissing';

export interface PairingDeviceSummary {
  id: string;
  device: string;
  pairedAt: number;
}

export type PairingAddressMode =
  | { kind: 'stopped' }
  | { kind: 'pollError'; allowLanAccess: boolean }
  | { kind: 'lan'; lanTarget: LanPairingTarget; copyAddress: string }
  | { kind: 'localOnly'; copyAddress: string }
  | { kind: 'lanNoNic'; copyAddress: string }
  | { kind: 'lanUnsupportedNic' };

export type PairingModalState =
  | { phase: 'closed'; seq: number }
  | { phase: 'issuing'; seq: number }
  | { phase: 'issued'; seq: number; code: string; baselineDeviceIds: readonly string[] }
  | { phase: 'success'; seq: number; device: PairingDeviceSummary }
  | { phase: 'expired'; seq: number }
  | { phase: 'error'; seq: number };

export const CLOSED_PAIRING_MODAL: PairingModalState = { phase: 'closed', seq: 0 };

// Matches `maapetit-web`'s 32-byte URL_SAFE_NO_PAD Base64 pairing code (`secret()`).
const PAIRING_CODE_RE = /^[A-Za-z0-9_-]{43}$/;
const PAIR_HASH_PREFIX = '#pair=';

export const CLOSED_QR_PANEL: QrPanelState = {
  open: false,
  status: 'idle',
  url: null,
  image: null,
};

export function isValidPairingCode(code: string): boolean {
  return PAIRING_CODE_RE.test(code);
}

/**
 * Matches the non-loopback IPv4 ranges accepted by `maapetit-web`'s `is_lan_host`:
 * RFC1918 private, RFC3927 link-local (169.254/16), and RFC6598 CGNAT (100.64/10).
 */
export function isSupportedLanIpv4(ip: string): boolean {
  const parts = ip.split('.');
  if (parts.length !== 4) return false;
  const octets: number[] = [];
  for (const part of parts) {
    if (!/^(0|[1-9]\d{0,2})$/.test(part)) return false;
    const value = Number(part);
    if (value < 0 || value > 255) return false;
    octets.push(value);
  }
  const [a, b] = octets;
  if (a === 127 || (a === 0 && octets.every((n) => n === 0))) return false;
  if (a === 10) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 169 && b === 254) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  return false;
}

/**
 * Only returns a LAN QR target when the server is actively listening on LAN,
 * its status poll succeeded, and the selected IP is accepted by `maapetit-web`.
 */
export function getLanPairingTarget(
  info: WebServerInfo | null,
  selectedIp?: string,
  infoFailed = false,
): LanPairingTarget | null {
  if (
    infoFailed ||
    !info?.running ||
    !info.port ||
    !Number.isInteger(info.port) ||
    info.port < 1 ||
    info.port > 65535 ||
    !info.allowLanAccess ||
    !info.lanAddresses.length
  ) {
    return null;
  }
  const chosen = info.lanAddresses.find(({ ip }) => ip === selectedIp) ?? info.lanAddresses[0];
  if (!chosen || !isSupportedLanIpv4(chosen.ip)) {
    return null;
  }
  return {
    ip: chosen.ip,
    port: info.port,
    address: `http://${chosen.ip}:${info.port}`,
    name: chosen.name,
  };
}

export function getCopyablePairingAddress(
  info: WebServerInfo | null,
  selectedIp?: string,
  infoFailed = false,
): string | null {
  const mode = resolvePairingAddressMode({
    info,
    selectedIp,
    infoFailed,
    sessionsFailed: false,
  });
  if (mode.kind === 'lan' || mode.kind === 'localOnly' || mode.kind === 'lanNoNic') {
    return mode.copyAddress;
  }
  return null;
}

function buildValidatedPairingUrl(
  baseUrl: string,
  code: string,
  allowLoopback: boolean,
): string | null {
  const normalizedCode = code.trim();
  if (!isValidPairingCode(normalizedCode)) return null;
  const trimmedBase = baseUrl.trim();
  if (!trimmedBase || /[\s\\]/.test(trimmedBase) || !/^[\x20-\x7E]+$/.test(trimmedBase)) {
    return null;
  }
  const normalizedBase = trimmedBase.replace(/\/+$/, '');
  let parsed: URL;
  try {
    parsed = new URL(`${normalizedBase}/`);
  } catch {
    return null;
  }
  if (
    (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') ||
    parsed.username !== '' ||
    parsed.password !== '' ||
    parsed.search !== '' ||
    parsed.hash !== '' ||
    parsed.pathname !== '/'
  ) {
    return null;
  }
  const hostOk = isSupportedLanIpv4(parsed.hostname) || (allowLoopback && parsed.hostname === '127.0.0.1');
  if (!hostOk) {
    return null;
  }
  if (parsed.port !== '') {
    const portNum = Number(parsed.port);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) return null;
  }
  return `${parsed.origin}/${PAIR_HASH_PREFIX}${normalizedCode}`;
}

export function buildPairingUrl(baseUrl: string, code: string): string | null {
  return buildValidatedPairingUrl(baseUrl, code, false);
}

export function buildCopyablePairingUrl(baseUrl: string, code: string): string | null {
  return buildValidatedPairingUrl(baseUrl, code, true);
}

export function extractPairingCodeFromHash(hash: string): string | null {
  if (!hash) return null;
  const normalized = hash.startsWith('#') ? hash : `#${hash}`;
  if (!normalized.startsWith(PAIR_HASH_PREFIX)) return null;
  const raw = normalized.slice(PAIR_HASH_PREFIX.length);
  if (!raw) return null;
  try {
    const decoded = decodeURIComponent(raw);
    return isValidPairingCode(decoded) ? decoded : null;
  } catch {
    return null;
  }
}

/**
 * Extracts a `#pair=<code>` invite from the current location and immediately
 * strips only the pairing fragment via `replaceState`, preserving `history.state`,
 * `pathname`, and `search`. Unrelated hashes are left untouched.
 */
export function consumePairingCodeFromLocation(
  loc: Pick<Location, 'pathname' | 'search' | 'hash'>,
  hist: Pick<History, 'state' | 'replaceState'>,
): string | null {
  const code = extractPairingCodeFromHash(loc.hash);
  if (!code) return null;
  try {
    hist.replaceState(hist.state, '', `${loc.pathname}${loc.search}`);
  } catch {
    // Ignore history mutation errors in restricted browser contexts.
  }
  return code;
}

// ── Desktop QR panel state machine ────────────────────────────────────────────

export function closeQrPanel(): QrPanelState {
  return CLOSED_QR_PANEL;
}

export function toggleQrPanel(state: QrPanelState, pairingUrl: string | null, canShow: boolean): QrPanelState {
  if (state.open || !canShow || !pairingUrl) {
    return CLOSED_QR_PANEL;
  }
  return { open: true, status: 'loading', url: pairingUrl, image: null };
}

export function reconcileQrPanel(
  state: QrPanelState,
  opts: { pairingUrl: string | null; canShow: boolean; hidden: boolean },
): QrPanelState {
  if (!state.open || !opts.canShow || !opts.pairingUrl || opts.hidden) {
    return CLOSED_QR_PANEL;
  }
  if (state.url === opts.pairingUrl && (state.status === 'ready' || state.status === 'loading')) {
    return state;
  }
  return { open: true, status: 'loading', url: opts.pairingUrl, image: null };
}

export function applyQrRenderResult(
  state: QrPanelState,
  renderedUrl: string,
  result: { ok: true; image: string } | { ok: false },
): QrPanelState {
  if (!state.open || state.url !== renderedUrl) {
    return state;
  }
  if (!result.ok) {
    return { open: true, status: 'error', url: renderedUrl, image: null };
  }
  return { open: true, status: 'ready', url: renderedUrl, image: result.image };
}

// ── Browser pairing invite state machine ──────────────────────────────────────

export function createInitialInviteState(initialCode: string | null): PairingInviteState {
  return {
    code: initialCode,
    version: initialCode ? 1 : 0,
    errorKey: null,
  };
}

export function receiveHashInvite(
  state: PairingInviteState,
  code: string,
  sessionReady: boolean,
): PairingInviteState {
  if (sessionReady) {
    return { code: null, version: state.version + 1, errorKey: null };
  }
  return {
    code,
    version: state.version + 1,
    errorKey: null,
  };
}

export function clearInviteState(state: PairingInviteState): PairingInviteState {
  return {
    code: null,
    version: state.version + 1,
    errorKey: null,
  };
}

export function applyHeartbeatReady(state: PairingInviteState): PairingInviteState {
  if (state.code === null && state.errorKey === null) {
    return state;
  }
  return {
    code: null,
    version: state.version + 1,
    errorKey: null,
  };
}

export function applyPairSubmitOutcome(
  state: PairingInviteState,
  opts: {
    submittedVersion: number;
    fromInvite: boolean;
    sessionReady: boolean;
    outcome: PairSubmitOutcome;
  },
): PairingInviteState {
  if (opts.sessionReady) {
    return applyHeartbeatReady(state);
  }
  if (opts.submittedVersion !== state.version) {
    return state;
  }
  if (opts.outcome === 'success') {
    return { code: null, version: state.version + 1, errorKey: null };
  }
  if (opts.outcome === 'invalidCode') {
    return {
      code: opts.fromInvite ? null : state.code,
      version: opts.fromInvite ? state.version + 1 : state.version,
      errorKey: 'invalidCode',
    };
  }
  return {
    ...state,
    errorKey: opts.outcome,
  };
}

// ── Desktop pairing modal address classification & lifecycle state machine ────

export function resolvePairingAddressMode(opts: {
  info: WebServerInfo | null;
  selectedIp?: string;
  infoFailed: boolean;
  sessionsFailed: boolean;
}): PairingAddressMode {
  const { info, selectedIp, infoFailed, sessionsFailed } = opts;
  if (!info?.running || !info.port || !Number.isInteger(info.port) || info.port < 1 || info.port > 65535) {
    if (infoFailed) {
      return { kind: 'pollError', allowLanAccess: Boolean(info?.allowLanAccess) };
    }
    return { kind: 'stopped' };
  }
  if (infoFailed || sessionsFailed) {
    return { kind: 'pollError', allowLanAccess: info.allowLanAccess };
  }
  if (!info.allowLanAccess) {
    return { kind: 'localOnly', copyAddress: `http://127.0.0.1:${info.port}` };
  }
  if (!info.lanAddresses.length) {
    return { kind: 'lanNoNic', copyAddress: `http://127.0.0.1:${info.port}` };
  }
  const lanTarget = getLanPairingTarget(info, selectedIp, false);
  if (!lanTarget) {
    return { kind: 'lanUnsupportedNic' };
  }
  return { kind: 'lan', lanTarget, copyAddress: lanTarget.address };
}

export function beginPairingModalSession(seq: number): PairingModalState {
  return { phase: 'issuing', seq };
}

export function completePairingModalIssue(
  state: PairingModalState,
  seq: number,
  code: string,
  baselineDeviceIds: readonly string[],
): PairingModalState {
  if (state.phase !== 'issuing' || state.seq !== seq) {
    return state;
  }
  return {
    phase: 'issued',
    seq,
    code,
    baselineDeviceIds: [...baselineDeviceIds],
  };
}

export function failPairingModalIssue(state: PairingModalState, seq: number): PairingModalState {
  if (state.phase !== 'issuing' || state.seq !== seq) {
    return state;
  }
  return { phase: 'error', seq };
}

export function reconcilePairingModalSnapshot(
  state: PairingModalState,
  snapshot: { devices: readonly PairingDeviceSummary[]; pairingSecondsLeft: number | null },
): PairingModalState {
  if (state.phase !== 'issued') {
    return state;
  }
  // Backend uses `as_secs()`, which can return `0` in the final sub-second while still valid.
  if (snapshot.pairingSecondsLeft !== null) {
    return state;
  }
  const baseline = new Set(state.baselineDeviceIds);
  const added = snapshot.devices.filter((d) => !baseline.has(d.id));
  if (added.length > 0) {
    const newest = added.reduce((best, cur) => (cur.pairedAt >= best.pairedAt ? cur : best));
    return { phase: 'success', seq: state.seq, device: newest };
  }
  return { phase: 'expired', seq: state.seq };
}

export function closePairingModal(seq: number): PairingModalState {
  return { phase: 'closed', seq };
}
