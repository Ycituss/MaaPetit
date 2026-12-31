import { describe, expect, it, vi } from 'vitest';
import {
  applyHeartbeatReady,
  applyPairSubmitOutcome,
  applyQrRenderResult,
  beginPairingModalSession,
  buildCopyablePairingUrl,
  buildPairingUrl,
  clearInviteState,
  CLOSED_PAIRING_MODAL,
  CLOSED_QR_PANEL,
  closePairingModal,
  closeQrPanel,
  completePairingModalIssue,
  consumePairingCodeFromLocation,
  createInitialInviteState,
  extractPairingCodeFromHash,
  failPairingModalIssue,
  getCopyablePairingAddress,
  getLanPairingTarget,
  isSupportedLanIpv4,
  isValidPairingCode,
  receiveHashInvite,
  reconcilePairingModalSnapshot,
  reconcileQrPanel,
  resolvePairingAddressMode,
  toggleQrPanel,
} from '@/utils/pairingUrl';
import type { WebServerInfo } from '@/features/settings/WebServerSection';

const CODE_A = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk012345';
const CODE_B = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefg';

const lanInfo: WebServerInfo = {
  running: true,
  port: 12701,
  allowLanAccess: true,
  lanAddresses: [
    { ip: '192.168.1.50', name: 'Wi-Fi' },
    { ip: '10.0.0.8', name: 'Ethernet' },
  ],
};

describe('pairingUrl validation and target derivation', () => {
  it('accepts only non-loopback IPv4 ranges supported by obsyc-web', () => {
    for (const ok of ['10.0.0.1', '172.16.0.5', '172.31.255.254', '192.168.1.50', '169.254.1.2', '100.64.0.1', '100.127.255.1']) {
      expect(isSupportedLanIpv4(ok), ok).toBe(true);
    }
    for (const bad of ['127.0.0.1', '127.0.0.2', '0.0.0.0', '8.8.8.8', '172.15.0.1', '172.32.0.1', '100.63.0.1', '100.128.0.1', '::1', 'fe80::1', '192.168.1.256', '01.2.3.4']) {
      expect(isSupportedLanIpv4(bad), bad).toBe(false);
    }
  });

  it('derives LAN pairing target only from healthy active non-loopback LAN listeners', () => {
    expect(getLanPairingTarget(lanInfo, '10.0.0.8')).toEqual({
      ip: '10.0.0.8',
      port: 12701,
      address: 'http://10.0.0.8:12701',
      name: 'Ethernet',
    });
    expect(getLanPairingTarget(lanInfo, '192.168.99.99')).toEqual({
      ip: '192.168.1.50',
      port: 12701,
      address: 'http://192.168.1.50:12701',
      name: 'Wi-Fi',
    });
    expect(getLanPairingTarget(lanInfo, '192.168.1.50', true)).toBeNull();
    expect(getLanPairingTarget(null)).toBeNull();
    expect(getLanPairingTarget({ ...lanInfo, running: false, port: null })).toBeNull();
    expect(getLanPairingTarget({ ...lanInfo, allowLanAccess: false })).toBeNull();
    expect(getLanPairingTarget({ ...lanInfo, lanAddresses: [] })).toBeNull();
    expect(getLanPairingTarget({ ...lanInfo, lanAddresses: [{ ip: '127.0.0.1', name: 'Loopback' }] })).toBeNull();
    expect(getLanPairingTarget({ ...lanInfo, lanAddresses: [{ ip: '8.8.8.8', name: 'Public' }] })).toBeNull();
  });

  it('strictly enforces 43-char Base64URL codes and LAN IPv4 authority', () => {
    expect(isValidPairingCode(CODE_A)).toBe(true);
    expect(isValidPairingCode('short')).toBe(false);
    expect(isValidPairingCode(`${CODE_A}x`)).toBe(false);
    expect(isValidPairingCode(`${CODE_A.slice(0, 42)} `)).toBe(false);

    expect(buildPairingUrl('http://192.168.1.50:12701/', CODE_A)).toBe(
      `http://192.168.1.50:12701/#pair=${CODE_A}`,
    );
    for (const badBase of [
      'javascript:alert(1)',
      'http://192.168.1.50:12701/?x=1',
      'http://evil.com\\192.168.1.50:12701',
      'http://:12701',
      'http://192.168.1.50:0',
      'http://192.168.1.50:65536',
      'http://192.168.1.50:abc',
      'http://127.0.0.1:12701',
      'http://8.8.8.8:12701',
      'http://[::1]:12701',
      'http://user@192.168.1.50:12701',
      'http://192.168.1.50:12701/path',
    ]) {
      expect(buildPairingUrl(badBase, CODE_A), badBase).toBeNull();
    }
    expect(buildPairingUrl('http://192.168.1.50:12701', 'bad')).toBeNull();
  });

  it('supports loopback and LAN addresses for copyable pairing links while blocking invalid hosts', () => {
    expect(getCopyablePairingAddress(lanInfo, '10.0.0.8')).toBe('http://10.0.0.8:12701');
    expect(getCopyablePairingAddress({ ...lanInfo, allowLanAccess: false })).toBe('http://127.0.0.1:12701');
    expect(getCopyablePairingAddress(lanInfo, '192.168.1.50', true)).toBeNull();
    expect(getCopyablePairingAddress({ ...lanInfo, lanAddresses: [{ ip: '8.8.8.8', name: 'Public' }] })).toBeNull();

    expect(buildCopyablePairingUrl('http://127.0.0.1:12701', CODE_A)).toBe(
      `http://127.0.0.1:12701/#pair=${CODE_A}`,
    );
    expect(buildCopyablePairingUrl('http://192.168.1.50:12701', CODE_A)).toBe(
      `http://192.168.1.50:12701/#pair=${CODE_A}`,
    );
    expect(buildCopyablePairingUrl('http://127.0.0.2:12701', CODE_A)).toBeNull();
    expect(buildCopyablePairingUrl('http://8.8.8.8:12701', CODE_A)).toBeNull();
    expect(buildCopyablePairingUrl('http://127.0.0.1:0', CODE_A)).toBeNull();
  });

  it('extracts pairing code from #pair= hash only and preserves unrelated hashes', () => {
    expect(extractPairingCodeFromHash(`#pair=${CODE_A}`)).toBe(CODE_A);
    expect(extractPairingCodeFromHash(`#pair=${encodeURIComponent(CODE_A)}`)).toBe(CODE_A);
    expect(extractPairingCodeFromHash('#section-webserver')).toBeNull();
    expect(extractPairingCodeFromHash('#pair=too-short')).toBeNull();
    expect(extractPairingCodeFromHash('')).toBeNull();

    const replaceState = vi.fn();
    const state = { tab: 'home' };
    expect(
      consumePairingCodeFromLocation(
        { pathname: '/', search: '?lang=zh', hash: `#pair=${CODE_A}` },
        { state, replaceState },
      ),
    ).toBe(CODE_A);
    expect(replaceState).toHaveBeenCalledTimes(1);
    expect(replaceState).toHaveBeenCalledWith(state, '', '/?lang=zh');

    const replaceUnrelated = vi.fn();
    expect(
      consumePairingCodeFromLocation(
        { pathname: '/', search: '', hash: '#section-webserver' },
        { state: null, replaceState: replaceUnrelated },
      ),
    ).toBeNull();
    expect(replaceUnrelated).not.toHaveBeenCalled();
  });
});

describe('Desktop QR panel state machine', () => {
  const urlWifi = `http://192.168.1.50:12701/#pair=${CODE_A}`;
  const urlEth = `http://10.0.0.8:12701/#pair=${CODE_A}`;

  it('clears sensitive SVG immediately on hide and prevents stale NIC image flashes', () => {
    let panel = CLOSED_QR_PANEL;
    panel = toggleQrPanel(panel, urlWifi, true);
    expect(panel).toEqual({ open: true, status: 'loading', url: urlWifi, image: null });

    panel = applyQrRenderResult(panel, urlWifi, { ok: true, image: 'data:image/svg+xml;base64,WIFI' });
    expect(panel).toEqual({ open: true, status: 'ready', url: urlWifi, image: 'data:image/svg+xml;base64,WIFI' });

    // Switching NIC drops the previous image immediately until the new QR renders.
    panel = reconcileQrPanel(panel, { pairingUrl: urlEth, canShow: true, hidden: false });
    expect(panel).toEqual({ open: true, status: 'loading', url: urlEth, image: null });

    // Late response for the previous NIC is ignored.
    panel = applyQrRenderResult(panel, urlWifi, { ok: true, image: 'data:image/svg+xml;base64,STALE' });
    expect(panel).toEqual({ open: true, status: 'loading', url: urlEth, image: null });

    panel = applyQrRenderResult(panel, urlEth, { ok: true, image: 'data:image/svg+xml;base64,ETH' });
    expect(panel).toEqual({ open: true, status: 'ready', url: urlEth, image: 'data:image/svg+xml;base64,ETH' });

    // Manual hide wipes the base64 SVG from memory immediately.
    panel = toggleQrPanel(panel, urlEth, true);
    expect(panel).toEqual(CLOSED_QR_PANEL);
  });

  it('auto-collapses on polling failure, hidden window, or expiry and stays closed after recovery', () => {
    const ready = applyQrRenderResult(
      toggleQrPanel(CLOSED_QR_PANEL, urlWifi, true),
      urlWifi,
      { ok: true, image: 'data:image/svg+xml;base64,WIFI' },
    );

    // Server info or session poll failure collapses and clears SVG.
    const afterPollFail = reconcileQrPanel(ready, { pairingUrl: null, canShow: false, hidden: false });
    expect(afterPollFail).toEqual(CLOSED_QR_PANEL);
    // Recovery does not auto-reopen QR.
    expect(reconcileQrPanel(afterPollFail, { pairingUrl: urlWifi, canShow: true, hidden: false })).toEqual(CLOSED_QR_PANEL);

    // Document hidden collapses QR.
    expect(reconcileQrPanel(ready, { pairingUrl: urlWifi, canShow: true, hidden: true })).toEqual(CLOSED_QR_PANEL);

    // Regeneration / explicit close clears QR.
    expect(closeQrPanel()).toEqual(CLOSED_QR_PANEL);
  });
});

describe('BrowserSession pairing invite state machine', () => {
  it('handles initial invite, heartbeat ready discard, and manual fallback cleanly', () => {
    const initial = createInitialInviteState(CODE_A);
    expect(initial).toEqual({ code: CODE_A, version: 1, errorKey: null });

    // Already signed-in session discards invite and clears any error.
    const withErr = applyPairSubmitOutcome(initial, {
      submittedVersion: initial.version,
      fromInvite: true,
      sessionReady: false,
      outcome: 'unavailable',
    });
    expect(withErr.errorKey).toBe('unavailable');
    expect(applyHeartbeatReady(withErr)).toEqual({ code: null, version: 2, errorKey: null });

    // Hash invite arriving while already signed in is discarded immediately.
    expect(receiveHashInvite({ code: null, version: 2, errorKey: null }, CODE_B, true)).toEqual({
      code: null,
      version: 3,
      errorKey: null,
    });
  });

  it('prevents stale 401 or error from an earlier invite submission from wiping a newer hashchange invite', () => {
    const inviteA = createInitialInviteState(CODE_A);
    const submittedVersionA = inviteA.version;

    // While submit(CODE_A) is in flight, hashchange delivers CODE_B.
    const inviteB = receiveHashInvite(inviteA, CODE_B, false);
    expect(inviteB).toEqual({ code: CODE_B, version: 2, errorKey: null });

    // Stale 401 from CODE_A must NOT clear CODE_B or attach an error to CODE_B.
    const afterStale401 = applyPairSubmitOutcome(inviteB, {
      submittedVersion: submittedVersionA,
      fromInvite: true,
      sessionReady: false,
      outcome: 'invalidCode',
    });
    expect(afterStale401).toEqual(inviteB);

    // Stale error arriving after user switched to manual mode must also be ignored.
    const manual = clearInviteState(inviteB);
    expect(
      applyPairSubmitOutcome(manual, {
        submittedVersion: inviteB.version,
        fromInvite: true,
        sessionReady: false,
        outcome: 'unavailable',
      }),
    ).toEqual(manual);

    // Current invite returning 401 clears itself and reports invalidCode.
    const expired = applyPairSubmitOutcome(inviteB, {
      submittedVersion: inviteB.version,
      fromInvite: true,
      sessionReady: false,
      outcome: 'invalidCode',
    });
    expect(expired.code).toBeNull();
    expect(expired.errorKey).toBe('invalidCode');
  });
});

describe('Desktop pairing modal address modes and lifecycle state machine', () => {
  it('classifies all 6 runtime address modes accurately without conflating failures with local-only mode', () => {
    expect(
      resolvePairingAddressMode({ info: lanInfo, selectedIp: '10.0.0.8', infoFailed: false, sessionsFailed: false }),
    ).toEqual({
      kind: 'lan',
      lanTarget: { ip: '10.0.0.8', port: 12701, address: 'http://10.0.0.8:12701', name: 'Ethernet' },
      copyAddress: 'http://10.0.0.8:12701',
    });

    expect(
      resolvePairingAddressMode({
        info: { ...lanInfo, allowLanAccess: false },
        infoFailed: false,
        sessionsFailed: false,
      }),
    ).toEqual({ kind: 'localOnly', copyAddress: 'http://127.0.0.1:12701' });

    expect(
      resolvePairingAddressMode({
        info: { ...lanInfo, lanAddresses: [] },
        infoFailed: false,
        sessionsFailed: false,
      }),
    ).toEqual({ kind: 'lanNoNic', copyAddress: 'http://127.0.0.1:12701' });

    expect(
      resolvePairingAddressMode({
        info: { ...lanInfo, lanAddresses: [{ ip: '8.8.8.8', name: 'Public' }] },
        infoFailed: false,
        sessionsFailed: false,
      }),
    ).toEqual({ kind: 'lanUnsupportedNic' });

    expect(
      resolvePairingAddressMode({ info: lanInfo, infoFailed: true, sessionsFailed: false }),
    ).toEqual({ kind: 'pollError', allowLanAccess: true });

    expect(
      resolvePairingAddressMode({ info: lanInfo, infoFailed: false, sessionsFailed: true }),
    ).toEqual({ kind: 'pollError', allowLanAccess: true });

    expect(
      resolvePairingAddressMode({
        info: { ...lanInfo, running: false, port: null },
        infoFailed: false,
        sessionsFailed: false,
      }),
    ).toEqual({ kind: 'stopped' });
  });

  it('guards issuing/closing/reopening with monotonic sequence numbers and distinguishes success vs expiry', () => {
    expect(CLOSED_PAIRING_MODAL).toEqual({ phase: 'closed', seq: 0 });

    // Open session 1, close immediately, reopen session 2: late issue for seq 1 must be ignored.
    const issuing1 = beginPairingModalSession(1);
    const closed2 = closePairingModal(2);
    expect(completePairingModalIssue(closed2, 1, CODE_A, ['dev-1'])).toEqual(closed2);
    expect(failPairingModalIssue(closed2, 1)).toEqual(closed2);

    const issuing3 = beginPairingModalSession(3);
    expect(completePairingModalIssue(issuing3, 1, CODE_A, ['dev-1'])).toEqual(issuing3);

    const issued3 = completePairingModalIssue(issuing3, 3, CODE_B, ['dev-1']);
    expect(issued3).toEqual({
      phase: 'issued',
      seq: 3,
      code: CODE_B,
      baselineDeviceIds: ['dev-1'],
    });

    // pairingSecondsLeft === 0 is STILL active (sub-second remaining), must not expire early.
    const stillActiveAtZero = reconcilePairingModalSnapshot(issued3, {
      devices: [{ id: 'dev-1', device: 'Safari', pairedAt: 100 }],
      pairingSecondsLeft: 0,
    });
    expect(stillActiveAtZero).toEqual(issued3);

    // When pairingSecondsLeft becomes null with a new device, transition to success and drop code.
    const paired = reconcilePairingModalSnapshot(issued3, {
      devices: [
        { id: 'dev-1', device: 'Safari', pairedAt: 100 },
        { id: 'dev-2', device: 'Chrome (Android)', pairedAt: 200 },
      ],
      pairingSecondsLeft: null,
    });
    expect(paired).toEqual({
      phase: 'success',
      seq: 3,
      device: { id: 'dev-2', device: 'Chrome (Android)', pairedAt: 200 },
    });

    // Terminal states are never overwritten by later ordinary snapshots.
    expect(
      reconcilePairingModalSnapshot(paired, {
        devices: [{ id: 'dev-1', device: 'Safari', pairedAt: 100 }],
        pairingSecondsLeft: null,
      }),
    ).toEqual(paired);

    // When pairingSecondsLeft becomes null with no new device, transition to expired and drop code.
    const expired = reconcilePairingModalSnapshot(issued3, {
      devices: [{ id: 'dev-1', device: 'Safari', pairedAt: 100 }],
      pairingSecondsLeft: null,
    });
    expect(expired).toEqual({ phase: 'expired', seq: 3 });

    // Issue failure enters recoverable error state.
    expect(failPairingModalIssue(issuing1, 1)).toEqual({ phase: 'error', seq: 1 });
  });
});
