import { describe, expect, it } from 'vitest';
import {
  getAddressOptions,
  getEffectivePortDisplay,
  getRuntimePublicAddress,
  isPublicOriginPendingRestart,
  normalizePublicOrigin,
  resolvePortInputCommit,
  type WebServerInfo,
} from '@/features/settings/WebServerSection';

const info: WebServerInfo = {
  running: true,
  port: 12703,
  allowLanAccess: true,
  lanAddresses: [
    { ip: '192.168.1.5', name: 'Wi-Fi' },
    { ip: '10.0.0.2', name: 'Ethernet' },
  ],
};

describe('Web server addresses', () => {
  it('preserves the recommendation and uses the bound port for all interfaces', () => {
    expect(getAddressOptions(info)).toEqual([
      { value: '192.168.1.5', label: 'http://192.168.1.5:12703', description: 'Wi-Fi' },
      { value: '10.0.0.2', label: 'http://10.0.0.2:12703', description: 'Ethernet' },
    ]);
  });

  it('only offers loopback for local listeners or when no LAN IP is available', () => {
    for (const override of [{ allowLanAccess: false }, { lanAddresses: [] }]) {
      expect(getAddressOptions({ ...info, ...override }).map(o => o.label))
        .toEqual(['http://127.0.0.1:12703']);
    }
  });

  it('never advertises a configured address while stopped or loading', () => {
    expect(getAddressOptions(null)).toEqual([]);
    expect(getAddressOptions({ ...info, running: false, port: null })).toEqual([]);
  });

  it('displays actual bound port when fallback occurred without overwriting configured port', () => {
    const fallbackInfo: WebServerInfo = { ...info, port: 12702 };
    expect(getEffectivePortDisplay(fallbackInfo, 12701, false)).toEqual({
      port: 12702,
      fallbackFrom: 12701,
    });
    expect(getEffectivePortDisplay(fallbackInfo, 12702, false)).toEqual({
      port: 12702,
      fallbackFrom: null,
    });
    expect(getEffectivePortDisplay(fallbackInfo, 12705, true)).toEqual({
      port: 12705,
      fallbackFrom: null,
    });
    expect(getEffectivePortDisplay({ ...info, running: false, port: null }, 12701, false)).toEqual({
      port: 12701,
      fallbackFrom: null,
    });
    // Upward fallback is bounded by backend MAX_PORT_ATTEMPTS (10: configured..configured+9).
    expect(getEffectivePortDisplay({ ...info, port: 12710 }, 12701, false)).toEqual({
      port: 12710,
      fallbackFrom: 12701,
    });
    expect(getEffectivePortDisplay({ ...info, port: 12711 }, 12701, false)).toEqual({
      port: 12701,
      fallbackFrom: null,
    });
    // Configured port higher than running port (e.g. pending restart after remount) is never a fallback.
    expect(getEffectivePortDisplay({ ...info, port: 12701 }, 12705, false)).toEqual({
      port: 12705,
      fallbackFrom: null,
    });
  });

  it('keeps fallback port edits clean without spurious config writes or restart prompts', () => {
    const fallbackInfo: WebServerInfo = { ...info, port: 12702 };

    // Focusing and blurring without changing the displayed fallback port is a no-op.
    expect(
      resolvePortInputCommit({
        rawInput: '12702',
        configuredPort: 12701,
        info: fallbackInfo,
        portEditedByUser: false,
      }),
    ).toEqual({ action: 'noop', nextInput: '12702' });

    // Invalid input resets back to the displayed effective port.
    expect(
      resolvePortInputCommit({
        rawInput: '99999',
        configuredPort: 12701,
        info: fallbackInfo,
        portEditedByUser: false,
      }),
    ).toEqual({ action: 'reset', nextInput: '12702' });

    // Explicitly changing port to 12705 commits and requires restart.
    expect(
      resolvePortInputCommit({
        rawInput: '12705',
        configuredPort: 12701,
        info: fallbackInfo,
        portEditedByUser: false,
      }),
    ).toEqual({
      action: 'commit',
      nextInput: '12705',
      nextConfiguredPort: 12705,
      nextPortEdited: true,
      needsRestart: true,
    });

    // Reverting from 12705 back to the active running port 12702 clears the edit flag.
    expect(
      resolvePortInputCommit({
        rawInput: '12702',
        configuredPort: 12705,
        info: fallbackInfo,
        portEditedByUser: true,
      }),
    ).toEqual({
      action: 'commit',
      nextInput: '12702',
      nextConfiguredPort: 12702,
      nextPortEdited: false,
      needsRestart: false,
    });
  });

  it('shows only the running effective public origin and flags pending config separately', () => {
    const runningInfo: WebServerInfo = {
      ...info,
      effectivePublicOrigin: null,
      publicOriginSource: 'none',
    };
    expect(getRuntimePublicAddress(runningInfo)).toBeNull();
    expect(getRuntimePublicAddress(null)).toBeNull();
    expect(getRuntimePublicAddress({ ...runningInfo, effectivePublicOrigin: 'https://live.example.com' }))
      .toBe('https://live.example.com');

    // Configured but not restarted: must not be advertised as the current address.
    expect(isPublicOriginPendingRestart({
      configured: 'https://pending.example.com',
      originConfigured: true,
      invalid: false,
      runtimeAddress: getRuntimePublicAddress(runningInfo),
      info: runningInfo,
    })).toBe(true);

    // Config matches running value after restart: no pending flag.
    const activeInfo: WebServerInfo = {
      ...runningInfo,
      effectivePublicOrigin: 'https://pending.example.com',
      publicOriginSource: 'config',
    };
    expect(isPublicOriginPendingRestart({
      configured: 'https://pending.example.com',
      originConfigured: true,
      invalid: false,
      runtimeAddress: getRuntimePublicAddress(activeInfo),
      info: activeInfo,
    })).toBe(false);

    // Legacy config absent + env fallback active: env pill explains the runtime value,
    // not a pending restart.
    const envInfo: WebServerInfo = {
      ...runningInfo,
      effectivePublicOrigin: 'https://env.example.com',
      publicOriginSource: 'env',
    };
    expect(isPublicOriginPendingRestart({
      configured: '',
      originConfigured: false,
      invalid: false,
      runtimeAddress: getRuntimePublicAddress(envInfo),
      info: envInfo,
    })).toBe(false);

    // Clicking "disable public trust (ignore env var)" writes an explicit empty marker;
    // it is pending until restart clears the env-sourced runtime value.
    expect(isPublicOriginPendingRestart({
      configured: '',
      originConfigured: true,
      invalid: false,
      runtimeAddress: getRuntimePublicAddress(envInfo),
      info: envInfo,
    })).toBe(true);
  });

  it('treats empty configured origin and disabled runtime as the same null state', () => {
    expect(normalizePublicOrigin('')).toBeNull();
    expect(normalizePublicOrigin('   ')).toBeNull();
    expect(normalizePublicOrigin('not-a-url')).toBeNull();
    expect(normalizePublicOrigin('https://*.example.com')).toBeNull();
    expect(normalizePublicOrigin('http://127.0.0.1:12701')).toBeNull();
    expect(normalizePublicOrigin('http://localhost:12701')).toBeNull();
    expect(normalizePublicOrigin('http://[::1]:12701')).toBeNull();
    // DNS root dots on special-purpose loopback hosts must not slip through.
    expect(normalizePublicOrigin('https://localhost.')).toBeNull();
    expect(normalizePublicOrigin('https://printer.localhost.')).toBeNull();
    expect(normalizePublicOrigin('https://127.0.0.1.')).toBeNull();
    expect(normalizePublicOrigin('https://[::1].')).toBeNull();
    expect(normalizePublicOrigin('https://obsyc.example.com:443/')).toBe('https://obsyc.example.com');
    expect(normalizePublicOrigin('https://obsyc.example.com:8443')).toBe('https://obsyc.example.com:8443');
    // Trailing dot is a distinct browser Origin, never folded into the bare domain.
    expect(normalizePublicOrigin('https://obsyc.example.com.')).toBe('https://obsyc.example.com.');
    expect(normalizePublicOrigin('https://[2001:db8::1]')).toBe('https://[2001:db8::1]');

    const disabledInfo: WebServerInfo = {
      ...info,
      effectivePublicOrigin: null,
      publicOriginSource: 'none',
    };
    expect(getRuntimePublicAddress(disabledInfo)).toBeNull();
    // Explicitly cleared + restarted: must NOT keep showing "pending restart".
    expect(isPublicOriginPendingRestart({
      configured: '',
      originConfigured: true,
      invalid: false,
      runtimeAddress: getRuntimePublicAddress(disabledInfo),
      info: disabledInfo,
    })).toBe(false);
  });
});
