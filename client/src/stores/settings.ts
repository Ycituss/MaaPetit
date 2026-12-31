/**
 * The settings of the program. `AppSettings` (`types/config.ts`) says what stands in the file, the two lists here what the store makes of it and
 * the other way round. Reading the file, writing it, what is worth saving and what the store begins with all go by these lists. So this is all of
 * a new setting, and the type check tells whoever forgets one of the first two:
 *
 *   in `AppSettings`     nightMode?: boolean; // 夜里把界面调暗，默认 false
 *   in `SAVED_AS_IS`     nightMode: { fallback: false },
 *   on the page          useAppStore((state) => state.nightMode) and changeSetting('nightMode', true)
 *   in the host          "nightMode" in `SETTINGS` of `obsyc-config/src/web.rs`, so that a browser has it as well
 *
 * If something else has to be done when it changes, such as telling the host, it gets a setter of its own in `stores/app/`, `setNightMode`. From then on
 * `changeSetting` does not take it, so nobody changes it and leaves the rest out.
 */
import { serverForSource } from '@/catalog/aggregatorSource';
import { parseGameServer, type GameServer } from '@/catalog/gameClock';
import type { AccentColor } from '@/themes';
import {
  clampHdrBrightness, DEFAULT_MAX_LOGS_PER_INSTANCE, defaultAccentColor, defaultExternalNotificationSettings, defaultHotkeySettings, defaultMirrorChyanSettings,
  defaultWindowPinSettings, defaultWindowSize, normalizeAddTaskPanelHeight, normalizeDebugOverlaySettings, normalizeFishingOverlaySettings, normalizeHdrCaptureMode, normalizeWindowPinSettings,
  type AppSettings, type ExternalNotificationSettings, type MirrorChyanSettings, type WindowPinSettings,
} from '@/types/config';
import { normalizeExplorationSettings } from '@/types/exploration';
import type { OptionValue, ProjectInterface } from '@/types/interface';
import { DEFAULT_MINIMAP_SETTINGS } from '@/types/minimap';
import type { LockedSecretEntry } from '@/utils/lockedSecrets';
import { loadExternalNotificationSettings, serializeExternalNotificationSettings } from '@/utils/notificationConfig';
import { DEFAULT_LOG_RETENTION_DAYS, resolveLogRetentionPolicy } from '@/utils/storagePolicy';
import { clampBackgroundBlur } from '@/utils/wallpaper';
import { patchWebUIAppearance, patchWebUILayout, type WebUIAppearance, type WebUILayout } from './appearanceStorage';
import { isTelemetryBlockedByBuild } from './telemetrySwitch';

/** Each browser keeps these itself (`appearanceStorage.ts`), as it need not look like the program on the desktop. What the host has of them stays as it is */
type Own<Key> = Key extends keyof WebUIAppearance ? { own: 'appearance' } : Key extends keyof WebUILayout ? { own: 'layout' } : { own?: never };

type AsIs<Key extends keyof AppSettings> = Own<Key> & {
  /** What it is for whoever has no file yet, where that is not what an empty file gives */
  first?: AppSettings[Key];
} & (
  | {
      /** What it is where the file says nothing. `undefined`: it may be missing */
      fallback: undefined extends AppSettings[Key] ? AppSettings[Key] : never;
      check?: never;
    }
  | {
      /** Or what makes something that will do of whatever stands there: a number out of range, a word that is none any more, nothing at all */
      check: (saved: AppSettings[Key]) => NonNullable<AppSettings[Key]>;
      fallback?: never;
    }
  // The file always says it
  | (undefined extends AppSettings[Key] ? never : { first: AppSettings[Key]; fallback?: never; check?: never })
);

/** The file has these as the store has them, and under the same name */
export const SAVED_AS_IS = {
  theme: { first: 'light', own: 'appearance' },
  language: { first: 'system', own: 'appearance' },
  backgroundImage: { fallback: undefined, own: 'appearance' },
  backgroundOpacity: { fallback: 50, own: 'appearance' },
  backgroundBlur: { check: clampBackgroundBlur, own: 'appearance' },
  confirmBeforeDelete: { fallback: false },
  interfaceMotionEnabled: { fallback: true },
  multiAccountStats: { fallback: true },
  maxLogsPerInstance: { fallback: DEFAULT_MAX_LOGS_PER_INSTANCE },
  autoClearLogsOnLaunch: { fallback: true },
  lastLogCleanupAt: { fallback: 0 },
  lastCacheCleanupAt: { fallback: 0 },
  windowSize: { fallback: defaultWindowSize, own: 'layout' },
  windowPosition: { fallback: undefined, own: 'layout' },
  showOptionPreview: { fallback: true, own: 'layout' },
  sidePanelExpanded: { fallback: true, own: 'layout' },
  connectionPanelExpanded: { fallback: true, own: 'layout' },
  rightPanelWidth: { fallback: 320, own: 'layout' },
  rightPanelCollapsed: { fallback: false, own: 'layout' },
  addTaskPanelHeight: { check: normalizeAddTaskPanelHeight, own: 'layout' },
  welcomeShownHash: { fallback: '' },
  devMode: { fallback: false },
  onboardingCompleted: { fallback: false },
  setupVersion: { fallback: 0 },
  preflightAcks: { fallback: [] },
  // Whoever is new gets F9 for the dialogue too, a file without any key does not
  hotkeys: { fallback: { startTasks: 'F10', stopTasks: 'F11', globalEnabled: false }, first: defaultHotkeySettings },
  tcpCompatMode: { fallback: false },
  explorationEnabled: { fallback: false },
  webServerEnabled: { fallback: false },
  webServerPort: { fallback: 12701 },
  // Trusted public origin behind a reverse proxy. `publicOriginConfigured` tracks whether the
  // key exists in the file, so explicit empty/invalid values never fall back to the env var.
  publicOrigin: { check: (saved) => (typeof saved === 'string' ? saved : '') },
  minimizeToTray: { fallback: false },
  releaseWindowWhenIdle: { fallback: true },
  win32CaptureCompatibility: { fallback: false },
  autoStartInstanceId: { fallback: undefined },
  autoRunOnLaunch: { fallback: false },
  autoStartRemovedInstanceName: { fallback: undefined },
  preActionConnectDelaySec: { fallback: 5 },
  hdrCaptureMode: { check: normalizeHdrCaptureMode },
  hdrBrightness: { check: clampHdrBrightness },
  fishingOverlay: { check: normalizeFishingOverlaySettings },
  debugOverlay: { check: normalizeDebugOverlaySettings },
} satisfies { [Key in Exclude<keyof AppSettings, (typeof SAVED_OTHERWISE)[keyof typeof SAVED_OTHERWISE]['keys'][number]>]-?: AsIs<Key> };

/** What is at hand when a file is read */
export interface Reading {
  saved: AppSettings;
  /** What this browser keeps itself: nothing on the desktop, nor in a browser that was never here */
  appearance: WebUIAppearance | null;
  layout: WebUILayout | null;
  browser: boolean;
  /** Another window has changed the file, and this one goes on as it is */
  goesOn: boolean;
  /** The program as it is, as far as a setting goes by that */
  now: { projectInterface: ProjectInterface | null; lockedSecrets: readonly LockedSecretEntry[]; windowPin: WindowPinSettings };
  /** The options of the task that the resident assist was before it became a setting */
  oldAssist?: Record<string, OptionValue>;
  /** Takes out what old versions saved of the credentials, which the host has now */
  withoutCredentials: (saved: AppSettings['mirrorChyan']) => MirrorChyanSettings;
}

/** What is at hand when one is written */
export interface Writing {
  /** In a browser: what the file has. It gets back what it had of those that every browser keeps itself */
  hosts?: Partial<AppSettings>;
  lockedSecrets: readonly LockedSecretEntry[];
  /** Puts back the old credentials that the host could not take over yet, or they would be lost */
  withOldCredentials: (kept: MirrorChyanSettings) => MirrorChyanSettings;
}

interface Otherwise<Kept, Key extends keyof AppSettings> {
  /** Its names in the file, also one that is only read any more */
  keys: readonly Key[];
  /** What it is for whoever has no file yet */
  first: Kept;
  read: (reading: Reading) => Kept;
  write: (kept: Kept, writing: Writing) => Pick<AppSettings, Key>;
  /** What of it is worth saving when it changes, where that is not all */
  parts?: (kept: Kept) => readonly unknown[];
  own?: 'appearance' | 'layout';
}
const otherwise = <Kept, const Key extends keyof AppSettings>(setting: Otherwise<Kept, Key>) => setting;

/** Accents there were once. A custom one is not known yet when the file is read, so no other name is refused */
const RETIRED_ACCENTS = new Set<string>([
  'emerald', 'lava', 'titanium', 'celadon', 'danxia', 'deepsea', 'cambrian', 'pearl', 'rosegold', 'gold', 'celeste', 'meadow', 'starsea', 'dream', 'slate', 'clover', 'lagoon', 'pebble',
]);
const mayReport = ({ now }: Reading) => !isTelemetryBlockedByBuild(now.projectInterface);
const retention = ({ saved }: Reading) => resolveLogRetentionPolicy(saved.logRetentionDays, saved.logRetentionConfigured);

/** The file has another name or another form for these, or they go by more than what was saved of them */
export const SAVED_OTHERWISE = {
  accentColor: otherwise<AccentColor, 'accentColor'>({
    keys: ['accentColor'],
    first: defaultAccentColor,
    read: ({ saved, appearance }) => appearance?.accentColor ?? (!saved.accentColor || RETIRED_ACCENTS.has(saved.accentColor) ? defaultAccentColor : saved.accentColor),
    write: (accentColor, { hosts }) => ({ accentColor: hosts?.accentColor ?? accentColor }),
    own: 'appearance',
  }),
  // It snows in a browser that was never here, whatever the host does
  winterSnowEnabled: otherwise({
    keys: ['winterSnowEnabled'],
    first: true,
    read: ({ saved, appearance, browser }) => (browser ? appearance : saved)?.winterSnowEnabled ?? true,
    write: (winterSnowEnabled, { hosts }) => ({ winterSnowEnabled: hosts ? hosts.winterSnowEnabled : winterSnowEnabled }),
    own: 'appearance',
  }),
  // The market was chosen once, and now goes by the server of the game
  gameServer: otherwise<GameServer, 'gameServer' | 'aggregatorSource'>({
    keys: ['gameServer', 'aggregatorSource'],
    first: 'cn',
    read: ({ saved }) => parseGameServer(saved.gameServer) ?? serverForSource(saved.aggregatorSource),
    write: (gameServer) => ({ gameServer }),
  }),
  // Each goes by both: days that nobody has chosen are not kept to
  logRetentionDays: otherwise({
    keys: ['logRetentionDays'],
    first: DEFAULT_LOG_RETENTION_DAYS,
    read: (reading) => retention(reading).logRetentionDays,
    write: (logRetentionDays) => ({ logRetentionDays }),
  }),
  logRetentionConfigured: otherwise({
    keys: ['logRetentionConfigured'],
    first: false,
    read: (reading) => retention(reading).logRetentionConfigured,
    write: (logRetentionConfigured) => ({ logRetentionConfigured }),
  }),
  helpImproveSoftware: otherwise({
    keys: ['helpImproveSoftware'],
    first: true,
    read: (reading) => mayReport(reading) && (reading.saved.helpImproveSoftware ?? true),
    write: (helpImproveSoftware) => ({ helpImproveSoftware }),
  }),
  // It had no switch of its own at first, and whoever had turned the other one off meant both
  helpImproveUsageTelemetry: otherwise({
    keys: ['helpImproveUsageTelemetry'],
    first: true,
    read: (reading) => mayReport(reading) && (reading.saved.helpImproveUsageTelemetry ?? reading.saved.helpImproveCoastalSamples ?? true),
    write: (helpImproveUsageTelemetry) => ({ helpImproveUsageTelemetry }),
  }),
  helpImproveCoastalSamples: otherwise({
    keys: ['helpImproveCoastalSamples'],
    first: true,
    read: (reading) => mayReport(reading) && (reading.saved.helpImproveCoastalSamples ?? true),
    write: (helpImproveCoastalSamples) => ({ helpImproveCoastalSamples }),
  }),
  explorationSettings: otherwise({
    keys: ['exploration'],
    first: normalizeExplorationSettings(),
    read: ({ saved, oldAssist }) => normalizeExplorationSettings(saved.exploration, oldAssist),
    write: (exploration) => ({ exploration }),
  }),
  proxySettings: otherwise<AppSettings['proxy'], 'proxy'>({
    keys: ['proxy'],
    first: undefined,
    read: ({ saved }) => saved.proxy,
    write: (proxy) => ({ proxy }),
  }),
  minimapSettings: otherwise({
    keys: ['minimap'],
    first: DEFAULT_MINIMAP_SETTINGS,
    read: ({ saved }) => ({ ...DEFAULT_MINIMAP_SETTINGS, ...saved.minimap }),
    write: (minimap) => ({ minimap }),
  }),
  // The file has a new name for it since players are told that nothing is encrypted, so that everybody was asked again
  allowLanAccess: otherwise({
    keys: ['allowLanHttp'],
    first: false,
    read: ({ saved }) => saved.allowLanHttp === true,
    write: (allowLanHttp) => ({ allowLanHttp }),
  }),
  mirrorChyanSettings: otherwise({
    keys: ['mirrorChyan'],
    first: defaultMirrorChyanSettings,
    read: ({ saved, withoutCredentials }) => withoutCredentials(saved.mirrorChyan),
    write: (kept, { withOldCredentials }) => ({ mirrorChyan: withOldCredentials(kept) }),
    // How it stands with the credentials the host saves itself
    parts: ({ channel, autoUpdate, autoCheckIntervalMinutes, customMirrors, customMirrorsOnly }) => [channel, autoUpdate, autoCheckIntervalMinutes, customMirrors, customMirrorsOnly],
  }),
  externalNotification: otherwise<ExternalNotificationSettings, 'externalNotification'>({
    keys: ['externalNotification'],
    first: defaultExternalNotificationSettings,
    read: ({ saved, now }) => loadExternalNotificationSettings(saved, now.projectInterface?.name, now.lockedSecrets),
    write: (kept, { lockedSecrets }) => ({ externalNotification: serializeExternalNotificationSettings(kept, lockedSecrets) }),
  }),
  // The window is never pinned when the program starts, and stays as it is when another one has changed the file
  windowPin: otherwise({
    keys: ['windowPinClickThrough', 'windowPinOpacity'],
    first: defaultWindowPinSettings,
    read: ({ saved, goesOn, now }) => (goesOn ? now.windowPin : normalizeWindowPinSettings({ clickThrough: saved.windowPinClickThrough, opacity: saved.windowPinOpacity })),
    write: ({ clickThrough, opacity }) => ({ windowPinClickThrough: clickThrough, windowPinOpacity: opacity }),
    parts: ({ clickThrough, opacity }) => [clickThrough, opacity],
  }),
};

type AsIsKey = keyof typeof SAVED_AS_IS;
type MayBeMissing = { [Key in AsIsKey]: (typeof SAVED_AS_IS)[Key] extends { fallback: undefined } ? Key : never }[AsIsKey];
/** What the store has of them. What each means stands in `AppSettings` */
export type Settings = Pick<AppSettings, MayBeMissing> & Required<Pick<AppSettings, Exclude<AsIsKey, MayBeMissing>>> & {
  [Name in keyof typeof SAVED_OTHERWISE]: ReturnType<(typeof SAVED_OTHERWISE)[Name]['read']>;
};

/** The lists as they are gone through, where it does not matter any more what each setting is */
interface AnyAsIs { first?: unknown; fallback?: unknown; check?: (saved: never) => unknown; own?: 'appearance' | 'layout' }
const asIs = Object.entries(SAVED_AS_IS) as [AsIsKey, AnyAsIs][];
const others = Object.entries(SAVED_OTHERWISE) as unknown as [keyof typeof SAVED_OTHERWISE, Otherwise<unknown, keyof AppSettings>][];
type Made = Record<string, unknown>;

/** What the store begins with. Whoever has no file yet goes on with it */
export function firstSettings(): Settings {
  const made: Made = {};
  for (const [name, { first, check, fallback }] of asIs) made[name] = first ?? (check ? check(undefined as never) : fallback);
  for (const [name, { first }] of others) made[name] = first;
  return made as Settings;
}

export function readSettings(reading: Reading): Settings {
  const made: Made = {};
  for (const [name, setting] of asIs) {
    const { check, fallback, own } = setting;
    const mayBeMissing = 'fallback' in setting && fallback === undefined;
    const itsOwn = own && (reading[own] as Partial<AppSettings> | null);
    // A browser that shows no picture shows none, whatever the host does
    const saved = itsOwn && mayBeMissing ? itsOwn[name] : itsOwn?.[name] ?? reading.saved[name];
    made[name] = check ? check(saved as never) : fallback === undefined ? saved : saved ?? fallback;
  }
  for (const [name, { read }] of others) made[name] = read(reading);
  return made as Settings;
}

export function writeSettings(settings: Settings, writing: Writing): AppSettings {
  const made: Made = {};
  for (const [name, { own }] of asIs) made[name] = (own && writing.hosts?.[name]) ?? settings[name];
  for (const [name, { write }] of others) Object.assign(made, write(settings[name], writing));
  return made as unknown as AppSettings;
}

/** What is saved as soon as it changes, to be compared one by one. What a browser keeps itself, it does not save */
export function worthSaving(settings: Settings, browser: boolean): Made {
  const made: Made = {};
  for (const [name, { own }] of asIs) if (!browser || !own) made[name] = settings[name];
  for (const [name, { own, parts }] of others) {
    if (browser && own) continue;
    if (parts) parts(settings[name]).forEach((part, index) => { made[`${name} ${index}`] = part; });
    else made[name] = settings[name];
  }
  return made;
}

/** What this browser keeps itself, for as long as the file of the host is not there */
export function settingsOfThisBrowser(kept: Pick<Reading, 'appearance' | 'layout'>): Partial<Settings> {
  const made: Made = {};
  for (const [name, { own }] of [...asIs, ...others]) {
    const value = own && (kept[own] as Made | null)?.[name];
    if (value !== undefined && value !== null) made[name] = value;
  }
  return made;
}

/** A setting that somebody has changed, as it goes into the store. What a browser keeps itself is put down there */
export function changedSetting<Name extends keyof Settings>(name: Name, value: Settings[Name], browser: boolean): Partial<Settings> {
  const { check, own }: AnyAsIs = { ...SAVED_AS_IS, ...SAVED_OTHERWISE }[name];
  const changed: Made = { [name]: check ? check(value as never) : value };
  if (browser && own === 'appearance') patchWebUIAppearance(changed);
  if (browser && own === 'layout') patchWebUILayout(changed);
  return changed;
}
