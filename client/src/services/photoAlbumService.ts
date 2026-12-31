/**
 * Tauri desktop service for read-only scanning, in-memory thumbnail/preview decoding,
 * and batch export of game photos and task screenshots.
 *
 * Security & safety invariant:
 * - Game directory (`PetitPlanet Game` / `PhData`) is NEVER written to, renamed, or deleted.
 * - `exportLocalPhotos` enforces a code-level guard rejecting any target inside the game directory.
 * - Export only writes to the user-selected destination directory via `.tmp` + atomic rename.
 */

import { invoke } from '@tauri-apps/api/core';
import { listScreenshotFiles, parseScreenshotTime } from './screenshotAlbum';
import type { ScreenshotSource } from '@/utils/screenshotFolder';
import { isTauri, getDataPath, openDirectory } from '@/utils/paths';
import {
  buildExportFileName,
  cleanDirPath,
  decodePhotoBytes,
  detectImageFormat,
  deriveProtectedGameRoots,
  type ForbiddenExportGuardPaths,
  groupPhDataEntries,
  isAlbumPhotoFileName,
  isForbiddenExportTarget,
  parseLauncherGameInstallDir,
  pickExportSourceFile,
  resolvePhDataCandidates,
  type PhDataCandidate,
  type PhotoAlbumEntry,
  type PhotoExportQuality,
} from '@/utils/photoAlbum';

export type PhotoAlbumSource = 'game' | ScreenshotSource;
const STORAGE_SOURCE_KEY = 'obsyc.photoAlbum.source';
const STORAGE_FOLDER_KEY = 'obsyc.photoAlbum.fishingFolder';
const STORAGE_CUSTOM_DIR_KEY = 'obsyc.photoAlbum.customDir';
const STORAGE_FEAST_FOLDER_KEY = 'obsyc.photoAlbum.feastFolder';
const STORAGE_FEAST_CUSTOM_KEY = 'obsyc.photoAlbum.feastCustomDir';
const STORAGE_GAME_DIR_KEY = 'obsyc.photoAlbum.gameDir';
const STORAGE_EXPORT_DIR_KEY = 'obsyc.photoAlbum.exportDir';
const STORAGE_QUALITY_KEY = 'obsyc.photoAlbum.quality';
const STORAGE_INCREMENTAL_KEY = 'obsyc.photoAlbum.incremental';
const STORAGE_UID_SUBFOLDER_KEY = 'obsyc.photoAlbum.uidSubfolder';

export interface PhotoAlbumAccount {
  uid: string;
  uidDir: string;
  entries: PhotoAlbumEntry[];
  photoCount: number;
  latestTimestampMs: number | null;
  earliestTimestampMs: number | null;
}

export interface PhotoAlbumScanResult {
  /** Resolved `PhData` directory path. */
  phDataDir: string;
  /** User-facing game root or selected directory path. */
  sourceDir: string;
  accounts: PhotoAlbumAccount[];
}

export interface PhotoAlbumFolder {
  uid: string | null;
  directory: string;
  entries: PhotoAlbumEntry[];
}

export interface PhotoAlbumExportOptions extends ForbiddenExportGuardPaths {
  uid: string | null;
  uidDir: string;
  entries: readonly PhotoAlbumEntry[];
  outputDir: string;
  quality: PhotoExportQuality;
  incremental: boolean;
  createUidSubfolder: boolean;
  onProgress?: (done: number, total: number, currentFileName: string) => void;
  signal?: AbortSignal;
}

export interface PhotoAlbumExportError {
  photoId: string;
  reason: string;
}

export interface PhotoAlbumExportResult {
  exported: number;
  skipped: number;
  failed: number;
  cancelled: boolean;
  totalBytes: number;
  targetDir: string;
  errors: PhotoAlbumExportError[];
}

export interface DecodedPreviewBlob {
  url: string;
  ext: '.png' | '.jpg' | '.webp';
  byteLength: number;
}

export interface PhDataProbeFs {
  exists: (path: string) => Promise<boolean>;
  readDir: (path: string) => Promise<Array<{ name: string; isDirectory: boolean; isFile: boolean }>>;
}

function joinNative(base: string, ...parts: string[]): string {
  const head = base.replace(/[\\/]+$/, '');
  const sep = base.includes('\\') && !base.includes('/') ? '\\' : '/';
  const cleaned = parts.map((p) => p.replace(/^[\\/]+|[\\/]+$/g, '')).filter(Boolean);
  return [head, ...cleaned].join(sep);
}

/**
 * Shared PhData directory validator used by BOTH `autoDetectGameDir` and `scanLocalPhotoAlbum`.
 *
 * Prevents false positives on arbitrary existing folders:
 * - Named `PhData` paths (`.../PhData`) are accepted when readable (even if empty before first photo),
 *   preferring candidates that already contain numeric `<UID>` subdirectories.
 * - Direct fallback paths (renamed folders) are accepted ONLY when they contain a numeric `<UID>`
 *   subdirectory that actually holds `.cache`/`.up`/`.tn` album files.
 */
export async function findValidPhDataCandidate(
  inputDir: string,
  fsOps: PhDataProbeFs,
  options: { includeDirectFallback?: boolean } = {},
): Promise<PhDataCandidate | null> {
  const candidates = resolvePhDataCandidates(inputDir, {
    includeDirectFallback: options.includeDirectFallback,
  });

  let emptyNamedPhData: PhDataCandidate | null = null;

  for (const cand of candidates) {
    if (!(await fsOps.exists(cand.phDataDir).catch(() => false))) {
      continue;
    }

    if (cand.fixedUid) {
      const uidDir = joinNative(cand.phDataDir, cand.fixedUid);
      const uidEntries = await fsOps.readDir(uidDir).catch(() => null);
      if (uidEntries !== null) {
        return cand;
      }
      continue;
    }

    const children = await fsOps.readDir(cand.phDataDir).catch(() => null);
    if (children === null) continue;

    const uidDirs = children.filter((c) => c.isDirectory && /^\d+$/.test(c.name));
    if (cand.isDirectFallback) {
      // Never accept an arbitrary existing folder unless a numeric child actually contains album files.
      for (const uidItem of uidDirs) {
        const subFiles = await fsOps.readDir(joinNative(cand.phDataDir, uidItem.name)).catch(() => []);
        if (subFiles.some((f) => f.isFile && isAlbumPhotoFileName(f.name))) {
          return cand;
        }
      }
      continue;
    }

    if (uidDirs.length > 0) {
      return cand;
    }
    if (!emptyNamedPhData && /[\\/]phdata$/i.test(cand.phDataDir)) {
      emptyNamedPhData = cand;
    }
  }

  return emptyNamedPhData;
}

/** Task ids belong to one instance. Keep the legacy unscoped preference as a fallback. */
function folderPreference(key: string, instanceId?: string | null) {
  return instanceId ? key + '.' + instanceId : key;
}

export function loadSavedPhotoAlbumPrefs(instanceId?: string | null): {
  source: PhotoAlbumSource;
  fishingFolder: string;
  customDir: string;
  feastFolder: string;
  feastCustomDir: string;
  gameDir: string;
  exportDir: string;
  quality: PhotoExportQuality;
  incremental: boolean;
  createUidSubfolder: boolean;
} {
  try {
    const source = localStorage.getItem(STORAGE_SOURCE_KEY);
    const qualityRaw = localStorage.getItem(STORAGE_QUALITY_KEY);
    return {
      source: source === 'fishing' || source === 'feast' ? source : 'game',
      feastFolder: localStorage.getItem(folderPreference(STORAGE_FEAST_FOLDER_KEY, instanceId)) ?? localStorage.getItem(STORAGE_FEAST_FOLDER_KEY) ?? '',
      feastCustomDir: localStorage.getItem(STORAGE_FEAST_CUSTOM_KEY) || '',
      fishingFolder: localStorage.getItem(folderPreference(STORAGE_FOLDER_KEY, instanceId)) ?? localStorage.getItem(STORAGE_FOLDER_KEY) ?? '',
      customDir: localStorage.getItem(STORAGE_CUSTOM_DIR_KEY) || '',
      gameDir: localStorage.getItem(STORAGE_GAME_DIR_KEY) || '',
      exportDir: localStorage.getItem(STORAGE_EXPORT_DIR_KEY) || '',
      quality: qualityRaw === 'compressed' ? 'compressed' : 'original',
      incremental: localStorage.getItem(STORAGE_INCREMENTAL_KEY) !== 'false',
      createUidSubfolder: localStorage.getItem(STORAGE_UID_SUBFOLDER_KEY) === 'true',
    };
  } catch {
    return {
      source: 'game',
      fishingFolder: '',
      feastFolder: '',
      feastCustomDir: '',
      customDir: '',
      gameDir: '',
      exportDir: '',
      quality: 'original',
      incremental: true,
      createUidSubfolder: false,
    };
  }
}

export function savePhotoAlbumPref(
  key: keyof ReturnType<typeof loadSavedPhotoAlbumPrefs>,
  value: string | boolean,
  instanceId?: string | null,
): void {
  try {
    const map = {
      source: STORAGE_SOURCE_KEY,
      fishingFolder: folderPreference(STORAGE_FOLDER_KEY, instanceId),
      feastFolder: folderPreference(STORAGE_FEAST_FOLDER_KEY, instanceId),
      feastCustomDir: STORAGE_FEAST_CUSTOM_KEY,
      customDir: STORAGE_CUSTOM_DIR_KEY,
      gameDir: STORAGE_GAME_DIR_KEY,
      exportDir: STORAGE_EXPORT_DIR_KEY,
      quality: STORAGE_QUALITY_KEY,
      incremental: STORAGE_INCREMENTAL_KEY,
      createUidSubfolder: STORAGE_UID_SUBFOLDER_KEY,
    } as const;
    localStorage.setItem(map[key], String(value));
  } catch {
    // Ignore storage quota / private mode failures.
  }
}

/**
 * Default export directory (`<Pictures>/Obsyc_Photos`, falling back to `<AppData>/exports/photos`).
 */
export async function getDefaultExportDir(): Promise<string> {
  if (!isTauri()) return '';
  try {
    const { pictureDir } = await import('@tauri-apps/api/path');
    const pic = await pictureDir();
    if (pic) {
      return joinNative(pic, 'Obsyc_Photos');
    }
  } catch {
    // Fallback below.
  }
  const dataPath = await getDataPath();
  return dataPath && dataPath !== '.' ? joinNative(dataPath, 'exports', 'photos') : '';
}

/**
 * Best-effort read-only auto-detection of `PetitPlanet Game` directory on Windows.
 * Uses the exact same PhData validity check as `scanLocalPhotoAlbum` (without loose direct fallback),
 * so an invalid previously-selected or launcher-only folder never short-circuits detection.
 */
export async function autoDetectGameDir(hintPaths: readonly string[] = []): Promise<string | null> {
  if (!isTauri()) return null;
  const { exists, readDir, readTextFile } = await import('@tauri-apps/plugin-fs');

  const probes: string[] = [];
  const pushProbe = (dir: string | null | undefined) => {
    const clean = cleanDirPath(dir || '');
    if (clean && !probes.some((p) => p.toLowerCase() === clean.toLowerCase())) {
      probes.push(clean);
    }
  };

  // 1. User-provided hints (saved dir, StartGame launcher/exe path, connectedProgramPath)
  for (const hint of hintPaths) {
    const clean = cleanDirPath(hint);
    if (!clean) continue;
    if (/\.exe$/i.test(clean)) {
      const parent = clean.replace(/[\\/][^\\/]+$/, '');
      pushProbe(parent);
      pushProbe(joinNative(parent, 'games', 'PetitPlanet Game'));
    } else {
      pushProbe(clean);
    }
  }

  // 2. Launcher config.ini in %LOCALAPPDATA%
  try {
    const { localDataDir } = await import('@tauri-apps/api/path');
    const localData = await localDataDir();
    if (localData) {
      for (const rel of [
        ['PetitPlanet Launcher', 'config.ini'],
        ['miHoYo', 'HYP', 'config.ini'],
      ]) {
        const cfgPath = joinNative(localData, ...rel);
        if (await exists(cfgPath).catch(() => false)) {
          const content = await readTextFile(cfgPath).catch(() => '');
          const parsed = parseLauncherGameInstallDir(content);
          if (parsed) pushProbe(parsed);
        }
      }
    }
  } catch {
    // Non-fatal.
  }

  // 3. Common install roots across drive letters C..G
  for (const drive of ['C:', 'D:', 'E:', 'F:', 'G:']) {
    pushProbe(`${drive}\\miHoYo Launcher\\games\\PetitPlanet Game`);
    pushProbe(`${drive}\\HoYoPlay\\games\\PetitPlanet Game`);
    pushProbe(`${drive}\\Program Files\\HoYoPlay\\games\\PetitPlanet Game`);
    pushProbe(`${drive}\\Program Files\\miHoYo Launcher\\games\\PetitPlanet Game`);
    pushProbe(`${drive}\\PetitPlanet Game`);
  }

  const fsOps: PhDataProbeFs = { exists, readDir };
  for (const probe of probes) {
    const valid = await findValidPhDataCandidate(probe, fsOps, { includeDirectFallback: false });
    if (valid) {
      return probe;
    }
  }

  return null;
}

/** Open a native folder picker dialog (Tauri desktop only). */
export async function pickAlbumDirectory(
  title: string,
  defaultPath?: string,
): Promise<string | null> {
  if (!isTauri()) return null;
  const { open } = await import('@tauri-apps/plugin-dialog');
  const selected = await open({
    directory: true,
    multiple: false,
    title,
    defaultPath: cleanDirPath(defaultPath || '') || undefined,
  });
  if (typeof selected === 'string' && selected.trim()) {
    return cleanDirPath(selected);
  }
  return null;
}

/**
 * Scan `PetitPlanet_Data/Persistent/PhData` (strictly read-only) and return discovered accounts & photos.
 */
export async function scanLocalPhotoAlbum(
  inputDir: string,
  sortOrder: 'newest' | 'oldest' = 'newest',
): Promise<PhotoAlbumScanResult> {
  if (!isTauri()) {
    throw new Error('PHOTO_ALBUM_DESKTOP_ONLY');
  }
  const clean = cleanDirPath(inputDir);
  if (!clean) {
    throw new Error('PHOTO_ALBUM_DIR_EMPTY');
  }

  const { exists, readDir } = await import('@tauri-apps/plugin-fs');
  const matched = await findValidPhDataCandidate(clean, { exists, readDir }, { includeDirectFallback: true });
  if (!matched) {
    throw new Error('PHOTO_ALBUM_PHDATA_NOT_FOUND');
  }

  const uidNames: string[] = [];
  if (matched.fixedUid) {
    uidNames.push(matched.fixedUid);
  } else {
    const dirEntries = await readDir(matched.phDataDir);
    for (const item of dirEntries) {
      if (item.isDirectory && /^\d+$/.test(item.name)) {
        uidNames.push(item.name);
      }
    }
    uidNames.sort();
  }

  const accounts: PhotoAlbumAccount[] = [];
  for (const uid of uidNames) {
    const uidDir = joinNative(matched.phDataDir, uid);
    const rawFiles = await readDir(uidDir).catch(() => []);
    const fileNames = rawFiles.filter((f) => f.isFile).map((f) => f.name);
    const entries = groupPhDataEntries(fileNames, sortOrder);
    let latestTimestampMs: number | null = null;
    let earliestTimestampMs: number | null = null;
    for (const entry of entries) {
      if (entry.timestampMs !== null) {
        if (latestTimestampMs === null || entry.timestampMs > latestTimestampMs) {
          latestTimestampMs = entry.timestampMs;
        }
        if (earliestTimestampMs === null || entry.timestampMs < earliestTimestampMs) {
          earliestTimestampMs = entry.timestampMs;
        }
      }
    }
    accounts.push({
      uid,
      uidDir,
      entries,
      photoCount: entries.length,
      latestTimestampMs,
      earliestTimestampMs,
    });
  }

  // Put accounts with the latest photo (or most photos) first.
  accounts.sort(
    (a, b) => (b.latestTimestampMs ?? 0) - (a.latestTimestampMs ?? 0) || b.photoCount - a.photoCount,
  );

  return {
    phDataDir: matched.phDataDir,
    sourceDir: clean,
    accounts,
  };
}

/** Read only the selected directory. Most agent captures need no per-file metadata I/O. */
export async function scanScreenshotAlbum(
  directory: string,
  signal?: AbortSignal,
  files?: string[],
): Promise<PhotoAlbumFolder> {
  if (!isTauri()) throw new Error('PHOTO_ALBUM_DESKTOP_ONLY');
  const { stat } = await import('@tauri-apps/plugin-fs');
  const images = files ?? await listScreenshotFiles(directory);
  const entries: PhotoAlbumEntry[] = [];
  for (let i = 0; i < images.length; i += 16) {
    signal?.throwIfAborted();
    const batch = await Promise.all(images.slice(i, i + 16).map(async (name) => {
      const timestampMs = parseScreenshotTime(name) ?? await stat(joinNative(directory, name))
        .then((info) => info.mtime?.getTime() ?? null)
        .catch(() => null);
      return { id: name, imageFile: name, timestampMs, cacheFile: null, upFile: null, tnFile: null };
    }));
    entries.push(...batch);
  }
  return { directory, uid: null, entries };
}

function readImage(raw: Uint8Array<ArrayBuffer>, uid: string | null) {
  if (uid !== null) return decodePhotoBytes(raw, uid);
  const format = detectImageFormat(raw);
  return format && { ...format, bytes: raw };
}

/** Keep only a small in-memory thumbnail for each full-resolution screenshot. */
async function screenshotThumbnail(blob: Blob): Promise<Blob> {
  const bitmap = await createImageBitmap(blob);
  try {
    const scale = Math.min(1, 480 / bitmap.width, 480 / bitmap.height);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext('2d');
    if (!context) throw new Error('canvas unavailable');
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((result) => result ? resolve(result) : reject(new Error('thumbnail failed')), 'image/jpeg', 0.85);
    });
  } finally {
    bitmap.close();
  }
}

/** The caller owns the object URL and revokes it when the preview changes. */
export async function loadPhotoPreviewUrl(
  directory: string,
  fileName: string,
  uid: string | null,
  thumbnail = false,
): Promise<DecodedPreviewBlob | null> {
  if (!isTauri()) return null;
  const { readFile } = await import('@tauri-apps/plugin-fs');
  const decoded = readImage(await readFile(joinNative(directory, fileName)), uid);
  if (!decoded) return null;
  const blob = new Blob([decoded.bytes], { type: decoded.mime });
  const preview = uid === null && thumbnail ? await screenshotThumbnail(blob) : blob;
  return { url: URL.createObjectURL(preview), ext: decoded.ext, byteLength: decoded.bytes.byteLength };
}

/** Check both the visible selection and the directory reached through links/junctions. */
export async function checkAlbumDestination(directory: string, guards: ForbiddenExportGuardPaths) {
  if (isForbiddenExportTarget(directory, guards)) throw new Error('PHOTO_ALBUM_EXPORT_INSIDE_GAME_DIR');
  await invoke('check_album_destination', { directory, protected: deriveProtectedGameRoots(guards) });
}

/**
 * Batch export selected local album photos into `outputDir` using atomic `.tmp` + rename writes.
 * Never writes or alters anything inside the game directory or `PhData`.
 */
export async function exportLocalPhotos(
  options: PhotoAlbumExportOptions,
): Promise<PhotoAlbumExportResult> {
  if (!isTauri()) {
    throw new Error('PHOTO_ALBUM_DESKTOP_ONLY');
  }

  const baseOut = cleanDirPath(options.outputDir);
  if (!baseOut) {
    throw new Error('PHOTO_ALBUM_EXPORT_DIR_EMPTY');
  }

  const targetDir = options.createUidSubfolder && options.uid ? joinNative(baseOut, options.uid) : baseOut;
  await checkAlbumDestination(baseOut, options);
  if (targetDir !== baseOut) await checkAlbumDestination(targetDir, options);
  const protectedDirs = deriveProtectedGameRoots(options);
  const { exists, mkdir, readFile, remove, writeFile } = await import('@tauri-apps/plugin-fs');
  if (!options.signal?.aborted) await mkdir(targetDir, { recursive: true });

  let exported = 0;
  let skipped = 0;
  let failed = 0;
  let totalBytes = 0;
  let cancelled = false;
  const errors: PhotoAlbumExportError[] = [];
  const total = options.entries.length;

  for (let index = 0; index < total; index += 1) {
    if (options.signal?.aborted) {
      cancelled = true;
      break;
    }

    const entry = options.entries[index];
    const sourceFile = pickExportSourceFile(entry, options.quality);
    if (!sourceFile || /[\\/]/.test(sourceFile) || sourceFile === '.' || sourceFile === '..') {
      failed += 1;
      errors.push({ photoId: entry.id, reason: 'missing_source' });
      options.onProgress?.(index + 1, total, entry.id);
      continue;
    }

    try {
      // Plain images retain their names. Game photo extensions are known only after decoding.
      if (options.incremental && entry.imageFile && await exists(joinNative(targetDir, sourceFile))) {
        skipped += 1;
        options.onProgress?.(index + 1, total, sourceFile);
        continue;
      }

      const raw = await readFile(joinNative(options.uidDir, sourceFile));
      const decoded = readImage(raw, options.uid);
      if (!decoded) {
        failed += 1;
        errors.push({ photoId: entry.id, reason: 'invalid_image_header' });
        options.onProgress?.(index + 1, total, sourceFile);
        continue;
      }

      const fileName = buildExportFileName(entry, decoded.ext);
      if (options.incremental && !entry.imageFile && await exists(joinNative(targetDir, fileName))) {
        skipped += 1;
        options.onProgress?.(index + 1, total, fileName);
        continue;
      }

      if (options.uid === null) {
        // A truncated PNG can have a valid magic header. Skip damaged captures on export.
        const bitmap = await createImageBitmap(new Blob([decoded.bytes], { type: decoded.mime }));
        bitmap.close();
      }
      if (options.signal?.aborted) {
        cancelled = true;
        break;
      }
      const token = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
        byte.toString(16).padStart(2, '0'),
      ).join('');
      const tmpPath = joinNative(targetDir, 'obsyc-' + token + '.tmp');
      await writeFile(tmpPath, decoded.bytes, { createNew: true });
      try {
        const published = await invoke<boolean>('publish_album_photo', {
          directory: targetDir, protected: protectedDirs, token, name: fileName, incremental: options.incremental,
        });
        if (!published) {
          skipped += 1;
          options.onProgress?.(index + 1, total, fileName);
          continue;
        }
      } catch (writeErr) {
        await remove(tmpPath).catch(() => {});
        throw writeErr;
      }

      exported += 1;
      totalBytes += decoded.bytes.byteLength;
      options.onProgress?.(index + 1, total, fileName);
    } catch (err) {
      failed += 1;
      errors.push({
        photoId: entry.id,
        reason: err instanceof Error ? err.message : String(err),
      });
      options.onProgress?.(index + 1, total, sourceFile);
    }
  }

  return {
    exported,
    skipped,
    failed,
    cancelled,
    totalBytes,
    targetDir,
    errors,
  };
}

/** Open an existing directory in the OS file explorer (creating it first if requested). */
export async function openExportDirectory(dirPath: string, guards?: ForbiddenExportGuardPaths): Promise<void> {
  if (!isTauri()) return;
  const clean = cleanDirPath(dirPath);
  if (!clean) return;
  if (guards) {
    await checkAlbumDestination(clean, guards);
    const { mkdir } = await import('@tauri-apps/plugin-fs');
    await mkdir(clean, { recursive: true });
  }
  await openDirectory(clean);
}
