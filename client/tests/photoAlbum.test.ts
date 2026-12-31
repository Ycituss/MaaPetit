import { describe, expect, it } from 'vitest';
import {
  buildExportFileName,
  decodePhotoBytes,
  detectImageFormat,
  directoryDisplayName,
  formatByteSize,
  formatPhotoDateOnly,
  formatPhotoDateTime,
  groupPhDataEntries,
  isForbiddenExportTarget,
  makePhotoXorKey,
  maskUid,
  maskUidInPath,
  parseLauncherGameInstallDir,
  parsePhotoTimestampMs,
  pickExportSourceFile,
  pickPreviewSourceFile,
  pickThumbSourceFile,
  resolvePhDataCandidates,
  xorPhotoBytes,
} from '@/utils/photoAlbum';
import { findValidPhDataCandidate, type PhDataProbeFs } from '@/services/photoAlbumService';

describe('photo album directory labels', () => {
  it('shows only the last folder name so long paths cannot widen the page header', () => {
    expect(directoryDisplayName('D:\\Games\\Very Long Folder\\星布谷地')).toBe('星布谷地');
    expect(directoryDisplayName('/home/player/PhData/')).toBe('PhData');
    expect(directoryDisplayName('  "C:\\Games\\PhData"  ')).toBe('PhData');
    expect(directoryDisplayName('')).toBe('');
  });
});

const SAMPLE_PNG = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
  0xaa, 0xbb, 0xcc,
]);

const SAMPLE_JPEG = new Uint8Array([
  0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0xff, 0xd9,
]);

const SAMPLE_WEBP = new Uint8Array([
  0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
]);

describe('photoAlbum XOR decoding & format detection', () => {
  it('derives 4-byte little-endian uint32 XOR keys accurately including >32-bit UIDs', () => {
    // 0x12345678 = 305419896 -> LE [0x78, 0x56, 0x34, 0x12]
    expect(Array.from(makePhotoXorKey('305419896'))).toEqual([0x78, 0x56, 0x34, 0x12]);
    // Masking >32-bit UID cleanly via BigInt
    expect(Array.from(makePhotoXorKey('4294967297'))).toEqual([0x01, 0x00, 0x00, 0x00]);
    expect(() => makePhotoXorKey('abc123')).toThrow();
    expect(() => makePhotoXorKey('')).toThrow();
  });

  it('round-trips PNG, JPEG, and WebP buffers cleanly via cyclic 4-byte XOR (including non-4-aligned lengths)', () => {
    const uid = '123456789';
    const key = makePhotoXorKey(uid);

    for (const [sample, expectedExt, expectedMime] of [
      [SAMPLE_PNG, '.png', 'image/png'],
      [SAMPLE_JPEG, '.jpg', 'image/jpeg'],
      [SAMPLE_WEBP, '.webp', 'image/webp'],
    ] as const) {
      const encrypted = xorPhotoBytes(sample, key);
      expect(detectImageFormat(encrypted)).toBeNull();

      const decoded = decodePhotoBytes(encrypted, uid);
      expect(decoded).not.toBeNull();
      expect(decoded!.ext).toBe(expectedExt);
      expect(decoded!.mime).toBe(expectedMime);
      expect(decoded!.wasEncrypted).toBe(true);
      expect(Array.from(decoded!.bytes)).toEqual(Array.from(sample));
    }
  });

  it('passes through already-plaintext images and safely rejects corrupt/wrong-UID data', () => {
    const plain = decodePhotoBytes(SAMPLE_PNG, '123456789');
    expect(plain).not.toBeNull();
    expect(plain!.wasEncrypted).toBe(false);
    expect(plain!.ext).toBe('.png');

    const encrypted = xorPhotoBytes(SAMPLE_PNG, makePhotoXorKey('123456789'));
    expect(decodePhotoBytes(encrypted, '987654321')).toBeNull();
    expect(decodePhotoBytes(new Uint8Array([1, 2, 3]), '123456789')).toBeNull();
  });
});

describe('photoAlbum entry grouping, naming & path resolution', () => {
  it('groups .cache/.up/.tn by stem, ignores unrelated files, and sorts newest-first or oldest-first', () => {
    const files = [
      '1796357089579.cache',
      '1796357089579.tn',
      '1796357089579.up',
      '1796368794190.cache',
      '1796368794190.tn',
      '1796361958811.up',
      'readme.txt',
      '.DS_Store',
    ];

    const newest = groupPhDataEntries(files, 'newest');
    expect(newest.map((e) => e.id)).toEqual(['1796368794190', '1796361958811', '1796357089579']);
    expect(newest[0]).toMatchObject({
      cacheFile: '1796368794190.cache',
      upFile: null,
      tnFile: '1796368794190.tn',
    });
    expect(pickExportSourceFile(newest[0], 'original')).toBe('1796368794190.cache');
    expect(pickExportSourceFile(newest[0], 'compressed')).toBe('1796368794190.cache');
    expect(pickExportSourceFile(newest[2], 'compressed')).toBe('1796357089579.up');
    expect(pickThumbSourceFile(newest[2])).toBe('1796357089579.tn');
    expect(pickPreviewSourceFile(newest[2])).toBe('1796357089579.up');

    const oldest = groupPhDataEntries(files, 'oldest');
    expect(oldest.map((e) => e.id)).toEqual(['1796357089579', '1796361958811', '1796368794190']);
  });

  it('parses plausible 13-digit ms timestamps and builds sortable export filenames', () => {
    const ts = parsePhotoTimestampMs('1796357089579');
    expect(ts).toBe(1796357089579);
    expect(parsePhotoTimestampMs('12345')).toBeNull();
    expect(parsePhotoTimestampMs('-1227711858')).toBeNull();

    const name = buildExportFileName(
      { id: '1796357089579', timestampMs: ts, cacheFile: '1796357089579.cache', upFile: null, tnFile: null },
      '.png',
    );
    expect(name).toMatch(/^\d{8}_\d{6}_579\.png$/);
    expect(formatPhotoDateTime(ts)).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/);
    expect(formatPhotoDateOnly(ts)).toMatch(/^\d{4}-\d{2}-\d{2}$/);

    const fallbackName = buildExportFileName(
      { id: 'photo#01', timestampMs: null, cacheFile: 'photo#01.cache', upFile: null, tnFile: null },
      'jpg',
    );
    expect(fallbackName).toBe('photo_01.jpg');
  });

  it('resolves PhData candidates regardless of which ancestor or UID folder the user selects', () => {
    expect(resolvePhDataCandidates('F:\\miHoYo Launcher\\games\\PetitPlanet Game')[0]).toEqual({
      phDataDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
    });
    expect(
      resolvePhDataCandidates('F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data')[0],
    ).toEqual({
      phDataDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
    });
    expect(
      resolvePhDataCandidates(
        'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
      )[0],
    ).toEqual({
      phDataDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
    });
    expect(
      resolvePhDataCandidates(
        'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData\\123456789',
      )[0],
    ).toEqual({
      phDataDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
      fixedUid: '123456789',
    });
  });

  it('parses launcher config.ini game_install_path and masks UIDs / formats byte sizes', () => {
    const ini = '[launcher]\ngame_install_path=F:\\miHoYo Launcher\\games\\PetitPlanet Game\n';
    expect(parseLauncherGameInstallDir(ini)).toBe('F:\\miHoYo Launcher\\games\\PetitPlanet Game');
    expect(maskUid('123456789')).toBe('123***789');
    expect(maskUid('12345')).toBe('12***5');
    expect(formatByteSize(0)).toBe('0 B');
    expect(formatByteSize(24576)).toBe('24.0 KB');
    expect(formatByteSize(4_821_623)).toBe('4.60 MB');
  });

  it('masks UID path segments under PhData and known UIDs without touching normal folder names', () => {
    expect(
      maskUidInPath('F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData\\100123456'),
    ).toBe('F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData\\100***456');
    expect(maskUidInPath('D:/Backup/PhData/100123456/nested')).toBe('D:/Backup/PhData/100***456/nested');
    expect(maskUidInPath('D:/Exports/100889900', ['100889900'])).toBe('D:/Exports/100***900');
    expect(maskUidInPath('F:\\miHoYo Launcher\\games\\PetitPlanet Game')).toBe(
      'F:\\miHoYo Launcher\\games\\PetitPlanet Game',
    );
  });

  it('blocks exporting into game root, PetitPlanet_Data, PhData, UID dir, or any nested subfolder while allowing safe siblings', () => {
    const guards = {
      phDataDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
      uidDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData\\100123456',
      sourceDir: 'F:\\miHoYo Launcher\\games\\PetitPlanet Game',
    };

    expect(isForbiddenExportTarget('F:\\miHoYo Launcher\\games\\PetitPlanet Game', guards)).toBe(true);
    expect(isForbiddenExportTarget('f:/mihoyo launcher/games/petitplanet game/exports', guards)).toBe(true);
    expect(
      isForbiddenExportTarget(
        'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
        guards,
      ),
    ).toBe(true);
    expect(
      isForbiddenExportTarget(
        'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData\\100123456',
        guards,
      ),
    ).toBe(true);
    expect(
      isForbiddenExportTarget(
        'F:\\miHoYo Launcher\\games\\SafeDir\\..\\PetitPlanet Game\\out',
        guards,
      ),
    ).toBe(true);

    // Safe sibling paths sharing a prefix must NOT be falsely blocked.
    expect(isForbiddenExportTarget('F:\\miHoYo Launcher\\games\\PetitPlanet Game_Export', guards)).toBe(
      false,
    );
    expect(isForbiddenExportTarget('C:\\Users\\Demo\\Pictures\\Obsyc_Photos', guards)).toBe(false);
  });

  it('prevents autoDetectGameDir false positives on arbitrary existing folders while validating real PhData paths', async () => {
    const dirs = new Map<string, Array<{ name: string; isDirectory: boolean; isFile: boolean }>>([
      ['d:\\wrongfolder', [{ name: 'notes.txt', isDirectory: false, isFile: true }]],
      [
        'd:\\launcheronly',
        [{ name: 'launcher.exe', isDirectory: false, isFile: true }],
      ],
      [
        'f:\\mihoyo launcher\\games\\petitplanet game\\petitplanet_data\\persistent\\phdata',
        [{ name: '100123456', isDirectory: true, isFile: false }],
      ],
      [
        'f:\\mihoyo launcher\\games\\petitplanet game\\petitplanet_data\\persistent\\phdata\\100123456',
        [{ name: '1796357089579.cache', isDirectory: false, isFile: true }],
      ],
      [
        'e:\\customphcopy',
        [{ name: '100123456', isDirectory: true, isFile: false }],
      ],
      [
        'e:\\customphcopy\\100123456',
        [{ name: '1796357089579.tn', isDirectory: false, isFile: true }],
      ],
    ]);

    const fakeFs: PhDataProbeFs = {
      exists: async (p) => dirs.has(p.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase()),
      readDir: async (p) => {
        const key = p.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase();
        const items = dirs.get(key);
        if (!items) throw new Error('ENOENT');
        return items;
      },
    };

    // Existing invalid folders MUST return null (never short-circuit auto-detection!).
    expect(
      await findValidPhDataCandidate('D:\\WrongFolder', fakeFs, { includeDirectFallback: false }),
    ).toBeNull();
    expect(
      await findValidPhDataCandidate('D:\\WrongFolder', fakeFs, { includeDirectFallback: true }),
    ).toBeNull();
    expect(
      await findValidPhDataCandidate('D:\\LauncherOnly', fakeFs, { includeDirectFallback: false }),
    ).toBeNull();

    // Real game directory resolves cleanly.
    const validGame = await findValidPhDataCandidate(
      'F:\\miHoYo Launcher\\games\\PetitPlanet Game',
      fakeFs,
      { includeDirectFallback: false },
    );
    expect(validGame?.phDataDir).toBe(
      'F:\\miHoYo Launcher\\games\\PetitPlanet Game\\PetitPlanet_Data\\Persistent\\PhData',
    );

    // Custom renamed copy works ONLY when includeDirectFallback is enabled and contains real album files.
    expect(
      await findValidPhDataCandidate('E:\\CustomPhCopy', fakeFs, { includeDirectFallback: false }),
    ).toBeNull();
    const validCustom = await findValidPhDataCandidate('E:\\CustomPhCopy', fakeFs, {
      includeDirectFallback: true,
    });
    expect(validCustom?.phDataDir).toBe('E:\\CustomPhCopy');
  });
});
