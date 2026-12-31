/** Reading the name of a thing off the shop in the game: the key for it, and what the page says when it did not work */

/** Convert a keyboard event into a Tauri global-shortcut compatible accelerator string. */
export function formatShortcutFromKeyEvent(event: {
  key: string;
  ctrlKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  metaKey: boolean;
}): string | null {
  const rawKey = event.key;
  if (!rawKey || ['Control', 'Shift', 'Alt', 'Meta', 'Dead', 'Process', 'Unidentified'].includes(rawKey)) {
    return null;
  }
  let normalizedKey = rawKey;
  if (/^F([1-9]|1[0-2])$/i.test(rawKey)) {
    normalizedKey = rawKey.toUpperCase();
  } else if (rawKey.length === 1 && /[a-z0-9]/i.test(rawKey)) {
    normalizedKey = rawKey.toUpperCase();
  } else if (rawKey === ' ') {
    normalizedKey = 'Space';
  } else if (['Insert', 'Delete', 'Home', 'End', 'PageUp', 'PageDown', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(rawKey)) {
    normalizedKey = rawKey;
  } else {
    return null;
  }

  const parts: string[] = [];
  if (event.ctrlKey || event.metaKey) parts.push('Ctrl');
  if (event.altKey) parts.push('Alt');
  if (event.shiftKey) parts.push('Shift');
  parts.push(normalizedKey);
  return parts.join('+');
}

const SHOP_OCR_ERROR_KEYS: Readonly<Record<string, string>> = {
  SHOP_OCR_OBSYC_UNAVAILABLE: 'aggregator.ocr.errors.obsycUnavailable',
  SHOP_OCR_TOOLKIT_UNAVAILABLE: 'aggregator.ocr.errors.toolkitUnavailable',
  SHOP_OCR_WINDOW_NOT_FOUND: 'aggregator.ocr.errors.windowNotFound',
  SHOP_OCR_CAPTURE_FAILED: 'aggregator.ocr.errors.captureFailed',
  SHOP_OCR_RESOURCE_NOT_FOUND: 'aggregator.ocr.errors.resourceNotFound',
  SHOP_OCR_RECOGNITION_FAILED: 'aggregator.ocr.errors.recognitionFailed',
};

/** Map structured backend shop OCR error codes to localized i18n keys. */
export function getShopOcrErrorKey(error: unknown): string {
  const raw = (error instanceof Error ? error.message : typeof error === 'string' ? error : '').trim();
  if (Object.prototype.hasOwnProperty.call(SHOP_OCR_ERROR_KEYS, raw)) {
    return SHOP_OCR_ERROR_KEYS[raw];
  }
  return 'aggregator.ocr.failed';
}
