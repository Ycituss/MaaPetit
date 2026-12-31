import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import { detectPlatform, isTauri } from '@/utils/paths';
import { pickDrawing, readDrop } from '@/utils/tileArtDesktop';
import { importDesign, TextureError } from './files';

export function modalOpen() {
  return !!document.querySelector('[role="dialog"], [aria-modal="true"], [data-mp-blocking-modal="true"], dialog[open]');
}

type Incoming = Awaited<ReturnType<typeof importDesign>>;

export function useDesignFiles(active: boolean, onLoad: (data: Incoming) => void) {
  const { t } = useTranslation(undefined, { keyPrefix: 'tileArt' });
  const input = useRef<HTMLInputElement>(null);
  const zone = useRef<HTMLElement>(null);
  const serial = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [picking, setPicking] = useState(false);
  const [admin, setAdmin] = useState(false);
  const desktop = isTauri();

  const loaded = useRef(onLoad);
  useLayoutEffect(() => { loaded.current = onLoad; }, [onLoad]);
  const receive = useCallback(async (pending?: File | Promise<File>) => {
    const id = ++serial.current;
    let csv = false;
    try {
      const file = await pending;
      if (id !== serial.current) return;
      csv = !!file && /\.csv$/i.test(file.name);
      const data = await importDesign(file);
      if (id === serial.current) loaded.current(data);
    } catch (error) {
      if (id === serial.current) toast.error(t(error instanceof TextureError ? 'textureError' : csv ? 'badCsv' : 'invalid'));
    }
  }, [t]);

  const initial = useEffectEvent(() => { void receive(); });
  useEffect(() => {
    initial();
    if (desktop && detectPlatform() === 'windows') {
      void import('@/services/obsycService').then(({ obsycService }) => obsycService.isElevated())
        .then(setAdmin).catch(() => { /* The native picker still works without the hint. */ });
    }
    return () => { serial.current++; };
  }, [desktop]);

  const upload = useEffectEvent((file: File | Promise<File>) => { void receive(file); });
  useEffect(() => {
    if (!active || picking) return;
    const inside = (target: EventTarget | null) => target instanceof Node && zone.current?.contains(target);
    const paste = (event: ClipboardEvent) => {
      if (event.defaultPrevented || modalOpen()) return;
      const file = event.clipboardData?.files[0];
      if (file) { event.preventDefault(); upload(file); }
    };
    const drag = (event: DragEvent) => {
      if (event.defaultPrevented || modalOpen() || !event.dataTransfer?.types.includes('Files')) return;
      event.preventDefault();
      const over = !!inside(event.target);
      event.dataTransfer.dropEffect = over ? 'copy' : 'none';
      setDragging(over);
    };
    const leave = (event: DragEvent) => { if (!inside(event.relatedTarget)) setDragging(false); };
    const drop = (event: DragEvent) => {
      setDragging(false);
      if (event.defaultPrevented || modalOpen() || !event.dataTransfer?.types.includes('Files')) return;
      event.preventDefault();
      const file = event.dataTransfer?.files[0];
      if (file && inside(event.target)) upload(file);
    };
    document.addEventListener('paste', paste);
    let disposed = false;
    // Native drop events use physical pixels. Never accept paths from the DOM.
    const listener = desktop && import('@tauri-apps/api/webview').then(({ getCurrentWebview }) =>
      getCurrentWebview().onDragDropEvent(({ payload }) => {
        if (disposed) return;
        if (payload.type === 'leave' || modalOpen()) { setDragging(false); return; }
        const { x, y } = payload.position;
        const over = !!inside(document.elementFromPoint(x / devicePixelRatio, y / devicePixelRatio));
        setDragging(over && payload.type !== 'drop');
        if (over && payload.type === 'drop' && payload.paths[0]) upload(readDrop(payload.paths[0]));
      })).catch(() => { if (!disposed) toast.error(t('invalid')); });
    if (!desktop) {
      document.addEventListener('dragover', drag);
      document.addEventListener('dragleave', leave);
      document.addEventListener('drop', drop);
    }
    return () => {
      disposed = true;
      setDragging(false);
      document.removeEventListener('paste', paste);
      document.removeEventListener('dragover', drag);
      document.removeEventListener('dragleave', leave);
      document.removeEventListener('drop', drop);
      if (listener) void listener.then(stop => stop?.());
    };
  }, [active, desktop, picking, t]);

  async function choose(kind: 'image' | 'csv') {
    if (picking || !active) return;
    if (!desktop) {
      if (!input.current) return;
      input.current.accept = kind === 'csv' ? '.csv' : 'image/png,image/jpeg,image/webp,image/gif,image/bmp,image/avif';
      input.current.click();
      return;
    }
    // Cancelling a picker must not invalidate a pending example or file.
    // A newer import (or unmount) takes precedence over a late picker result.
    const atOpen = serial.current;
    setPicking(true);
    try {
      const file = await pickDrawing(kind);
      if (file && atOpen === serial.current) await receive(file);
    } catch {
      if (atOpen === serial.current) toast.error(t(kind === 'csv' ? 'badCsv' : 'invalid'));
    } finally { setPicking(false); }
  }
  return { input, zone, dragging, picking, admin, choose, receive };
}
