import { invoke } from '@tauri-apps/api/core';
import { create } from 'zustand';
import { readLocalFile } from './localFiles';
import { runWorkbenchTask } from './workbenchTask';
import type { Recording, RouteDocument } from './routeDocument';

const INSTANCE_ID = 'obsyc-route';
const RECORDING_FILE = 'config/route_recording.json';

type Status = 'idle' | 'starting' | 'recording' | 'running' | 'stopping';
export const useRouteStudioStore = create<{
  status: Status;
  recording: Recording | null;
  /** A finished recording waiting for the user to keep or discard it. */
  finished: Recording | null;
}>(() => ({ status: 'idle', recording: null, finished: null }));

export interface RouteSummary {
  id: string; title: string; map: string; points: number; builtin: boolean; path: string;
  teleport?: RouteDocument['teleport'];
}

export const listRoutes = () => invoke<{ user: RouteSummary[]; builtin: RouteSummary[] }>('list_routes');
export const saveUserRoute = (route: RouteDocument) => invoke<string>('save_user_route', { id: route.id, route });
export const deleteUserRoute = (id: string) => invoke<void>('delete_user_route', { id });
export { readLocalFile };

export async function readRoute(summary: Pick<RouteSummary, 'id' | 'builtin'>): Promise<RouteDocument> {
  const folder = summary.builtin ? 'resource/routes/daily' : 'config/routes';
  return JSON.parse((await readLocalFile(`${folder}/${summary.id}.json`)).replace(/^﻿/, ''));
}

let pending: Promise<void> | null = null;
let cancellation: AbortController | null = null;

export function stopRouteSession() {
  if (!pending) return;
  useRouteStudioStore.setState({ status: 'stopping' });
  cancellation?.abort();
}

async function readRecording(since: number) {
  try {
    const value = JSON.parse(await readLocalFile(RECORDING_FILE)) as Recording;
    // A file left by an earlier recording must not appear as this one.
    return Date.parse(value.started_at) >= since ? value : null;
  } catch {
    return null;
  }
}

/** Takes the game window like a daily run, so assist features pause and resume by themselves. */
function session(status: Status, label: string, entry: string, params: Record<string, unknown>,
  poll?: () => Promise<void>): Promise<void> {
  if (pending) return pending;
  const abort = new AbortController();
  cancellation = abort;
  useRouteStudioStore.setState({ status: 'starting' });
  pending = runWorkbenchTask({
    instanceId: INSTANCE_ID, taskName: `route_${status}`, label, entry, params, signal: abort.signal,
    onStarted: () => useRouteStudioStore.setState({ status }), poll,
  }).finally(() => {
    pending = null;
    cancellation = null;
    useRouteStudioStore.setState({ status: 'idle', recording: null });
  });
  return pending;
}

/** Record the player's own run. The agent only observes and sends no game input. */
export function startRecording(map: string) {
  const since = Date.now()-5000;
  useRouteStudioStore.setState({ finished: null });
  return session('recording', '录制路线', 'Obsyc_RouteRecord', { map }, async () => {
    const recording = await readRecording(since);
    if (!recording) return;
    useRouteStudioStore.setState({ recording });
    if (!pending || cancellation?.signal.aborted || recording.state === 'finished' || recording.state === 'failed') {
      useRouteStudioStore.setState({ finished: recording.samples.length ? recording : null });
    }
  });
}

export function runRoute(path: string, mode: 'full' | 'movement', start: number) {
  return session('running', mode === 'full' ? '试跑路线' : '试走路线', 'Obsyc_RouteRun', { file: path, mode, start });
}

export function discardRecording() {
  useRouteStudioStore.setState({ finished: null });
}
