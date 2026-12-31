import { ANCHOR_OPTIONS } from './tileMapping';
import type { MusicAnalysisMode, NoteEvent, RhythmAnalysis, RhythmHit } from './types';

/**
 * Saved recognitions live only in this device's localStorage. A template keeps
 * the detected notes and the chosen tonic rather than an AudioBuffer, so it
 * stays small, survives reloads and can be re-mapped or auto-played at once.
 */
export interface MusicTemplate {
  id: string;
  name: string;
  createdAt: number;
  updatedAt: number;
  mode: MusicAnalysisMode;
  notes: NoteEvent[];
  /** null means automatic tonic selection; otherwise this is the chosen Do. */
  anchorMidi: number | null;
  /** Present only for rhythm templates; melody templates keep null. */
  rhythm: RhythmAnalysis | null;
}

export interface MusicTemplateStore {
  version: 1;
  templates: MusicTemplate[];
}

export const MUSIC_TEMPLATES_STORAGE_KEY = 'obsyc.musicTemplates.v1';
export const MAX_MUSIC_TEMPLATES = 100;
export const MAX_TEMPLATE_NAME_LENGTH = 48;
export const TEMPLATE_NAME_REQUIRED_ERROR = 'Template name is required.';
const TEMPLATE_HAS_NOTES_ERROR = 'Template needs at least one valid note.';
const TEMPLATE_HAS_RHYTHM_HITS_ERROR = 'Template needs at least one valid rhythm hit.';
const ANCHOR_SET = new Set<number>(ANCHOR_OPTIONS);
const MAX_STORED_RHYTHM_HITS = 4000;

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function validAnchor(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && ANCHOR_SET.has(value) ? value : null;
}

/** Trim and collapse whitespace, then cap the name at the storage limit. */
export function normalizeTemplateName(raw: string): string {
  return Array.from(raw.replace(/\s+/g, ' ').trim()).slice(0, MAX_TEMPLATE_NAME_LENGTH).join('').trim();
}

function cloneNote(note: NoteEvent): NoteEvent {
  return {
    start: note.start,
    end: note.end,
    midi: note.midi,
    frequency: note.frequency,
    confidence: note.confidence,
  };
}

function makeTemplateId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  return `music-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export interface CreateMusicTemplateInput {
  name: string;
  mode?: MusicAnalysisMode;
  notes?: readonly NoteEvent[];
  anchorMidi?: number | null;
  rhythm?: RhythmAnalysis | null;
}

export interface CreateMusicTemplateOptions {
  now?: number;
  id?: string;
}

/**
 * Create an immutable snapshot for storage. Notes are copied so later edits to
 * the live recognition cannot mutate a saved template in memory.
 */
export function createMusicTemplate(
  input: CreateMusicTemplateInput,
  options: CreateMusicTemplateOptions = {},
): MusicTemplate {
  const name = normalizeTemplateName(input.name);
  if (!name) throw new Error(TEMPLATE_NAME_REQUIRED_ERROR);
  const now = Math.round(finiteNumber(options.now) ?? Date.now());
  const id = options.id?.trim() || makeTemplateId();
  if (input.mode === 'rhythm') {
    const rhythm = cloneRhythmAnalysis(input.rhythm);
    if (!rhythm) throw new Error(TEMPLATE_HAS_RHYTHM_HITS_ERROR);
    return { id, name, createdAt: now, updatedAt: now, mode: 'rhythm', notes: [], anchorMidi: null, rhythm };
  }
  const notes = (input.notes ?? []).map(cloneNote).filter(
    (note) =>
      Number.isFinite(note.start) &&
      Number.isFinite(note.end) &&
      note.start >= 0 &&
      note.end > note.start &&
      Number.isFinite(note.midi) &&
      Number.isFinite(note.frequency) &&
      Number.isFinite(note.confidence),
  );
  if (notes.length === 0) throw new Error(TEMPLATE_HAS_NOTES_ERROR);
  return {
    id,
    name,
    createdAt: now,
    updatedAt: now,
    mode: 'melody',
    notes,
    anchorMidi: validAnchor(input.anchorMidi),
    rhythm: null,
  };
}

/**
 * Produce a friendly default name from the clip filename (or a translated
 * fallback), adding " (2)", " (3)"… when the base name already exists.
 */
export function suggestTemplateName(
  baseName: string,
  existingNames: Iterable<string>,
  fallback: string,
): string {
  const stripExtension = baseName.replace(/\\/g, '/').split('/').pop()?.replace(/\.[^./]+$/, '') ?? '';
  const clean = normalizeTemplateName(stripExtension) || normalizeTemplateName(fallback) || 'Music';
  const used = new Set<string>();
  for (const existing of existingNames) {
    const normalized = normalizeTemplateName(existing);
    if (normalized) used.add(normalized);
  }
  if (!used.has(clean)) return clean;
  let suffixNumber = 2;
  while (true) {
    const suffix = ` (${suffixNumber})`;
    const stem = Array.from(clean).slice(0, Math.max(1, MAX_TEMPLATE_NAME_LENGTH - suffix.length)).join('').trimEnd();
    const candidate = `${stem}${suffix}`;
    if (!used.has(candidate)) return candidate;
    suffixNumber += 1;
  }
}

export function renameMusicTemplate(
  templates: readonly MusicTemplate[],
  id: string,
  rawName: string,
  now = Date.now(),
): MusicTemplate[] {
  const name = normalizeTemplateName(rawName);
  if (!name) throw new Error(TEMPLATE_NAME_REQUIRED_ERROR);
  let changed = false;
  const next = templates.map((template) => {
    if (template.id !== id) return template;
    changed = true;
    return { ...template, name, updatedAt: Math.round(now) };
  });
  return changed ? next : (templates as MusicTemplate[]);
}

/** Persist a new tonic choice for an already saved template, if it is active. */
export function setMusicTemplateAnchor(
  templates: readonly MusicTemplate[],
  id: string,
  anchorMidi: number | null,
  now = Date.now(),
): MusicTemplate[] {
  let changed = false;
  const next = templates.map((template) => {
    if (template.id !== id) return template;
    if (template.mode === 'rhythm') return template;
    const nextAnchor = validAnchor(anchorMidi);
    if (template.anchorMidi === nextAnchor) return template;
    changed = true;
    return { ...template, anchorMidi: nextAnchor, updatedAt: Math.round(now) };
  });
  return changed ? next : (templates as MusicTemplate[]);
}

export function deleteMusicTemplate(templates: readonly MusicTemplate[], id: string): MusicTemplate[] {
  const next = templates.filter((template) => template.id !== id);
  return next.length === templates.length ? (templates as MusicTemplate[]) : next;
}

function readStoredNote(value: unknown): NoteEvent | null {
  if (!value || typeof value !== 'object') return null;
  const raw = value as Partial<Record<keyof NoteEvent, unknown>>;
  const start = finiteNumber(raw.start);
  const end = finiteNumber(raw.end);
  const midi = finiteNumber(raw.midi);
  const frequency = finiteNumber(raw.frequency);
  const confidence = finiteNumber(raw.confidence);
  if (
    start === null ||
    end === null ||
    midi === null ||
    frequency === null ||
    confidence === null ||
    start < 0 ||
    end <= start ||
    frequency <= 0
  ) {
    return null;
  }
  return {
    start,
    end,
    midi,
    frequency,
    confidence: Math.min(1, Math.max(0, confidence)),
  };
}

function readStoredRhythmHit(value: unknown): RhythmHit | null {
  if (!value || typeof value !== 'object') return null;
  const raw = value as Partial<Record<keyof RhythmHit, unknown>>;
  const start = finiteNumber(raw.start);
  const confidence = finiteNumber(raw.confidence);
  if (start === null || confidence === null || start < 0) return null;
  return {
    start,
    confidence: Math.min(1, Math.max(0, confidence)),
    accent: Boolean(raw.accent),
  };
}

function readStoredRhythm(value: unknown): RhythmAnalysis | null {
  if (!value || typeof value !== 'object') return null;
  const raw = value as { hits?: unknown; bpm?: unknown };
  if (!Array.isArray(raw.hits)) return null;
  const hits = raw.hits
    .map(readStoredRhythmHit)
    .filter((hit): hit is RhythmHit => hit !== null)
    .sort((left, right) => left.start - right.start)
    .slice(0, MAX_STORED_RHYTHM_HITS);
  if (hits.length === 0) return null;
  const bpmValue = finiteNumber(raw.bpm);
  const bpm = bpmValue !== null && bpmValue > 0 && bpmValue <= 400 ? bpmValue : null;
  return { hits, bpm };
}

function cloneRhythmAnalysis(value: RhythmAnalysis | null | undefined): RhythmAnalysis | null {
  if (!value) return null;
  const hits = value.hits
    .filter(
      (hit) =>
        Number.isFinite(hit.start) &&
        hit.start >= 0 &&
        Number.isFinite(hit.confidence),
    )
    .map((hit) => ({
      start: hit.start,
      confidence: Math.min(1, Math.max(0, hit.confidence)),
      accent: Boolean(hit.accent),
    }))
    .sort((left, right) => left.start - right.start)
    .slice(0, MAX_STORED_RHYTHM_HITS);
  if (hits.length === 0) return null;
  const bpm =
    typeof value.bpm === 'number' && Number.isFinite(value.bpm) && value.bpm > 0 && value.bpm <= 400
      ? value.bpm
      : null;
  return { hits, bpm };
}

function readStoredTemplate(value: unknown): MusicTemplate | null {
  if (!value || typeof value !== 'object') return null;
  const raw = value as Partial<Record<keyof MusicTemplate, unknown>>;
  if (typeof raw.id !== 'string' || !raw.id.trim() || typeof raw.name !== 'string') return null;
  const name = normalizeTemplateName(raw.name);
  if (!name) return null;
  const createdAt = Math.max(0, Math.round(finiteNumber(raw.createdAt) ?? 0));
  const updatedAt = Math.max(createdAt, Math.round(finiteNumber(raw.updatedAt) ?? createdAt));
  if (raw.mode === 'rhythm') {
    const rhythm = readStoredRhythm(raw.rhythm);
    if (!rhythm) return null;
    return {
      id: raw.id.trim(),
      name,
      createdAt,
      updatedAt,
      mode: 'rhythm',
      notes: [],
      anchorMidi: null,
      rhythm,
    };
  }
  if (!Array.isArray(raw.notes)) return null;
  const notes = raw.notes
    .map(readStoredNote)
    .filter((note): note is NoteEvent => note !== null)
    .sort((left, right) => left.start - right.start || left.midi - right.midi || left.end - right.end);
  if (notes.length === 0) return null;
  return {
    id: raw.id.trim(),
    name,
    createdAt,
    updatedAt,
    mode: 'melody',
    notes,
    anchorMidi: validAnchor(raw.anchorMidi),
    rhythm: null,
  };
}

/** Tolerantly read storage written by older versions or partially edited data. */
export function parseMusicTemplates(raw: string | null): MusicTemplate[] {
  if (!raw) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return [];
  }
  const entries =
    Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as { templates?: unknown }).templates)
        ? (parsed as { templates: unknown[] }).templates
        : [];
  const templates: MusicTemplate[] = [];
  const seenIds = new Set<string>();
  for (const entry of entries) {
    const template = readStoredTemplate(entry);
    if (!template || seenIds.has(template.id)) continue;
    seenIds.add(template.id);
    templates.push(template);
    if (templates.length >= MAX_MUSIC_TEMPLATES) break;
  }
  return templates;
}

export function serializeMusicTemplates(templates: readonly MusicTemplate[]): string {
  const payload: MusicTemplateStore = { version: 1, templates: [...templates] };
  return JSON.stringify(payload);
}

type ReadableStorage = Pick<Storage, 'getItem'>;
type WritableStorage = Pick<Storage, 'setItem'>;

function defaultReadStorage(): ReadableStorage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

function defaultWriteStorage(): WritableStorage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

export function loadMusicTemplates(storage: ReadableStorage | null = defaultReadStorage()): MusicTemplate[] {
  if (!storage) return [];
  try {
    return parseMusicTemplates(storage.getItem(MUSIC_TEMPLATES_STORAGE_KEY));
  } catch {
    return [];
  }
}

/** Returns false when storage is unavailable or full, so the caller can warn. */
export function saveMusicTemplates(
  templates: readonly MusicTemplate[],
  storage: WritableStorage | null = defaultWriteStorage(),
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(MUSIC_TEMPLATES_STORAGE_KEY, serializeMusicTemplates(templates));
    return true;
  } catch {
    return false;
  }
}
