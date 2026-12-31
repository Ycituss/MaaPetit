import type { RhythmAnalysis, TileId, TilePlan, TileStep } from './types';

/** The seven physical keys of the game's instruments, in Do..Ti order. */
export const INSTRUMENT_KEYS = ['A', 'S', 'D', 'F', 'J', 'K', 'L'] as const;
export type InstrumentKey = (typeof INSTRUMENT_KEYS)[number];

/** Instruments supported by the desktop input timeline. */
export type InstrumentId = 'recorder' | 'guitar' | 'maracas' | 'snare';
export const INSTRUMENT_IDS: readonly InstrumentId[] = ['recorder', 'guitar', 'maracas', 'snare'];

/** Diatonic keys: on the recorder these are notes Do..Ti, on guitar they are C, Dm, Em, F, G, Am, G7. */
export const TILE_TO_INSTRUMENT_KEY: Record<TileId, InstrumentKey> = {
  do: 'A',
  re: 'S',
  mi: 'D',
  fa: 'F',
  sol: 'J',
  la: 'K',
  ti: 'L',
  doHigh: 'A',
};

export const AUTOPLAY_LEAD_IN_MS = 1800;
/** Never emit shorter presses (the desktop player also enforces a 38 ms floor). */
export const AUTOPLAY_MIN_EVENT_MS = 45;
export const AUTOPLAY_MAX_EVENT_MS = 10_000;
/** Single-hit instruments (guitar strum, maracas, snare) are triggered by a short tap. */
export const AUTOPLAY_PULSE_MS = 70;
export const AUTOPLAY_MIN_RETRIGGER_GAP_MS = 24;
export const AUTOPLAY_MAX_EVENTS = 8000;
export const AUTOPLAY_MAX_DURATION_MS = 300_000;

export interface InstrumentPlayEvent {
  atMs: number;
  durationMs: number;
  keys: InstrumentKey[];
}

export interface InstrumentPlayback {
  instrument: InstrumentId;
  events: InstrumentPlayEvent[];
  leadInMs: number;
  /** End of the last note relative to the start of the audio clip. */
  songMs: number;
  /** Lead-in plus the last note, used for the "about N seconds" label. */
  durationMs: number;
  /** Hits that need an octave fold (including the eighth, high-Do tile). */
  foldedHits: number;
  /** Extra simultaneous tile hits omitted because every supported instrument is played one key at a time. */
  mergedHits: number;
  /** Rhythm hits assigned the accented F/J percussion key. */
  accentHits: number;
  skippedHits: number;
  approximatedHits: number;
  tooManySteps: boolean;
  tooLong: boolean;
}

export interface InstrumentPlaybackOptions {
  instrument?: InstrumentId;
  /** Required for accent-aware maracas/snare playback of a rhythm plan. */
  rhythm?: RhythmAnalysis | null;
  /** In physical key order. Omit for relative solfège / manual Do. */
  recorderPitches?: readonly number[];
  voice?: 'auto' | 'upper' | 'lower';
}

function primaryHit(step: TileStep, voice: InstrumentPlaybackOptions['voice'], previous?: number) {
  if (step.tiles.length <= 1) return step.tiles[0] ?? null;
  if (voice === 'upper' || voice === 'lower') {
    return [...step.tiles].sort((a, b) => (voice === 'upper' ? -1 : 1) * (a.sourceMidi - b.sourceMidi))[0];
  }
  // Between comparably clear voices, prefer the one that follows the line.
  const salience = (midi: number, confidence: number) =>
    confidence - (previous === undefined ? 0 : Math.min(0.18, Math.abs(midi - previous) * 0.018));
  return [...step.tiles].sort(
    (left, right) =>
      salience(right.sourceMidi, right.confidence) - salience(left.sourceMidi, left.confidence) ||
      right.targetMidi - left.targetMidi ||
      right.sourceMidi - left.sourceMidi,
  )[0];
}

function isPercussion(instrument: InstrumentId): boolean {
  return instrument === 'maracas' || instrument === 'snare';
}

// Sustain up to the next attack. A repeat also needs a short release.
// Never shorten a previous note for an attack we end up discarding.
function playableTimeline(events: InstrumentPlayEvent[], mono: boolean) {
  const kept: InstrumentPlayEvent[] = [];
  const previousByKey = new Map<InstrumentKey, InstrumentPlayEvent>();
  for (const event of events) {
    const key = event.keys[0];
    const same = previousByKey.get(key);
    const prev = kept[kept.length - 1];
    if (same && event.atMs - same.atMs < AUTOPLAY_MIN_EVENT_MS + AUTOPLAY_MIN_RETRIGGER_GAP_MS) continue;
    if (mono && prev && event.atMs - prev.atMs < AUTOPLAY_MIN_EVENT_MS) continue;
    if (same) same.durationMs = Math.min(same.durationMs, event.atMs - same.atMs - AUTOPLAY_MIN_RETRIGGER_GAP_MS);
    if (mono && prev) prev.durationMs = Math.min(prev.durationMs, event.atMs - prev.atMs);
    previousByKey.set(key, event);
    kept.push(event);
  }
  return kept;
}

/** Match measured pitches in physical key order, even if the keys are not ordered by pitch. */
export function closestRecorderKey(midi: number, pitches: readonly number[]) {
  if (pitches.length !== 7 || !pitches.every(Number.isFinite)) throw new Error('Invalid recorder tuning');
  const choices = pitches.map((pitch, index) => {
    const octaves = Math.round((midi - pitch) / 12);
    const error = Math.abs(midi - pitch - 12 * octaves);
    return { key: INSTRUMENT_KEYS[index], error, octaves, cost: error + 0.28 * Math.abs(octaves) };
  });
  return choices.sort((a, b) => a.cost - b.cost)[0];
}

/** Build the exact payload consumed by the `obsyc.music_play` action. */
export function buildInstrumentPlayback(
  plan: Pick<TilePlan, 'steps'>,
  leadInMsOrOptions: number | InstrumentPlaybackOptions = AUTOPLAY_LEAD_IN_MS,
): InstrumentPlayback {
  const options = typeof leadInMsOrOptions === 'number' ? {} : leadInMsOrOptions;
  const leadInMs = typeof leadInMsOrOptions === 'number' ? leadInMsOrOptions : AUTOPLAY_LEAD_IN_MS;
  const instrument = options.instrument ?? 'recorder';
  const rhythm = options.rhythm ?? null;
  const events: InstrumentPlayEvent[] = [];
  let foldedHits = 0;
  let mergedHits = 0;
  let accentHits = 0;
  let previous: { midi: number; end: number } | undefined;
  let songMs = 0;
  let approximatedHits = 0;

  (plan.steps as TileStep[]).forEach((step, stepIndex) => {
    if (step.tiles.length === 0) return;
    mergedHits += Math.max(0, step.tiles.length - 1);
    let atMs = Math.max(0, Math.round(step.start * 1000));
    let key: InstrumentKey;
    let durationMs: number;

    if (isPercussion(instrument)) {
      const accent = rhythm?.hits[stepIndex]?.accent ?? false;
      key = accent ? 'J' : 'F';
      if (accent) accentHits++;
      durationMs = AUTOPLAY_PULSE_MS;
    } else {
      // Recorder is monophonic and guitar is one chord per key: pick one main hit.
      const hit = instrument === 'recorder'
        ? primaryHit(step, options.voice, previous && step.start - previous.end < 0.65 ? previous.midi : undefined)
        : primaryHit(step, 'auto');
      if (!hit) return;
      previous = { midi: hit.sourceMidi, end: hit.end ?? step.end };
      key = TILE_TO_INSTRUMENT_KEY[hit.tileId];
      if (instrument === 'recorder' && options.recorderPitches && !rhythm) {
        const match = closestRecorderKey(hit.sourceMidi, options.recorderPitches);
        key = match.key;
        if (match.octaves) foldedHits++;
        if (match.error > 0.5) approximatedHits++;
      } else if (hit.folded || hit.tileId === 'doHigh') foldedHits++;
      if (instrument === 'recorder') atMs = Math.max(0, Math.round((hit.start ?? step.start) * 1000));
      const rawDuration = Math.round((hit.end ?? step.end) * 1000) - atMs;
      durationMs =
        instrument === 'guitar'
          ? AUTOPLAY_PULSE_MS
          : Math.min(AUTOPLAY_MAX_EVENT_MS, Math.max(AUTOPLAY_MIN_EVENT_MS, rawDuration));
    }
    events.push({ atMs, durationMs, keys: [key] });
  });

  // Keep events deterministic even if a caller passes an unsorted custom plan.
  events.sort((left, right) => left.atMs - right.atMs);
  const playableEvents = playableTimeline(events, instrument === 'recorder');
  if (isPercussion(instrument)) accentHits = playableEvents.filter(event => event.keys[0] === 'J').length;
  for (const event of playableEvents) {
    songMs = Math.max(songMs, event.atMs + event.durationMs);
  }
  const tooManySteps = events.length > AUTOPLAY_MAX_EVENTS;
  const tooLong = songMs + leadInMs > AUTOPLAY_MAX_DURATION_MS;
  return {
    instrument,
    events: playableEvents,
    leadInMs,
    songMs,
    durationMs: songMs + leadInMs,
    foldedHits,
    mergedHits,
    accentHits,
    skippedHits: events.length - playableEvents.length,
    approximatedHits,
    tooManySteps,
    tooLong,
  };
}

/** The payload's auto-play fields, kept separate so UI-only metrics aren't sent. */
export function instrumentPlaybackParams(playback: InstrumentPlayback): {
  leadInMs: number;
  instrument: InstrumentId;
  events: InstrumentPlayEvent[];
} {
  return {
    leadInMs: playback.leadInMs,
    instrument: playback.instrument,
    events: playback.events.map((event) => ({
      atMs: event.atMs,
      durationMs: event.durationMs,
      keys: [...event.keys],
    })),
  };
}
