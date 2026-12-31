import { useEffect, useMemo, useRef, useState } from 'react';
import { useInstrumentSound } from './useInstrumentSound';
import { MAX_SCALE_FILE_BYTES, REFERENCE_PITCHES } from '@/features/mini-games/music/core/instrumentSound';
import { midiNoteName } from '@/features/mini-games/music/core/tileMapping';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, Loader2, Music2, Play, Square } from 'lucide-react';
import { toast } from 'sonner';
import { createWorkbenchRun } from '@/runs';
import { isTauri, isWindowsOS } from '@/utils/paths';
import { NativeFileTooLargeError, pickNativeFiles } from '@/utils/nativeFilePicker';
import {
  INSTRUMENT_IDS,
  INSTRUMENT_KEYS,
  buildInstrumentPlayback,
  instrumentPlaybackParams,
  type InstrumentId,
} from '@/features/mini-games/music/core/instrumentPlayback';
import type { RhythmAnalysis, TilePlan } from '@/features/mini-games/music/core/types';

const MUSIC_PLAY_INSTANCE_ID = 'music_workbench_autoplay';
type AutoPlayPhase = 'idle' | 'starting' | 'playing';

export function MusicAutoPlayPanel({
  plan,
  rhythm = null,
  beforeSound,
  listening,
  preferredInstrument = null,
  instrumentRevision = 0,
}: {
  plan: TilePlan | null;
  rhythm?: RhythmAnalysis | null;
  beforeSound?: () => void;
  listening?: boolean;
  /** Instrument recommended by an imported sheet (for example guitar). */
  preferredInstrument?: InstrumentId | null;
  /** Increments for every explicit recommendation so choosing the same song still applies it. */
  instrumentRevision?: number;
}) {
  const { t } = useTranslation();
  const [phase, setPhase] = useState<AutoPlayPhase>('idle');
  const phaseRef = useRef<AutoPlayPhase>('idle');
  phaseRef.current = phase;
  const [failure, setFailure] = useState<string | null>(null);
  const [instrument, setInstrument] = useState<InstrumentId>('recorder');
  const [run] = useState(() => createWorkbenchRun(MUSIC_PLAY_INSTANCE_ID, ({ active }) => { if (!active) setPhase('idle'); }));
  const appliedInstrumentRevisionRef = useRef(instrumentRevision);

  const sound = useInstrumentSound();
  const scaleInput = useRef<HTMLInputElement>(null);
  const [fixed, setFixed] = useState(false);
  const [voice, setVoice] = useState<'auto' | 'upper' | 'lower'>('auto');
  const recorderPitches = fixed ? sound.bank?.pitches ?? REFERENCE_PITCHES : undefined;
  const available = isTauri() && isWindowsOS();
  const playback = useMemo(
    () => (plan ? buildInstrumentPlayback(plan, { instrument, rhythm, recorderPitches, voice }) : null),
    [plan, instrument, rhythm, recorderPitches, voice],
  );
  const stopSound = sound.stop;
  const chooseScaleFile = async () => {
    if (!isTauri()) {
      scaleInput.current?.click();
      return;
    }
    try {
      const [file] = await pickNativeFiles({
        filters: [{ name: 'Audio', extensions: ['mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac', 'opus', 'webm'] }],
        maxBytes: MAX_SCALE_FILE_BYTES,
      });
      if (file && phaseRef.current === 'idle') {
        beforeSound?.();
        void sound.start(file);
      }
    } catch (error) {
      if (error instanceof NativeFileTooLargeError) {
        toast.error(t('music.match.scaleError'));
      } else {
        toast.error(String(error));
      }
    }
  };
  useEffect(() => { stopSound(); }, [playback, stopSound]);
  useEffect(() => { if (listening) stopSound(); }, [listening, stopSound]);
  useEffect(() => { if (sound.bank) setFixed(true); }, [sound.bank]);
  const instrumentName = t(`music.autoPlay.instrumentNames.${instrument}`);
  const playbackKey = useMemo(
    () => (playback ? JSON.stringify(instrumentPlaybackParams(playback)) : ''),
    [playback],
  );
  const lastPlaybackKeyRef = useRef(playbackKey);
  const noteCount = playback
    ? playback.events.reduce((total, event) => total + event.keys.length, 0)
    : 0;
  const problem = !playback
    ? t('music.autoPlay.noPlanAny')
    : playback.events.length === 0
      ? t('music.autoPlay.empty')
      : playback.tooManySteps || playback.tooLong
        ? t('music.autoPlay.tooLong')
        : null;
  const active = phase !== 'idle';
  const pulseInstrument = instrument !== 'recorder';

  // Imported sheets carry their own instrument. Wait until a currently playing
  // task has aborted before switching, and remember the revision so a later
  // manual choice is not overwritten on every re-render.
  useEffect(() => {
    if (appliedInstrumentRevisionRef.current === instrumentRevision) return;
    if (active) return;
    appliedInstrumentRevisionRef.current = instrumentRevision;
    if (!preferredInstrument) return;
    setFailure(null);
    setInstrument(preferredInstrument);
  }, [active, instrumentRevision, preferredInstrument]);

  // A new key selection/trim produces a new schedule. Don't keep playing the old one.
  useEffect(() => {
    if (lastPlaybackKeyRef.current !== playbackKey) {
      lastPlaybackKeyRef.current = playbackKey;
      run.stop();
    }
  }, [playbackKey, run]);

  // Closing the page must never leave notes held.
  useEffect(() => run.stop, [run]);

  const start = () => {
    if (run.running() || !available || !playback || problem) return;
    sound.stop();
    beforeSound?.();
    const params = instrumentPlaybackParams(playback) as unknown as Record<string, unknown>;
    setFailure(null);
    setPhase('starting');
    let finished = false;
    void run.start(async ({ signal, perform }) => {
      try {
        await perform({
          taskName: 'music_play',
          label: t('music.autoPlay.titleDynamic', { instrument: instrumentName }),
          entry: 'Obsyc_MusicPlay',
          params,
          onStarted: () => {
            if (!signal.aborted) setPhase('playing');
          },
          onSuccess: async () => {
            finished = true;
            toast.success(t('music.autoPlay.doneDynamic', { instrument: instrumentName }));
          },
        });
        if (!signal.aborted && !finished) setFailure(t('music.autoPlay.failed'));
      } catch {
        if (!signal.aborted) setFailure(t('music.autoPlay.failed'));
      }
    });
  };

  return (
    <div
      className="rounded-xl border border-accent/25 bg-accent/[0.04] p-3 md:p-4"
      data-testid="music-autoplay-panel"
      data-ready={playback ? 'true' : 'false'}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <Music2 className="h-4 w-4 flex-none text-accent" aria-hidden="true" />
            <h3 className="text-body font-semibold text-text-primary">
              {t('music.autoPlay.titleDynamic', { instrument: instrumentName })}
            </h3>
          </div>
          <p className="mt-1.5 text-caption leading-relaxed text-text-secondary">
            {t('music.autoPlay.hintDynamic', { instrument: instrumentName })}
          </p>
        </div>
        {active ? (
          <button
            type="button"
            onClick={run.stop}
            className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-lg border border-error/35 bg-error/10 px-3.5 text-caption font-semibold text-text-primary transition-colors hover:bg-error/15 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
            data-testid="music-autoplay-stop"
          >
            <Square className="h-3.5 w-3.5" aria-hidden="true" />
            {t('music.autoPlay.stop')}
          </button>
        ) : (
          <button
            type="button"
            onClick={start}
            disabled={!available || Boolean(problem) || sound.busy === 'calibrate'}
            title={problem ?? (!available ? t('music.autoPlay.desktopOnly') : undefined)}
            className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-lg bg-accent px-3.5 text-caption font-semibold text-on-accent transition-colors hover:bg-accent-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50"
            data-testid="music-autoplay-start"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            {t('music.autoPlay.start')}
          </button>
        )}
      </div>

      <div className="mt-3 border-t border-accent/20 pt-2.5">
        <div className="flex flex-wrap items-center gap-1.5" role="radiogroup" aria-label={t('music.autoPlay.instrumentLabel')} data-testid="music-instrument-selector">
          <span className="mr-1 text-caption font-medium text-text-secondary">
            {t('music.autoPlay.instrumentLabel')}
          </span>
          {INSTRUMENT_IDS.map((id) => (
            <button
              key={id}
              type="button"
              role="radio"
              aria-checked={instrument === id}
              disabled={active}
              onClick={() => {
                setFailure(null);
                setInstrument(id);
              }}
              className={`inline-flex h-8 items-center rounded-lg border px-2.5 text-caption font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60 ${
                instrument === id
                  ? 'border-accent/55 bg-accent/15 text-text-primary'
                  : 'border-border bg-bg-primary/60 text-text-secondary hover:border-accent/35 hover:text-text-primary'
              }`}
              data-testid={`music-instrument-${id}`}
            >
              {t(`music.autoPlay.instrumentNames.${id}`)}
            </button>
          ))}
        </div>
        <p className="mt-1.5 text-caption leading-relaxed text-text-secondary" data-testid="music-instrument-hint">
          {t(`music.autoPlay.instrumentHints.${instrument}`)}
        </p>
      </div>

      {playback && (
        <div className="mt-3 space-y-2 rounded-xl border border-border bg-bg-elevated p-3 text-xs text-text-secondary">
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" data-testid="music-preview"
              disabled={active || Boolean(problem) || sound.busy === 'calibrate'}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-accent/15 px-3 font-semibold text-accent disabled:opacity-50"
              onClick={() => {
                if (sound.busy) sound.stop();
                else { beforeSound?.(); void sound.start(playback); }
              }}>
              {sound.busy === 'preview' ? <Square size={14} /> : <Play size={14} />}
              {t(sound.busy === 'preview' ? 'music.match.stop' : 'music.match.preview')}
            </button>
            <span>{t(instrument === 'recorder' && sound.bank ? 'music.match.sample' : 'music.match.synth')}</span>
            {instrument === 'recorder' && !rhythm && (
              <>
                <select aria-label={t('music.match.tune')} data-testid="music-tuning"
                  className="h-9 rounded-lg border border-border bg-bg-primary px-2 text-text-primary"
                  disabled={active || sound.busy === 'calibrate'} value={fixed ? 'fixed' : 'relative'}
                  onChange={e => setFixed(e.target.value === 'fixed')}>
                  <option value="relative">{t('music.match.relative')}</option>
                  <option value="fixed">{t(sound.bank ? 'music.match.measured' : 'music.match.fixed')}</option>
                </select>
                {plan?.combos.length ? (
                  <select aria-label={t('music.match.line')} data-testid="music-voice"
                    className="h-9 rounded-lg border border-border bg-bg-primary px-2 text-text-primary"
                    disabled={active} value={voice} onChange={e => setVoice(e.target.value as typeof voice)}>
                    <option value="auto">{t('music.match.auto')}</option>
                    <option value="upper">{t('music.match.upper')}</option>
                    <option value="lower">{t('music.match.lower')}</option>
                  </select>
                ) : null}
              </>
            )}
          </div>
          {instrument === 'recorder' && !rhythm && (
            <>
              <div className="grid grid-cols-7 gap-1 text-center" data-testid="music-key-bank">
                {INSTRUMENT_KEYS.map((key, i) => (
                  <div key={key} className="rounded-lg bg-bg-primary py-1.5">
                    <b className="text-text-primary">{key}</b>
                    <div className="mt-0.5 text-caption">{midiNoteName((sound.bank?.pitches ?? REFERENCE_PITCHES)[i])}</div>
                  </div>
                ))}
              </div>
              <details className="leading-relaxed">
                <summary className="cursor-pointer font-medium text-accent">{t('music.match.calibrate')}</summary>
                <p className="my-2">{t('music.match.instructions')}</p>
                <input type="file" hidden accept="audio/*" ref={scaleInput} data-testid="music-scale-file"
                  onChange={e => {
                    const file = e.target.files?.[0];
                    e.target.value = '';
                    if (file && !active) { beforeSound?.(); void sound.start(file); }
                  }} />
                <button type="button" className="rounded-lg border border-border px-3 py-1.5 text-text-primary"
                  onClick={() => void chooseScaleFile()} disabled={active || Boolean(sound.busy)}>
                  {t(sound.busy === 'calibrate' ? 'music.analyzing' : 'music.match.load')}
                </button>
                {sound.bank && <button type="button" className="ml-3 text-accent" disabled={active}
                  onClick={() => { sound.clear(); setFixed(false); }}>{t('music.match.reset')}</button>}
              </details>
              {playback.approximatedHits > 0 && <p>{t('music.match.approx', { n: playback.approximatedHits })}</p>}
            </>
          )}
          {playback.skippedHits > 0 && <p>{t('music.match.skipped', { n: playback.skippedHits })}</p>}
          {sound.error && <p className="text-error" role="alert">{t('music.match.' + sound.error)}</p>}
        </div>
      )}

      {!available && !problem && (
        <p className="mt-2.5 flex items-start gap-1.5 rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-2 text-caption leading-relaxed text-text-primary">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 flex-none text-warning" aria-hidden="true" />
          <span>{t('music.autoPlay.desktopOnly')}</span>
        </p>
      )}
      {problem && (
        <p className="mt-2.5 flex items-start gap-1.5 rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-2 text-caption leading-relaxed text-text-primary">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 flex-none text-warning" aria-hidden="true" />
          <span>{problem}</span>
        </p>
      )}
      {failure && !active && (
        <p
          role="alert"
          className="mt-2.5 flex items-start gap-1.5 rounded-lg border border-warning/35 bg-warning/10 px-2.5 py-2 text-caption leading-relaxed text-text-primary"
        >
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 flex-none text-warning" aria-hidden="true" />
          <span>{failure}</span>
        </p>
      )}

      {playback && (
        <>
          <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-accent/20 pt-2.5 text-caption leading-relaxed text-text-secondary">
            <span className="font-semibold tabular-nums text-text-primary">
              {t('music.autoPlay.summary', {
                steps: playback.events.length,
                notes: noteCount,
                duration: Math.ceil(playback.durationMs / 1000),
              })}
            </span>
            {active && (
              <span role="status" className="inline-flex items-center gap-1.5 font-medium text-accent">
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                {phase === 'playing'
                  ? t('music.autoPlay.playing')
                  : t('music.autoPlay.starting')}
              </span>
            )}
          </div>
          <p className="mt-2 text-caption leading-relaxed text-text-secondary">
            {pulseInstrument ? t('music.autoPlay.tipPulse') : t('music.autoPlay.tip')}
          </p>
          <p className="mt-1.5 text-caption leading-relaxed text-text-muted">
            {t(`music.autoPlay.legends.${instrument}`)}
          </p>
          {playback.foldedHits > 0 && (
            <p className="mt-1.5 text-caption leading-relaxed text-text-secondary">
              {t('music.autoPlay.folded', { n: playback.foldedHits })}
            </p>
          )}
          {playback.mergedHits > 0 && (
            <p className="mt-1.5 text-caption leading-relaxed text-text-secondary">
              {t('music.autoPlay.monoTrimmed', { n: playback.mergedHits })}
            </p>
          )}
          {playback.instrument !== 'recorder' && playback.instrument !== 'guitar' && playback.accentHits > 0 && (
            <p className="mt-1.5 text-caption leading-relaxed text-text-secondary">
              {t('music.autoPlay.accentInfo', { n: playback.accentHits })}
            </p>
          )}
        </>
      )}
    </div>
  );
}
