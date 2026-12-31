# Rhythm audio templates

Fixed host demo sounds used by `src/obsyc/agent/rhythm_audio.py`:

| file | length | content |
| --- | --- | --- |
| `a.npy`, `w.npy`, `d.npy` | 0.40 s @48 kHz | host's A / W / D demonstration sound |
| `whoosh.npy` | 0.35 s @48 kHz | bar-start cue (`开始` / listen-bar start) |
| `countdown_beep.npy` | 0.35 s @48 kHz | 3-2-1 count-in beep; three evenly spaced hits mark a song start |

All are float64 mono, zero-mean and unit-norm. The detector matches them against the
game audio band-passed to 300–6000 Hz. The A template's reference sits about one 16th
(136.3 ms) later than the actual sound, hence `KEY_TIME_OFFSET["A"] = -0.1363` in the
module.

## Provenance / rebuild

The A/W/D and whoosh templates were extracted from a clean HARD-mode recording. A/W/D
are the aligned average of the host's PLAY-phase sounds, using the video pose onsets as
reference; `whoosh` is the "开始" cue at the listen-bar start. `countdown_beep` is one
beep of the 3-2-1 count-in.

If the game changes its SFX or a new song uses a different host voice, rebuild them from
a clean run with the same alignment, for example with the lab tooling
(`3rd/rhythm-audio-lab/scripts/13b_templates_play.py`, kept outside this repository).
Keep the reference convention (video pose onset) unchanged, otherwise the A offset
calibration needs to be re-derived against a hand-verified chart.

## Song card sound (`song_card.npy`)

The song card ("本场曲目") that shows before each song has a sound of its own: a few
knocks, then a record spinning up. `SongCardCue` in
`src/obsyc/agent/rhythm_song_card.py` listens for it to know when to read the card.
The template is float32 of shape (60, 32): 60 frames of 20 ms (1.2 s, starting 0.1 s
before the card shows) by 32 log-spaced bands from 200 Hz to 12 kHz. Each value is the
band's energy in dB, `10 * log10(power + 1e-3)`, of a 2048-sample Hann-windowed spectrum
at 48 kHz, summed over the band's bins. Matching takes each band's mean out of both the
template and the live window before correlating them, so only the shape counts, not the
level or the music underneath.

It is the average of five live cards, aligned on the frame where the card's header first
shows. Left out one at a time, those cards score 0.90–0.94 against the others' average;
23 reference recordings score 0.81–0.94, and nothing else scores above 0.46 (threshold
0.7). If the game changes the card's sound, record a few cards, align them on the header
frame, average their band energies with the same parameters, and check the scores on
recordings again.

## Chart library (`charts.json`)

Pre-encoded hit charts for the 24 song and level combinations: 8 songs, each as `easy`,
`normal` and `hard`. A chart's number is its 1-based position in `charts`. Each chart fixes
the rhythm and, for every round, which notes share a key. The keys themselves are
reassigned at random in every round of every play, so they are not stored.

| field | meaning |
| --- | --- |
| `song`, `level` | song title as shown in the game; `easy`, `normal` or `hard` |
| `bar` | bar length in seconds (a round is a LISTEN bar, then a PLAY bar of the same length) |
| `count_in` | the 3-2-1 beeps that were heard, in beats from the first whoosh |
| `rounds[].slots` | note positions in sixteenths: slot `s` sounds `(s + 4) * bar / 16` after the round's LISTEN whoosh, so slot 0 is the first beat after it; `.5` marks a thirty-second; the player repeats the bar one bar later |
| `rounds[].pattern` | one letter per note, named in order of first use: equal letters share a key, different letters never do |
| `rounds[].unsure` | optional: slots still to be checked by hand |

The charts were extracted from reference recordings of every song and level: audio
onsets on a fitted bar grid, with keys cross-checked against the host's poses in the
video. They were then checked by hand in the debug UI (`tests/rhythm_audio_debug/`). The
same-key patterns held in 16 further plays of 7 charts (239 rounds, no contradiction).
Edit the file with that debug UI, which keeps the format and a one-time backup;
`tests/test_rhythm_charts.py` checks its structure.
