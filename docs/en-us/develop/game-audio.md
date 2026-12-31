# Game Audio Capture

`src/obsyc/agent/game_audio.py` provides `GameAudioCapture`, a shared component that records what the game plays through WASAPI loopback and hands it out as mono 48 kHz blocks of 20 ms. It calls the Windows audio APIs through `ctypes` and needs nothing but NumPy at runtime, so it adds no Python package. Tasks that listen to the game should reuse it instead of writing their own capture.

## Audio Sources

| Source | `source` value | What it records | Requirements |
| --- | --- | --- | --- |
| Process loopback | `"process"` | Only the sound of the game process: no music player, voice chat or system notification sounds | A game process id; Windows 10 version 2004 (build 19041) or later / Windows 11 |
| System loopback | `"system"` | Everything on the default playback device, that is everything the user hears | Used when no process id is given, and as the fallback when process loopback cannot be opened |

- Process loopback uses the "include process tree" mode of `ActivateAudioInterfaceAsync`. Measured on Windows 11 build 26300, it covers the target process and its direct children only; sound from grandchildren is not captured. The game plays its sound from its main process, so passing the process that owns the game window is enough.
- Microsoft documents build 20348 as the minimum, but process loopback works from build 19041 in practice. Like OBS, the component tries it starting with that build. On older builds or if activation or stream opening fails, it falls back to system loopback by default, records the reason in `process_error` and logs a warning.
- Pass `system_fallback=False` to rule system loopback out: `start()` then fails if process loopback cannot be opened or no process id is given.
- When the target process starts playing from silence or closes its last audio stream, process loopback pauses for 25 to 80 ms (measured) and the block after the pause carries `gap`. While one stream keeps playing, opening or closing others neither interrupts the capture nor loses sound.
- When the game process exits, process loopback reports no error and keeps delivering silent blocks. Check the game process yourself if the task needs to know.
- System loopback binds to the default playback device at `start()`. It does not follow a later change of the default device; call `stop()` and `start()` again.

## Basic Usage

```python
from obsyc.agent.game_audio import GameAudioCapture, window_process_id
from obsyc.agent.navigation.controller import is_win32_controller_info

info = runtime.controller.info
pid = window_process_id(info["hwnd"]) if is_win32_controller_info(info) else None
with GameAudioCapture(pid) as capture:  # None records system loopback
    if capture.start(stopped=lambda: runtime.stopped):
        reader = capture.reader()
        while capture.running and not runtime.stopped:
            for block in reader.read(timeout=0.05):
                handle(block.samples, block.position, block.t)
    if capture.error and not runtime.stopped:
        runtime.log(f"Game audio unavailable: {capture.error}")
```

`reader.read(timeout=0.05)` waits at most 50 ms per call and `start()` checks `stopped` every 50 ms while the source opens, so the task reacts to stop requests as [Cooperative Task Control & Mouse Guard Rules](custom-agent.md#cooperative-task-control--mouse-guard-rules) requires.

The loop condition must check `running` as well. Capture errors (the device was removed, for example) never raise into the caller: the capture thread stops, `running` turns `False`, `error` says why, and from then on `read()` only waits out its timeout and returns an empty list. A loop that checks nothing but the stop request would wait forever.

## Interface

`GameAudioCapture(process_id=None, *, system_fallback=True, history_sec=6.0)`:

| Member | Description |
| --- | --- |
| `start(timeout=4.0, *, stopped=...)` | Opens the source and starts the capture thread. `True` means the capture is running; `False` means the source could not be opened, see `error`. If the audio service does not answer, it gives up after about `timeout` seconds; meanwhile it calls `stopped` every 50 ms and gives up as soon as that returns true. If `stopped` raises (`TaskStopped`, for example), it gives up the same way and lets the exception through. Calling it again while running returns `True`, and it can be called again after an error. |
| `stop()` | Stops capturing and releases the audio device; captured blocks stay readable. A `with` statement stops it automatically. |
| `reader(since=None)` | Creates an independent cursor (`AudioReader`). It starts at the next block, or at the first block in the history with `t >= since` when `since` is given. |
| `blocks_since(t_min)` | Returns the blocks in the history with `t >= t_min` at once. |
| `running` | `True` while the capture is active; turns `False` at once when it fails or `stop()` is called. |
| `error` | Why the capture is not running (could not open, device removed, ...). |
| `source` | The source in use: `"process"` or `"system"`. |
| `process_error` | Why process loopback was not used although a process id was given. |
| `mix_format` | The stream's format before conversion (rate, channels, bits, float or not): the device mix format for system loopback, always 48 kHz stereo 32-bit float for process loopback. |

`AudioReader`:

| Member | Description |
| --- | --- |
| `read(timeout=0.05)` | Returns the blocks after the cursor, waiting up to `timeout` seconds for one. Returns an empty list on timeout or once the cursor is closed; it also waits out the timeout while the capture is stopped, so a polling loop never spins. |
| `missed` | Blocks overwritten before this cursor read them, because it fell more than `history_sec` behind. Blocks from before `since` do not count. |
| `close()` | Closes the cursor and wakes a thread blocked in `read`. |

`window_process_id(hwnd)` returns the id of the process that owns the window, or `None` off Windows or for an invalid handle.

Several tasks or threads can each hold their own cursor without affecting each other. Keep one `GameAudioCapture` at a time; its owner calls `start()` and `stop()`.

## Block Contract

`AudioBlock` fields:

| Field | Meaning |
| --- | --- |
| `samples` | 960 mono `float64` samples (48 kHz, 20 ms), the mean of all channels, clipped to [-1, 1]. The array is read-only: every cursor gets the same object. |
| `index` | Block number counting from 0; never repeats. |
| `position` | Stream position of the block's first sample, in 48 kHz samples. Within continuous audio consecutive blocks are exactly 960 apart; across a gap it jumps by the missing time. Use it for sample arithmetic. |
| `t` | `time.perf_counter()` time of the block's first sample, taken from the audio engine's QPC stamps and smoothed. It strictly increases. |
| `gap` | This block starts a new run of continuous audio: the capture just started, the source resumed after delivering nothing for a while, or data was lost. The component never invents silence for missing audio, and it drops the incomplete block (under 20 ms) before a gap. |

The level depends on the number of channels: with system loopback, stereo sound is 12 dB lower on a 7.1 device than on a stereo one. Detect on relative levels instead of fixed absolute thresholds.

System loopback delivers nothing while no program plays sound, so the first block after sound resumes carries `gap`. When the device mix format is not 48 kHz the component resamples: above 48 kHz a 20 kHz anti-alias low-pass runs before interpolation, below 48 kHz linear interpolation upsamples, and the phase stays continuous from packet to packet.

## Timestamp Semantics

`t` uses the `time.perf_counter()` clock. Most frame and key press times in the agent come from `time.monotonic()` or `task_time.monotonic()`, which start from a different zero; in Python 3.12 on Windows `time.monotonic()` also advances only every 15.6 ms. Never subtract them from `t`: take `time.perf_counter()` as well for the frames and key presses to line up with the sound.

`t` is accurate within these limits:

- **Relative time within a stream is accurate**: time differences between blocks of one stream are right to tens of microseconds. For two sounds 1.5 s apart, the measured error was at most 15 µs with system loopback and zero with process loopback.
- **The absolute offset is unknown**: `t` is when the audio engine processed the sound, without the speakers' output latency, and its offset to the sound actually heard depends on the device, the driver and the source. Measured on two Windows 11 (build 26300) PCs:
  - Process loopback stamps the same sound 9 to 19 ms later than system loopback. The difference stays fixed while both streams run (within 0.03 ms) and changes whenever a stream is opened again.
  - With system loopback, the time from a block's `t` until a cursor receives the whole block was about 11 ms on one PC and 22 ms on the other (medians), so the two machines' stamps differ by about 10 ms.

> [!IMPORTANT]
> A task that must line sound up with frames or key presses in absolute time (pressing on the beat, for example) should calibrate the offset once at the start of every session and must not mix the two sources in one timing model.

## Threading & Performance

- The capture thread sleeps on the WASAPI event and wakes once per audio packet (usually every 10 ms) without busy waiting; while the source delivers nothing it checks the buffer every 20 ms. A 200 ms WASAPI buffer rides out short stalls of the reading thread; a longer stall loses data and the next block carries `gap`.
- The capture thread only converts and cuts blocks. Keep recognition and detection work in the consumer's own thread and fetch blocks through a cursor.
- The ring keeps the last 6 s by default (`history_sec`). When a cursor falls further behind, the oldest blocks are overwritten and counted in `missed`.
- Measured cost: with the game running, the capture uses about 1.9 % of one core (CPU cycle count).

## Privacy Boundaries

- System loopback records everything the user hears, which can include voice chat and other programs. Prefer process loopback whenever the game process id is available.
- The component keeps only the last `history_sec` seconds in memory and never writes or uploads audio. A task that saves audio for debugging should keep it local and document it, and must not attach it to diagnostic bundles or telemetry (see [Telemetry & Privacy Boundaries](architecture.md#telemetry--privacy-boundaries)).

## Self-Check & Tests

Record for a while on this machine and print statistics; no audio is saved:

```powershell
uv run --frozen python -m obsyc.agent.game_audio --seconds 10
```

Add `--pid` with a process id to record only that process, and `--no-fallback` to forbid falling back to system loopback. The output lists the source in use, the stream format, block count and gaps, level, delivery delay, block spacing deviation and approximate CPU use. The exit code is 1 when the source cannot be opened, no data arrives, or the capture fails midway.

`tests/test_game_audio.py` opens no audio device. It covers format parsing, channel mixing, resampling, the timeline, starting and stopping the capture thread and the cursors with synthetic data, and drives the WASAPI code through real vtables of fake COM objects written in Python to check call order, reference counts and the completion handler's lifetime.

## Known Limitations

- Windows only (WASAPI); on other platforms `start()` returns `False`.
- Process loopback covers the target process and its direct children (measured), and keeps delivering silence after the game exits.
- A change of the default playback device is not followed. When the device is removed the capture stops, `error` says why, and `start()` can be called again.
- A pause under 30 ms is only certain once the stamps of the next 3 audio packets confirm it. Until `gap` marks it, about 20 ms of audio carry a `t` and `position` that are early by the length of the pause.
- For a stream whose driver gives no time stamps, `t` is estimated from the read times, and pauses under 0.5 s are not marked with `gap`.
- Run in session 0 (for example a command over `ssh`), process loopback opens but only records silence, because the game plays in the desktop session. Test remotely with system loopback or run inside the user's desktop session.
