"""Load a recording, run the audio analyzer and align the chart library to it."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from obsyc.agent import rhythm_audio as ra
from obsyc.agent.rhythm_dsp import fir_filter, ncc, read_wav

from . import charts, media

Progress = Callable[[str, float], None]

ROOT = media.ROOT
# reference recordings are named "NN - <song>-<level>节奏.mp4"
REFERENCE_NAME = re.compile(r"^\d+\s*-\s*(.+)-(简单|中等|困难)节奏")


@dataclass
class Recording:
    video: Path
    audio: Path
    samples: np.ndarray            # float32 mono at ra.SR
    analysis: ra.Analysis
    evidence: charts.Evidence
    ffmpeg: str | None
    proxy: Path
    library: charts.ChartLibrary | None = None
    alignments: list[charts.Alignment] = field(default_factory=list)
    hint: charts.Chart | None = None   # chart named by the file name, if any

    @property
    def duration(self) -> float:
        return len(self.samples) / float(ra.SR)


def find_charts(explicit: Path | None = None) -> Path | None:
    """The chart library: ``--charts``, the resource folder, or a ``.build`` copy."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.resolve()
    candidates = [ROOT / "resource" / "audio" / "rhythm" / "charts.json"]
    for base in (ROOT, *ROOT.parents[:3]):
        candidates.append(base / ".build" / "rhythm-charts" / "charts.json")
        candidates.append(base / "rhythm-charts" / "charts.json")
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def chart_hint(video: Path, library: charts.ChartLibrary | None) -> charts.Chart | None:
    if library is None:
        return None
    match = REFERENCE_NAME.match(video.stem)
    if not match:
        return None
    return library.find(match.group(1).strip(), charts.LEVEL_BY_NAME[match.group(2)])


def whoosh_curve(audio48: np.ndarray, template_dir: Path = ra.DEFAULT_TEMPLATE_DIR) -> np.ndarray:
    """Whoosh NCC on the 48 kHz grid (sample ``i`` -> ``i / SR + WHOOSH_PRE``)."""
    band = fir_filter(audio48, ra._bandpass(ra.SR))
    return ncc(band, ra._load_template(Path(template_dir) / "whoosh.npy"))


def match_charts(rec: Recording, chart: charts.Chart | None = None) -> list[charts.Alignment]:
    """Identify the library charts in a recording, or place one chosen chart."""
    if rec.library is None:
        return []
    notes = rec.analysis.notes
    if chart is not None:
        al = charts.align_chart(chart, notes, rec.evidence)
        return [al] if al is not None else []
    found = charts.identify(rec.library, notes, rec.evidence)
    if not found and rec.hint is not None:
        al = charts.align_chart(rec.hint, notes, rec.evidence)
        if al is not None:
            found = [al]
    return found


def load_recording(
    video: Path,
    audio: Path | None = None,
    ffmpeg: str | None = None,
    bar: float | None = None,
    charts_path: Path | None = None,
    library: charts.ChartLibrary | None = None,
    progress: Progress | None = None,
    make_proxy: bool = True,
) -> Recording:
    """Decode, analyze and match a recording.

    ``library`` reuses a chart library already in memory (with unsaved edits);
    otherwise ``charts_path`` or ``find_charts`` names the file to read.
    """
    video = Path(video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    report = progress or (lambda stage, frac: None)

    report("定位 ffmpeg...", 0.02)
    resolved_ffmpeg = media.find_ffmpeg(ffmpeg)
    cache = media.cache_dir_for(video)

    report("抽取音频...", 0.06)
    audio_path = media.ensure_audio(video, cache, resolved_ffmpeg, audio)

    if make_proxy:
        report("生成 960 宽 @30 视频代理（首次较慢）...", 0.15)
        proxy = media.ensure_proxy(video, cache, resolved_ffmpeg)
    else:
        proxy = video

    report("读取音频...", 0.40)
    sr, data = read_wav(audio_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    audio48 = np.asarray(data, dtype=np.float64)
    if sr != ra.SR:
        audio48 = ra._resampler(ra.SR, sr)(audio48)
    duration = len(audio48) / float(ra.SR)

    report("计算三个按键的模板匹配曲线（HPSS）...", 0.45)
    curves = ra.key_curves(audio48)
    report("检出音符、whoosh 与 3-2-1...", 0.75)
    analysis = ra.analyze(audio48, bar=bar, curves=curves)
    evidence = charts.make_evidence(curves, whoosh_curve(audio48), duration)
    del curves

    report("读取谱库并识别谱面...", 0.90)
    if library is None:
        path = find_charts(charts_path)
        if path is not None:
            library = charts.load_library(path)
    rec = Recording(
        video=video,
        audio=audio_path,
        samples=audio48.astype(np.float32),
        analysis=analysis,
        evidence=evidence,
        ffmpeg=resolved_ffmpeg,
        proxy=proxy,
        library=library,
        hint=chart_hint(video, library),
    )
    rec.alignments = match_charts(rec)
    report("完成", 1.0)
    return rec
