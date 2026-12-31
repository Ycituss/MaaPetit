"""Local single-line OCR shared by star-visit and visit-request helpers.

The recognition model and glyph keys come from the bundled `resource/model/ocr`
files and run through the project's ONNX Runtime wrapper, so callers do not
round-trip through the framework OCR or log private text.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from obsyc.agent.daily.runtime import RESOURCE
from obsyc.agent.img_types import Frame
from obsyc.agent.ort_ctypes import DmlCacheKey, _dml_enabled, create_ort_session, dml_cache_key


@lru_cache(maxsize=1)
def local_ocr_session(_selection: DmlCacheKey):
    folder = RESOURCE / "model/ocr"
    keys = [""] + (folder / "keys.txt").read_text(encoding="utf8").splitlines() + [" "]
    return create_ort_session(
        (folder / "rec.onnx").read_bytes(),
        intra_op_threads=2,
        model_id="ocr/rec",
    ), keys


def read_line_label(line: Frame, *, color: bool = False, confidence: float = .85) -> str:
    """Recognize one line locally. Coloured inventory badges use a tightly cropped BGR line."""
    try:
        model, keys = local_ocr_session(dml_cache_key(_dml_enabled()))
        if model is None:
            return ""
        width = round(line.shape[1] * 48 / line.shape[0])
        if color:
            image = cv2.resize(line, (max(24, width), 48), interpolation=cv2.INTER_CUBIC)
            blob = np.ascontiguousarray((image.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])
        else:
            image = cv2.resize(line, (width, 48))
            blob = np.zeros((1, 3, 48, max(width, 320)), np.float32)
            blob[0, :, :, :width] = image.astype(np.float32) / 127.5 - 1
        scores = model.run(blob)[0]
    except (OSError, RuntimeError, ValueError):
        return ""
    if scores.ndim != 2 or scores.shape[1] != len(keys):
        return ""
    # CTC: collapse consecutive equal classes, then remove blank tokens.
    last = 0
    chars: list[str] = []
    for row in scores:
        k = int(row.argmax())
        if k and k != last:
            if not float(row[k]) >= confidence:
                return ""
            chars.append(keys[k])
        last = k
    return "".join(chars)
