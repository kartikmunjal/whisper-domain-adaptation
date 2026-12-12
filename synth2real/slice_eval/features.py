"""Acoustic descriptors used for slicing.

``silence_fraction`` and ``heuristic_snr_db`` follow the definitions locked in
the parent repository (REAL_FINANCIAL_AUDIO_PLAN.md, Amendments 1 and 2):

* frames: 25 ms window, 10 ms hop, RMS in dBFS;
* silence_fraction: share of frames more than 40 dB below the loudest frame;
* heuristic_snr_db: among "active" frames (>= -80 dBFS and within 50 dB of the
  peak), the 90th minus 10th percentile level; None with fewer than 2 such frames.

``speaking_rate_wps`` is reference words per second of clip duration, so it
includes pauses; it is a property of the clip's reference text and timing, not
of any model output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
FRAME, HOP = 400, 160


def frame_levels_db(audio: np.ndarray) -> np.ndarray:
    if len(audio) < FRAME:
        audio = np.pad(audio, (0, FRAME - len(audio)))
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(audio[idx].astype(np.float64) ** 2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-8))


def descriptors_from_audio(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    levels = frame_levels_db(audio)
    peak = float(levels.max())
    active = levels[(levels >= -80.0) & (levels >= peak - 50.0)]
    return {
        "duration_seconds": len(audio) / sample_rate,
        "silence_fraction": float(np.mean(levels < peak - 40.0)),
        "heuristic_snr_db": (float(np.percentile(active, 90) - np.percentile(active, 10))
                             if len(active) >= 2 else None),
    }


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    import librosa
    audio, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    return audio


def descriptors_from_file(path: str | Path) -> dict:
    return descriptors_from_audio(load_audio(path))
