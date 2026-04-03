"""
Key and tempo detection module.

Uses librosa to analyse an audio file or numpy array and return:
  - estimated tempo (BPM)
  - estimated musical key (e.g. "C major", "A minor")
"""

from __future__ import annotations

import numpy as np
import librosa


# Chromatic scale note names (starting at C)
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles for major and minor keys.
# Each array has 12 values corresponding to pitch classes C … B.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


def detect_tempo(audio: np.ndarray, sr: int = 22050) -> float:
    """Return the estimated tempo (BPM) for *audio*.

    Parameters
    ----------
    audio:
        Mono audio signal as a 1-D NumPy float array.
    sr:
        Sample rate of *audio*.

    Returns
    -------
    float
        Beats-per-minute estimate (rounded to two decimal places).
    """
    if audio is None or len(audio) == 0:
        raise ValueError("audio must be a non-empty array")

    # librosa.beat.beat_track returns (tempo, beat_frames)
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    # tempo may be returned as a 1-element array in newer librosa versions
    bpm = float(np.atleast_1d(tempo)[0])
    return round(bpm, 2)


def detect_key(audio: np.ndarray, sr: int = 22050) -> str:
    """Return the estimated musical key for *audio* (e.g. "C major").

    Uses the Krumhansl-Schmuckler algorithm on chromagram energy.

    Parameters
    ----------
    audio:
        Mono audio signal as a 1-D NumPy float array.
    sr:
        Sample rate of *audio*.

    Returns
    -------
    str
        Key name in the format "<root> major" or "<root> minor".
    """
    if audio is None or len(audio) == 0:
        raise ValueError("audio must be a non-empty array")

    # Compute the chromagram and collapse to a single 12-element chroma vector
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)  # shape: (12,)

    best_score = -np.inf
    best_key = "C major"

    for root in range(12):
        # Rotate the chroma vector so that *root* aligns with the profile start
        rotated = np.roll(chroma_mean, -root)

        major_score = float(np.corrcoef(rotated, _MAJOR_PROFILE)[0, 1])
        minor_score = float(np.corrcoef(rotated, _MINOR_PROFILE)[0, 1])

        if major_score > best_score:
            best_score = major_score
            best_key = f"{_NOTE_NAMES[root]} major"

        if minor_score > best_score:
            best_score = minor_score
            best_key = f"{_NOTE_NAMES[root]} minor"

    return best_key


def analyse_stem(audio: np.ndarray, sr: int = 22050) -> dict:
    """Return a dict with ``tempo`` and ``key`` for the given stem audio.

    Parameters
    ----------
    audio:
        Mono audio signal.
    sr:
        Sample rate.

    Returns
    -------
    dict
        ``{"tempo": float, "key": str}``
    """
    return {
        "tempo": detect_tempo(audio, sr),
        "key": detect_key(audio, sr),
    }
