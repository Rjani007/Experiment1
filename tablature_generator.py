"""
Tablature generator module.

Converts an audio signal to ASCII guitar/bass tablature by:
  1. Running librosa pitch and onset detection to obtain MIDI note events.
  2. Mapping pitches to fret positions on a standard guitar or bass tuning.
  3. Formatting the result as ASCII tab strings.
"""

from __future__ import annotations

import numpy as np
import librosa

# ---------------------------------------------------------------------------
# Tuning definitions (MIDI note numbers, low → high string)
# ---------------------------------------------------------------------------

# Standard guitar tuning: E2 A2 D3 G3 B3 E4
GUITAR_TUNING = [40, 45, 50, 55, 59, 64]
GUITAR_STRING_NAMES = ["E", "A", "D", "G", "B", "e"]

# Standard bass tuning: E1 A1 D2 G2
BASS_TUNING = [28, 33, 38, 43]
BASS_STRING_NAMES = ["E", "A", "D", "G"]

MAX_FRET = 22  # maximum fret number considered


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pitch_to_fret(midi_pitch: int, tuning: list[int]) -> tuple[int, int] | None:
    """Return the (string_index, fret) closest to the open string position.

    Prefers lower strings (higher index in *tuning*) and lower fret numbers.
    Returns *None* if the pitch cannot be played within *MAX_FRET*.
    """
    best: tuple[int, int] | None = None
    best_score = float("inf")

    for string_idx, open_note in enumerate(tuning):
        fret = midi_pitch - open_note
        if 0 <= fret <= MAX_FRET:
            # Prefer lower frets (easier to play) and prefer lower strings
            score = fret + (len(tuning) - string_idx) * 0.1
            if score < best_score:
                best_score = score
                best = (string_idx, fret)

    return best


def _notes_to_tab_lines(
    notes: list[tuple[float, float, int]],
    tuning: list[int],
    string_names: list[str],
    bars_per_line: int = 4,
    beats_per_bar: int = 4,
    tempo_bpm: float = 120.0,
) -> list[str]:
    """Convert a list of (start_time, end_time, midi_pitch) notes to ASCII tab.

    Parameters
    ----------
    notes:
        List of ``(start_seconds, end_seconds, midi_pitch)`` tuples.
    tuning:
        Open-string MIDI pitches, low to high.
    string_names:
        Display name for each string (same order as *tuning*).
    bars_per_line:
        How many bars to print on each tab line.
    beats_per_bar:
        Time signature numerator (default 4/4).
    tempo_bpm:
        Tempo used to convert seconds → beat positions.

    Returns
    -------
    list[str]
        Lines of ASCII tablature ready for display/print.
    """
    if not notes:
        return [f"{name}|" + "-" * 40 + "|" for name in reversed(string_names)]

    seconds_per_beat = 60.0 / tempo_bpm
    seconds_per_bar = seconds_per_beat * beats_per_bar
    cols_per_beat = 4  # resolution within a beat
    cols_per_bar = cols_per_beat * beats_per_bar

    # Find total number of bars
    max_time = max(end for _, end, _ in notes)
    total_bars = max(1, int(np.ceil(max_time / seconds_per_bar)))

    # Grid: num_strings × total_cols, filled with '-'
    n_strings = len(tuning)
    total_cols = total_bars * cols_per_bar
    grid = [["-"] * total_cols for _ in range(n_strings)]

    for start, _end, pitch in notes:
        placement = _pitch_to_fret(pitch, tuning)
        if placement is None:
            continue
        string_idx, fret = placement
        col = int(round(start / seconds_per_beat * cols_per_beat))
        col = min(col, total_cols - 1)
        fret_str = str(fret)
        for i, ch in enumerate(fret_str):
            if col + i < total_cols:
                grid[string_idx][col + i] = ch

    # Render into text lines (highest string first)
    output_lines: list[str] = []
    cols_per_line = bars_per_line * cols_per_bar

    for line_start in range(0, total_cols, cols_per_line):
        line_end = min(line_start + cols_per_line, total_cols)
        for string_idx in reversed(range(n_strings)):
            name = string_names[string_idx]
            segment = "".join(grid[string_idx][line_start:line_end])
            output_lines.append(f"{name}|{segment}|")
        output_lines.append("")  # blank line between tab sections

    return output_lines


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_tablature(
    audio: np.ndarray,
    sr: int,
    instrument: str = "guitar",
    tempo_bpm: float = 120.0,
) -> dict:
    """Generate ASCII tablature from *audio* using librosa pitch detection.

    Parameters
    ----------
    audio:
        Mono or stereo audio signal as a NumPy float array.
    sr:
        Sample rate of *audio*.
    instrument:
        One of ``"guitar"``, ``"bass"``.  Any other value returns an empty result.
    tempo_bpm:
        Tempo used for beat-aligned formatting.

    Returns
    -------
    dict
        ``{"tab": str, "notes": list}``  where *tab* is the full ASCII
        tablature as a single string and *notes* is a list of
        ``{"pitch": int, "start": float, "end": float, "velocity": int}`` dicts.
    """
    if instrument not in ("guitar", "bass"):
        return {"tab": "", "notes": []}

    # Work on a mono signal — audio may be (samples,) or (channels, samples) or (samples, channels)
    if audio.ndim == 1:
        mono = audio
    elif audio.shape[0] <= 8:
        # (channels, samples) layout – average over axis 0
        mono = np.mean(audio, axis=0)
    else:
        # (samples, channels) layout – average over axis 1
        mono = np.mean(audio, axis=1)

    # Detect note onsets
    onset_frames = librosa.onset.onset_detect(y=mono, sr=sr, units="frames")
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)

    # Use pyin for fundamental frequency estimation (monophonic)
    f0, voiced_flag, _ = librosa.pyin(
        mono,
        fmin=librosa.note_to_hz("C1"),
        fmax=librosa.note_to_hz("C8"),
        sr=sr,
    )

    frame_times = librosa.times_like(f0, sr=sr)

    # Build note events: for each onset, find the median pitch in the next segment
    notes: list[tuple[float, float, int]] = []
    note_dicts: list[dict] = []

    for i, onset_t in enumerate(onset_times):
        next_onset_t = onset_times[i + 1] if i + 1 < len(onset_times) else onset_t + 0.5
        duration = max(0.1, next_onset_t - onset_t)

        # Find all f0 frames within this onset window
        mask = (frame_times >= onset_t) & (frame_times < next_onset_t)
        voiced_mask = mask & voiced_flag

        if not np.any(voiced_mask):
            continue

        median_f0 = float(np.nanmedian(f0[voiced_mask]))
        if not np.isfinite(median_f0) or median_f0 <= 0:
            continue

        midi_pitch = int(round(librosa.hz_to_midi(median_f0)))
        end_t = onset_t + duration

        notes.append((onset_t, end_t, midi_pitch))
        note_dicts.append(
            {
                "pitch": midi_pitch,
                "start": round(onset_t, 3),
                "end": round(end_t, 3),
                "velocity": 80,
            }
        )

    if instrument == "guitar":
        tuning = GUITAR_TUNING
        string_names = GUITAR_STRING_NAMES
    else:
        tuning = BASS_TUNING
        string_names = BASS_STRING_NAMES

    tab_lines = _notes_to_tab_lines(
        notes, tuning, string_names, tempo_bpm=tempo_bpm
    )
    tab_str = "\n".join(tab_lines)

    return {"tab": tab_str, "notes": note_dicts}
