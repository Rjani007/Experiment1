"""
Tests for key_tempo_detector.py

These tests use synthetic audio signals so they can run without real music
files and without GPU hardware.
"""

import numpy as np
import pytest

from key_tempo_detector import detect_tempo, detect_key, analyse_stem


SR = 22050  # sample rate used throughout


def _sine(freq_hz: float, duration_s: float = 4.0, sr: int = SR) -> np.ndarray:
    """Return a mono sine wave at *freq_hz*."""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    return np.sin(2 * np.pi * freq_hz * t).astype(np.float32)


def _click_track(bpm: float, duration_s: float = 8.0, sr: int = SR) -> np.ndarray:
    """Return an audio signal with sharp clicks at *bpm*."""
    audio = np.zeros(int(sr * duration_s), dtype=np.float32)
    period = sr * 60.0 / bpm
    click_len = max(1, int(sr * 0.01))
    sample = 0.0
    while sample < len(audio):
        idx = int(sample)
        audio[idx : idx + click_len] = 1.0
        sample += period
    return audio


# ---------------------------------------------------------------------------
# detect_tempo
# ---------------------------------------------------------------------------


class TestDetectTempo:
    def test_returns_float(self):
        audio = _click_track(120.0)
        bpm = detect_tempo(audio, SR)
        assert isinstance(bpm, float)

    def test_reasonable_bpm_range(self):
        """Estimated BPM should fall within a plausible range for a click track."""
        audio = _click_track(120.0)
        bpm = detect_tempo(audio, SR)
        # Allow ±50% tolerance – beat tracking on synthetic clicks can be noisy
        assert 60 <= bpm <= 240, f"BPM {bpm} out of range"

    def test_raises_on_empty_audio(self):
        with pytest.raises((ValueError, Exception)):
            detect_tempo(np.array([], dtype=np.float32), SR)

    def test_raises_on_none_audio(self):
        with pytest.raises((ValueError, Exception, TypeError)):
            detect_tempo(None, SR)  # type: ignore[arg-type]

    def test_result_is_rounded(self):
        audio = _click_track(120.0)
        bpm = detect_tempo(audio, SR)
        # Should have at most 2 decimal places
        assert round(bpm, 2) == bpm


# ---------------------------------------------------------------------------
# detect_key
# ---------------------------------------------------------------------------


class TestDetectKey:
    def test_returns_string(self):
        audio = _sine(261.63)  # C4
        key = detect_key(audio, SR)
        assert isinstance(key, str)

    def test_format_major(self):
        audio = _sine(261.63)
        key = detect_key(audio, SR)
        # Must end with "major" or "minor"
        assert key.endswith("major") or key.endswith("minor"), f"Bad key format: {key!r}"

    def test_root_is_valid_note(self):
        audio = _sine(440.0)  # A4
        key = detect_key(audio, SR)
        root = key.split()[0]
        valid_roots = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}
        assert root in valid_roots, f"Unexpected root: {root!r}"

    def test_raises_on_empty_audio(self):
        with pytest.raises((ValueError, Exception)):
            detect_key(np.array([], dtype=np.float32), SR)


# ---------------------------------------------------------------------------
# analyse_stem
# ---------------------------------------------------------------------------


class TestAnalyseStem:
    def test_returns_dict_with_required_keys(self):
        audio = _click_track(90.0)
        result = analyse_stem(audio, SR)
        assert "tempo" in result
        assert "key" in result

    def test_tempo_and_key_types(self):
        audio = _click_track(90.0)
        result = analyse_stem(audio, SR)
        assert isinstance(result["tempo"], float)
        assert isinstance(result["key"], str)
