"""
Tests for tablature_generator.py

Uses synthetic audio (silence / sine) to validate the tablature generation
pipeline without real audio files or GPU hardware.  librosa pyin may find
zero voiced frames in silence, which is a valid outcome.
"""

import numpy as np
import pytest

from tablature_generator import (
    _pitch_to_fret,
    _notes_to_tab_lines,
    GUITAR_TUNING,
    GUITAR_STRING_NAMES,
    BASS_TUNING,
    BASS_STRING_NAMES,
    MAX_FRET,
    generate_tablature,
)


SR = 22050


# ---------------------------------------------------------------------------
# _pitch_to_fret
# ---------------------------------------------------------------------------


class TestPitchToFret:
    def test_open_e_string_guitar(self):
        """MIDI 40 = E2, the lowest open string on guitar."""
        result = _pitch_to_fret(40, GUITAR_TUNING)
        assert result is not None
        string_idx, fret = result
        assert fret == 0

    def test_first_fret_f_guitar(self):
        """MIDI 41 = F2, fret 1 on lowest E string."""
        result = _pitch_to_fret(41, GUITAR_TUNING)
        assert result is not None
        _, fret = result
        assert fret == 1

    def test_out_of_range_returns_none(self):
        """MIDI 0 = C-1, which cannot be played on guitar."""
        result = _pitch_to_fret(0, GUITAR_TUNING)
        assert result is None

    def test_above_max_fret_returns_none(self):
        """A pitch too high for the highest string at MAX_FRET is unreachable."""
        highest = max(GUITAR_TUNING) + MAX_FRET + 1
        result = _pitch_to_fret(highest, GUITAR_TUNING)
        assert result is None

    def test_open_e_bass(self):
        """MIDI 28 = E1, lowest open string on bass."""
        result = _pitch_to_fret(28, BASS_TUNING)
        assert result is not None
        _, fret = result
        assert fret == 0

    def test_returns_tuple_of_two_ints(self):
        result = _pitch_to_fret(60, GUITAR_TUNING)
        assert result is not None
        string_idx, fret = result
        assert isinstance(string_idx, int)
        assert isinstance(fret, int)


# ---------------------------------------------------------------------------
# _notes_to_tab_lines
# ---------------------------------------------------------------------------


class TestNotesToTabLines:
    def test_returns_list_of_strings(self):
        notes = [(0.0, 0.5, 40), (0.5, 1.0, 45)]
        lines = _notes_to_tab_lines(notes, GUITAR_TUNING, GUITAR_STRING_NAMES)
        assert isinstance(lines, list)
        assert all(isinstance(line, str) for line in lines)

    def test_empty_notes_returns_dashes(self):
        lines = _notes_to_tab_lines([], GUITAR_TUNING, GUITAR_STRING_NAMES)
        # Should still produce 6 lines (one per string) filled with dashes
        non_empty = [l for l in lines if l.strip()]
        assert len(non_empty) == len(GUITAR_TUNING)
        for line in non_empty:
            assert "-" in line

    def test_each_line_has_pipe_separator(self):
        notes = [(0.0, 0.5, 40)]
        lines = _notes_to_tab_lines(notes, GUITAR_TUNING, GUITAR_STRING_NAMES)
        non_empty = [l for l in lines if l.strip()]
        for line in non_empty:
            assert "|" in line

    def test_bass_tuning(self):
        notes = [(0.0, 0.5, 28)]
        lines = _notes_to_tab_lines(notes, BASS_TUNING, BASS_STRING_NAMES)
        non_empty = [l for l in lines if l.strip()]
        assert len(non_empty) == len(BASS_TUNING)


# ---------------------------------------------------------------------------
# generate_tablature  (integration – uses basic-pitch)
# ---------------------------------------------------------------------------


class TestGenerateTablature:
    def _silent_audio(self, duration_s: float = 2.0) -> np.ndarray:
        return np.zeros(int(SR * duration_s), dtype=np.float32)

    def test_guitar_returns_dict_with_required_keys(self):
        audio = self._silent_audio()
        result = generate_tablature(audio, SR, instrument="guitar")
        assert "tab" in result
        assert "notes" in result

    def test_bass_returns_dict_with_required_keys(self):
        audio = self._silent_audio()
        result = generate_tablature(audio, SR, instrument="bass")
        assert "tab" in result
        assert "notes" in result

    def test_unknown_instrument_returns_empty(self):
        audio = self._silent_audio()
        result = generate_tablature(audio, SR, instrument="violin")
        assert result["tab"] == ""
        assert result["notes"] == []

    def test_notes_is_list(self):
        audio = self._silent_audio()
        result = generate_tablature(audio, SR, instrument="guitar")
        assert isinstance(result["notes"], list)

    def test_tab_is_string(self):
        audio = self._silent_audio()
        result = generate_tablature(audio, SR, instrument="guitar")
        assert isinstance(result["tab"], str)
