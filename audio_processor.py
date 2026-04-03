"""
Audio processor module.

Orchestrates the full pipeline:
  1. Stem separation via Demucs
  2. Per-stem tempo + key detection via librosa
  3. Per-stem tablature generation via basic-pitch (guitar & bass only)
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import librosa

from key_tempo_detector import analyse_stem
from tablature_generator import generate_tablature


# Stems for which we attempt tablature generation
TABBED_STEMS = {"guitar", "bass"}

# Sample rate used for librosa analysis (down-sampled for speed)
ANALYSIS_SR = 22050


def _load_stem_audio(stem_path: str, sr: int = ANALYSIS_SR) -> np.ndarray:
    """Load a stem WAV file as a mono float32 array at *sr* Hz."""
    audio, _ = librosa.load(stem_path, sr=sr, mono=True)
    return audio


def process_audio(
    audio_path: str,
    output_dir: str,
    model_name: str = "htdemucs_6s",
) -> dict[str, Any]:
    """Run the full pipeline on *audio_path*.

    Parameters
    ----------
    audio_path:
        Path to the uploaded audio file.
    output_dir:
        Directory where intermediate stem files will be stored.
    model_name:
        Demucs model for source separation.

    Returns
    -------
    dict
        ``{
            "stems": {
                "<stem_name>": {
                    "audio_path": str,
                    "tempo": float,
                    "key": str,
                    "tab": str,          # only for guitar / bass
                    "notes": list,       # only for guitar / bass
                }
            }
        }``
    """
    from stem_separator import separate_stems_to_files

    # Step 1: separate into stems
    stem_paths = separate_stems_to_files(audio_path, output_dir, model_name)

    results: dict[str, Any] = {"stems": {}}

    for stem_name, stem_path in stem_paths.items():
        # Step 2: load mono audio for analysis
        audio = _load_stem_audio(stem_path, sr=ANALYSIS_SR)

        # Step 3: detect tempo and key
        analysis = analyse_stem(audio, sr=ANALYSIS_SR)

        stem_result: dict[str, Any] = {
            "audio_path": stem_path,
            "tempo": analysis["tempo"],
            "key": analysis["key"],
        }

        # Step 4: generate tablature for guitar and bass
        if stem_name in TABBED_STEMS:
            # basic-pitch works better at 22050 Hz
            tab_result = generate_tablature(
                audio,
                sr=ANALYSIS_SR,
                instrument=stem_name,
                tempo_bpm=analysis["tempo"],
            )
            stem_result["tab"] = tab_result["tab"]
            stem_result["notes"] = tab_result["notes"]
        else:
            stem_result["tab"] = ""
            stem_result["notes"] = []

        results["stems"][stem_name] = stem_result

    return results
