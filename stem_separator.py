"""
Stem separator module.

Uses Facebook Research's Demucs model to separate an audio file into
individual instrument stems.  The 6-stem HTDemucs model (htdemucs_6s)
is used when available; it separates into:

    drums, bass, guitar, piano, vocals, other

Falls back to the standard 4-stem model (htdemucs) on failure, which
separates into:

    drums, bass, vocals, other
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import soundfile as sf

# Lazy imports for demucs internals (avoid import overhead when not needed)
_demucs_available: bool | None = None


def _check_demucs() -> bool:
    global _demucs_available
    if _demucs_available is None:
        try:
            import demucs  # noqa: F401
            _demucs_available = True
        except ImportError:
            _demucs_available = False
    return _demucs_available


def separate_stems(audio_path: str, model_name: str = "htdemucs_6s") -> dict[str, np.ndarray]:
    """Separate *audio_path* into instrument stems.

    Parameters
    ----------
    audio_path:
        Path to the input audio file (WAV, MP3, FLAC, etc.).
    model_name:
        Demucs model to use.  Defaults to ``"htdemucs_6s"`` (6 stems).

    Returns
    -------
    dict
        Mapping of stem name → mono NumPy float32 array at 44 100 Hz.
        Keys depend on the model used (e.g. ``"drums"``, ``"bass"``,
        ``"guitar"``, ``"piano"``, ``"vocals"``, ``"other"``).

    Raises
    ------
    RuntimeError
        If demucs is not installed or separation fails.
    """
    if not _check_demucs():
        raise RuntimeError(
            "demucs is not installed. Install it with: pip install demucs"
        )

    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio

    # Load the model
    try:
        model = get_model(model_name)
    except Exception:
        # Fall back to 4-stem model
        model_name = "htdemucs"
        model = get_model(model_name)

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Load audio with torchaudio so we get a tensor directly
    waveform, original_sr = torchaudio.load(audio_path)

    # Resample to the model's expected sample rate
    target_sr = model.samplerate
    if original_sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=original_sr, new_freq=target_sr
        )
        waveform = resampler(waveform)

    # Ensure stereo (2 channels)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2, :]

    # Add batch dimension: (1, channels, samples)
    mix = waveform.unsqueeze(0).to(device)

    with torch.no_grad():
        sources = apply_model(model, mix, device=device)[0]  # (sources, channels, samples)

    stems: dict[str, np.ndarray] = {}
    for idx, name in enumerate(model.sources):
        stem_tensor = sources[idx]  # (channels, samples)
        # Convert to mono by averaging channels
        mono = stem_tensor.mean(dim=0).cpu().numpy().astype(np.float32)
        stems[name] = mono

    return stems


def separate_stems_to_files(
    audio_path: str,
    output_dir: str,
    model_name: str = "htdemucs_6s",
) -> dict[str, str]:
    """Separate *audio_path* and write each stem to *output_dir* as WAV.

    Parameters
    ----------
    audio_path:
        Path to the input audio file.
    output_dir:
        Directory where stem WAV files will be written.
    model_name:
        Demucs model to use.

    Returns
    -------
    dict
        Mapping of stem name → absolute path to the written WAV file.
    """
    from demucs.pretrained import get_model

    stems = separate_stems(audio_path, model_name)

    # Determine the model's sample rate for writing files
    try:
        model = get_model(model_name)
        sr = model.samplerate
    except Exception:
        sr = 44100

    os.makedirs(output_dir, exist_ok=True)
    paths: dict[str, str] = {}

    for name, audio in stems.items():
        out_path = os.path.join(output_dir, f"{name}.wav")
        sf.write(out_path, audio, sr)
        paths[name] = os.path.abspath(out_path)

    return paths
