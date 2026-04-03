# Experiment1
Just some fun stuff that I'll be working on

---

# 🎵 Song Splitter

A web application that **splits any song into its composite instrument stems**, then:

- 🥁 **Separates stems** – drums, bass, guitar, piano, vocals, and "other" using Facebook Research's [Demucs](https://github.com/facebookresearch/demucs) neural network (6-stem HTDemucs model).
- 🎸 **Generates tablature** – ASCII guitar and bass tablature from detected MIDI notes via librosa pitch detection.
- 🎼 **Detects tempo & key** – per-stem BPM and musical key (Krumhansl-Schmuckler algorithm) using [librosa](https://librosa.org).
- 💾 **Download stems** – each separated stem can be downloaded as a WAV file.

---

## Project Structure

```
.
├── app.py                      # Flask web application
├── audio_processor.py          # Orchestrates the full pipeline
├── stem_separator.py           # Demucs-based source separation
├── key_tempo_detector.py       # librosa-based tempo & key detection
├── tablature_generator.py      # ASCII tablature generation
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Test configuration
├── templates/
│   ├── index.html              # Upload page
│   └── results.html            # Results / analysis page
├── static/
│   ├── css/style.css           # Stylesheet
│   └── js/app.js               # Frontend JavaScript
└── tests/
    ├── test_app.py             # Flask route tests
    ├── test_key_tempo_detector.py
    └── test_tablature_generator.py
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU note:** Demucs runs on CPU by default; a CUDA-capable GPU will dramatically speed up stem separation.

### 2. Run the development server

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

### 3. Upload a song

- Drag-and-drop (or browse for) a WAV, MP3, FLAC, OGG, AIFF, or M4A file (max 200 MB).
- Click **▶ Analyse Song**.
- Wait for processing to complete (the results page polls for progress automatically).

---

## How It Works

### Stem Separation (`stem_separator.py`)

Uses the `htdemucs_6s` model (6 stems: drums, bass, guitar, piano, vocals, other). Falls back to the standard 4-stem `htdemucs` model if the 6-stem model is unavailable.

### Tempo Detection (`key_tempo_detector.py`)

Uses `librosa.beat.beat_track` on the downsampled (22 050 Hz) mono stem audio.

### Key Detection (`key_tempo_detector.py`)

Computes a chromagram with `librosa.feature.chroma_cqt`, averages it to a 12-element chroma vector, then scores each of the 24 possible keys (12 major + 12 minor) using the **Krumhansl-Schmuckler** key profiles via Pearson correlation.

### Tablature Generation (`tablature_generator.py`)

1. Detects note onsets with `librosa.onset.onset_detect`.
2. Estimates pitch per segment with `librosa.pyin` (probabilistic YIN).
3. Converts Hz → MIDI pitch number.
4. Maps each MIDI pitch to the most playable fret position on the instrument's tuning (guitar or bass).
5. Renders an ASCII grid aligned to beats.

---

## Running Tests

```bash
pytest
```

All 39 tests should pass.

---

## Dependencies

| Package | Purpose |
|---|---|
| Flask | Web framework |
| librosa | Audio analysis (tempo, key, pitch, onsets) |
| demucs | Neural network source separation |
| soundfile | Audio I/O |
| pretty_midi | MIDI utilities |
| torch / torchaudio | Demucs model inference |
| numpy / scipy | Numerical processing |
