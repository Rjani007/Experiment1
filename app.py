"""
Flask web application for the Song Splitter tool.

Routes
------
GET  /          – Upload page
POST /upload    – Accept uploaded file, run analysis, redirect to results
GET  /results/<job_id>  – Show per-stem analysis for a completed job
GET  /download/<job_id>/<stem>  – Download a separated stem WAV
GET  /status/<job_id>   – JSON status endpoint (for polling)
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from audio_processor import process_audio

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "aiff", "m4a"}
MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory job store: job_id → {"status": str, "result": dict | None, "error": str | None}
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _run_job(job_id: str, audio_path: str, output_dir: str) -> None:
    """Background thread target that runs the audio processing pipeline."""
    with _jobs_lock:
        _jobs[job_id]["status"] = "processing"

    try:
        result = process_audio(audio_path, output_dir)
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = result
    except Exception as exc:  # pylint: disable=broad-except
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    """Render the upload page."""
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Handle file upload and start the processing job."""
    if "file" not in request.files:
        flash("No file part in the request.", "danger")
        return redirect(url_for("index"))

    uploaded_file = request.files["file"]

    if uploaded_file.filename == "":
        flash("No file selected.", "danger")
        return redirect(url_for("index"))

    if not _allowed_file(uploaded_file.filename):
        flash(
            f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
            "danger",
        )
        return redirect(url_for("index"))

    job_id = str(uuid.uuid4())
    job_upload_dir = UPLOAD_DIR / job_id
    job_output_dir = OUTPUT_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    job_output_dir.mkdir(parents=True, exist_ok=True)

    # Save upload using a sanitized filename to prevent path traversal
    ext = uploaded_file.filename.rsplit(".", 1)[-1].lower()
    safe_filename = f"upload.{ext}"
    audio_path = str(job_upload_dir / safe_filename)
    uploaded_file.save(audio_path)

    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "result": None, "error": None}

    thread = threading.Thread(
        target=_run_job, args=(job_id, audio_path, str(job_output_dir)), daemon=True
    )
    thread.start()

    return redirect(url_for("results", job_id=job_id))


@app.route("/results/<job_id>")
def results(job_id: str):
    """Render the results page (polls until the job is done)."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        flash("Job not found.", "danger")
        return redirect(url_for("index"))

    return render_template("results.html", job_id=job_id, job=job)


@app.route("/status/<job_id>")
def status(job_id: str):
    """Return JSON status for a job (used by the frontend polling loop)."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        return jsonify({"status": "not_found"}), 404

    payload = {"status": job["status"]}

    if job["status"] == "done":
        # Build a JSON-serialisable summary; exclude large audio paths from payload
        stems_summary: dict = {}
        for stem_name, stem_data in job["result"]["stems"].items():
            stems_summary[stem_name] = {
                "tempo": stem_data["tempo"],
                "key": stem_data["key"],
                "has_tab": bool(stem_data.get("tab")),
                "tab": stem_data.get("tab", ""),
                "notes_count": len(stem_data.get("notes", [])),
            }
        payload["stems"] = stems_summary

    elif job["status"] == "error":
        payload["error"] = job.get("error", "Unknown error")

    return jsonify(payload)


@app.route("/download/<job_id>/<stem_name>")
def download_stem(job_id: str, stem_name: str):
    """Stream the separated stem WAV file to the client."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None or job["status"] != "done":
        return jsonify({"error": "Job not ready"}), 404

    stem_data = job["result"]["stems"].get(stem_name)
    if stem_data is None:
        return jsonify({"error": "Stem not found"}), 404

    audio_path = stem_data.get("audio_path", "")
    if not os.path.exists(audio_path):
        return jsonify({"error": "Audio file not found"}), 404

    return send_file(
        audio_path,
        as_attachment=True,
        download_name=f"{stem_name}.wav",
        mimetype="audio/wav",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode, host="0.0.0.0", port=5000)
