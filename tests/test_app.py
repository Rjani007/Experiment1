"""
Tests for the Flask application (app.py).

Uses Flask's built-in test client.  These tests do NOT invoke the real
processing pipeline – they just verify routing, form validation, and the
status endpoint.
"""

import json
import io
import pytest

# Patch the heavy processing function before importing the app
import unittest.mock as mock

# We patch audio_processor.process_audio so tests don't need demucs/librosa
with mock.patch("audio_processor.process_audio"):
    from app import app as flask_app, _jobs, _jobs_lock


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = False
    with flask_app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# Index page
# ---------------------------------------------------------------------------

class TestIndex:
    def test_get_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_contains_upload_form(self, client):
        resp = client.get("/")
        assert b"upload" in resp.data.lower()


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

class TestUpload:
    def test_no_file_redirects_to_index(self, client):
        resp = client.post("/upload", data={})
        assert resp.status_code in (302, 303)
        assert "/" in resp.headers.get("Location", "/")

    def test_empty_filename_redirects(self, client):
        data = {"file": (io.BytesIO(b""), "")}
        resp = client.post("/upload", data=data, content_type="multipart/form-data")
        assert resp.status_code in (302, 303)

    def test_unsupported_extension_redirects(self, client):
        data = {"file": (io.BytesIO(b"data"), "song.txt")}
        resp = client.post("/upload", data=data, content_type="multipart/form-data")
        assert resp.status_code in (302, 303)

    def test_valid_file_creates_job_and_redirects(self, client):
        data = {"file": (io.BytesIO(b"\x00" * 100), "song.wav")}
        resp = client.post("/upload", data=data, content_type="multipart/form-data")
        assert resp.status_code in (302, 303)
        location = resp.headers.get("Location", "")
        assert "/results/" in location


# ---------------------------------------------------------------------------
# Status endpoint
# ---------------------------------------------------------------------------

class TestStatus:
    def _inject_job(self, job_id: str, status: str, result=None, error=None):
        with _jobs_lock:
            _jobs[job_id] = {"status": status, "result": result, "error": error}

    def test_not_found_returns_404(self, client):
        resp = client.get("/status/nonexistent-job-id")
        assert resp.status_code == 404

    def test_queued_job_returns_status(self, client):
        self._inject_job("test-queued", "queued")
        resp = client.get("/status/test-queued")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "queued"

    def test_processing_job_returns_status(self, client):
        self._inject_job("test-proc", "processing")
        resp = client.get("/status/test-proc")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "processing"

    def test_error_job_returns_error_field(self, client):
        self._inject_job("test-err", "error", error="Something went wrong")
        resp = client.get("/status/test-err")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "error"
        assert "Something went wrong" in data.get("error", "")

    def test_done_job_returns_stems(self, client):
        fake_result = {
            "stems": {
                "drums": {"tempo": 120.0, "key": "C major", "tab": "", "notes": [], "audio_path": "/tmp/drums.wav"},
                "bass":  {"tempo": 120.0, "key": "A minor", "tab": "E|--0--|", "notes": [{"pitch": 40, "start": 0.0, "end": 0.5, "velocity": 80}], "audio_path": "/tmp/bass.wav"},
            }
        }
        self._inject_job("test-done", "done", result=fake_result)
        resp = client.get("/status/test-done")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "done"
        assert "stems" in data
        assert "drums" in data["stems"]
        assert "bass" in data["stems"]
        assert data["stems"]["bass"]["has_tab"] is True


# ---------------------------------------------------------------------------
# Results page
# ---------------------------------------------------------------------------

class TestResultsPage:
    def test_unknown_job_redirects(self, client):
        resp = client.get("/results/unknown-job-id")
        assert resp.status_code in (302, 303)

    def test_known_job_returns_200(self, client):
        with _jobs_lock:
            _jobs["page-test"] = {"status": "processing", "result": None, "error": None}
        resp = client.get("/results/page-test")
        assert resp.status_code == 200
