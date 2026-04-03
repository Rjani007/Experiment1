/* =========================================================
   Song Splitter – Frontend JavaScript
   ========================================================= */

// ── Upload page: drag-and-drop + file picker ────────────────────────────────

(function setupUploadPage() {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const fileNameEl = document.getElementById('file-name');
  const submitBtn = document.getElementById('submit-btn');

  if (!dropZone) return; // not on the upload page

  function setFile(file) {
    if (!file) return;
    fileNameEl.textContent = file.name;
    submitBtn.disabled = false;
    // Transfer the file to the hidden input via DataTransfer
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
  }

  // Click on the label already opens the file picker via the hidden input.
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  dropZone.addEventListener('click', (e) => {
    // Avoid double-open when the user clicks the <label>
    if (e.target.tagName !== 'LABEL') fileInput.click();
  });

  // Keyboard accessibility: trigger file picker on Enter / Space
  dropZone.setAttribute('tabindex', '0');
  dropZone.setAttribute('role', 'button');
  dropZone.setAttribute('aria-label', 'Drop audio file here or press Enter to browse');
  dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });

  ['dragleave', 'dragend'].forEach(evt =>
    dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'))
  );

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });
})();


// ── Results page: polling + dynamic rendering ───────────────────────────────

(function setupResultsPage() {
  if (typeof JOB_ID === 'undefined') return; // not on the results page

  const processingView = document.getElementById('processing-view');
  const errorView = document.getElementById('error-view');
  const resultsView = document.getElementById('results-view');
  const processingStatus = document.getElementById('processing-status');
  const errorMessage = document.getElementById('error-message');
  const stemsContainer = document.getElementById('stems-container');

  // Stem display metadata
  const STEM_META = {
    drums:  { icon: '🥁', label: 'Drums' },
    bass:   { icon: '🎸', label: 'Bass' },
    guitar: { icon: '🎸', label: 'Guitar' },
    piano:  { icon: '🎹', label: 'Piano' },
    vocals: { icon: '🎤', label: 'Vocals' },
    other:  { icon: '🎻', label: 'Other' },
  };

  function showProcessing() {
    processingView.style.display = '';
    errorView.style.display = 'none';
    resultsView.style.display = 'none';
  }

  function showError(msg) {
    processingView.style.display = 'none';
    errorView.style.display = '';
    resultsView.style.display = 'none';
    errorMessage.textContent = msg;
  }

  function buildStemCard(stemName, data) {
    const tmpl = document.getElementById('stem-card-template');
    const card = tmpl.content.cloneNode(true);

    const meta = STEM_META[stemName] || { icon: '🎵', label: stemName };
    card.querySelector('.stem-icon').textContent = meta.icon;
    card.querySelector('.stem-name').textContent = meta.label;
    card.querySelector('.stem-badge').textContent = stemName;
    card.querySelector('.tempo-value').textContent = `${data.tempo} BPM`;
    card.querySelector('.key-value').textContent = data.key;
    card.querySelector('.notes-count').textContent =
      data.notes_count != null ? data.notes_count : '—';

    if (data.has_tab && data.tab) {
      const tabSection = card.querySelector('.tab-section');
      tabSection.style.display = '';
      card.querySelector('.tab-pre').textContent = data.tab;
    }

    const downloadBtn = card.querySelector('.download-btn');
    downloadBtn.href = `/download/${JOB_ID}/${encodeURIComponent(stemName)}`;
    downloadBtn.setAttribute('download', `${stemName}.wav`);

    return card;
  }

  function showResults(data) {
    processingView.style.display = 'none';
    errorView.style.display = 'none';
    resultsView.style.display = '';

    stemsContainer.innerHTML = '';

    // Preferred display order
    const ORDER = ['vocals', 'guitar', 'bass', 'drums', 'piano', 'other'];
    const stemNames = [
      ...ORDER.filter(n => data.stems[n]),
      ...Object.keys(data.stems).filter(n => !ORDER.includes(n)),
    ];

    for (const stemName of stemNames) {
      stemsContainer.appendChild(buildStemCard(stemName, data.stems[stemName]));
    }
  }

  let pollInterval = null;

  function poll() {
    fetch(`/status/${JOB_ID}`)
      .then(r => r.json())
      .then(data => {
        if (data.status === 'done') {
          clearInterval(pollInterval);
          showResults(data);
        } else if (data.status === 'error') {
          clearInterval(pollInterval);
          showError(data.error || 'An unknown error occurred.');
        } else {
          // still queued / processing
          const statusText =
            data.status === 'queued' ? 'Waiting to start…' : 'Processing your song…';
          processingStatus.textContent = statusText;
        }
      })
      .catch(() => {
        // network hiccup – keep polling
      });
  }

  // Start with the known initial status from the server-rendered page
  if (INITIAL_STATUS === 'done') {
    poll(); // fetch results immediately
  } else if (INITIAL_STATUS === 'error') {
    fetch(`/status/${JOB_ID}`)
      .then(r => r.json())
      .then(data => showError(data.error || 'An unknown error occurred.'));
  } else {
    showProcessing();
    pollInterval = setInterval(poll, 3000);
    poll(); // immediate first check
  }
})();
