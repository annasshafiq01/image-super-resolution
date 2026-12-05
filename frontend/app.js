(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const els = {
    status: $("serverStatus"), alert: $("alert"), alertText: $("alertText"), alertClose: $("alertClose"),
    dropzone: $("dropzone"), fileInput: $("fileInput"), limits: $("limits"),
    previewPanel: $("previewPanel"), previewImg: $("previewImg"),
    fileName: $("fileName"), fileInfo: $("fileInfo"), scaleOptions: $("scaleOptions"),
    modeOptions: $("modeOptions"), modeHint: $("modeHint"),
    enhanceBtn: $("enhanceBtn"), resetBtn: $("resetBtn"), busyNote: $("busyNote"),
    resultCard: $("resultCard"), compare: $("compare"), beforeImg: $("beforeImg"), afterImg: $("afterImg"),
    pixelToggle: $("pixelToggle"), downloadBtn: $("downloadBtn"),
    statOriginal: $("statOriginal"), statEnhanced: $("statEnhanced"),
    statTime: $("statTime"), statMeta: $("statMeta"),
  };

  const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];
  const ALLOWED_EXT = /\.(png|jpe?g|webp|bmp)$/i;

  const state = {
    file: null,
    previewUrl: null,
    resultUrl: null,
    width: 0,
    height: 0,
    limits: { maxSide: 800, maxMb: 10, scales: [], modes: {} },
  };

  /* ---------- messages ---------- */
  function showError(message) {
    els.alertText.textContent = message;
    els.alert.hidden = false;
  }
  function clearError() {
    els.alert.hidden = true;
    els.alertText.textContent = "";
  }
  els.alertClose.addEventListener("click", clearError);

  function formatBytes(n) {
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + " KB";
    return (n / (1024 * 1024)).toFixed(1) + " MB";
  }

  /* ---------- server info ---------- */
  const MODE_INFO = {
    standard: { label: "Standard", hint: "Best for clean images." },
    robust: { label: "Robust", hint: "Better for noisy, compressed or blocky images. Slightly less sharp on clean ones." },
  };

  function selectedMode() {
    return (document.querySelector('input[name="mode"]:checked') || {}).value;
  }
  function selectedScale() {
    return (document.querySelector('input[name="scale"]:checked') || {}).value;
  }

  function renderScales(available, preferred) {
    const pick = available.includes(preferred) ? preferred : available[0];
    let html = "";
    [2, 4].forEach((s) => {
      const ok = available.includes(s);
      html += `<input type="radio" name="scale" id="scale${s}" value="${s}" ${ok ? "" : "disabled"} ${s === pick ? "checked" : ""}>` +
              `<label for="scale${s}" title="${ok ? "" : "No model trained for this factor in this mode"}">${s}x${ok ? "" : " (n/a)"}</label>`;
    });
    els.scaleOptions.innerHTML = html;
  }

  function onModeChange() {
    const mode = selectedMode();
    els.modeHint.textContent = mode && MODE_INFO[mode] ? MODE_INFO[mode].hint : "";
    renderScales(state.limits.modes[mode] || [], Number(selectedScale()));
  }

  function renderModes() {
    const names = Object.keys(state.limits.modes);
    els.modeOptions.innerHTML = names.map((m, i) =>
      `<input type="radio" name="mode" id="mode_${m}" value="${m}" ${i === 0 ? "checked" : ""}>` +
      `<label for="mode_${m}">${MODE_INFO[m] ? MODE_INFO[m].label : m}</label>`).join("");
    els.modeOptions.querySelectorAll('input[name="mode"]').forEach((input) =>
      input.addEventListener("change", onModeChange));
    onModeChange();
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("bad status");
      const h = await res.json();
      state.limits = { maxSide: h.max_input_side, maxMb: h.max_upload_mb,
                       scales: h.available_scales, modes: h.available };
      renderModes();
      els.limits.textContent =
        `PNG, JPEG, WEBP or BMP. Up to ${h.max_upload_mb} MB, longest side at most ${h.max_input_side}px.`;
      if (h.available_scales.length === 0) {
        els.status.textContent = "No model loaded";
        els.status.className = "pill bad";
        showError("The server has no trained model. Put best.pth in checkpoints/srnet_x2/ and restart it.");
      } else {
        const summary = Object.entries(h.available)
          .map(([m, s]) => `${m} ${s.map((x) => x + "x").join("/")}`).join(", ");
        els.status.textContent = `Ready: ${summary} on ${h.device}`;
        els.status.className = "pill ok";
      }
    } catch (err) {
      els.status.textContent = "Server unreachable";
      els.status.className = "pill bad";
      state.limits.modes = {};
      renderModes();
      showError("Cannot reach the server. Make sure uvicorn is running, then reload this page.");
    }
  }

  /* ---------- choosing a file ---------- */
  function releaseUrl(url) { if (url) URL.revokeObjectURL(url); }

  function resetAll() {
    releaseUrl(state.previewUrl);
    releaseUrl(state.resultUrl);
    state.file = null; state.previewUrl = null; state.resultUrl = null;
    els.fileInput.value = "";
    els.previewPanel.hidden = true;
    els.resultCard.hidden = true;
    els.dropzone.hidden = false;
    setBusy(false);
  }

  function handleFile(file) {
    clearError();
    if (!file) return;

    const typeOk = ALLOWED_TYPES.includes(file.type) || ALLOWED_EXT.test(file.name);
    if (!typeOk) {
      showError("This file is not a supported image. Use PNG, JPEG, WEBP or BMP.");
      return;
    }
    if (file.size > state.limits.maxMb * 1024 * 1024) {
      showError(`The file is ${formatBytes(file.size)}. The limit is ${state.limits.maxMb} MB.`);
      return;
    }

    const url = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      if (Math.max(probe.naturalWidth, probe.naturalHeight) > state.limits.maxSide) {
        URL.revokeObjectURL(url);
        showError(`This image is ${probe.naturalWidth}x${probe.naturalHeight}. ` +
                  `The longest side must be at most ${state.limits.maxSide}px. Please resize it first.`);
        return;
      }
      releaseUrl(state.previewUrl);
      releaseUrl(state.resultUrl);
      state.resultUrl = null;
      state.file = file;
      state.previewUrl = url;
      state.width = probe.naturalWidth;
      state.height = probe.naturalHeight;

      els.previewImg.src = url;
      els.fileName.textContent = file.name;
      els.fileInfo.textContent = `${probe.naturalWidth} x ${probe.naturalHeight} px, ${formatBytes(file.size)}`;
      els.dropzone.hidden = true;
      els.previewPanel.hidden = false;
      els.resultCard.hidden = true;
      els.enhanceBtn.disabled = state.limits.scales.length === 0;
    };
    probe.onerror = () => {
      URL.revokeObjectURL(url);
      showError("This file could not be opened as an image. It may be damaged.");
    };
    probe.src = url;
  }

  els.fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); }
  });
  ["dragenter", "dragover"].forEach((ev) =>
    els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("drag"); }));
  els.dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  els.resetBtn.addEventListener("click", () => { clearError(); resetAll(); });

  /* ---------- enhancing ---------- */
  function setBusy(busy) {
    els.enhanceBtn.disabled = busy || state.limits.scales.length === 0;
    els.resetBtn.disabled = busy;
    els.enhanceBtn.classList.toggle("busy", busy);
    els.enhanceBtn.textContent = busy ? "Enhancing..." : "Enhance image";
    els.busyNote.hidden = !busy;
  }

  function errorText(data, status) {
    if (data && typeof data.detail === "string") return data.detail;
    if (status === 422) return "The request was not valid. Please choose the image again.";
    return `The server returned an error (${status}).`;
  }

  async function enhance() {
    if (!state.file) return;
    clearError();
    const scale = selectedScale();
    const mode = selectedMode();
    if (!scale || !mode) { showError("No model is available for this selection."); return; }

    const form = new FormData();
    form.append("file", state.file);
    form.append("scale", scale);
    form.append("mode", mode);

    setBusy(true);
    try {
      const res = await fetch("/api/enhance", { method: "POST", body: form });
      let data = null;
      try { data = await res.json(); } catch (_) { /* non-JSON error body */ }
      if (!res.ok) throw new Error(errorText(data, res.status));
      await showResult(data);
    } catch (err) {
      if (err instanceof TypeError) {
        showError("Cannot reach the server. Make sure uvicorn is still running.");
      } else {
        showError(err.message);
      }
    } finally {
      setBusy(false);
    }
  }
  els.enhanceBtn.addEventListener("click", enhance);

  /* ---------- showing the result ---------- */
  async function showResult(data) {
    // Turn the base64 data URL into a Blob: lighter in memory and reliable for downloads.
    const blob = await (await fetch(data.enhanced_image)).blob();
    releaseUrl(state.resultUrl);
    state.resultUrl = URL.createObjectURL(blob);

    els.afterImg.src = state.resultUrl;
    els.beforeImg.src = state.previewUrl;
    els.compare.style.setProperty("--ar", data.enhanced.width / data.enhanced.height);
    setPosition(50);

    els.statOriginal.textContent = `${data.original.width} x ${data.original.height}`;
    els.statEnhanced.textContent = `${data.enhanced.width} x ${data.enhanced.height}`;
    els.statTime.textContent = `${data.processing_time_s.toFixed(2)} s`;
    els.statMeta.textContent = `${data.scale}x, ${data.mode}, ${data.device.toUpperCase()}`;

    const base = state.file.name.replace(/\.[^.]+$/, "");
    els.downloadBtn.href = state.resultUrl;
    els.downloadBtn.download = `${base}_x${data.scale}_${data.mode}.png`;

    els.resultCard.hidden = false;
    els.resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  els.pixelToggle.addEventListener("change", () =>
    els.beforeImg.classList.toggle("pixelated", els.pixelToggle.checked));

  /* ---------- before/after slider ---------- */
  let dragging = false;

  function setPosition(percent) {
    const p = Math.max(0, Math.min(100, percent));
    els.compare.style.setProperty("--pos", p + "%");
    els.compare.setAttribute("aria-valuenow", String(Math.round(p)));
  }
  function moveTo(clientX) {
    const rect = els.compare.getBoundingClientRect();
    setPosition(((clientX - rect.left) / rect.width) * 100);
  }

  els.compare.addEventListener("pointerdown", (e) => {
    dragging = true;
    els.compare.setPointerCapture(e.pointerId);
    moveTo(e.clientX);
  });
  els.compare.addEventListener("pointermove", (e) => { if (dragging) moveTo(e.clientX); });
  ["pointerup", "pointercancel"].forEach((ev) =>
    els.compare.addEventListener(ev, () => { dragging = false; }));
  els.compare.addEventListener("keydown", (e) => {
    const now = Number(els.compare.getAttribute("aria-valuenow"));
    if (e.key === "ArrowLeft") { e.preventDefault(); setPosition(now - 5); }
    if (e.key === "ArrowRight") { e.preventDefault(); setPosition(now + 5); }
  });

  /* ---------- start ---------- */
  renderScales([], 2);
  loadHealth();
})();
