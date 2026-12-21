"use strict";

const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 30;
const fmt = (value, digits = 3) =>
  value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const seconds = (value) => fmt(value, 1) + " s";

const state = { blob: null, name: "", url: null, request: null };

/* ---------- Model line ---------- */

fetch("/api/model")
  .then((r) => r.json())
  .then((m) => {
    $("model-line").textContent =
      `Model: ${m.file} (${m.name}, epoch ${m.epoch}) · decision threshold\u00a0${fmt(m.threshold)}`;
  })
  .catch(() => { $("model-line").textContent = "Could not reach the model server."; });

/* ---------- Tabs ---------- */

const tabs = [$("tab-record"), $("tab-upload")];
function selectTab(tab) {
  if (tab === $("tab-upload") && recorder) stopRecording();
  tabs.forEach((t) => {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  });
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const next = tabs[(i + 1) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

/* ---------- Current take ---------- */

function setTake(blob, name) {
  state.request?.abort();
  state.request = null;
  player.pause();
  setPlaying(null);
  player.removeAttribute("src");
  player.load();
  result.hidden = true;
  result.replaceChildren();
  window.onresize = drawLive;
  if (state.url) URL.revokeObjectURL(state.url);
  state.blob = blob;
  state.name = name;
  state.url = blob ? URL.createObjectURL(blob) : null;
  $("take").hidden = !blob;
  if (state.url) $("take-audio").src = state.url;
  else {
    $("take-audio").removeAttribute("src");
    $("take-audio").load();
  }
  $("take-name").textContent = name;
  setBusy(false);
  showError("");
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

/* ---------- Waveform drawing ---------- */

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height };
}

// stretch: spread the peaks over the full width; otherwise draw one bar per peak.
function drawBars(canvas, peaks, colorAt, stretch = true) {
  const { ctx, width, height } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const step = 4;
  const count = Math.floor(width / step);
  if (!stretch) {
    const mid = height / 2;
    const visible = peaks.slice(-count);
    for (let i = 0; i < count; i++) {
      const h = Math.max(2, (visible[i] || 0) * (height - 12));
      ctx.fillStyle = i < visible.length ? colorAt(i / count) : "#c9ced6";
      ctx.beginPath();
      ctx.roundRect(i * step, mid - h / 2, 2, h, 1);
      ctx.fill();
    }
    return;
  }
  const mid = height / 2;
  for (let i = 0; i < count; i++) {
    // Each bar shows the loudest point in its slice, so short peaks survive.
    const from = Math.floor((i / count) * peaks.length);
    const to = Math.max(from + 1, Math.floor(((i + 1) / count) * peaks.length));
    const peak = peaks.length ? Math.max(...peaks.slice(from, to)) : 0;
    const h = Math.max(2, peak * (height - 12));
    ctx.fillStyle = colorAt(i / count);
    ctx.beginPath();
    ctx.roundRect(i * step, mid - h / 2, 2, h, 1);
    ctx.fill();
  }
  return { ctx, width, height };
}

let recorder = null;
const liveCanvas = $("live-wave");
let livePeaks = [];
const drawLive = () => drawBars(liveCanvas, livePeaks, () => "#6b7480", false);
drawLive();

/* ---------- Recording (raw PCM -> WAV, no lossy codec) ---------- */

const WORKLET = `class Tap extends AudioWorkletProcessor {
  process(inputs) { const c = inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
}
registerProcessor("tap", Tap);`;

async function startRecording() {
  showError("");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      // Training audio was not processed by a browser, so turn the processing off.
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (error) {
    showError(error.name === "NotAllowedError"
      ? "The browser has no access to the microphone. Allow it next to the address bar and try again."
      : "No microphone found. Connect one or upload a recording instead.");
    return;
  }
  const context = new AudioContext();
  const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
  await context.audioWorklet.addModule(url);
  URL.revokeObjectURL(url);
  const source = context.createMediaStreamSource(stream);
  const tap = new AudioWorkletNode(context, "tap");
  const parts = [];
  let windowPeak = 0;
  let windowSize = 0;
  const perBar = Math.round(context.sampleRate * 0.05);
  livePeaks = [];
  tap.port.onmessage = ({ data }) => {
    parts.push(data);
    for (let i = 0; i < data.length; i++) {
      windowPeak = Math.max(windowPeak, Math.abs(data[i]));
      if (++windowSize === perBar) {
        livePeaks.push(Math.min(1, windowPeak * 1.6));
        windowPeak = 0;
        windowSize = 0;
      }
    }
  };
  source.connect(tap);
  const started = performance.now();
  if ($("panel-record").hidden) {
    stream.getTracks().forEach((t) => t.stop());
    context.close();
    return;
  }
  recorder = { stream, context, parts, started };
  setTake(null, "");
  $("file").value = "";
  $("record").classList.add("is-recording");
  $("record-label").textContent = "Stop";
  $("timer").classList.add("is-live");
  (function tick() {
    if (!recorder) return;
    const elapsed = (performance.now() - started) / 1000;
    $("timer").textContent = `0:${String(Math.floor(elapsed)).padStart(2, "0")}`;
    drawBars(liveCanvas, livePeaks, () => "#d0312d", false);
    if (elapsed >= MAX_SECONDS) stopRecording();
    else requestAnimationFrame(tick);
  })();
}

function stopRecording() {
  const { stream, context, parts } = recorder;
  recorder = null;
  stream.getTracks().forEach((t) => t.stop());
  context.close();
  $("record").classList.remove("is-recording");
  $("record-label").textContent = "Record again";
  $("timer").classList.remove("is-live");
  drawLive();
  const samples = parts.reduce((n, p) => n + p.length, 0);
  if (samples < context.sampleRate * 0.5) {
    showError("The recording was shorter than half a second. Try again.");
    return;
  }
  setTake(encodeWav(parts, samples, context.sampleRate), `Your recording · ${seconds(samples / context.sampleRate)}`);
  $("check").focus();
}

function encodeWav(parts, samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVE");
  text(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); text(36, "data"); view.setUint32(40, samples * 2, true);
  let offset = 44;
  for (const part of parts) {
    for (let i = 0; i < part.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, part[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
  }
  return new Blob([view], { type: "audio/wav" });
}

$("record").addEventListener("click", async () => {
  if (recorder) return stopRecording();
  $("record").disabled = true;
  try {
    await startRecording();
  } finally {
    $("record").disabled = false;
  }
});

/* ---------- Upload ---------- */

function useFile(file) {
  if (!file) return;
  $("file").value = "";
  const mb = file.size / 1024 / 1024;
  if (mb > 50) {
    setTake(null, "");
    showError("The file is larger than 50 MB. Choose a shorter recording.");
    return;
  }
  const size = mb < 1 ? `${Math.max(1, Math.round(file.size / 1024))} KB` : `${fmt(mb, 1)} MB`;
  setTake(file, `${file.name} · ${size}`);
}

$("file").addEventListener("change", (e) => useFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((type) => drop.addEventListener(type, (e) => {
  e.preventDefault();
  drop.classList.add("is-over");
}));
["dragleave", "drop"].forEach((type) => drop.addEventListener(type, () => drop.classList.remove("is-over")));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  useFile(e.dataTransfer.files[0]);
});

/* ---------- Analysis ---------- */

const result = $("result");

function showLoading() {
  result.hidden = false;
  result.className = "result is-loading";
  result.innerHTML = `<div class="skeleton word"></div><div class="skeleton line"></div>
    <div class="skeleton bar"></div><p class="loading-note">Splitting the recording into chunks and asking the model…</p>`;
}

function setBusy(busy) {
  const button = $("check");
  button.disabled = busy || !state.blob;
  button.classList.toggle("is-busy", busy);
  button.textContent = busy ? "Checking…" : "Check voice";
}

$("check").addEventListener("click", async () => {
  if (!state.blob || state.request) return;
  const request = new AbortController();
  state.request = request;
  setBusy(true);
  showError("");
  showLoading();
  const body = new FormData();
  body.append("file", state.blob, state.blob.name || "recording.wav");
  try {
    const response = await fetch("/api/analyze", { method: "POST", body, signal: request.signal });
    const data = await response.json();
    if (request !== state.request) return;
    if (!response.ok) throw new Error(data.detail || "The server could not process the recording.");
    render(data);
  } catch (error) {
    if (request !== state.request) return;
    result.hidden = true;
    showError(error.message === "Failed to fetch"
      ? "The server is not responding. Check that the app is still running in the terminal."
      : error.message);
  } finally {
    if (request === state.request) {
      state.request = null;
      setBusy(false);
    }
  }
});

const plural = (n, one, many) => (n === 1 ? one : many);

function render(data) {
  result.className = "result";
  result.replaceChildren($("result-template").content.cloneNode(true));
  const q = (sel) => result.querySelector(sel);
  const n = data.chunks.length;

  if (!n) {
    result.classList.add("is-empty");
    q(".verdict-word").textContent = "No speech heard";
    q(".verdict-why").textContent =
      "The voice detector found no speech longer than a second. Record again, closer to the microphone.";
    q(".scale").remove();
    q(".details").remove();
  } else {
    result.classList.add(data.allowed ? "is-allowed" : "is-denied");
    q(".verdict-word").textContent = data.allowed ? "Access granted" : "Access denied";
    const relation = data.allowed ? "meets" : "is below";
    q(".verdict-why").textContent =
      `The mean score ${fmt(data.mean_score, 5)} ${relation} the threshold of ${fmt(data.threshold)}. ` +
      `The model scored ${n} speech ${plural(n, "chunk", "chunks")}.`;
    const scale = q(".scale");
    scale.style.setProperty("--t", `${data.threshold * 100}%`);
    q(".scale-threshold span").textContent = `threshold ${fmt(data.threshold)}`;
    // Keep the label inside the track when the threshold sits near either end.
    scale.dataset.edge = data.threshold < 0.15 ? "start" : data.threshold > 0.85 ? "end" : "";
    scale.style.setProperty("--m", "0%");
    requestAnimationFrame(() => requestAnimationFrame(() =>
      scale.style.setProperty("--m", `${data.mean_score * 100}%`)));
    q(".details summary").textContent = `Chunk details (${n})`;
    fillTable(q(".chunks tbody"), data.chunks);
    if (data.skipped.length) {
      q(".skipped").textContent = "Skipped: " + data.skipped
        .map((s) => `${fmt(s.start, 1)}–${seconds(s.end)} (${s.reason})`).join(", ") + ".";
    }
  }

  const caption = q(".recording-caption");
  caption.textContent = `Recording: ${seconds(data.duration)}, ${fmt(data.sample_rate / 1000, 1)} kHz` +
    (n ? ". Highlighted chunks went to the model." : ".");
  const wave = q(".result-wave");
  const paint = () => {
    const { ctx, width, height } = drawBars(wave, data.waveform, (x) => {
    const t = x * data.duration;
    const chunk = data.chunks.find((c) => t >= c.start && t < c.end);
    if (!chunk) return "#c9ced6";
    return chunk.allowed ? "#12703f" : "#b02a22";
    });
    // Tint each chunk the model heard and number it.
    ctx.globalCompositeOperation = "destination-over";
    data.chunks.forEach((c, i) => {
      const x0 = (c.start / data.duration) * width;
      const x1 = (c.end / data.duration) * width;
      ctx.fillStyle = c.allowed ? "#e6f4ec" : "#fbeae8";
      ctx.beginPath();
      ctx.roundRect(x0 + 1, 0, Math.max(2, x1 - x0 - 2), height, 6);
      ctx.fill();
    });
    ctx.globalCompositeOperation = "source-over";
    ctx.font = "500 11px " + getComputedStyle(document.body).fontFamily;
    ctx.fillStyle = "#576170";
    data.chunks.forEach((c, i) => ctx.fillText(String(i + 1), (c.start / data.duration) * width + 6, 13));
  };
  paint();
  window.onresize = () => { paint(); drawLive(); };
  result.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

const player = new Audio();
let playingRow = null;
const PLAY = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z"/></svg>';
const PAUSE = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="6.5" y="5" width="4" height="14" rx="1"/><rect x="13.5" y="5" width="4" height="14" rx="1"/></svg>';

function setPlaying(row) {
  if (playingRow) {
    playingRow.classList.remove("is-playing");
    const b = playingRow.querySelector(".play");
    b.innerHTML = PLAY;
    b.setAttribute("aria-label", b.dataset.label);
  }
  playingRow = row;
  if (row) {
    row.classList.add("is-playing");
    const b = row.querySelector(".play");
    b.innerHTML = PAUSE;
    b.setAttribute("aria-label", "Stop playback");
  }
}
player.addEventListener("ended", () => setPlaying(null));

function fillTable(body, chunks) {
  chunks.forEach((c, i) => {
    const row = document.createElement("tr");
    row.innerHTML = `<td>${i + 1}</td>
      <td>${fmt(c.start, 1)}–${seconds(c.end)}</td>
      <td class="num">${Math.round(c.speech_ratio * 100)}%</td>
      <td class="num">${fmt(c.score)}</td>
      <td><span class="pill ${c.allowed ? "ok" : "no"}">${c.allowed ? "met" : "below"}</span></td>
      <td class="num"><button class="play" type="button">${PLAY}</button></td>`;
    const button = row.querySelector(".play");
    button.dataset.label = `Listen to chunk ${i + 1}`;
    button.setAttribute("aria-label", button.dataset.label);
    button.addEventListener("click", () => {
      if (playingRow === row) {
        player.pause();
        setPlaying(null);
        return;
      }
      player.src = c.audio;
      player.play();
      setPlaying(row);
    });
    body.append(row);
  });
}
