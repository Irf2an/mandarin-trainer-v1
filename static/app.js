/* ==========================================================================
   Language Learner — frontend logic
   mic -> /api/transcribe -> /api/chat -> /api/tts -> speaker
   ========================================================================== */

"use strict";

const $ = (sel) => document.querySelector(sel);

// ---------------------------------------------------------------------------
// Elements
// ---------------------------------------------------------------------------
const messagesEl = $("#messages");
const recordBtn = $("#record-btn");
const recLabel = recordBtn.querySelector(".rec-label");
const micIcon = recordBtn.querySelector(".mic-icon");
const textInput = $("#text-input");
const sendBtn = $("#send-btn");
const scenarioSel = $("#scenario");
const modeSeg = $("#mode-seg");
const rateSlider = $("#rate");
const rateVal = $("#rate-val");
const backendSel = $("#backend");
const statusbar = $("#statusbar");
const toastEl = $("#toast");
const clearBtn = $("#clear-btn");

// ---------------------------------------------------------------------------
// State + settings persistence
// ---------------------------------------------------------------------------
const LS_KEY = "ll-settings";

const state = {
  scenario: "free_talk",
  mode: "gentle",
  rate: 100,
  backend: "moss",
  history: [], // [{role: "user"|"assistant", content: string}]
  recording: false,
  busy: false,
};

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(LS_KEY) || "{}");
    if (saved.scenario) state.scenario = saved.scenario;
    if (["gentle", "strict"].includes(saved.mode)) state.mode = saved.mode;
    if (saved.rate >= 60 && saved.rate <= 130) state.rate = saved.rate;
    if (["moss"].includes(saved.backend)) state.backend = saved.backend;
  } catch (_) { /* corrupted settings are fine, use defaults */ }

  scenarioSel.value = state.scenario;
  rateSlider.value = state.rate;
  rateVal.textContent = `${state.rate}%`;
  backendSel.value = state.backend;
  modeSeg.querySelectorAll("button").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.mode);
  });
}

function saveSettings() {
  localStorage.setItem(LS_KEY, JSON.stringify({
    scenario: state.scenario,
    mode: state.mode,
    rate: state.rate,
    backend: state.backend,
  }));
}

// ---------------------------------------------------------------------------
// Toast
// ---------------------------------------------------------------------------
let toastTimer = null;

function showToast(message, isError = false) {
  toastEl.textContent = message;
  toastEl.classList.toggle("err", isError);
  toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 4000);
}

// ---------------------------------------------------------------------------
// Health / status bar
// ---------------------------------------------------------------------------
function setStatus(itemId, level, detail) {
  const item = $(itemId);
  if (!item) return;
  const dot = item.querySelector(".dot");
  dot.classList.remove("ok", "warn", "err");
  dot.classList.add(level);
  const detailEl = item.querySelector(".detail");
  if (detailEl) detailEl.textContent = detail;
}

async function refreshHealth() {
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) throw new Error(`health ${resp.status}`);
    const h = await resp.json();

    // LLM
    if (!h.llm_reachable) {
      setStatus("#st-llm", "err", "LLM server not running");
    } else if (!h.llm_models.includes(h.llm_model)) {
      setStatus("#st-llm", "warn", `LLM up · model missing: ${h.llm_model}`);
    } else {
      setStatus("#st-llm", "ok", h.llm_model);
    }

    // ASR (whisper)
    if (h.whisper_error) {
      setStatus("#st-whisper", "err", h.whisper_error);
    } else if (!h.ffmpeg_found) {
      setStatus("#st-whisper", "warn", "needs ffmpeg on PATH");
    } else {
      setStatus("#st-whisper", "ok", `${h.whisper_model} · ${h.whisper_loaded ? "loaded" : "ready"}`);
    }

    // ffmpeg
    setStatus("#st-ffmpeg", h.ffmpeg_found ? "ok" : "err",
      h.ffmpeg_found ? "on PATH" : "not found");

    // Voice
    if (h.zh_voice_found) {
      setStatus("#st-voice", "ok", "MOSS voice ready");
    } else {
      setStatus("#st-voice", "warn", "MOSS not ready");
    }
  } catch (err) {
    setStatus("#st-llm", "err", "server offline");
    setStatus("#st-whisper", "err", "server offline");
    setStatus("#st-ffmpeg", "err", "server offline");
    setStatus("#st-voice", "err", "server offline");
  }
}

// ---------------------------------------------------------------------------
// Message rendering
// ---------------------------------------------------------------------------
function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addUserMessage(text) {
  const msg = document.createElement("div");
  msg.className = "msg user";
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  msg.appendChild(body);
  messagesEl.appendChild(msg);
  scrollToBottom();
  return msg;
}

function addThinking(label) {
  const el = document.createElement("div");
  el.className = "thinking";
  el.textContent = label;
  messagesEl.appendChild(el);
  scrollToBottom();
  return el;
}

function addAssistantMessage(reply) {
  const msg = document.createElement("div");
  msg.className = "msg assistant";

  if (reply.zh) {
    const zh = document.createElement("div");
    zh.className = "zh";
    zh.textContent = reply.zh;
    msg.appendChild(zh);
  }
  if (reply.pinyin) {
    const py = document.createElement("div");
    py.className = "pinyin";
    py.textContent = reply.pinyin;
    msg.appendChild(py);
  }
  if (reply.en) {
    const en = document.createElement("div");
    en.className = "en";
    en.textContent = reply.en;
    msg.appendChild(en);
  }
  if (reply.note) {
    const note = document.createElement("div");
    note.className = "note";
    note.textContent = reply.note;
    msg.appendChild(note);
  }

  // Replay button
  const actions = document.createElement("div");
  actions.className = "msg-actions";
  const replayBtn = document.createElement("button");
  replayBtn.className = "replay-btn";
  replayBtn.textContent = "🔊 Replay";
  replayBtn.addEventListener("click", () => playTts(reply.zh, replayBtn));
  actions.appendChild(replayBtn);
  msg.appendChild(actions);

  messagesEl.appendChild(msg);
  scrollToBottom();
  return msg;
}

function showIntro() {
  messagesEl.innerHTML = "";
  const msg = document.createElement("div");
  msg.className = "msg assistant";
  msg.innerHTML =
    '<div class="zh">你好！</div>' +
    '<div class="pinyin">nǐ hǎo!</div>' +
    '<div class="en">Hi! Press the mic and speak Mandarin (or English). ' +
    "I'll reply in Chinese with pinyin and translation, and read it aloud. " +
    'Pick a scenario above to practice something specific.</div>';
  messagesEl.appendChild(msg);
}

// ---------------------------------------------------------------------------
// TTS playback
// ---------------------------------------------------------------------------
let currentAudio = null;

async function playTts(text, btn) {
  if (!text) return;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "🔊 …";
  }
  try {
    const resp = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        backend: state.backend,
        rate: state.rate,
      }),
    });
    if (!resp.ok) {
      let detail = `TTS failed (${resp.status})`;
      try { detail = (await resp.json()).detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const blob = await resp.blob();
    if (currentAudio) {
      currentAudio.pause();
      URL.revokeObjectURL(currentAudio.src);
    }
    currentAudio = new Audio(URL.createObjectURL(blob));
    currentAudio.play();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🔊 Replay";
    }
  }
}

// ---------------------------------------------------------------------------
// Conversation pipeline
// ---------------------------------------------------------------------------
async function sendUserText(text) {
  text = text.trim();
  if (!text || state.busy) return;

  state.busy = true;
  sendBtn.disabled = true;
  addUserMessage(text);
  state.history.push({ role: "user", content: text });

  const thinking = addThinking("Thinking");
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        scenario: state.scenario,
        mode: state.mode,
        history: state.history,
      }),
    });
    if (!resp.ok) {
      let detail = `Chat failed (${resp.status})`;
      try { detail = (await resp.json()).detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const reply = await resp.json();
    thinking.remove();
    addAssistantMessage(reply);
    if (reply.zh) {
      state.history.push({ role: "assistant", content: reply.zh });
      playTts(reply.zh, null);
    }
  } catch (err) {
    thinking.remove();
    showToast(err.message, true);
  } finally {
    state.busy = false;
    sendBtn.disabled = false;
  }
}

async function processAudio(blob) {
  state.busy = true;
  sendBtn.disabled = true;
  recordBtn.disabled = true;

  const thinking = addThinking("Listening");
  let text = "";
  try {
    const form = new FormData();
    form.append("audio", blob, "recording.webm");
    const resp = await fetch("/api/transcribe", { method: "POST", body: form });
    if (!resp.ok) {
      let detail = `Transcribe failed (${resp.status})`;
      try { detail = (await resp.json()).detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const result = await resp.json();
    text = (result.text || "").trim();
  } catch (err) {
    thinking.remove();
    showToast(err.message, true);
    return;
  }

  thinking.remove();
  if (!text) {
    showToast("I didn't catch that — try speaking a bit closer to the mic.", true);
    return;
  }

  state.busy = false; // sendUserText sets it again
  await sendUserText(text);
}

// ---------------------------------------------------------------------------
// Recording (MediaRecorder)
// ---------------------------------------------------------------------------
let mediaRecorder = null;
let recordChunks = [];
let micStream = null;

function setRecordingUi(recording) {
  recordBtn.classList.toggle("recording", recording);
  recLabel.textContent = recording ? "Stop" : "Talk";
  micIcon.textContent = recording ? "⏹" : "🎙️";
  recordBtn.title = recording
    ? "Press to stop and transcribe"
    : "Talk: press to record, press again to stop";
}

async function startRecording() {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    showToast("Microphone access was blocked. Check browser permissions.", true);
    return;
  }

  recordChunks = [];
  const mime = ["audio/webm;codecs=opus", "audio/webm"].find(
    (m) => MediaRecorder.isTypeSupported(m)
  );
  mediaRecorder = new MediaRecorder(micStream, mime ? { mimeType: mime } : undefined);
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordChunks.push(e.data); };
  mediaRecorder.onstop = () => {
    micStream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(recordChunks, { type: mime || "audio/webm" });
    recordChunks = [];
    if (blob.size > 0) processAudio(blob);
  };

  mediaRecorder.start();
  state.recording = true;
  setRecordingUi(true);
  showToast("Recording… press the mic again to stop.");
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  state.recording = false;
  setRecordingUi(false);
}

recordBtn.addEventListener("click", () => {
  if (state.busy) return;
  if (state.recording) stopRecording();
  else startRecording();
});

// ---------------------------------------------------------------------------
// Controls wiring
// ---------------------------------------------------------------------------
sendBtn.addEventListener("click", () => sendUserText(textInput.value));
textInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendUserText(textInput.value);
});

scenarioSel.addEventListener("change", () => {
  state.scenario = scenarioSel.value;
  saveSettings();
});

modeSeg.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  modeSeg.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  state.mode = btn.dataset.mode;
  saveSettings();
});

rateSlider.addEventListener("input", () => {
  state.rate = Number(rateSlider.value);
  rateVal.textContent = `${state.rate}%`;
  saveSettings();
});

backendSel.addEventListener("change", () => {
  state.backend = backendSel.value;
  saveSettings();
});

clearBtn.addEventListener("click", () => {
  if (state.recording) stopRecording();
  state.history = [];
  if (currentAudio) {
    currentAudio.pause();
    URL.revokeObjectURL(currentAudio.src);
    currentAudio = null;
  }
  showIntro();
  showToast("New conversation started.");
});

statusbar.addEventListener("click", refreshHealth);

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
loadSettings();
showIntro();
refreshHealth();
setInterval(refreshHealth, 15000);