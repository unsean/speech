/* Real-Time Bilingual Meeting Transcription — frontend logic.
 *
 * UX state machine for the start button:
 *   loading (models not ready) → idle → starting → listening → idle
 * Audio level bars are the primary feedback that capture is alive.
 */

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- state
const state = {
  ws: null,
  modelsReady: false,
  ui: "loading",          // loading | idle | starting | listening
  speakers: {},           // raw label -> display name
  speakerOrder: [],
  segCount: 0,
  wordCount: 0,
  startTime: null,
  durationTimer: null,
  userScrolledUp: false,
  latencySamples: [],
  activePartials: {},     // channel+utterance -> element being updated
};

const WAVE_BARS = 48;

// ---------------------------------------------------------------- waveform
function buildWave(id) {
  const el = $(id);
  el.innerHTML = "";
  el.classList.add("idle");
  const bars = [];
  for (let i = 0; i < WAVE_BARS; i++) {
    const bar = document.createElement("div");
    bar.className = "bar";
    el.appendChild(bar);
    bars.push(bar);
  }
  return { bars, levels: new Array(WAVE_BARS).fill(0) };
}

const waveEls = {};

function pushLevel(channel, rms) {
  const w = waveEls[channel];
  if (!w) return;
  // dB scaling with a noise floor: silence (<-50dB) renders flat,
  // quiet speech (~-40dB) is visible, normal speech (~-20dB) is near full
  const db = 20 * Math.log10(Math.max(rms, 1e-6));
  const level = Math.max(0, Math.min(1, (db + 50) / 40));
  w.levels.push(level);
  w.levels.shift();
  const bars = w.bars;
  for (let i = 0; i < WAVE_BARS; i++) {
    const lv = w.levels[i];
    bars[i].style.height = Math.max(4, lv * 100) + "%";
    bars[i].classList.toggle("hot", lv > 0.05);
  }
}

function waveIdle(channel, idle) {
  const w = waveEls[channel];
  if (!w) return;
  w.el.classList.toggle("idle", idle);
  if (idle) {
    for (const b of w.bars) { b.style.height = "4%"; b.classList.remove("hot"); }
    w.levels.fill(0);
  }
}

// ---------------------------------------------------------------- toast
function toast(msg, kind = "info", ms = 4500) {
  const el = document.createElement("div");
  el.className = "toast" + (kind !== "info" ? " " + kind : "");
  el.textContent = msg;
  $("toast-wrap").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

// ---------------------------------------------------------------- pills
function setConn(connected, label) {
  $("conn-dot").className = "dot " + (connected ? "connected" : "disconnected");
  $("conn-text").textContent = label || (connected ? "connected" : "disconnected");
}

function setModelStatus(text, ok) {
  $("model-text").textContent = text;
  $("pill-model").className = "pill" + (ok ? " ok" : "");
}

function updateLatencyPill() {
  if (!state.latencySamples.length) return;
  const mean = state.latencySamples.reduce((a, b) => a + b, 0) / state.latencySamples.length;
  $("pill-latency").classList.remove("hidden");
  $("latency-text").textContent = Math.round(mean) + " ms latency";
}

// ---------------------------------------------------------------- ui state machine
function setUi(next) {
  state.ui = next;
  const btn = $("btn-start");
  const txt = $("btn-start-text");
  const icon = btn.querySelector(".btn-icon");
  btn.className = "btn-start";
  btn.disabled = false;
  icon.textContent = next === "listening" ? "■" : "●";

  if (next === "loading") {
    btn.disabled = true;
    txt.textContent = "Loading models…";
  } else if (next === "idle") {
    txt.textContent = "Start listening";
    $("empty-state")?.classList.remove("hidden");
  } else if (next === "starting") {
    btn.disabled = true;
    btn.classList.add("starting");
    txt.textContent = "Starting…";
  } else if (next === "listening") {
    btn.classList.add("listening");
    txt.textContent = "Stop";
    $("empty-state")?.classList.add("hidden");
  }
  // device selects only editable while idle
  $("mic-device").disabled = next !== "idle" && next !== "loading";
  $("loopback-device").disabled = next !== "idle" && next !== "loading";
  $("src-mic").disabled = next !== "idle" && next !== "loading";
  $("src-loopback").disabled = next !== "idle" && next !== "loading";
}

// capture state per channel: live | error | null (not capturing)
const capState = { mic: null, loopback: null };

function setSourceState(channel, s) {
  capState[channel] = s === "off" ? null : s;
  updateSourceVisuals();
}

function updateSourceVisuals() {
  for (const kind of ["mic", "loopback"]) {
    const on = $("src-" + kind).checked;
    const el = $(kind + "-state");
    const card = $("source-" + kind);
    let text, cls = "source-state";
    if (capState[kind] === "live")       { text = "live";  cls += " live"; }
    else if (capState[kind] === "error") { text = "error"; cls += " error"; }
    else if (!on)                        { text = "off"; }
    else                                 { text = "ready"; cls += " ready"; }
    el.className = cls;
    el.textContent = text;
    // dim the whole card when the source is disabled - the feedback for
    // flipping the toggle must be visible even before Start is pressed
    card.classList.toggle("disabled", !on);
  }
}

// ---------------------------------------------------------------- stats
function fmtDur(sec) {
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return m + ":" + String(s).padStart(2, "0");
}

function startDurationTimer() {
  state.startTime = performance.now();
  clearInterval(state.durationTimer);
  state.durationTimer = setInterval(() => {
    $("stat-duration").textContent = fmtDur((performance.now() - state.startTime) / 1000);
  }, 1000);
}

function stopDurationTimer() { clearInterval(state.durationTimer); }

// ---------------------------------------------------------------- transcript
function speakerClass(label) {
  if (label === "You") return "spk-you";
  const idx = state.speakerOrder.indexOf(label);
  return "spk-" + Math.max(0, idx) % 5;
}

function speakerName(label) {
  return state.speakers[label] || label;
}

function ensureSpeaker(label) {
  if (state.speakers[label] !== undefined) return;
  state.speakers[label] = label === "You" ? "You" : label;
  if (label !== "You" && !state.speakerOrder.includes(label)) state.speakerOrder.push(label);
  renderSpeakers();
}

function renderSpeakers() {
  const list = $("speaker-list");
  const keys = Object.keys(state.speakers);
  if (!keys.length) {
    list.innerHTML = "<em class='muted'>Speakers appear here as they talk</em>";
    return;
  }
  list.innerHTML = "";
  for (const label of keys) {
    const row = document.createElement("div");
    row.className = "speaker-row";
    const chip = document.createElement("span");
    chip.className = "speaker-chip " + speakerClass(label);
    chip.textContent = label === "You" ? "mic" : label;
    const input = document.createElement("input");
    input.value = speakerName(label);
    input.placeholder = "rename…";
    input.onchange = async () => {
      const name = input.value.trim() || label;
      await fetch("/api/rename?label=" + encodeURIComponent(label) +
                  "&name=" + encodeURIComponent(name), { method: "POST" });
      state.speakers[label] = name;
      updateSpeakerNames();
      renderSpeakers();
    };
    row.appendChild(chip);
    row.appendChild(input);
    list.appendChild(row);
  }
}

function updateSpeakerNames() {
  document.querySelectorAll(".seg .speaker").forEach((el) => {
    const raw = el.dataset.raw;
    if (raw) {
      el.textContent = speakerName(raw);
      el.className = "speaker " + speakerClass(raw);
    }
  });
}

function langBadge(lang) {
  if (!lang) return "";
  return `<span class="lang-badge">${lang}</span>`;
}

function addFinal(ev, isReplay) {
  $("empty-state")?.classList.add("hidden");
  // replace the partial element for this utterance if one exists
  const key = ev.channel + ":" + ev.segment_id;
  const partial = state.activePartials[key];
  if (partial) { partial.remove(); delete state.activePartials[key]; }

  const label = ev.speaker_label || (ev.channel === "mic" ? "You" : "?");
  ensureSpeaker(label);
  // server-side display name reflects renames made before this final arrived
  if (ev.speaker_display && ev.speaker_display !== label) {
    state.speakers[label] = ev.speaker_display;
  }
  const seg = document.createElement("div");
  seg.className = "seg final";
  // degraded audio still gets transcribed (recall over precision) but the
  // line is dimmed so a possibly-wrong sentence never reads as certain
  if (ev.low_confidence) seg.classList.add("low-conf");
  const time = new Date((ev.wallclock_end || Date.now() / 1000) * 1000);
  seg.innerHTML = `
    <div class="meta">
      <span class="speaker ${speakerClass(label)}" data-raw="${label}">${escapeHtml(speakerName(label))}</span>
      <span>${time.toLocaleTimeString()}</span>
      ${langBadge(ev.language)}
      ${ev.low_confidence ? '<span class="conf-badge" title="low confidence audio">?</span>' : ""}
    </div>
    <div class="text">${escapeHtml(ev.text)}</div>`;
  insertChronological(seg, ev.wallclock_start);
  state.segCount++;
  state.wordCount += ev.text.split(/\s+/).filter(Boolean).length;
  $("stat-segments").textContent = state.segCount;
  $("stat-words").textContent = state.wordCount;
  // user-facing latency = time from utterance end to final text on screen
  // (skipped for replayed history - those latencies describe the past,
  // not current system responsiveness)
  const lat = ev.finalization_latency_ms;
  if (lat != null && !isReplay) {
    state.latencySamples.push(lat);
    if (state.latencySamples.length > 20) state.latencySamples.shift();
    updateLatencyPill();
  }
  maybeScroll();
}

// speech just started but no transcription exists yet - show immediate
// feedback so the system feels responsive even before the first partial
function showListening(ev) {
  $("empty-state")?.classList.add("hidden");
  const key = ev.channel + ":" + ev.segment_id;
  if (state.activePartials[key]) return;
  const seg = document.createElement("div");
  seg.className = "seg partial";
  const speaker = ev.channel === "mic" ? "You" : "meeting";
  seg.innerHTML = `
    <div class="meta">
      <span class="speaker ${speakerClass(speaker)}" data-raw="${speaker}">${escapeHtml(speakerName(speaker))}</span>
    </div>
    <div class="text listening-dots"><span class="stable"></span>listening…</div>`;
  insertChronological(seg, ev.wallclock_start);
  state.activePartials[key] = seg;
  maybeScroll();
}

function upsertPartial(ev) {
  $("empty-state")?.classList.add("hidden");
  const key = ev.channel + ":" + ev.segment_id;
  let seg = state.activePartials[key];
  if (!seg) {
    seg = document.createElement("div");
    seg.className = "seg partial";
    // hint only — true attribution is decided when the utterance finalizes
    const speaker = ev.speaker_hint || (ev.channel === "mic" ? "You" : "meeting");
    seg.innerHTML = `
      <div class="meta">
        <span class="speaker ${speakerClass(speaker)}" data-raw="${speaker}">${escapeHtml(speakerName(speaker))}</span>
        ${langBadge(ev.language)}
      </div>
      <div class="text"></div>`;
    insertChronological(seg, ev.wallclock_start);
    state.activePartials[key] = seg;
  }
  const textEl = seg.querySelector(".text");
  textEl.classList.remove("listening-dots");
  const stable = ev.stable || "";
  const unstable = ev.text.slice(stable.length);
  textEl.innerHTML =
    `<span class="stable">${escapeHtml(stable)}</span>${escapeHtml(unstable)}`;
  maybeScroll();
}

// transcript is ordered by speech time, not event arrival time: finals
// arrive late (inference + speaker analysis) while the next utterance's
// live partial is already on screen. without this, late finals landed
// below the live partial and the transcript read out of order.
function insertChronological(seg, ts) {
  seg.dataset.ts = ts || Date.now() / 1000;
  const t = $("transcript");
  for (const child of t.children) {
    if (parseFloat(child.dataset.ts || "0") > seg.dataset.ts) {
      t.insertBefore(seg, child);
      return;
    }
  }
  t.appendChild(seg);
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function maybeScroll() {
  const t = $("transcript");
  if (!state.userScrolledUp) t.scrollTop = t.scrollHeight;
}

// ---------------------------------------------------------------- devices
async function loadDevices() {
  try {
    const res = await fetch("/api/devices");
    const data = await res.json();
    if (!data.devices) return;
    // mic indices are sounddevice's, loopback indices PyAudioWPatch's -
    // the backends use independent native stacks and independent numbering
    fillDeviceSelect("mic-device", data.devices.filter(d => d.api === "sounddevice"));
    fillDeviceSelect("loopback-device", data.devices.filter(d => d.loopback));
  } catch (e) { /* device list is best-effort */ }
}

function fillDeviceSelect(id, devices) {
  const sel = $(id);
  sel.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = "default device";
  sel.appendChild(def);
  for (const d of devices) {
    const opt = document.createElement("option");
    opt.value = d.index;
    opt.textContent = `${d.name.slice(0, 42)}`;
    sel.appendChild(opt);
  }
}

// ---------------------------------------------------------------- actions
async function startCapture() {
  const kinds = [];
  if ($("src-mic").checked) kinds.push("mic");
  if ($("src-loopback").checked) kinds.push("loopback");
  if (!kinds.length) { toast("Select at least one audio source", "error"); return; }

  setUi("starting");
  const params = new URLSearchParams({ kinds: kinds.join(",") });
  if ($("mic-device").value) params.set("mic_device", $("mic-device").value);
  if ($("loopback-device").value) params.set("loopback_device", $("loopback-device").value);

  try {
    const res = await fetch("/api/start?" + params, { method: "POST" });
    const data = await res.json();
    if (!res.ok || data.error) {
      setUi("idle");
      toast("Start failed: " + (data.detail || data.error || res.status), "error", 7000);
      return;
    }
    // errors per channel are reported even when overall start succeeds
    for (const [kind, err] of Object.entries(data.errors || {})) {
      toast(`${kind}: ${err}`, "error", 7000);
      setSourceState(kind, "error");
    }
    if (!data.started?.length && !data.already) {
      setUi("idle");
      toast("No audio source could be started — see errors above", "error", 7000);
      return;
    }
    for (const kind of data.started || []) {
      setSourceState(kind, "live");
      waveIdle(kind, false);
    }
    setUi("listening");
    startDurationTimer();
    toast("Listening — speak or play meeting audio", "success");
  } catch (e) {
    setUi("idle");
    toast("Start failed: " + e.message, "error", 7000);
  }
}

async function stopCapture() {
  await fetch("/api/stop", { method: "POST" });
  setUi("idle");
  stopDurationTimer();
  for (const ch of ["mic", "loopback"]) { waveIdle(ch, true); setSourceState(ch, "off"); }
  // leftover partials are deliberately NOT orphaned here: the backend
  // flushes open utterances on stop, so their finals (or dropped events)
  // arrive moments later and must still find the bubble to replace it -
  // orphaning them would duplicate the closing lines of the transcript
}

// ---------------------------------------------------------------- websocket
function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;

  ws.onopen = () => {
    setConn(true);
    // sync current server state
    fetch("/api/status").then(r => r.json()).then(st => {
      state.modelsReady = st.models_ready;
      if (st.running) {
        setUi("listening");
        startDurationTimer();
        // /api/status exposes capture as {kind: {alive, ...}}, not a list
        for (const [kind, info] of Object.entries(st.capture || {})) {
          if (info && info.alive) { setSourceState(kind, "live"); waveIdle(kind, false); }
        }
      } else {
        setUi(st.models_ready ? "idle" : "loading");
      }
      if (st.models_ready) setModelStatus((st.config && st.config.model_size) || "ready", true);
    });
  };

  ws.onclose = () => {
    setConn(false, "reconnecting…");
    setTimeout(connectWs, 1200);
  };

  ws.onerror = () => ws.close();

  ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    handleEvent(ev);
  };
}

function handleEvent(ev) {
  switch (ev.type) {
    case "sync": {
      // full server state on connect: without this, refreshing the browser
      // (or joining mid-meeting) wiped the visible transcript even though
      // the server carefully kept it. Replay history, then live events
      // continue on top.
      state.speakers = {};
      state.speakerOrder = [];
      for (const [label, name] of Object.entries(ev.speaker_names || {})) {
        state.speakers[label] = name;
        if (label !== "You") state.speakerOrder.push(label);
      }
      for (const seg of ev.segments || []) {
        addFinal({ ...seg, type: "final" }, true);
      }
      renderSpeakers();
      break;
    }

    case "level":
      pushLevel(ev.channel, ev.rms);
      break;

    case "state":
      if (ev.state === "listening") {
        // server confirmed capture up (may arrive after REST response)
        for (const kind of ev.channels || []) { setSourceState(kind, "live"); waveIdle(kind, false); }
      } else if (ev.state === "idle") {
        if (state.ui === "listening") {
          setUi("idle");
          stopDurationTimer();
          for (const ch of ["mic", "loopback"]) { waveIdle(ch, true); setSourceState(ch, "off"); }
        }
      }
      break;

    case "model_status":
      if (ev.ready) {
        state.modelsReady = true;
        setModelStatus("ready", true);
        if (state.ui === "loading") setUi("idle");
      } else if (ev.error) {
        setModelStatus("load failed", false);
        toast("Model load failed: " + ev.message, "error", 8000);
      } else {
        setModelStatus(ev.message, false);
      }
      break;

    case "partial":
      upsertPartial(ev);
      break;

    case "utterance_start":
      showListening(ev);
      break;

    case "dropped":
      // utterance too short / empty: remove any listening bubble
      const dropKey = ev.channel + ":" + ev.segment_id;
      if (state.activePartials[dropKey]) {
        state.activePartials[dropKey].remove();
        delete state.activePartials[dropKey];
      }
      break;

    case "final":
      addFinal(ev);
      break;

    case "rename":
      state.speakers[ev.label] = ev.name;
      updateSpeakerNames();
      renderSpeakers();
      break;

    case "speakers_reset":
      // server forgot all voice centroids, but label numbering continues -
      // so old labels never get reused and the user's manual renames stay
      // valid for the history they describe. Only the legend ordering
      // restarts; wiping names would destroy rename work the user did
      // mid-meeting (and the server keeps them too - export stays consistent)
      updateSpeakerNames();
      renderSpeakers();
      toast("Speakers cleared - new voices enroll fresh", "success");
      break;


  }
}

// ---------------------------------------------------------------- init
window.addEventListener("DOMContentLoaded", () => {
  waveEls.mic = { ...buildWave("wave-mic"), el: $("wave-mic") };
  waveEls.loopback = { ...buildWave("wave-loopback"), el: $("wave-loopback") };

  $("btn-start").onclick = () => {
    if (state.ui === "listening") stopCapture();
    else startCapture();
  };

  $("src-mic").addEventListener("change", updateSourceVisuals);
  $("src-loopback").addEventListener("change", updateSourceVisuals);
  updateSourceVisuals();

  $("btn-reset-speakers").onclick = async () => {
    const res = await fetch("/api/speakers/reset", { method: "POST" });
    if (!res.ok) toast("Reset failed", "error");
    // success feedback arrives via the speakers_reset broadcast
  };

  $("btn-clear").onclick = () => {
    $("transcript").innerHTML = "";
    state.segCount = 0;
    state.wordCount = 0;
    $("stat-segments").textContent = "0";
    $("stat-words").textContent = "0";
  };

  $("btn-export").onclick = async () => {
    const res = await fetch("/api/export.txt");
    if (!res.ok) { toast("Export failed", "error"); return; }
    const text = await res.text();
    if (!text.trim()) { toast("Nothing to export yet", "error"); return; }
    const blob = new Blob([text], { type: "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    // honor the server's timestamped filename so exports don't overwrite
    const dispo = res.headers.get("Content-Disposition") || "";
    const m = dispo.match(/filename=([^;\s]+)/);
    a.download = m ? m[1] : "transcript.txt";
    a.click();
    toast("Transcript downloaded", "success");
  };

  // auto-scroll management
  const t = $("transcript");
  t.addEventListener("scroll", () => {
    const atBottom = t.scrollHeight - t.scrollTop - t.clientHeight < 60;
    state.userScrolledUp = !atBottom;
    $("btn-scroll").classList.toggle("hidden", atBottom);
  });
  $("btn-scroll").onclick = () => {
    state.userScrolledUp = false;
    t.scrollTop = t.scrollHeight;
    $("btn-scroll").classList.add("hidden");
  };

  setUi("loading");
  loadDevices();
  connectWs();
});
