/* Real-Time Bilingual Meeting Transcription — frontend logic.
 *
 * UX state machine for the start button:
 *   loading (models not ready) → idle → starting → listening → idle
 * Audio level bars are the primary feedback that capture is alive.
 */

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- api
// state-changing routes require the CSRF token the server embeds in the
// page. A restarted backend issues a new one, so a 403 re-reads it once.
let csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";

async function refreshCsrf() {
  try {
    const html = await (await window.fetch("/", { cache: "no-store" })).text();
    const m = html.match(/name="csrf-token" content="([^"]+)"/);
    if (m) csrfToken = m[1];
  } catch (_) {}
}

async function api(url, opts = {}) {
  const send = () => window.fetch(url, {
    ...opts,
    headers: { ...(opts.headers || {}), "X-CSRF-Token": csrfToken },
  });
  let res = await send();
  if (res.status === 403) {
    await refreshCsrf();
    res = await send();
  }
  return res;
}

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
  loopbackMode: "system", // system | tab | window
  liveChannels: new Set(), // channels the current session actually started
  browserAudio: null,     // { stream, ctx, proc, ws } when using browser picker
  hardware: null,         // latest /api/hardware snapshot
  hwSwitching: false,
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
  $("model-text").textContent = text ? "· " + text : "";
  $("pill-model").className = "pill" + (ok ? " ok" : "");
  const sel = $("model-select");
  if (sel) sel.disabled = !ok || state.ui === "listening" || state.ui === "starting";
}

function syncModelSelect(modelSize, computeType) {
  const sel = $("model-select");
  if (!sel || !modelSize) return;
  const val = `${modelSize}|${computeType || "int8_float16"}`;
  const opts = Array.from(sel.options);
  if (opts.some(o => o.value === val)) {
    sel.value = val;
    return;
  }
  // On CPU mode compute_type is 'int8'; match the model_size entry cleanly
  const byModel = opts.find(o => o.value.startsWith(modelSize + "|"));
  if (byModel) sel.value = byModel.value;
}

function updateHardwareUi(hw, switching = false) {
  const toggle = $("toggle-gpu");
  const badge = $("hw-status-badge");
  const detail = $("hw-device-detail");
  if (!toggle || !badge || !detail) return;

  state.hwSwitching = Boolean(switching);
  if (hw) state.hardware = hw;
  const info = state.hardware;

  if (switching) {
    badge.className = "hw-badge switching";
    badge.textContent = "Switching…";
    toggle.disabled = true;
    detail.textContent = "Reloading STT & speaker models on target device…";
    return;
  }

  if (!info) return;
  const useGpu = info.provider === "cuda";
  toggle.checked = useGpu;
  toggle.disabled = !state.modelsReady || state.ui === "listening" || state.ui === "starting";

  try { localStorage.setItem("asr_use_gpu", useGpu ? "1" : "0"); } catch (_) {}

  if (info.fallback) {
    badge.className = "hw-badge warn";
    badge.textContent = "CPU Fallback";
    detail.textContent = info.fallback_reason || "No compatible GPU detected — running on CPU (int8)";
  } else if (useGpu) {
    badge.className = "hw-badge gpu";
    badge.textContent = "GPU: CUDA Active";
    const vram = info.vram_mb ? ` (${(info.vram_mb / 1024).toFixed(1)} GB)` : "";
    detail.textContent = `${info.gpu_name || "CUDA GPU"}${vram} · ${info.compute_type || "int8_float16"}`;
  } else {
    badge.className = "hw-badge cpu";
    badge.textContent = "CPU Mode";
    const threads = info.cpu_threads || 4;
    detail.textContent = `${threads}-thread CPU · ${info.compute_type || "int8"}` +
      (info.gpu_available ? " (GPU available)" : " (no CUDA GPU detected)");
  }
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
    // the hero belongs to an EMPTY transcript only - after a stop the rows
    // of the session are still on screen and the two must not overlap
    const hasRows = !!document.querySelector("#transcript .seg.final");
    $("empty-state")?.classList.toggle("hidden", hasRows);
  } else if (next === "starting") {
    btn.disabled = true;
    btn.classList.add("starting");
    txt.textContent = "Starting…";
  } else if (next === "listening") {
    btn.classList.add("listening");
    txt.textContent = "Stop";
    $("empty-state")?.classList.add("hidden");
  }
  // device & model selects only editable while idle
  $("mic-device").disabled = next !== "idle" && next !== "loading";
  $("loopback-device").disabled = next !== "idle" && next !== "loading";
  $("src-mic").disabled = next !== "idle" && next !== "loading";
  $("src-loopback").disabled = next !== "idle" && next !== "loading";
  const modelSel = $("model-select");
  if (modelSel) modelSel.disabled = !state.modelsReady || next !== "idle";
  const gpuToggle = $("toggle-gpu");
  if (gpuToggle) gpuToggle.disabled = state.hwSwitching || !state.modelsReady || next !== "idle";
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
  const mergeable = keys.filter(k => k !== "You");
  // UNKNOWN / "?" are the unattributed bucket, not a voice: merging INTO
  // them cannot move a voice profile, so they are sources only
  const mergeTargets = mergeable.filter(k => k !== "UNKNOWN" && k !== "?");
  const mergeToggleBtn = $("btn-merge-speakers");
  const mergeBar = $("speaker-merge-bar");
  if (mergeToggleBtn) {
    mergeToggleBtn.classList.toggle("hidden", mergeable.length < 2);
    if (mergeable.length < 2 && mergeBar) mergeBar.classList.add("hidden");
  }
  if (mergeBar && mergeable.length >= 2) {
    const srcSel = $("merge-source");
    const tgtSel = $("merge-target");
    if (srcSel && tgtSel) {
      srcSel.innerHTML = "";
      tgtSel.innerHTML = "";
      for (const k of mergeable) {
        const o1 = document.createElement("option");
        o1.value = k;
        o1.textContent = speakerName(k);
        srcSel.appendChild(o1);
      }
      for (const k of mergeTargets) {
        const o2 = document.createElement("option");
        o2.value = k;
        o2.textContent = speakerName(k);
        tgtSel.appendChild(o2);
      }
      if (mergeable.length >= 2 && mergeTargets.length) {
        tgtSel.value = mergeTargets[0];
        srcSel.value = [...mergeable].reverse().find(k => k !== tgtSel.value) || mergeable[0];
      }
    }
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
      const res = await api("/api/rename?label=" + encodeURIComponent(label) +
                  "&name=" + encodeURIComponent(name), { method: "POST" });
      if (!res.ok) {
        // rejected (overlong/invalid): restore the real name - without this
        // the input kept showing a value Export TXT never used
        input.value = speakerName(label);
        toast("Rename rejected by server", "error", 5000);
        return;
      }
      state.speakers[label] = name;
      updateSpeakerNames();
      renderSpeakers();
    };
    row.appendChild(chip);
    row.appendChild(input);

    if (label !== "You") {
      const menuBtn = document.createElement("button");
      menuBtn.className = "speaker-menu-btn";
      menuBtn.title = `Actions for ${label}`;
      menuBtn.textContent = "⋮";
      menuBtn.onclick = (e) => {
        e.stopPropagation();
        const wasOpen = !!row.querySelector(".speaker-menu");
        document.querySelectorAll(".speaker-menu").forEach(m => m.remove());
        if (wasOpen) return;

        const menu = document.createElement("div");
        menu.className = "speaker-menu";
        const targets = mergeTargets.filter(t => t !== label);
        if (targets.length) {
          for (const target of targets) {
            const item = document.createElement("button");
            item.className = "speaker-menu-item";
            item.textContent = `Merge into ${speakerName(target)}`;
            item.onclick = async () => {
              menu.remove();
              const res = await api(
                "/api/speakers/merge?source=" + encodeURIComponent(label) +
                "&target=" + encodeURIComponent(target),
                { method: "POST" }
              );
              if (!res.ok) toast("Merge failed: " + await mergeError(res), "error");
            };
            menu.appendChild(item);
          }
        } else {
          const none = document.createElement("div");
          none.className = "speaker-menu-item disabled";
          none.textContent = "No other speaker to merge into";
          menu.appendChild(none);
        }
        const del = document.createElement("button");
        del.className = "speaker-menu-item danger";
        del.textContent = `Delete ${speakerName(label)}`;
        del.onclick = async () => {
          menu.remove();
          const lines = [...document.querySelectorAll(".seg .speaker")]
            .filter(el => el.dataset.raw === label).length;
          const msg = lines
            ? `Delete ${speakerName(label)}? This also removes ${lines} transcript line${lines === 1 ? "" : "s"}. This cannot be undone.`
            : `Delete ${speakerName(label)}? The voice profile is forgotten; if the person keeps talking they enroll as a new speaker.`;
          if (!confirm(msg)) return;
          const res = await api(
            "/api/speakers/delete?label=" + encodeURIComponent(label),
            { method: "POST" }
          );
          if (!res.ok) toast("Delete failed: " + await mergeError(res), "error");
          // success feedback arrives via the speaker_deleted broadcast
        };
        menu.appendChild(del);
        row.appendChild(menu);
        // any click elsewhere closes the menu (deferred so this opening
        // click does not immediately close it)
        setTimeout(() => {
          document.addEventListener("click", () => menu.remove(), { once: true });
        }, 0);
      };
      row.appendChild(menuBtn);
    }

    list.appendChild(row);
  }
}

async function mergeError(res) {
  try {
    const data = await res.json();
    return data.error || data.detail || res.status;
  } catch (_) {
    return res.status;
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

function clearTranscriptRows() {
  document.querySelectorAll("#transcript .seg").forEach((el) => el.remove());
  state.activePartials = {};
  state.segCount = 0;
  state.wordCount = 0;
  $("stat-segments").textContent = "0";
  $("stat-words").textContent = "0";
  $("empty-state")?.classList.remove("hidden");
}

function langBadge(lang) {
  if (!lang) return "";
  return `<span class="lang-badge">${escapeHtml(String(lang))}</span>`;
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
  // built node by node: labels and text come from the server (and from a
  // restored backup), so none of it may be parsed as markup
  const meta = document.createElement("div");
  meta.className = "meta";
  const spk = document.createElement("span");
  spk.className = "speaker " + speakerClass(label);
  spk.dataset.raw = label;
  spk.textContent = speakerName(label);
  const when = document.createElement("span");
  when.textContent = time.toLocaleTimeString();
  meta.append(spk, when);
  if (ev.language) {
    const lang = document.createElement("span");
    lang.className = "lang-badge";
    lang.textContent = ev.language;
    meta.append(lang);
  }
  if (ev.low_confidence) {
    const conf = document.createElement("span");
    conf.className = "conf-badge";
    conf.title = "low confidence audio";
    conf.textContent = "?";
    meta.append(conf);
  }
  const body = document.createElement("div");
  body.className = "text";
  body.textContent = ev.text;
  seg.append(meta, body);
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
      <span class="speaker ${speakerClass(speaker)}" data-raw="${escapeHtml(speaker)}">${escapeHtml(speakerName(speaker))}</span>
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
        <span class="speaker ${speakerClass(speaker)}" data-raw="${escapeHtml(speaker)}">${escapeHtml(speakerName(speaker))}</span>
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
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function maybeScroll() {
  const t = $("transcript");
  if (!state.userScrolledUp) t.scrollTop = t.scrollHeight;
}

// ---------------------------------------------------------------- devices
async function loadDevices() {
  try {
    const res = await api("/api/devices");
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
const TARGET_SAMPLE_RATE = 16000;
const BLOCK_SAMPLES = 1600; // 100 ms at 16 kHz

function setLoopbackModeLabel(mode, detail) {
  const el = $("loopback-mode-label");
  if (!el) return;
  if (mode === "app" && detail) {
    el.textContent = "— " + detail;
    return;
  }
  const labels = { system: "— system", tab: "— browser tab", app: "— app" };
  el.textContent = labels[mode] || "— system";
}

async function loadAudioSessions() {
  const sel = $("app-session-select");
  const card = $("picker-card-app");
  const badge = $("app-support-badge");
  const desc = $("app-picker-desc");
  const row = $("picker-app-row");
  if (!sel || !card) return false;

  try {
    const res = await api("/api/audio-sessions");
    const data = await res.json();
    if (!data.supported) {
      card.classList.add("disabled");
      card.dataset.unsupported = "true";
      badge.textContent = "Needs Win 10 20348+";
      badge.classList.add("warn");
      desc.textContent = "Not supported on this Windows build — Entire System audio will be used instead.";
      row.classList.add("hidden");
      return false;
    }

    card.classList.remove("disabled");
    delete card.dataset.unsupported;
    badge.textContent = "Per-App";
    badge.classList.remove("warn");
    desc.textContent = "Capture audio from a single desktop app (Zoom, Discord, Teams, etc.) without virtual cables";
    row.classList.remove("hidden");

    const prev = sel.value;
    sel.innerHTML = "";
    const sessions = data.sessions || [];
    if (!sessions.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No active audio apps found (play audio first)";
      sel.appendChild(opt);
      return true;
    }
    for (const s of sessions) {
      const opt = document.createElement("option");
      opt.value = String(s.pid);
      opt.dataset.name = s.name;
      const dot = s.active ? "● " : "";
      const title = s.title ? ` — ${s.title.slice(0, 28)}` : "";
      opt.textContent = `${dot}${s.name}${title}`;
      sel.appendChild(opt);
    }
    if (prev && Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;
    return true;
  } catch (_) {
    return false;
  }
}

function openAudioPicker() {
  return new Promise((resolve) => {
    const modal = $("audio-picker-modal");
    const cards = Array.from(modal.querySelectorAll(".picker-card"));
    const radios = Array.from(modal.querySelectorAll('input[name="audio-source-mode"]'));
    const appSelect = $("app-session-select");
    const refreshBtn = $("btn-refresh-apps");

    const syncSelection = (mode) => {
      for (const c of cards) c.classList.toggle("selected", c.dataset.mode === mode);
      for (const r of radios) r.checked = (r.value === mode);
    };
    syncSelection(state.loopbackMode || "system");

    loadAudioSessions().then((supported) => {
      if (!supported && state.loopbackMode === "app") {
        syncSelection("system");
      }
    });

    const cleanup = (result) => {
      modal.classList.add("hidden");
      modal.removeEventListener("click", onBackdrop);
      document.removeEventListener("keydown", onKey);
      $("picker-cancel").onclick = null;
      $("picker-close").onclick = null;
      $("picker-confirm").onclick = null;
      if (refreshBtn) refreshBtn.onclick = null;
      for (const c of cards) c.onclick = null;
      resolve(result);
    };

    const onBackdrop = (e) => { if (e.target === modal) cleanup(null); };
    const onKey = (e) => { if (e.key === "Escape") cleanup(null); };

    for (const c of cards) {
      c.onclick = (e) => {
        if (c.dataset.unsupported === "true") {
          toast("Per-app capture requires Windows 10 20348+ / Windows 11; using Entire System", "info");
          syncSelection("system");
          return;
        }
        syncSelection(c.dataset.mode);
      };
    }
    if (appSelect) {
      appSelect.onclick = (e) => { e.stopPropagation(); syncSelection("app"); };
      appSelect.onchange = () => syncSelection("app");
    }
    if (refreshBtn) {
      refreshBtn.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        loadAudioSessions();
      };
    }

    $("picker-cancel").onclick = () => cleanup(null);
    $("picker-close").onclick = () => cleanup(null);
    $("picker-confirm").onclick = () => {
      const checked = radios.find(r => r.checked);
      const mode = checked ? checked.value : "system";
      if (mode === "app") {
        const card = $("picker-card-app");
        if (card?.dataset.unsupported === "true") {
          cleanup({ mode: "system" });
          return;
        }
        const pid = appSelect?.value ? parseInt(appSelect.value, 10) : null;
        if (!pid) {
          toast("Select an app playing audio (or click ↻ to refresh)", "error");
          return;
        }
        const procName = appSelect.selectedOptions[0]?.dataset.name || "App";
        cleanup({ mode: "app", pid, procName });
        return;
      }
      cleanup({ mode });
    };

    modal.addEventListener("click", onBackdrop);
    document.addEventListener("keydown", onKey);
    modal.classList.remove("hidden");
  });
}

function downsampleLinear(input, inRate, outRate) {
  if (inRate === outRate) return input;
  const ratio = inRate / outRate;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] || 0;
    const b = input[Math.min(idx + 1, input.length - 1)] || 0;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function stopBrowserAudio() {
  const ba = state.browserAudio;
  if (!ba) return;
  state.browserAudio = null;
  try { ba.proc?.disconnect(); } catch (_) {}
  try { ba.source?.disconnect(); } catch (_) {}
  try { ba.ctx?.close(); } catch (_) {}
  try { ba.stream?.getTracks().forEach(t => t.stop()); } catch (_) {}
  try { ba.ws?.close(); } catch (_) {}
}

async function startBrowserAudio(mode) {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    throw new Error("Browser tab/window audio capture is not supported here");
  }
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: { displaySurface: mode === "tab" ? "browser" : "window" },
    audio: {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
    preferCurrentTab: false,
  });

  // Audio-only: immediately stop video tracks so no screen video is captured.
  for (const vt of stream.getVideoTracks()) {
    vt.stop();
    stream.removeTrack(vt);
  }

  const audioTracks = stream.getAudioTracks();
  if (!audioTracks.length) {
    stream.getTracks().forEach(t => t.stop());
    throw new Error("No audio track shared — check 'Share audio' or use Entire System");
  }

  const surface = audioTracks[0].getSettings?.().displaySurface;
  if (surface === "monitor") {
    toast("Sharing Entire Screen audio (includes all open tabs/apps; use Browser Tab to isolate one tab)", "info", 6500);
  }

  audioTracks[0].onended = () => {
    // the user ended the share from the browser's own UI: only the shared
    // channel is gone - the microphone must keep capturing. The server
    // removes the external channel when the socket closes and idles the
    // pipeline itself if nothing else is feeding it.
    if (!state.browserAudio) return;
    stopBrowserAudio();
    setSourceState("loopback", "off");
    waveIdle("loopback", true);
    if (state.ui === "listening") {
      toast(state.liveChannels?.has("mic")
        ? "Shared audio stopped — microphone still listening"
        : "Shared audio stopped", "info");
    }
  };

  state.browserAudio = { stream };
}

// second half of browser capture: the server only accepts audio on a channel
// the current /api/start registered, from a socket carrying that session's
// token - so the socket opens after start, not before
async function connectBrowserAudio(token) {
  const ba = state.browserAudio;
  if (!ba?.stream) throw new Error("No shared audio stream");
  if (!token) throw new Error("Server did not authorize browser audio");
  const stream = ba.stream;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(
    `${proto}://${location.host}/ws/audio/loopback?token=${encodeURIComponent(token)}`);
  ws.binaryType = "arraybuffer";
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = () => reject(new Error("Audio WebSocket connection failed"));
  });

  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (ctx.state === "suspended") await ctx.resume();
  const source = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);

  let pending = new Float32Array(0);
  proc.onaudioprocess = (ev) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    const mono = ev.inputBuffer.getChannelData(0);
    const resampled = downsampleLinear(mono, ctx.sampleRate, TARGET_SAMPLE_RATE);
    const merged = new Float32Array(pending.length + resampled.length);
    merged.set(pending, 0);
    merged.set(resampled, pending.length);
    let offset = 0;
    while (offset + BLOCK_SAMPLES <= merged.length) {
      const chunk = merged.slice(offset, offset + BLOCK_SAMPLES);
      ws.send(chunk.buffer);
      offset += BLOCK_SAMPLES;
    }
    pending = merged.slice(offset);
  };

  source.connect(proc);
  proc.connect(ctx.destination);

  state.browserAudio = { stream, ctx, source, proc, ws };
}

async function startCapture() {
  const micOn = $("src-mic").checked;
  const loopbackOn = $("src-loopback").checked;
  if (!micOn && !loopbackOn) { toast("Select at least one audio source", "error"); return; }

  let pick = { mode: "system" };
  if (loopbackOn) {
    pick = await openAudioPicker();
    if (!pick) return; // user cancelled
    state.loopbackMode = pick.mode;
    setLoopbackModeLabel(pick.mode, pick.procName);
  }

  setUi("starting");

  const hwKinds = [];
  const extKinds = [];
  if (micOn) hwKinds.push("mic");
  if (loopbackOn) {
    if (pick.mode === "system" || pick.mode === "app") {
      hwKinds.push("loopback");
    } else {
      try {
        await startBrowserAudio(pick.mode);
        extKinds.push("loopback");
      } catch (e) {
        stopBrowserAudio();
        setUi("idle");
        if (e.name !== "NotAllowedError") {
          toast(e.message || "Audio capture cancelled", "error", 6000);
        } else {
          toast("Audio share cancelled", "info");
        }
        return;
      }
    }
  }

  const params = new URLSearchParams({ kinds: hwKinds.join(",") });
  if (extKinds.length) params.set("external_channels", extKinds.join(","));
  if ($("mic-device").value) params.set("mic_device", $("mic-device").value);
  if (pick.mode === "system" && $("loopback-device").value) {
    params.set("loopback_device", $("loopback-device").value);
  }
  if (pick.mode === "app" && pick.pid) {
    params.set("loopback_pid", String(pick.pid));
    if (pick.procName) params.set("loopback_proc_name", pick.procName);
  }

  try {
    const res = await api("/api/start?" + params, { method: "POST" });
    const data = await res.json();
    if (!res.ok || data.error) {
      stopBrowserAudio();
      setUi("idle");
      toast("Start failed: " + (data.detail || data.error || res.status), "error", 7000);
      return;
    }
    if (data.fallback) {
      toast(data.fallback, "info", 7000);
      setLoopbackModeLabel("system");
    }
    // errors per channel are reported even when overall start succeeds
    for (const [kind, err] of Object.entries(data.errors || {})) {
      toast(`${kind}: ${err}`, "error", 7000);
      setSourceState(kind, "error");
    }
    if (!data.started?.length && !data.already) {
      stopBrowserAudio();
      setUi("idle");
      toast("No audio source could be started — see errors above", "error", 7000);
      return;
    }
    if (extKinds.length) {
      try {
        await connectBrowserAudio(data.audio_token);
      } catch (e) {
        await stopCapture();
        toast("Start failed: " + (e.message || "browser audio"), "error", 7000);
        return;
      }
    }
    state.liveChannels = new Set(data.started || []);
    for (const kind of data.started || []) {
      setSourceState(kind, "live");
      waveIdle(kind, false);
    }
    setUi("listening");
    state.latencySamples = [];
    $("pill-latency")?.classList.add("hidden");
    startDurationTimer();
    toast("Listening — speak or play meeting audio", "success");
  } catch (e) {
    stopBrowserAudio();
    setUi("idle");
    toast("Start failed: " + e.message, "error", 7000);
  }
}

async function stopCapture() {
  stopBrowserAudio();
  await api("/api/stop", { method: "POST" });
  state.liveChannels = new Set();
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
    api("/api/status").then(r => r.json()).then(st => {
      state.modelsReady = st.models_ready;
      if (st.running) {
        setUi("listening");
        startDurationTimer();
        // /api/status exposes capture as {kind: {alive, ...}}, not a list
        for (const [kind, info] of Object.entries(st.capture || {})) {
          if (info && info.alive) {
            state.liveChannels.add(kind);
            setSourceState(kind, "live");
            waveIdle(kind, false);
          }
        }
      } else {
        setUi(st.models_ready ? "idle" : "loading");
      }
      if (st.config) syncModelSelect(st.config.model_size, st.config.compute_type);
      if (st.hardware) updateHardwareUi(st.hardware, false);
      if (st.models_ready) setModelStatus("ready", true);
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
      // rows already on the page are dropped first: after a backend restart
      // (or a reconnect) the snapshot is the truth, and replaying it on top
      // of old rows showed lines Export TXT no longer contained
      clearTranscriptRows();
      state.speakers = {};
      state.speakerOrder = [];
      for (const [label, name] of Object.entries(ev.speaker_names || {})) {
        state.speakers[label] = name;
        if (label !== "You") state.speakerOrder.push(label);
      }
      for (const seg of ev.segments || []) {
        addFinal({ ...seg, type: "final" }, true);
      }
      if (ev.hardware) updateHardwareUi(ev.hardware, false);
      renderSpeakers();
      break;
    }

    case "hardware_status":
      updateHardwareUi(ev.hardware, Boolean(ev.switching));
      if (!ev.switching && ev.error) {
        toast("Hardware switch failed: " + ev.error, "error", 7000);
      } else if (!ev.switching && ev.hardware) {
        if (ev.hardware.fallback) {
          toast(ev.hardware.fallback_reason || "No compatible GPU detected — fell back to CPU", "error", 7000);
        } else if (ev.hardware.provider === "cuda") {
          toast(`GPU acceleration enabled (${ev.hardware.gpu_name || "CUDA"})`, "success");
        } else {
          toast("Switched to CPU mode (int8)", "info");
        }
      }
      break;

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
      if (ev.model_size) syncModelSelect(ev.model_size, ev.compute_type);
      if (ev.hardware) updateHardwareUi(ev.hardware, false);
      if (ev.ready) {
        // also the outcome of a failed switch the server rolled back: the
        // previous model is serving again, so controls come back and the
        // selector (synced above) shows what is actually loaded
        state.modelsReady = true;
        setModelStatus("ready", true);
        if (state.ui === "loading") setUi("idle");
        if (ev.error) {
          toast(`Model switch failed — still on ${ev.model_size || "previous model"}: ${ev.message}`, "error", 8000);
        }
      } else if (ev.error) {
        state.modelsReady = false;
        setModelStatus("load failed", false);
        toast("Model load failed: " + ev.message, "error", 8000);
      } else {
        state.modelsReady = false;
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
      // server forgot all voice centroids; clear sidebar speaker list so new
      // voices enroll fresh, while leaving already-rendered transcript text intact
      state.speakers = state.speakers.You !== undefined ? { You: state.speakers.You } : {};
      state.speakerOrder = [];
      renderSpeakers();
      toast("Speakers cleared - new voices enroll fresh", "success");
      break;

    case "speakers_merged":
      document.querySelectorAll(".seg .speaker").forEach((el) => {
        if (el.dataset.raw === ev.source) {
          el.dataset.raw = ev.target;
          el.textContent = speakerName(ev.target);
          el.className = "speaker " + speakerClass(ev.target);
        }
      });
      delete state.speakers[ev.source];
      state.speakerOrder = state.speakerOrder.filter(s => s !== ev.source);
      renderSpeakers();
      toast(ev.merged_centroid === false
        ? `Merged ${ev.source} → ${speakerName(ev.target)} (history only — ${ev.source} had no voice profile)`
        : `Merged ${ev.source} → ${speakerName(ev.target)}`, "success");
      break;

    case "speaker_deleted":
      document.querySelectorAll(".seg .speaker").forEach((el) => {
        if (el.dataset.raw === ev.label) {
          const row = el.closest(".seg");
          if (row) row.remove();
        }
      });
      delete state.speakers[ev.label];
      state.speakerOrder = state.speakerOrder.filter(s => s !== ev.label);
      renderSpeakers();
      toast(ev.removed
        ? `Deleted ${ev.label} and ${ev.removed} transcript line${ev.removed === 1 ? "" : "s"}`
        : `Deleted ${ev.label}`, "success");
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
    const res = await api("/api/speakers/reset", { method: "POST" });
    if (!res.ok) toast("Reset failed", "error");
    // success feedback arrives via the speakers_reset broadcast
  };

  $("toggle-gpu").onchange = async (e) => {
    const wantGpu = e.target.checked;
    if (wantGpu && state.hardware && !state.hardware.gpu_available) {
      toast("No compatible CUDA GPU detected — staying on CPU Fallback", "error", 6500);
      e.target.checked = false;
      updateHardwareUi({ ...state.hardware, fallback: true, fallback_reason: "No compatible CUDA GPU detected — running on CPU (int8)" }, false);
      return;
    }
    state.modelsReady = false;
    setUi("loading");
    updateHardwareUi(state.hardware, true);
    setModelStatus(wantGpu ? "switching to GPU…" : "switching to CPU…", false);
    try {
      const res = await api("/api/hardware", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_gpu: wantGpu }),
      });
      if (!res.ok) {
        toast("Hardware switch failed", "error");
        updateHardwareUi(state.hardware, false);
      }
    } catch (err) {
      toast("Hardware switch failed: " + err.message, "error");
      updateHardwareUi(state.hardware, false);
    }
  };

  $("model-select").onchange = async (e) => {
    const [modelSize, computeType] = e.target.value.split("|");
    state.modelsReady = false;
    setUi("loading");
    setModelStatus(`loading ${modelSize}…`, false);
    try {
      const res = await api(
        "/api/model?model_size=" + encodeURIComponent(modelSize) +
        "&compute_type=" + encodeURIComponent(computeType),
        { method: "POST" }
      );
      if (!res.ok) toast("Model switch failed", "error");
    } catch (err) {
      toast("Model switch failed: " + err.message, "error");
    }
  };

  $("btn-restart-server").onclick = async () => {
    const btn = $("btn-restart-server");
    btn.disabled = true;
    stopBrowserAudio();
    stopDurationTimer();
    for (const ch of ["mic", "loopback"]) { waveIdle(ch, true); setSourceState(ch, "off"); }
    const prevUi = state.ui;
    state.modelsReady = false;
    setUi("loading");
    setModelStatus("restarting backend…", false);
    toast("Restarting backend processes…", "info");
    try {
      const res = await api("/api/restart", { method: "POST" });
      if (!res.ok) {
        // the backend aborts the restart when the transcript backup cannot
        // be written - nothing was torn down, so restore the UI as it was
        const data = await res.json().catch(() => ({}));
        toast("Restart aborted: " + (data.error || res.status), "error", 9000);
        state.modelsReady = true;
        setUi(prevUi === "loading" ? "idle" : prevUi);
        setModelStatus("models ready", true);
        btn.disabled = false;
        return;
      }
    } catch (_) {
      // Expected if uvicorn closes the connection during restart; WS auto-reconnects
    } finally {
      setTimeout(() => { btn.disabled = false; }, 3000);
    }
  };

  $("btn-merge-speakers").onclick = () => {
    $("speaker-merge-bar")?.classList.toggle("hidden");
  };

  $("btn-do-merge").onclick = async () => {
    const source = $("merge-source")?.value;
    const target = $("merge-target")?.value;
    if (!source || !target || source === target) {
      toast("Choose two different speakers to merge", "error");
      return;
    }
    const res = await api(
      "/api/speakers/merge?source=" + encodeURIComponent(source) +
      "&target=" + encodeURIComponent(target),
      { method: "POST" }
    );
    if (!res.ok) toast("Merge failed: " + await mergeError(res), "error");
    else $("speaker-merge-bar")?.classList.add("hidden");
  };

  $("btn-clear").onclick = () => {
    $("transcript").innerHTML = "";
    state.segCount = 0;
    state.wordCount = 0;
    $("stat-segments").textContent = "0";
    $("stat-words").textContent = "0";
  };

  $("btn-export").onclick = async () => {
    const res = await api("/api/export.txt");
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
