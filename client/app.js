import { PcmPlayer } from './player.js';
import { GenerationFilter, parseAudioFrame } from './gen_filter.js';

const PING_INTERVAL_MS = 10_000;
const BACKOFF_BASE_MS = 500;
const BACKOFF_MAX_MS = 10_000;
// Server close codes that mean "stop": reconnecting would defeat the idle/session/audio limits.
const TERMINAL_CLOSE = {
  4403: 'This site is not allowed to start calls here.',
  4429: 'Too many calls right now. Please try again later.',
  4408: 'Disconnected: no audio received (idle).',
  4409: 'Session time limit reached. Press Start talking to begin a new session.',
  4410: 'Audio limit for this session reached. Press Start talking to begin a new session.',
  4411: 'Conversation limit for this session reached. Press Start talking to begin a new session.',
};
const MAX_BUFFERED_BYTES = 256 * 1024; // drop mic frames rather than build a backlog
// Instant local barge-in: loud mic audio while the agent is audible cuts playback at once, before the server confirms.
const HINT_DB = -38;      // mic level (dBFS) that counts as "the user is talking"
const HINT_MS = 240;      // ... for this long in a row
const HINT_GRACE_MS = 400; // ignore the first moments of playback (start transients / echo)

const $ = (id) => document.getElementById(id);
const ui = {
  toggle: $('toggle'), mute: $('mute'), echo: $('echo'), echoWarn: $('echoWarn'), error: $('error'),
  meter: $('meter'), dot: $('dot'), conn: $('conn'), agent: $('agent'),
  rtt: $('rtt'), stats: $('stats'), transcript: $('transcript'), vad: $('vad'),
};
const stars = [...document.querySelectorAll('#stars .bar')]; // the mic level, as a row of bars
const STATE_LABEL = { idle: 'ready', listening: 'listening', thinking: 'thinking', speaking: 'speaking', interrupted: 'interrupted' };
const root = document.documentElement;
const setPage = (key, value) => { document.body.dataset[key] = value; }; // the page look is driven by data attributes

// Everything that must be cleaned up on Stop lives in this object.
let s = null;
const newSession = () => ({
  active: true, ws: null, ctx: null, stream: null, node: null, player: null,
  pingTimer: null, reconnectTimer: null, attempt: 0, pingSentAt: null,
  gens: new GenerationFilter(), genHeader: false, lastRtt: null,
  level: 0, muted: false, hintOk: false, loudMs: 0, playingSince: 0, rafId: 0, framesSent: 0, framesDropped: 0, bytesIn: 0, interim: {},
});

// ---------- UI helpers ----------
function setConn(text, kind = '') {
  ui.conn.textContent = text;
  ui.dot.className = 'dot ' + kind;
  setPage('conn', kind || 'off');
}
function setSpeaking(on) {
  ui.vad.textContent = on ? 'You: speaking' : 'You: quiet';
  ui.vad.classList.toggle('speaking', on);
  setPage('user', on ? 'speaking' : 'silent');
}
function showError(msg) { ui.error.textContent = msg || ''; }
function renderStats() {
  if (!s) { ui.stats.textContent = '-'; return; }
  ui.stats.textContent =
    `${s.framesSent} frames sent (${s.framesDropped} dropped), ${(s.bytesIn / 1024).toFixed(1)} KiB received` +
    ` @ ${s.ctx ? s.ctx.sampleRate : '?'} Hz -> 16000 Hz`;
}
function addTranscript({ role = 'user', text, final = true }) {
  if (typeof text !== 'string') return;
  let el = s.interim[role];
  if (final && text === '') { // empty final = the server dropped a partial line (e.g. cancelled answer)
    if (el) { el.remove(); delete s.interim[role]; }
    return;
  }
  if (!el) {
    el = document.createElement('div');
    const who = document.createElement('b');
    who.textContent = role === 'assistant' ? 'Agent' : 'You';
    el.append(who, document.createElement('span'));
    el.className = `line interim ${role}`;
    ui.transcript.append(el);
    s.interim[role] = el;
  }
  el.lastChild.textContent = text; // textContent, never innerHTML: transcript is untrusted
  if (final) {
    el.classList.remove('interim');
    delete s.interim[role];
  }
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

// ---------- Mic meter (animated at display rate, fed by the audio frames) ----------
function meterLoop() {
  if (!s) return;
  ui.meter.style.width = `${Math.round(s.level * 100)}%`;
  root.style.setProperty('--level', s.level.toFixed(2));
  const lit = Math.round(s.level * stars.length);
  stars.forEach((st, i) => st.classList.toggle('lit', i < lit));
  s.level *= 0.85; // fast attack (set on each frame), smooth decay
  s.rafId = requestAnimationFrame(meterLoop);
}
// Agent audio = 4-byte little-endian generation id + PCM16. A chunk of a cancelled (or older) generation is
// rejected: it must never play, whatever order things arrive in.
function acceptAgentAudio(me, data) {
  const frame = parseAudioFrame(data);
  if (!frame) return;
  const verdict = me.gens.accept(frame.gen);
  if (verdict === 'stale') return;
  if (verdict === 'first') send(me, { type: 'audio_received', generation_id: frame.gen, rtt_ms: me.lastRtt ?? undefined });
  me.player.enqueue(frame.payload, frame.gen);
}
function send(me, obj) {
  if (s === me && me.ws && me.ws.readyState === WebSocket.OPEN) me.ws.send(JSON.stringify(obj));
}
function markInterrupted(heard) {
  const lines = ui.transcript.querySelectorAll('.line.assistant');
  const el = lines[lines.length - 1];
  if (!el) return;
  const body = el.lastChild;
  const full = body.textContent;
  if (!heard) { el.remove(); return; } // nothing was heard: the answer never happened
  body.textContent = heard;
  const rest = full.startsWith(heard) ? full.slice(heard.length) : '';
  if (rest.trim()) {
    const cut = document.createElement('span');
    cut.className = 'cut';
    cut.textContent = rest;
    body.append(cut);
  }
  el.classList.add('interrupted');
}
function updateLevel(int16) {
  let sum = 0;
  for (let i = 0; i < int16.length; i++) sum += int16[i] * int16[i];
  const rms = Math.sqrt(sum / int16.length) / 32768;
  const db = 20 * Math.log10(rms || 1e-9); // dBFS
  s.level = Math.max(s.level, Math.min(1, Math.max(0, (db + 60) / 60))); // map -60..0 dB to 0..1
  return db;
}

// ---------- WebSocket ----------
function wsUrl() {
  return `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`;
}

function connect() {
  const me = s;
  setConn(me.attempt === 0 ? 'Connecting…' : 'Reconnecting…', 'wait');
  const ws = new WebSocket(wsUrl());
  ws.binaryType = 'arraybuffer';
  me.ws = ws;

  ws.onopen = () => {
    me.attempt = 0;
    setConn('Connected', 'on');
    sendPing();
    me.pingTimer = setInterval(heartbeat, PING_INTERVAL_MS);
  };
  ws.onmessage = (ev) => onServerMessage(me, ev.data);
  ws.onclose = (ev) => {
    if (s === me && me.ws === ws && TERMINAL_CLOSE[ev.code]) {
      showError(TERMINAL_CLOSE[ev.code]);
      stop();
      return;
    }
    handleSocketLoss(me, ws);
  };
  ws.onerror = () => { /* onclose always follows; handled there */ };
}

function handleSocketLoss(me, ws) {
  if (s !== me || me.ws !== ws || !me.active) return;
  clearInterval(me.pingTimer);
  me.pingTimer = null;
  me.pingSentAt = null;
  ui.rtt.textContent = '-';
  setSpeaking(false); // a new connection starts with a fresh server-side VAD
  const delay = Math.min(BACKOFF_MAX_MS, BACKOFF_BASE_MS * 2 ** me.attempt) * (0.8 + Math.random() * 0.4);
  me.attempt++;
  setConn(`Reconnecting in ${(delay / 1000).toFixed(1)}s…`, 'wait');
  me.reconnectTimer = setTimeout(() => { if (s === me && me.active) connect(); }, delay);
}

function sendPing() {
  if (s.ws && s.ws.readyState === WebSocket.OPEN) {
    s.pingSentAt = performance.now();
    s.ws.send(JSON.stringify({ type: 'ping' }));
  }
}

// Application-level heartbeat: if the previous ping never got a pong, the connection is
// dead even if the browser hasn't noticed (e.g. wifi dropped). Tear it down and reconnect.
function heartbeat() {
  if (s.pingSentAt !== null) {
    const dead = s.ws;
    dead.onopen = dead.onmessage = dead.onclose = dead.onerror = null;
    try { dead.close(); } catch { /* already closed */ }
    handleSocketLoss(s, dead);
    return;
  }
  sendPing();
}

function onServerMessage(me, data) {
  if (s !== me) return;
  if (typeof data !== 'string') { // binary = raw PCM16 audio from the agent
    me.bytesIn += data.byteLength;
    // Binary = the agent's voice (once the server announced an audio_format) or, in the ECHO_ENABLED
    // debug mode (no TTS), your own mic echoed back: only played if "Hear echo" is ticked.
    if (me.agentAudio && me.genHeader) { acceptAgentAudio(me, data); return; }
    if (me.agentAudio || ui.echo.checked) me.player.enqueue(data);
    return;
  }
  let msg;
  try { msg = JSON.parse(data); } catch { return; }
  if (!msg || typeof msg !== 'object') return;
  switch (msg.type) {
    case 'pong':
      if (me.pingSentAt !== null) {
        me.lastRtt = performance.now() - me.pingSentAt;
        ui.rtt.textContent = `${me.lastRtt.toFixed(1)} ms`;
        me.pingSentAt = null;
      }
      break;
    case 'state':
      if (typeof msg.state === 'string') { ui.agent.textContent = STATE_LABEL[msg.state] || msg.state; setPage('agent', msg.state); }
      break;
    case 'vad':
      setSpeaking(msg.speaking === true);
      break;
    case 'transcript':
      addTranscript(msg);
      break;
    case 'error':
      if (typeof msg.message === 'string') showError(msg.message);
      break;
    case 'audio_format': // the agent's voice: tell the player which sample rate the binary frames use
      if (Number.isInteger(msg.sample_rate) && msg.sample_rate >= 8000 && msg.sample_rate <= 48000) {
        me.player.setSampleRate(msg.sample_rate);
        me.agentAudio = true;
      }
      break;
    case 'clear_audio': // drop the queue and refuse every later chunk of that generation (or an older one)
      me.gens.cancel(msg.generation_id);
      me.player.flush();
      break;
    case 'features': // does this session allow interrupting the agent, and may we cut playback locally?
      me.hintOk = msg.barge_in === true && msg.browser_hint === true;
      me.genHeader = msg.generation_header === true;
      break;
    case 'interrupted': // the answer was cut off: show what the user heard, the rest faded
      markInterrupted(typeof msg.heard === 'string' ? msg.heard : '');
      break;
    default: // unknown type: ignore safely (forward compatibility)
  }
}

// ---------- Start / Stop ----------
async function start() {
  ui.toggle.disabled = true;
  showError('');
  s = newSession();
  const me = s;
  try {
    me.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    me.ctx = new AudioContext(); // default (hardware) rate; the worklet resamples to 16 kHz
    await me.ctx.resume();
    await me.ctx.audioWorklet.addModule('audio-worklet.js');

    me.player = new PcmPlayer(me.ctx, { sampleRate: 16000 });
    // Tell the server what is audible: it leaves its SPEAKING state only after the browser has really finished.
    // Every ack carries the generation id, so the server never confuses a late ack with the current answer.
    me.player.onPlaybackStart = (gen, t) => send(me, {
      type: 'playback_started', generation_id: me.genHeader ? gen : undefined, rtt_ms: me.lastRtt ?? undefined,
      audible_in_ms: Math.round(t.audibleInMs), receive_to_start_ms: Math.round(t.receiveToStartMs),
      stale_dropped: me.gens.stale,
    });
    me.player.onPlaybackEnd = (reason, gen, playedMs) => send(me, {
      type: 'playback_ended', generation_id: me.genHeader ? gen : undefined, reason, played_ms: playedMs,
      rtt_ms: me.lastRtt ?? undefined, stale_dropped: me.gens.stale,
    });
    me.node = new AudioWorkletNode(me.ctx, 'mic-processor', { numberOfOutputs: 1, outputChannelCount: [1] });
    me.node.port.onmessage = (ev) => onMicFrame(me, ev.data);
    const source = me.ctx.createMediaStreamSource(me.stream);
    const mute = me.ctx.createGain(); // worklet output is silent anyway; this keeps the graph "pulled"
    mute.gain.value = 0;
    source.connect(me.node).connect(mute).connect(me.ctx.destination);

    me.stream.getAudioTracks()[0].onended = () => { showError('Microphone disconnected.'); stop(); };
  } catch (err) {
    showError(err.name === 'NotAllowedError' ? 'Microphone permission denied.' : `Could not start: ${err.message}`);
    teardown(me);
    s = null;
    ui.toggle.disabled = false;
    return;
  }

  connect();
  me.rafId = requestAnimationFrame(meterLoop);
  me.statsTimer = setInterval(renderStats, 500);
  ui.toggle.textContent = 'End call';
  ui.mute.disabled = false;
  ui.toggle.classList.add('stop');
  setPage('running', '1');
  ui.toggle.disabled = false;
}

function checkBargeInHint(me, db) {
  const p = me.player;
  if (!me.hintOk || me.muted || !p || !p.playing) { me.loudMs = 0; me.playingSince = 0; return; }
  const now = performance.now();
  if (!me.playingSince) me.playingSince = now;
  if (now - me.playingSince < HINT_GRACE_MS) return;
  me.loudMs = db > HINT_DB ? me.loudMs + 20 : 0; // one worklet frame = 20 ms
  if (me.loudMs >= HINT_MS) {
    me.loudMs = 0;
    send(me, { type: 'barge_in_hint', generation_id: me.gens.current, played_ms: p.playedMs }); // BEFORE the flush: it triggers a playback_ended
    p.flush(); // instant: the agent goes quiet now, the server follows
  }
}

function onMicFrame(me, buf) {
  if (s !== me) return;
  if (me.muted) buf = new ArrayBuffer(buf.byteLength); // muted: send silence, so the server's VAD/idle timers keep working
  const db = updateLevel(new Int16Array(buf));
  checkBargeInHint(me, db);
  const ws = me.ws;
  if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < MAX_BUFFERED_BYTES) {
    ws.send(buf); // 640 bytes of PCM16
    me.framesSent++;
  } else {
    me.framesDropped++;
  }
}

function teardown(me) {
  me.active = false;
  clearInterval(me.pingTimer);
  clearTimeout(me.reconnectTimer);
  clearInterval(me.statsTimer);
  cancelAnimationFrame(me.rafId);
  if (me.ws) {
    me.ws.onopen = me.ws.onmessage = me.ws.onclose = me.ws.onerror = null;
    try { me.ws.close(1000); } catch { /* already closed */ }
  }
  if (me.node) { me.node.port.onmessage = null; me.node.disconnect(); }
  if (me.player) me.player.flush();
  if (me.stream) me.stream.getTracks().forEach((t) => { t.onended = null; t.stop(); });
  if (me.ctx && me.ctx.state !== 'closed') me.ctx.close().catch(() => {});
}

function stop() {
  if (!s) return;
  teardown(s);
  s = null;
  ui.toggle.textContent = 'Start talking';
  setMuted(false);
  ui.mute.disabled = true;
  ui.toggle.classList.remove('stop');
  ui.toggle.disabled = false;
  ui.meter.style.width = '0';
  root.style.setProperty('--level', '0');
  stars.forEach((st) => st.classList.remove('lit'));
  setPage('running', '0');
  setPage('agent', 'idle');
  ui.agent.textContent = 'idle';
  ui.rtt.textContent = '-';
  setSpeaking(false);
  setConn('Disconnected');
  renderStats();
}

function setMuted(on) {
  if (s) {
    s.muted = on;
    if (s.stream) s.stream.getAudioTracks().forEach((t) => { t.enabled = !on; });
  }
  ui.mute.setAttribute('aria-pressed', String(on));
  ui.mute.textContent = on ? 'Unmute' : 'Mute';
  setPage('muted', on ? '1' : '0');
}
ui.mute.addEventListener('click', () => { if (s) setMuted(!s.muted); });
ui.toggle.addEventListener('click', () => (s ? stop() : start()));
// "Hear echo" is a debug aid: only visible with ?debug=1 (the same player now plays the agent's voice).
if (new URLSearchParams(location.search).get('debug') === '1') $('echoLabel').hidden = false;
ui.echo.addEventListener('change', () => {
  ui.echoWarn.hidden = !ui.echo.checked;
  if (!ui.echo.checked && s) s.player.flush();
});
window.addEventListener('beforeunload', () => { if (s) teardown(s); });
