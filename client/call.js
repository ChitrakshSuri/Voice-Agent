// Voice call over the existing /ws protocol: mic -> worklet -> server, agent audio -> PcmPlayer.
import { PcmPlayer } from './player.js';
import { GenerationFilter, parseAudioFrame } from './gen_filter.js';

const PING_MS = 10_000, BACKOFF_BASE = 500, BACKOFF_MAX = 10_000, MAX_BUFFERED = 256 * 1024;
const HINT_DB = -38, HINT_MS = 240, HINT_GRACE_MS = 400;
// closes that mean "stop": reconnecting would defeat the limits
const TERMINAL = {
  4403: 'This site is not allowed to start calls here.',
  4408: 'The call ended: no audio was received.',
  4409: 'Time limit reached.',
  4410: 'Audio limit for this call reached.',
  4411: 'Conversation limit for this call reached.',
  4429: 'Too many calls right now. Please try again later.',
};

export class VoiceCall {
  /** cb: onStatus(text), onAgentState(state), onUserSpeaking(bool), onCaption(role, text, final), onInterrupted(heard),
   *      onLevel(0..1), onFeatures({maxSessionS, mode}), onMode(mode, accepted), onEnd(reason|null), getHistory() */
  constructor(cb) {
    this.cb = cb; this.active = false; this.muted = false; this.attempt = 0; this.gens = new GenerationFilter();
    this.level = 0; this.lastRtt = null; this.pingSentAt = null; this.interim = {}; this.hintOk = false; this.genHeader = false;
    this.agentAudio = false; this.loudMs = 0; this.playingSince = 0; this.seeded = false; this.mode = 'balanced';
  }

  async start(mode) {
    this.mode = mode; this.active = true;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      this.ctx = new AudioContext();
      await this.ctx.resume();
      await this.ctx.audioWorklet.addModule(new URL('./audio-worklet.js', import.meta.url));
      this.player = new PcmPlayer(this.ctx, { sampleRate: 16000 });
      // a tap on the agent's output (real level of what is audible; the player itself is untouched)
      this.an = this.ctx.createAnalyser(); this.an.fftSize = 512; this.anBuf = new Uint8Array(this.an.fftSize);
      this.player.output.connect(this.an);
      this.player.onPlaybackStart = (gen, t) => this.send({
        type: 'playback_started', generation_id: this.genHeader ? gen : undefined, rtt_ms: this.lastRtt ?? undefined,
        audible_in_ms: Math.round(t.audibleInMs), receive_to_start_ms: Math.round(t.receiveToStartMs), stale_dropped: this.gens.stale,
      });
      this.player.onPlaybackEnd = (reason, gen, playedMs) => this.send({
        type: 'playback_ended', generation_id: this.genHeader ? gen : undefined, reason, played_ms: playedMs,
        rtt_ms: this.lastRtt ?? undefined, stale_dropped: this.gens.stale,
      });
      this.node = new AudioWorkletNode(this.ctx, 'mic-processor', { numberOfOutputs: 1, outputChannelCount: [1] });
      this.node.port.onmessage = (ev) => this.onMic(ev.data);
      const src = this.ctx.createMediaStreamSource(this.stream);
      const sink = this.ctx.createGain(); sink.gain.value = 0;
      src.connect(this.node).connect(sink).connect(this.ctx.destination);
      this.stream.getAudioTracks()[0].onended = () => this.end('Microphone disconnected.');
    } catch (err) {
      this.teardown();
      throw new Error(err.name === 'NotAllowedError' ? 'Microphone permission was denied.' : `Could not start the call: ${err.message}`);
    }
    this.connect();
    this.raf = requestAnimationFrame(() => this.levelLoop());
  }

  levelLoop() {
    if (!this.active) return;
    this.cb.onLevel?.(this.level);
    this.level *= 0.85;
    this.raf = requestAnimationFrame(() => this.levelLoop());
  }

  /** real signal levels, 0..1 */
  micLevel() { return this.muted ? 0 : this.level; }
  outLevel() {
    if (!this.an) return 0;
    this.an.getByteTimeDomainData(this.anBuf);
    let sum = 0; for (let i = 0; i < this.anBuf.length; i++) { const v = (this.anBuf[i] - 128) / 128; sum += v * v; }
    return Math.min(1, Math.sqrt(sum / this.anBuf.length) * 3.2);
  }

  send(obj) { if (this.active && this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj)); }

  connect() {
    this.cb.onStatus?.(this.attempt ? 'Reconnecting…' : 'Connecting…');
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;
    ws.onopen = () => {
      this.attempt = 0; this.cb.onStatus?.('Connected');
      this.send({ type: 'set_mode', mode: this.mode });
      const h = this.cb.getHistory?.() || [];
      if (h.length && !this.seeded) this.send({ type: 'seed_context', history: h });
      this.seeded = true;
      this.pingSentAt = null; this.sendPing();
      this.pingTimer = setInterval(() => this.heartbeat(), PING_MS);
    };
    ws.onmessage = (ev) => this.onMessage(ev.data);
    ws.onclose = (ev) => {
      if (this.ws !== ws || !this.active) return;
      if (TERMINAL[ev.code]) return this.end(TERMINAL[ev.code], ev.code);
      this.loss(ws);
    };
    ws.onerror = () => {};
  }

  loss(ws) {
    if (!this.active || this.ws !== ws) return;
    clearInterval(this.pingTimer); this.pingSentAt = null;
    this.cb.onUserSpeaking?.(false);
    const delay = Math.min(BACKOFF_MAX, BACKOFF_BASE * 2 ** this.attempt) * (0.8 + Math.random() * 0.4);
    this.attempt++;
    this.cb.onStatus?.('Reconnecting…');
    this.reconnectTimer = setTimeout(() => { if (this.active) this.connect(); }, delay);
  }

  sendPing() { if (this.ws?.readyState === WebSocket.OPEN) { this.pingSentAt = performance.now(); this.ws.send('{"type":"ping"}'); } }
  heartbeat() {
    if (this.pingSentAt !== null) { // no pong for a whole interval: the link is dead
      const dead = this.ws; dead.onopen = dead.onmessage = dead.onclose = dead.onerror = null;
      try { dead.close(); } catch { /* closed */ }
      this.loss(dead); return;
    }
    this.sendPing();
  }

  onMessage(data) {
    if (typeof data !== 'string') {
      if (this.agentAudio && this.genHeader) {
        const f = parseAudioFrame(data); if (!f) return;
        const v = this.gens.accept(f.gen); if (v === 'stale') return;
        if (v === 'first') this.send({ type: 'audio_received', generation_id: f.gen, rtt_ms: this.lastRtt ?? undefined });
        this.player.enqueue(f.payload, f.gen);
      } else if (this.agentAudio) this.player.enqueue(data);
      return;
    }
    let m; try { m = JSON.parse(data); } catch { return; }
    if (!m || typeof m !== 'object') return;
    switch (m.type) {
      case 'pong': if (this.pingSentAt !== null) { this.lastRtt = performance.now() - this.pingSentAt; this.pingSentAt = null; } break;
      case 'state': this.cb.onAgentState?.(m.state); break;
      case 'vad': this.cb.onUserSpeaking?.(m.speaking === true); break;
      case 'transcript': if (typeof m.text === 'string') this.caption(m); break;
      case 'error': if (typeof m.message === 'string') this.cb.onNotice?.(m.message); break;
      case 'audio_format':
        if (Number.isInteger(m.sample_rate) && m.sample_rate >= 8000 && m.sample_rate <= 48000) { this.player.setSampleRate(m.sample_rate); this.agentAudio = true; }
        break;
      case 'clear_audio': this.gens.cancel(m.generation_id); this.player.flush(); break;
      case 'features':
        this.hintOk = m.barge_in === true && m.browser_hint === true; this.genHeader = m.generation_header === true;
        this.cb.onFeatures?.({ maxSessionS: typeof m.max_session_s === 'number' ? m.max_session_s : null, mode: m.mode });
        break;
      case 'mode_set': this.mode = m.mode; this.cb.onMode?.(m.mode, m.accepted !== false); break;
      case 'interrupted': this.cb.onInterrupted?.(typeof m.heard === 'string' ? m.heard : ''); break;
      default: // unknown: ignore (forward compatible)
    }
  }

  caption(m) {
    const role = m.role === 'assistant' ? 'assistant' : 'user';
    if (m.final && m.text === '') { delete this.interim[role]; this.cb.onCaption?.(role, '', true, true); return; }
    this.cb.onCaption?.(role, m.text, m.final === true, false);
  }

  setMode(mode) { this.mode = mode; this.send({ type: 'set_mode', mode }); }
  setMuted(on) { this.muted = on; this.stream?.getAudioTracks().forEach((t) => { t.enabled = !on; }); }

  onMic(buf) {
    if (!this.active) return;
    if (this.muted) buf = new ArrayBuffer(buf.byteLength); // silence keeps the server's VAD and idle timers working
    const a = new Int16Array(buf); let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * a[i];
    const db = 20 * Math.log10(Math.sqrt(sum / a.length) / 32768 || 1e-9);
    this.level = Math.max(this.level, Math.min(1, Math.max(0, (db + 60) / 60)));
    this.bargeHint(db);
    if (this.ws?.readyState === WebSocket.OPEN && this.ws.bufferedAmount < MAX_BUFFERED) this.ws.send(buf);
  }

  bargeHint(db) { // loud mic while the agent is audible: cut playback at once, the server follows
    const p = this.player;
    if (!this.hintOk || this.muted || !p || !p.playing) { this.loudMs = 0; this.playingSince = 0; return; }
    const now = performance.now();
    if (!this.playingSince) this.playingSince = now;
    if (now - this.playingSince < HINT_GRACE_MS) return;
    this.loudMs = db > HINT_DB ? this.loudMs + 20 : 0;
    if (this.loudMs >= HINT_MS) {
      this.loudMs = 0;
      this.send({ type: 'barge_in_hint', generation_id: this.gens.current, played_ms: p.playedMs });
      p.flush();
    }
  }

  /** Ends the conversation. Idempotent; safe in any state (connecting, listening, thinking, speaking). `reason` is shown to the visitor. */
  end(reason = null, code = null) {
    if (!this.active) return;
    this.teardown();
    this.ended = true;
    this.cb.onEnd?.(reason, code);
  }

  /** Orderly shutdown: stop capturing first, silence playback, then close the socket (the server cancels its LLM / TTS / STT work when it sees the close). */
  teardown() {
    this.active = false;
    clearInterval(this.pingTimer); clearTimeout(this.reconnectTimer); cancelAnimationFrame(this.raf);
    if (this.node) { this.node.port.onmessage = null; try { this.node.disconnect(); } catch { /* gone */ } }   // 1. no more microphone frames
    this.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); });                                   //    the microphone is released
    this.player?.flush();                                                                                      // 2. the agent goes quiet at once
    if (this.ws) {                                                                                             // 3. close the session on the server
      this.ws.onopen = this.ws.onmessage = this.ws.onclose = this.ws.onerror = null;
      try { this.ws.close(1000, 'client_end'); } catch { /* already closed */ }
    }
    if (this.ctx && this.ctx.state !== 'closed') this.ctx.close().catch(() => {});                              // 4. release the audio hardware
  }
}
