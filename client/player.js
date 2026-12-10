// Gapless PCM16 playback. Each chunk becomes an AudioBufferSourceNode scheduled to start
// exactly when the previous one ends, on the AudioContext's own (sample-accurate) clock.
export class PcmPlayer {
  /**
   * @param {AudioContext} ctx
   * @param {{sampleRate?: number, leadTime?: number}} opts
   *   sampleRate: rate of incoming PCM16 (default 16000; changes when TTS changes)
   *   leadTime: seconds of cushion added after an underrun to absorb network jitter
   */
  constructor(ctx, { sampleRate = 16000, leadTime = 0.06 } = {}) {
    this.ctx = ctx;
    this.sampleRate = sampleRate;
    this.leadTime = leadTime;
    this.nextTime = 0; // when the next chunk should start (ctx.currentTime clock)
    this.sources = new Set(); // scheduled or playing, so flush() can stop them
    this.carry = null; // leftover odd byte when a chunk splits a 2-byte sample
    this.onPlaybackStart = null; // (generation, {audibleInMs, receiveToStartMs}) when the queue goes empty -> non-empty
    this.onPlaybackEnd = null; // (reason 'drained'|'flushed', generation, playedMs) when the queue stops
    this.playGen = 0; // generation of the audio now in the queue
    this.playedSec = 0; // audio of playGen that has finished playing
    this.rxAt = 0; // performance.now() when the first chunk of this queue arrived
    this.output = ctx.createGain();
    this.output.connect(ctx.destination);
  }

  setSampleRate(rate) {
    this.sampleRate = rate;
  }

  /** @param {ArrayBuffer} data little-endian PCM16 mono */
  enqueue(data, generation = 0) {
    let bytes = new Uint8Array(data);
    if (this.carry !== null) {
      const joined = new Uint8Array(bytes.length + 1);
      joined[0] = this.carry;
      joined.set(bytes, 1);
      bytes = joined;
      this.carry = null;
    }
    if (bytes.length % 2 === 1) {
      this.carry = bytes[bytes.length - 1];
      bytes = bytes.subarray(0, bytes.length - 1);
    }
    const count = bytes.length / 2;
    if (count === 0) return;

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    const buffer = this.ctx.createBuffer(1, count, this.sampleRate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < count; i++) samples[i] = view.getInt16(i * 2, true) / 32768;

    const wasEmpty = this.sources.size === 0;
    if (wasEmpty) { this.playGen = generation; this.playedSec = 0; this.rxAt = performance.now(); }
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.output);
    src.onended = () => {
      this.sources.delete(src);
      src.disconnect();
      this.playedSec += src.dur;
      if (this.sources.size === 0 && this.onPlaybackEnd) this.onPlaybackEnd('drained', this.playGen, this.playedMs);
    };

    const now = this.ctx.currentTime;
    if (this.nextTime < now) this.nextTime = now + this.leadTime; // first chunk, or we ran dry
    const startAt = this.nextTime;
    src.dur = buffer.duration;
    src.at = startAt;
    src.start(startAt);
    this.nextTime += buffer.duration;
    this.sources.add(src);
    if (wasEmpty && this.onPlaybackStart) {
      const audibleInMs = Math.max(0, (startAt - this.ctx.currentTime) * 1000);
      this.onPlaybackStart(generation, { audibleInMs, receiveToStartMs: performance.now() - this.rxAt + audibleInMs });
    }
  }

  /** Stop everything immediately (barge-in). */
  flush() {
    const wasPlaying = this.sources.size > 0;
    const playedMs = this.playedMs; // measure before stopping
    for (const src of this.sources) {
      src.onended = null;
      try { src.stop(); } catch { /* already stopped */ }
      src.disconnect();
    }
    this.sources.clear();
    this.nextTime = 0;
    this.carry = null;
    if (wasPlaying && this.onPlaybackEnd) this.onPlaybackEnd('flushed', this.playGen, playedMs);
  }

  /** Milliseconds of the current generation actually played so far (finished chunks + the one playing now). */
  get playedMs() {
    const now = this.ctx.currentTime;
    let sec = this.playedSec;
    for (const src of this.sources) if (src.at < now) sec += Math.min(src.dur, now - src.at);
    return Math.round(sec * 1000);
  }

  /** True while audio is audible or queued. */
  get playing() {
    return this.sources.size > 0;
  }

  /** Seconds of audio still queued. */
  get queuedSeconds() {
    return Math.max(0, this.nextTime - this.ctx.currentTime);
  }
}
