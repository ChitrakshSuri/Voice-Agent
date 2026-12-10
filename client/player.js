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
    this.onPlaybackStart = null; // called when the queue goes empty -> non-empty (audio becomes audible)
    this.onPlaybackEnd = null; // called when the queue drains (everything received has been played)
    this.output = ctx.createGain();
    this.output.connect(ctx.destination);
  }

  setSampleRate(rate) {
    this.sampleRate = rate;
  }

  /** @param {ArrayBuffer} data little-endian PCM16 mono */
  enqueue(data) {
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
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.output);
    src.onended = () => {
      this.sources.delete(src);
      src.disconnect();
      if (this.sources.size === 0 && this.onPlaybackEnd) this.onPlaybackEnd();
    };

    const now = this.ctx.currentTime;
    if (this.nextTime < now) this.nextTime = now + this.leadTime; // first chunk, or we ran dry
    src.start(this.nextTime);
    this.nextTime += buffer.duration;
    this.sources.add(src);
    if (wasEmpty && this.onPlaybackStart) this.onPlaybackStart();
  }

  /** Stop everything immediately (barge-in). */
  flush() {
    const wasPlaying = this.sources.size > 0;
    for (const src of this.sources) {
      src.onended = null;
      try { src.stop(); } catch { /* already stopped */ }
      src.disconnect();
    }
    this.sources.clear();
    this.nextTime = 0;
    this.carry = null;
    if (wasPlaying && this.onPlaybackEnd) this.onPlaybackEnd();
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
