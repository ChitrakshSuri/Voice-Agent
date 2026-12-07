// Runs on the browser's audio thread. Receives mic audio in 128-sample blocks at the
// AudioContext's rate (usually 48000 or 44100 Hz), converts to 16 kHz mono PCM16 and posts
// 20 ms frames (320 samples = 640 bytes) to the main thread.
import { Resampler } from './resampler.js';

const OUT_RATE = 16000;
const FRAME_SAMPLES = 320; // 20 ms at 16 kHz

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.resampler = new Resampler(sampleRate, OUT_RATE); // `sampleRate` is a worklet global
    this.frame = new Int16Array(FRAME_SAMPLES);
    this.filled = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || channels.length === 0) return true;

    let mono = channels[0];
    if (channels.length > 1) { // average to mono if the device gave us stereo
      mono = new Float32Array(channels[0].length);
      for (const ch of channels) for (let i = 0; i < ch.length; i++) mono[i] += ch[i] / channels.length;
    }

    const out = this.resampler.process(mono);
    for (let i = 0; i < out.length; i++) {
      const s = Math.max(-1, Math.min(1, out[i]));
      this.frame[this.filled++] = Math.round(s < 0 ? s * 32768 : s * 32767);
      if (this.filled === FRAME_SAMPLES) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]); // transfer, no copy
        this.frame = new Int16Array(FRAME_SAMPLES);
        this.filled = 0;
      }
    }
    return true; // keep the processor alive
  }
}

registerProcessor('mic-processor', MicProcessor);
