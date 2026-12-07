// Streaming sample-rate converter (windowed-sinc). Pure logic, no browser APIs,
// so it can be unit-tested in Node and used inside the AudioWorklet.
//
// Why not just drop samples? Going 48 kHz -> 16 kHz by keeping every 3rd sample makes
// everything above 8 kHz fold back down as ugly aliasing noise. A windowed-sinc filter
// low-passes at the new Nyquist (8 kHz) first, then samples.
export class Resampler {
  constructor(inRate, outRate, lobes = 8) {
    this.ratio = inRate / outRate; // input samples consumed per output sample
    this.scale = Math.max(1, this.ratio); // widen the kernel when downsampling (= low-pass)
    this.lobes = lobes;
    this.half = Math.ceil(lobes * this.scale); // kernel half-width in input samples
    this.res = 256; // lookup-table entries per unit of distance
    this.table = new Float32Array(lobes * this.res + 1);
    for (let i = 0; i < this.table.length; i++) {
      const d = i / this.res;
      const sinc = d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d);
      const t = Math.PI * d / lobes;
      const blackman = 0.42 + 0.5 * Math.cos(t) + 0.08 * Math.cos(2 * t);
      this.table[i] = sinc * blackman;
    }
    this.buf = new Float32Array(this.half); // zero pre-roll so the first output has a full kernel
    this.pos = this.half; // position (in buf) of the next output sample
  }

  /** Feed input samples (Float32Array), get the resampled output (Float32Array). */
  process(input) {
    const merged = new Float32Array(this.buf.length + input.length);
    merged.set(this.buf);
    merged.set(input, this.buf.length);
    this.buf = merged;

    const out = new Float32Array(Math.ceil(input.length / this.ratio) + 2);
    let n = 0;
    // Only compute an output once all samples its kernel needs have arrived.
    while (Math.floor(this.pos + this.half) < this.buf.length) {
      const pos = this.pos;
      let sum = 0;
      let wsum = 0;
      for (let i = Math.ceil(pos - this.half), end = Math.floor(pos + this.half); i <= end; i++) {
        const d = Math.abs(i - pos) / this.scale;
        if (d >= this.lobes) continue;
        const w = this.table[(d * this.res + 0.5) | 0];
        sum += this.buf[i] * w;
        wsum += w;
      }
      out[n++] = sum / wsum; // dividing by the weight sum keeps DC gain exactly 1
      this.pos += this.ratio;
    }

    // Forget input samples no future output can need.
    const drop = Math.max(0, Math.ceil(this.pos - this.half));
    if (drop > 0) {
      this.buf = this.buf.slice(drop);
      this.pos -= drop;
    }
    return out.subarray(0, n);
  }
}
