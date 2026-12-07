// Run with: node --test tests/js     (needs Node 22+; not part of the Docker image)
import test from 'node:test';
import assert from 'node:assert/strict';
import { Resampler } from '../../client/resampler.js';

const tone = (freq, rate, seconds) =>
  Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => Math.sin((2 * Math.PI * freq * i) / rate));

// Feed in 128-sample blocks like the AudioWorklet does.
function run(rs, input) {
  const parts = [];
  for (let i = 0; i < input.length; i += 128) parts.push(rs.process(input.subarray(i, i + 128)));
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
const rms = (a) => Math.sqrt(a.reduce((s, x) => s + x * x, 0) / a.length);
const steady = (a) => a.subarray(Math.floor(a.length * 0.2)); // skip filter warm-up

for (const inRate of [48000, 44100, 16000, 32000]) {
  test(`${inRate} -> 16000: output length is right`, () => {
    const out = run(new Resampler(inRate, 16000), tone(440, inRate, 1));
    // The filter looks 8 output-samples (0.5 ms) ahead, so the tail is that much shorter.
    assert.ok(out.length <= 16000 && out.length >= 16000 - 10, `got ${out.length}`);
  });

  test(`${inRate} -> 16000: 1 kHz tone keeps its amplitude`, () => {
    const out = steady(run(new Resampler(inRate, 16000), tone(1000, inRate, 1)));
    assert.ok(Math.abs(rms(out) - Math.SQRT1_2) < 0.02, `rms ${rms(out)}`);
  });
}

test('DC passes through unchanged', () => {
  const out = steady(run(new Resampler(48000, 16000), new Float32Array(48000).fill(0.5)));
  assert.ok(out.every((x) => Math.abs(x - 0.5) < 1e-3));
});

test('a tone above the new Nyquist is filtered out, not aliased', () => {
  // 12 kHz is above 8 kHz. Naive sample-dropping would alias it to 4 kHz at full volume.
  const out = steady(run(new Resampler(48000, 16000), tone(12000, 48000, 1)));
  assert.ok(rms(out) < 0.02, `rms ${rms(out)}`);
});

test('block size does not change the result', () => {
  const input = tone(700, 48000, 0.5);
  const a = run(new Resampler(48000, 16000), input);
  const b = new Resampler(48000, 16000).process(input);
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < 1e-6);
});
