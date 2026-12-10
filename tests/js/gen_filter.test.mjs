// Run with: node --test tests/js
import test from 'node:test';
import assert from 'node:assert/strict';
import { GenerationFilter, parseAudioFrame } from '../../client/gen_filter.js';

const frame = (gen, n = 8) => {
  const b = new Uint8Array(4 + n);
  new DataView(b.buffer).setUint32(0, gen, true);
  b.fill(7, 4);
  return b.buffer;
};

test('parses the generation id and strips the header', () => {
  const f = parseAudioFrame(frame(300, 16));
  assert.equal(f.gen, 300);
  assert.equal(f.payload.byteLength, 16);
  assert.equal(parseAudioFrame(new ArrayBuffer(4)), null); // header only: no audio
});

test('first chunk of a generation is announced once, later chunks are plain accepts', () => {
  const g = new GenerationFilter();
  assert.deepEqual([g.accept(1), g.accept(1), g.accept(1)], ['first', 'accept', 'accept']);
  assert.equal(g.accept(2), 'first');
});

test('chunks of a cancelled generation are rejected after clear_audio, even if they arrive late', () => {
  const g = new GenerationFilter();
  g.accept(1);
  g.cancel(1); // response A cancelled, response B (gen 2) starts
  assert.equal(g.accept(2), 'first');
  assert.equal(g.accept(1), 'stale'); // delayed chunk of A arrives during B
  assert.equal(g.accept(2), 'accept');
  assert.equal(g.stale, 1);
});

test('older generations are rejected even without a clear_audio', () => {
  const g = new GenerationFilter();
  g.accept(5);
  assert.equal(g.accept(4), 'stale');
});

test('clear_audio without an id cancels the generation playing now', () => {
  const g = new GenerationFilter();
  g.accept(3);
  g.cancel(undefined);
  assert.equal(g.accept(3), 'stale');
  assert.equal(g.accept(4), 'first');
});
