// Generation filter: agent audio frames are [4-byte little-endian generation id][PCM16]. A frame that belongs to a
// cancelled (or older) generation must never be played, whatever order things arrive in. Pure logic, no DOM.

/** @returns {{gen: number, payload: ArrayBuffer} | null} null if the frame is too short to hold audio. */
export function parseAudioFrame(buffer) {
  if (!buffer || buffer.byteLength <= 4) return null;
  return { gen: new DataView(buffer).getUint32(0, true), payload: buffer.slice(4) };
}

export class GenerationFilter {
  constructor() {
    this.current = 0; // newest generation accepted so far
    this.dead = 0; // generations <= dead were cancelled (clear_audio)
    this.stale = 0; // chunks rejected (reported to the server)
    this.announced = 0; // generation whose first chunk was already acknowledged
  }

  /** @returns {'stale' | 'first' | 'accept'} 'first' = first accepted chunk of a new generation. */
  accept(gen) {
    if (gen <= this.dead || gen < this.current) {
      this.stale++;
      return 'stale';
    }
    this.current = gen;
    if (this.announced !== gen) {
      this.announced = gen;
      return 'first';
    }
    return 'accept';
  }

  /** clear_audio for `gen` (or, if the server gave none, the generation playing now). */
  cancel(gen) {
    this.dead = Math.max(this.dead, Number.isInteger(gen) ? gen : this.current);
  }
}
