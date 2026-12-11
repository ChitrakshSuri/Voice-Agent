// Dot-matrix visuals drawn on <canvas>.
//  DotWave : an equaliser-like wave made of dots. With a level source (microphone or the agent's output) it reacts to the
//            real signal; without one (home page) it is decorative.
//  dotArt  : static halftone illustrations (signal, network, path) for the home page sections.
const LIME = '#d9f562', CYAN = '#7fd3e6', DIM = 'rgba(217,245,98,0.13)';
const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

function fit(canvas) {
  const dpr = Math.min(2, window.devicePixelRatio || 1), r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const c = canvas.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, w, h };
}

// Every temporal frequency below is an integer multiple of W0 = 2π / LOOP, so the whole animation repeats exactly every LOOP seconds.
// The clock is wrapped with the same period, which keeps the numbers small forever and makes the wrap invisible (no jump, no end).
const LOOP = 12, W0 = (2 * Math.PI) / LOOP;

export class DotWave {
  /** opts.getState(): 'ambient'|'listening'|'thinking'|'speaking'   opts.getLevel(): 0..1 (real signal only)   opts.gap: dot spacing px
   *  The ambient motion never depends on a signal: a real level only adds to it. */
  constructor(canvas, { getState = () => 'ambient', getLevel = () => 0, gap = 13 } = {}) {
    this.cv = canvas; this.getState = getState; this.getLevel = getLevel; this.gap = gap; this.lv = 0; this.t0 = performance.now(); this.raf = 0; this.visible = true; this.last = 0;
    this.wt = { ambient: 1, listening: 0, thinking: 0, speaking: 0 };   // eased state weights: states cross-fade instead of jumping
    this.kick = 0; this.kickAt = 0; this.prev = 0;                      // interrupt pulse
    this.io = new IntersectionObserver((e) => {
      this.visible = e[0].isIntersecting;
      if (this.visible) this.loop(); else { cancelAnimationFrame(this.raf); this.raf = 0; }
    });
    this.ro = new ResizeObserver(() => this.draw(performance.now()));
    this.onVis = () => { if (!document.hidden) this.loop(); };
  }
  start() { this.io.observe(this.cv); this.ro.observe(this.cv); document.addEventListener('visibilitychange', this.onVis); this.loop(); return this; }
  stop() { this.io.disconnect(); this.ro.disconnect(); document.removeEventListener('visibilitychange', this.onVis); cancelAnimationFrame(this.raf); this.raf = 0; }
  /** a short, restrained ring that travels outward from the centre (used when the visitor interrupts the agent) */
  pulse() { this.kickAt = performance.now(); this.kick = 1; }
  loop() {
    if (this.raf || !this.visible || document.hidden) return;
    const step = (now) => {
      this.raf = 0;
      if (!this.visible || document.hidden) return;
      // reduced motion: only redraw a few times a second (so a real level still shows) and never animate on a clock
      if (!reduce() || now - this.last > 200) { this.draw(now); this.last = now; }
      this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }
  draw(now) {
    const { c, w, h } = fit(this.cv), g = this.gap, cols = Math.max(2, Math.floor(w / g)), rows = Math.max(3, Math.floor(h / g) | 1);
    const ox = (w - (cols - 1) * g) / 2, oy = (h - (rows - 1) * g) / 2, mid = (rows - 1) / 2;
    const rm = reduce(), el = (now - this.t0) / 1000, t = rm ? 0 : (el % LOOP);          // wrapped clock: exact period, invisible wrap
    const dt = Math.min(0.1, Math.max(0, (now - (this.prev || now)) / 1000)); this.prev = now;
    const k = rm ? 1 : 1 - Math.exp(-dt * 7);                                              // ease the state weights (about 0.3 s)
    const state = this.getState(); let tot = 0;
    for (const n of ['ambient', 'listening', 'thinking', 'speaking']) { this.wt[n] += ((n === state ? 1 : 0) - this.wt[n]) * k; tot += this.wt[n]; }
    const real = clamp(this.getLevel());                                                   // 0 when there is no signal: the ambient baseline carries the motion
    this.lv += (real - this.lv) * 0.35;
    const lv = this.lv, W = this.wt;
    const ring = this.kick ? clamp((now - this.kickAt) / 650) : 1; if (ring >= 1) this.kick = 0;
    c.clearRect(0, 0, w, h);
    const lime = new Path2D(), cyan = new Path2D(), dim = new Path2D();
    for (let i = 0; i < cols; i++) {
      const u = i / (cols - 1), env = Math.pow(Math.sin(Math.PI * (0.06 + 0.88 * u)), 1.3);
      // ambient: two slow travelling swells; always at least a thin lively band, never flat
      const amb = 0.07 + 0.17 * (0.5 + 0.5 * Math.sin(i * 0.19 + t * 2 * W0 + 0.8 * Math.sin(t * W0 + i * 0.05)))
                        * (0.55 + 0.45 * Math.sin(i * 0.07 - t * W0 + 1.3));
      // listening / speaking: the ambient baseline plus the real signal on top of a fast shimmer
      const shim = 0.45 + 0.55 * Math.abs(Math.sin(i * 0.33 + t * 6 * W0));
      const live = amb * 0.8 + lv * 1.25 * shim;
      const spk = amb * 0.8 + lv * 1.3 * (0.4 + 0.6 * Math.abs(Math.sin(i * 0.21 - t * 5 * W0))) + 0.03 * Math.sin(i * 0.5 + t * 7 * W0);
      // thinking: a calm pulse with a dot-wave travelling across, clearly unlike the other states
      const thk = 0.07 + 0.2 * (0.5 + 0.5 * Math.sin(i * 0.24 - t * 7 * W0)) * (0.7 + 0.3 * Math.sin(t * 2 * W0));
      let a = (amb * W.ambient + live * W.listening + thk * W.thinking + spk * W.speaking) / (tot || 1);
      if (this.kick) a += 0.16 * Math.exp(-Math.pow((Math.abs(u - 0.5) * 2 - ring) / 0.12, 2)) * (1 - ring * 0.6);   // soft ring going out from the centre
      const half = clamp(a * env + 0.02) * (rows / 2);
      for (let j = 0; j < rows; j++) {
        const d = Math.abs(j - mid), v = clamp(1 - (d - half) / 2.2), x = ox + i * g, y = oy + j * g;
        const r = g * (0.06 + 0.27 * v);
        const p = v > 0.62 ? lime : v > 0.08 ? cyan : dim;
        p.moveTo(x + r, y); p.arc(x, y, r, 0, 6.2832);
      }
    }
    c.fillStyle = DIM; c.fill(dim);
    c.globalAlpha = 0.8; c.fillStyle = CYAN; c.fill(cyan);
    c.globalAlpha = 1; c.fillStyle = LIME; c.fill(lime);
  }
}

// ---- static halftone illustrations ----
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

export function dotArt(canvas, kind, { gap = 11, ink = ['#7fd3e6', '#c9ee52', '#2f8f78'] } = {}) {
  const draw = () => {
    const { c, w, h } = fit(canvas), cols = Math.floor(w / gap), rows = Math.floor(h / gap);
    const ox = (w - (cols - 1) * gap) / 2, oy = (h - (rows - 1) * gap) / 2, R = rng(kind.length * 7919 + 13);
    c.clearRect(0, 0, w, h);
    let field;
    if (kind === 'signal') {                                           // sound radiating from a point
      field = (u, v) => { const d = Math.hypot((u - 0.32) * (w / h), v - 0.5); const ring = 1 - Math.abs(((d * 6.2) % 1) - 0.5) * 2; return clamp(ring * clamp(1.15 - d * 1.05)) ; };
    } else if (kind === 'network') {                                   // nodes and the links between them
      const n = Array.from({ length: 9 }, () => [0.12 + R() * 0.76, 0.12 + R() * 0.76]);
      const e = []; n.forEach((a, i) => n.forEach((b, j) => { if (j > i && Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.42) e.push([a, b]); }));
      field = (u, v) => {
        let best = 0; const x = u * (w / h), pt = [x, v];
        for (const a of n) best = Math.max(best, clamp(1 - Math.hypot(x - a[0] * (w / h), v - a[1]) / 0.07));
        for (const [a, b] of e) {
          const ax = a[0] * (w / h), bx = b[0] * (w / h), dx = bx - ax, dy = b[1] - a[1], L = dx * dx + dy * dy || 1;
          const k = clamp(((pt[0] - ax) * dx + (pt[1] - a[1]) * dy) / L), d = Math.hypot(pt[0] - (ax + k * dx), pt[1] - (a[1] + k * dy));
          best = Math.max(best, clamp(1 - d / 0.022) * 0.7);
        }
        return best;
      };
    } else {                                                           // a stepped climb: the journey
      field = (u, v) => { const step = Math.floor(u * 7) / 7, top = 0.86 - step * 0.62 - 0.02 * Math.sin(u * 22); return v > top ? clamp(1 - (v - top) * 1.6) * (0.55 + 0.45 * ((u * 7) % 1)) : 0; };
    }
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const u = i / (cols - 1), v = j / (rows - 1), f = field(u, v);
      if (f < 0.06) continue;
      c.fillStyle = ink[Math.min(2, Math.floor(clamp(u * 0.5 + (1 - v) * 0.6 + (R() - 0.5) * 0.25) * 3))];
      c.globalAlpha = 0.35 + 0.65 * f;
      c.beginPath(); c.arc(ox + i * gap, oy + j * gap, gap * (0.1 + 0.34 * f), 0, 6.2832); c.fill();
    }
    c.globalAlpha = 1;
  };
  new ResizeObserver(draw).observe(canvas); draw();
}
