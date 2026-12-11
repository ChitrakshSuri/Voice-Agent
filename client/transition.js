// AUDÉ signature transition between the text chat and the voice page. Purely presentational.
//
//  chat -> voice : the page fades to forest green, a stream of lime and cyan dots flows in from both sides toward the centre,
//                  gathers, then spreads out and assembles into the voice waveform; the Ready screen is revealed.
//  voice -> chat : the waveform's dots disperse outward and the chat fades in.
//
// How it works: one full-screen canvas on the page being left draws the first part of a single timeline (u = 0 .. OUT/TOTAL), then the
// browser navigates normally. The page being opened reads a tiny sessionStorage marker (direction + time, nothing else) and continues
// the same timeline from where it stopped (u = OUT/TOTAL .. 1) while the page underneath fades in. The particle layout is deterministic,
// so both pages draw the same dots at the same point of the timeline.
//
// It never carries state: no transcript, no session, no microphone. The destination is an ordinary page load and the voice page still
// waits for an explicit "Start conversation". If anything here cannot run (reduced motion, no canvas, a hidden tab, modifier clicks)
// the link simply navigates.
const KEY = 'aude.xt';
const OUT = 430, IN = 250, TOTAL = OUT + IN, U_OUT = OUT / TOTAL;   // ~680 ms in all
const reduce = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const easeIO = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const easeOut = (x) => 1 - Math.pow(1 - x, 3);
const LIME = '#d9f562', CYAN = '#7fd3e6';
const rng = (seed) => { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); };

function build(W, H) {
  const cols = W < 600 ? 34 : 50, span = Math.min(W * 0.82, 900), g = clamp(span / cols, 7, 18), cx = W / 2, cy = H / 2, R = rng(7);
  const P = [];
  for (let i = 0; i < cols; i++) {                                    // the destination: a small dot-matrix waveform
    const u = (i + 0.5) / cols, env = Math.pow(Math.sin(Math.PI * u), 1.3), n = Math.round(0.6 + 3.4 * env * (0.55 + 0.45 * Math.sin(i * 0.45)));
    for (let j = -n; j <= n; j++) {
      const tx = cx + (u - 0.5) * cols * g, ty = cy + j * g, near = Math.abs(j) < 2;
      P.push({
        tx, ty, sx: tx < cx ? -24 : W + 24, sy: cy + (R() - 0.5) * H * 0.45,                     // stream: enters from the near side
        hx: cx + (R() - 0.5) * 70, hy: cy + (R() - 0.5) * 50,                                    // hub: gathers near the centre
        d: R() * 0.22, w: 6 + R() * 16, ph: R() * 6.283, lime: near ? R() > 0.2 : R() > 0.8,
        r: g * (0.1 + 0.27 * (1 - Math.abs(j) / (n + 1))),
      });
    }
  }
  return P;
}

function frame(c, P, W, H, u, dir) {
  const k = dir === 'voice-chat' ? 1 - u : u;                         // the reverse transition runs the same dots backwards
  const fade = u > U_OUT ? 1 - easeIO(clamp((u - U_OUT) / (1 - U_OUT))) : 1;
  c.clearRect(0, 0, W, H);
  c.globalAlpha = 0.97 * easeIO(clamp(u / (U_OUT * 0.75))) * fade;   // forest backdrop so the lime and cyan read clearly
  c.fillStyle = '#112a1f'; c.fillRect(0, 0, W, H);
  c.globalAlpha = clamp(u / 0.1) * fade;
  const lime = new Path2D(), cyan = new Path2D();
  for (const p of P) {
    const s = clamp((k - p.d) / (1 - p.d)), A = clamp(s / 0.6), B = clamp((s - 0.5) / 0.5), e = easeIO(A);
    let x = p.sx + (p.hx - p.sx) * e, y = p.sy + (p.hy - p.sy) * e + Math.sin(e * 6.283 + p.ph) * p.w * (1 - e);
    if (B > 0) { const o = easeOut(B); x += (p.tx - x) * o; y += (p.ty - y) * o; }
    const r = Math.max(1.2, p.r * (0.55 + 0.45 * s)), path = p.lime ? lime : cyan;
    path.moveTo(x + r, y); path.arc(x, y, r, 0, 6.2832);
  }
  c.fillStyle = CYAN; c.fill(cyan); c.fillStyle = LIME; c.fill(lime);
  c.globalAlpha = 1;
}

function overlay(blocking) {
  const cv = document.createElement('canvas');
  cv.setAttribute('aria-hidden', 'true');
  cv.className = 'xt-canvas'; if (blocking) cv.classList.add('block');
  document.body.append(cv);
  const dpr = Math.min(1.5, window.devicePixelRatio || 1), W = innerWidth, H = innerHeight;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  const c = cv.getContext('2d'); if (!c) { cv.remove(); return null; }
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { cv, c, W, H, P: build(W, H) };
}

let busy = false;
const warmed = new Set();
function warm(url) {                                                  // static page only; lets the browser have it ready when the animation ends
  if (warmed.has(url)) return; warmed.add(url);
  const l = document.createElement('link'); l.rel = 'prefetch'; l.href = url; document.head.append(l);
}

/** Make a link play the transition. `before` runs once the transition starts (the voice page uses it to end a live call first). */
export function link(a, { dir, before } = {}) {
  if (!a) return;
  const url = a.getAttribute('href');
  for (const ev of ['pointerenter', 'focus', 'touchstart']) a.addEventListener(ev, () => warm(url), { passive: true, once: true });
  a.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || a.target === '_blank') return;
    if (busy) { e.preventDefault(); return; }                         // a second click while it plays does nothing
    if (reduce() || document.hidden || !window.requestAnimationFrame || !HTMLCanvasElement.prototype.getContext) return;   // plain navigation
    let o; try { o = overlay(true); } catch { o = null; }
    if (!o) return;
    e.preventDefault(); busy = true;
    try { before?.(); } catch { /* navigation must not depend on it */ }
    document.documentElement.classList.add('xt-out');
    const t0 = performance.now(); let gone = false;
    const go = () => {
      if (gone) return; gone = true;
      try { sessionStorage.setItem(KEY, JSON.stringify({ dir, at: Date.now() })); } catch { /* marker is optional */ }
      location.assign(url);
    };
    const step = (now) => {
      const u = clamp((now - t0) / TOTAL, 0, U_OUT);
      frame(o.c, o.P, o.W, o.H, u, dir);
      if (now - t0 >= OUT) go(); else requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    setTimeout(go, OUT + 150);                                        // navigation never waits on the animation
  });
}

// Arrival: continue the timeline, if the visitor came through one of the links above a moment ago.
function arrive() {
  let m = null;
  try { m = JSON.parse(sessionStorage.getItem(KEY) || 'null'); sessionStorage.removeItem(KEY); } catch { m = null; }
  if (!m || Date.now() - m.at > 5000 || reduce() || !document.body) return;
  let o; try { o = overlay(false); } catch { o = null; }
  if (!o) return;
  const t0 = performance.now() - OUT;
  const step = (now) => {
    const u = clamp((now - t0) / TOTAL, U_OUT, 1);
    frame(o.c, o.P, o.W, o.H, u, m.dir);
    if (u < 1) requestAnimationFrame(step); else o.cv.remove();
  };
  requestAnimationFrame(step);
  setTimeout(() => o.cv.remove(), TOTAL + 400);
}

// Coming back with the browser's Back button can restore this page frozen mid-transition: reset it.
addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  busy = false; document.documentElement.classList.remove('xt-out');
  document.querySelectorAll('.xt-canvas').forEach((n) => n.remove());
});

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', arrive, { once: true }); else arrive();
