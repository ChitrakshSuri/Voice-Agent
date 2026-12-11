// Small DOM helpers shared by the text-chat page and the voice page.
export const $ = (id) => document.getElementById(id);
export const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
export function toast(msg, ms = 5000) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms); }
export const fmt = (s) => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };
export const list = (v) => { if (Array.isArray(v)) return v; try { const j = JSON.parse(v); return Array.isArray(j) ? j : []; } catch { return []; } };
export const safeUrl = (u) => (typeof u === 'string' && /^https:\/\//.test(u) ? u : null);

// minimal, safe markdown (paragraphs, "- " lists, **bold**, https links), built with DOM nodes only: the text is model output
function inline(parent, s) {
  const re = /\*\*([^*]+)\*\*|(https?:\/\/[^\s<>()]+)/g;
  let i = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > i) parent.append(s.slice(i, m.index));
    if (m[1]) parent.append(el('strong', '', m[1]));
    else {
      let url = m[2], tail = '';
      const p = url.match(/[.,;:!?]+$/); if (p) { tail = p[0]; url = url.slice(0, -tail.length); }
      const a = el('a', '', url.replace(/^https?:\/\/(www\.)?/, '').replace(/\/$/, '')); a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer';
      parent.append(a, tail);
    }
    i = m.index + m[0].length;
  }
  if (i < s.length) parent.append(s.slice(i));
}
export function renderText(node, text) {
  node.textContent = '';
  let ul = null, p = null;
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd(), b = line.match(/^\s*[-*•]\s+(.*)/);
    if (b) { p = null; if (!ul) { ul = el('ul'); node.append(ul); } const li = el('li'); inline(li, b[1]); ul.append(li); continue; }
    ul = null;
    if (!line.trim()) { p = null; continue; }
    if (!p) { p = el('p'); node.append(p); } else p.append(document.createElement('br'));
    inline(p, line.trim());
  }
}

// top/bottom edge fade that appears only while there is more content in that direction
export function fades(node) {
  node.classList.add('fade');
  const u = () => { node.classList.toggle('t', node.scrollTop > 4); node.classList.toggle('b', node.scrollHeight - node.scrollTop - node.clientHeight > 4); };
  node.addEventListener('scroll', u, { passive: true });
  new ResizeObserver(u).observe(node);
  new MutationObserver(u).observe(node, { childList: true, subtree: true, characterData: true });
  u();
}
export function scrollDown(scroller, force) { if (force || scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 160) scroller.scrollTop = scroller.scrollHeight; }
