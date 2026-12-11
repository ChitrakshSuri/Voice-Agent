import { DotWave, dotArt } from './viz.js';
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

// nav menu (small screens)
$('menuBtn').onclick = () => { const o = $('navLinks').classList.toggle('open'); $('menuBtn').setAttribute('aria-expanded', String(o)); };
$('navLinks').addEventListener('click', () => { $('navLinks').classList.remove('open'); $('menuBtn').setAttribute('aria-expanded', 'false'); });

// ticker: the skills the headline already states; the list is repeated so the loop is seamless
const items = ['Agentic AI', 'LLM systems', 'RAG', 'MCP', 'Voice AI', 'LangGraph', 'FastAPI', 'Fine-tuning'];
{
  const t = $('ticker');
  for (let n = 0; n < 2; n++) { const g = el('span'); items.forEach((x, i) => { g.append(el('b', '', x), el('i', '', ['✕', '▸', '●'][i % 3])); }); t.append(g); }
  t.querySelectorAll('i').forEach((i) => { i.style.fontStyle = 'normal'; });
}

// hero visual (decorative here: there is no live signal on the home page) and the section illustrations
new DotWave($('heroWave'), { getState: () => 'ambient', gap: 13 }).start();
document.querySelectorAll('canvas[data-art]').forEach((c) => dotArt(c, c.dataset.art, { gap: c.dataset.art === 'network' ? 9 : 11 }));

// scroll reveal
const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.12 });
document.querySelectorAll('.reveal').forEach((n) => io.observe(n));
