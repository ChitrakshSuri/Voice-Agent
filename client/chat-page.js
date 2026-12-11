import { conv, MODES } from './store.js';
import { ask, getJSON, AskError } from './chat.js';
import { $, el, toast, list, safeUrl, renderText, fades, scrollDown as sd } from './ui.js';
import { link } from './transition.js';

const EMBED = new URLSearchParams(location.search).get('embed') === '1' || /\/embed\/?$/.test(location.pathname);
if (EMBED) document.body.classList.add('embed');

const st = { mode: 'balanced', busy: false, abort: null, projects: {} };
const MODE_LABEL = { quick: 'Quick', balanced: 'Balanced', deep: 'Deep Think' };
const MODE_TIP = {
  quick: 'Quick (Claude Haiku): the fastest answers',
  balanced: 'Balanced (Claude Sonnet): the default, good reasoning at good speed',
  deep: 'Deep Think (Claude Opus): the most thorough, with a stricter daily limit',
};

// ---------- header: thinking modes ----------
function buildModes() {
  const box = $('modes'); box.textContent = '';
  for (const m of MODES) {
    const b = el('button', '', MODE_LABEL[m]); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.mode = m; b.title = MODE_TIP[m];
    b.onclick = () => { st.mode = m; paintModes(); };
    box.append(b);
  }
  paintModes();
}
function paintModes() { document.querySelectorAll('#modes button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.mode === st.mode))); }

// ---------- conversation ----------
const msgs = $('msgs');
const scrollDown = (force) => sd($('page'), force);
function syncWelcome() { const started = !!msgs.querySelector('.turn'); $('welcome').hidden = started; $('newChat').hidden = !started; }
function turn(role) {
  const t = el('article', `turn ${role}`), who = el('div', 'who', role === 'user' ? 'You' : `AUDÉ · ${MODE_LABEL[st.mode]}`), body = el('div', 'body');
  t.append(who, body); msgs.append(t); syncWelcome(); scrollDown(true); return { t, body, who };
}
function setBusy(on) { st.busy = on; $('stopBtn').hidden = !on; $('sendBtn').hidden = on; syncSend(); }
function syncSend() { $('sendBtn').disabled = st.busy || !$('input').value.trim(); }
$('input').addEventListener('input', syncSend);
$('stopBtn').onclick = () => st.abort?.abort();

// real backend tool events, shown with plain-language labels (never arguments or reasoning)
const STEP = [[/introduction/, 'Preparing an introduction'], [/profile/, 'Reading the public profile'], [/certif/, 'Checking certifications'], [/project/, 'Retrieving project information'],
  [/experience/, 'Looking up experience'], [/skill/, 'Checking skills'], [/educat/, 'Looking up education'], [/github/, 'Searching public repositories'], [/search|knowledge/, 'Searching personal knowledge']];
const stepLabel = (tool) => (STEP.find(([re]) => re.test(tool || '')) || [0, 'Looking things up'])[1];

function renderSources(t, sources) {
  const projs = [], seen = new Set(), labels = [];
  for (const s of sources || []) {
    if (s.verification !== 'verified') continue;
    const m = /^projects:(.+)$/.exec(s.ref || '');
    if (m) { const p = st.projects[m[1]]; if (p && !seen.has(p.slug) && projs.length < 3) { seen.add(p.slug); projs.push(p); } }
    else if (s.title && !/[\/\\]|\.(md|txt|pdf)$/i.test(s.title) && !labels.includes(s.title) && labels.length < 5) labels.push(s.title);
  }
  const names = new Set(projs.map((p) => p.slug));
  const rest = labels.filter((l) => !names.has(l));
  if (!projs.length && !rest.length) return;
  const box = el('div', 'src');
  for (const p of projs) {
    const d = el('details', 'proj'), sm = el('summary', '', p.name), pb = el('div', 'pb');
    pb.append(el('p', '', p.summary || ''));
    const tg = el('div', 'tags'); list(p.technologies).slice(0, 6).forEach((x) => tg.append(el('span', 'tag', String(x)))); if (tg.children.length) pb.append(tg);
    const ln = el('div', 'links');
    for (const [label, u] of [['GitHub', safeUrl(p.repo_url)], ['Live demo', safeUrl(p.demo_url)]]) if (u) { const a = el('a', '', label); a.href = u; a.target = '_blank'; a.rel = 'noopener noreferrer'; ln.append(a); }
    if (ln.children.length) pb.append(ln);
    d.append(sm, pb); box.append(d);
  }
  if (rest.length) { const tg = el('div', 'tags'); rest.forEach((x) => tg.append(el('span', 'tag', x))); box.append(el('div', 'lab', 'Drawn from'), tg); }
  t.t.append(box);
}

async function submit(question) {
  question = (question || '').trim().slice(0, 500);
  if (!question || st.busy) return;
  const history = conv.history();
  const u = turn('user'); u.body.textContent = question;
  const a = turn('assistant'); a.t.classList.add('live');
  const steps = el('ul', 'steps'); a.t.insertBefore(steps, a.body);
  const running = new Map();
  $('input').value = ''; st.abort = new AbortController(); setBusy(true);
  let text = '';
  const settle = () => { steps.classList.add('done'); steps.querySelectorAll('li').forEach((li) => li.classList.remove('run')); if (!steps.children.length) steps.remove(); };
  try {
    const done = await ask({
      question, mode: st.mode, history, signal: st.abort.signal,
      onActivity: (e) => {
        if (e.type === 'tool.started') { const li = el('li', 'run', stepLabel(e.tool)); steps.append(li); running.set(e.tool, li); scrollDown(); }
        else if (e.type === 'tool.completed') running.get(e.tool)?.classList.remove('run');
        else if (e.type === 'agent.response_started') settle();
      },
      onDelta: (d) => { if (!text) settle(); text += d; renderText(a.body, text); scrollDown(); },
    });
    if (!text && done?.answer) text = done.answer;
    settle(); renderText(a.body, text || 'I could not produce an answer. Please try again.');
    conv.add('user', question); conv.add('assistant', text);
    renderSources(a, done?.sources);
  } catch (err) {
    if (err.name === 'AbortError') { if (text) { conv.add('user', question); conv.add('assistant', text); } else { a.t.remove(); u.t.remove(); } }
    else {
      a.t.classList.add('err'); steps.remove(); a.body.textContent = err instanceof AskError ? err.message : 'Something went wrong. Please try again.';
      if (!(err instanceof AskError && err.limit)) { const r = el('button', 'retry', 'Try again'); r.type = 'button'; r.onclick = () => { a.t.remove(); u.t.remove(); submit(question); }; a.t.append(r); }
    }
  } finally { a.t.classList.remove('live'); st.abort = null; setBusy(false); syncWelcome(); scrollDown(); $('input').focus({ preventScroll: true }); }
}
$('composer').addEventListener('submit', (e) => { e.preventDefault(); submit($('input').value); });

const SUGGEST = [
  ['Featured projects', 'What are his featured projects?'], ['Work experience', "Walk me through Chitraksh's work experience."],
  ['Research', 'Tell me about his research and publications.'], ['Skills', 'What are his strongest technical skills?'], ['Contact', 'How can I contact Chitraksh?'],
];
function buildSuggestions() {
  const box = $('sugg'); box.textContent = '';
  for (const [label, q] of SUGGEST) { const b = el('button', '', label); b.type = 'button'; b.onclick = () => submit(q); box.append(b); }
}

// ---------- a new text session ----------
$('newChat').onclick = () => { st.abort?.abort(); conv.turns.length = 0; msgs.textContent = ''; syncWelcome(); $('input').focus(); };

// ---------- embed ----------
if (EMBED) {
  const c = $('closeEmbed'); c.hidden = false; $('homeLink').hidden = true; $('talkLink').hidden = true; $('voiceLink').hidden = true;
  c.onclick = () => parent.postMessage({ type: 'cs-assistant:close' }, '*');
  addEventListener('keydown', (e) => { if (e.key === 'Escape') c.click(); });
}

link($('voiceLink'), { dir: 'chat-voice' }); link($('talkLink'), { dir: 'chat-voice' });   // presentation only: /voice still opens in its Ready state
fades($('page'));

// ---------- boot ----------
buildModes(); buildSuggestions(); syncSend(); syncWelcome();
getJSON('/api/knowledge/projects').then((d) => { for (const p of (Array.isArray(d) ? d : d?.projects || [])) st.projects[p.slug] = p; });
{
  const params = new URLSearchParams(location.search), q = params.get('q');
  if (!EMBED && q) submit(q.slice(0, 500));                                 // /chat?q=... asks that question
}
