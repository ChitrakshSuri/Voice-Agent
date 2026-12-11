import { conv, MODES, MODE_HINT } from './store.js';
import { ask, getJSON, AskError } from './chat.js';
import { VoiceCall } from './call.js';

const $ = (id) => document.getElementById(id);
const EMBED = new URLSearchParams(location.search).get('embed') === '1' || /\/embed\/?$/.test(location.pathname);
if (EMBED) document.body.classList.add('embed');

const st = { mode: 'balanced', busy: false, abort: null, call: null, profile: null, view: 'profile', callTurns: [] };

// ---------- helpers ----------
function toast(msg, ms = 5000) {
  const t = $('toast'); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms);
}
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

// minimal, safe markdown: paragraphs, "- " lists, **bold**, https links. Built with DOM nodes only: the text is model output.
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
function renderText(node, text) {
  node.textContent = '';
  let ul = null, p = null;
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd();
    const b = line.match(/^\s*[-*•]\s+(.*)/);
    if (b) { p = null; if (!ul) { ul = el('ul'); node.append(ul); } const li = el('li'); inline(li, b[1]); ul.append(li); continue; }
    ul = null;
    if (!line.trim()) { p = null; continue; }
    if (!p) { p = el('p'); node.append(p); } else p.append(document.createElement('br'));
    inline(p, line.trim());
  }
}

// ---------- profile ----------
function parseJSON(v) { if (typeof v !== 'string') return v; try { return JSON.parse(v); } catch { return null; } }

function fillProfile(p) {
  st.profile = p;
  $('name').textContent = p.full_name || 'Chitraksh Suri'; $('callName').textContent = $('name').textContent;
  const head = (p.headline || '').split('|').map((x) => x.trim()).filter(Boolean);
  $('role').textContent = head.slice(0, 2).join(' · ') || 'AI Engineer'; $('role').title = p.headline || '';
  $('loc').textContent = p.location || '';
  if (p.photo_url) for (const [img, ph] of [['avatar', 'avatarPh'], ['callAvatar', 'callAvatarPh']]) {
    const i = $(img); i.src = p.photo_url; i.referrerPolicy = 'no-referrer';
    i.onload = () => { i.hidden = false; $(ph).hidden = true; };
  }
  const bio = $('bio'); bio.textContent = p.summary || '';
  if ((p.summary || '').length > 320) {
    bio.style.cssText = 'display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden';
    const more = el('button', 'retry', 'Read more'); more.type = 'button';
    more.onclick = () => { const open = bio.style.overflow === ''; bio.style.cssText = open ? 'display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden' : ''; more.textContent = open ? 'Read more' : 'Show less'; };
    bio.after(more);
  }
  const links = parseJSON(p.links) || {}, box = $('links');
  const add = (label, href) => { if (typeof href === 'string' && /^(https?:|mailto:)/.test(href)) { const a = el('a', '', label); a.href = href; a.target = '_blank'; a.rel = 'noopener noreferrer'; box.append(a); } };
  add('GitHub', links.github); add('LinkedIn', links.linkedin); add('Portfolio', links.portfolio);
  if (p.contact_public && p.contact?.email) add('Email', 'mailto:' + p.contact.email);
  add('Résumé', p.resume_url);
  $('avail').textContent = p.availability || '';
}

const STATIC_CARDS = [
  { i: '💼', t: 'Work experience', s: 'Roles, companies and what he built', q: "Walk me through Chitraksh's work experience." },
  { i: '🔬', t: 'Research', s: 'Published paper on emotion-aware agents', q: 'Tell me about his research and publications.' },
  { i: '🧠', t: 'Skills', s: 'LLMs, agents, RAG, voice AI, backend', q: 'What are his strongest technical skills?' },
  { i: '✉️', t: 'Get in touch', s: 'Email, LinkedIn and availability', q: 'How can I contact Chitraksh?' },
];
function buildCards(projects) {
  const box = $('cards'); box.textContent = '';
  const cards = [{ i: '🚀', t: 'Featured projects', s: 'His most important work', q: 'What are his featured projects?' }];
  for (const pr of (projects || []).filter((x) => x.category === 'featured').slice(0, 5)) {
    cards.push({ i: '🛠', t: pr.name, s: pr.summary || '', q: `Tell me about the ${pr.name} project.` });
  }
  for (const c of [...cards, ...STATIC_CARDS]) {
    const b = el('button', 'card'); b.type = 'button';
    b.append(el('i', '', c.i), el('b', '', c.t), el('span', '', c.s));
    b.onclick = () => submit(c.q);
    box.append(b);
  }
}

// ---------- views ----------
function setTab(name) {
  st.view = name;
  $('profileView').hidden = name !== 'profile'; $('chatView').hidden = name !== 'chat';
  $('tabProfile').setAttribute('aria-selected', name === 'profile'); $('tabChat').setAttribute('aria-selected', name === 'chat');
  if (name === 'chat') { renderEmpty(); scrollDown(true); }
}
function screen(name) { // 'call' | 'ended' | null
  $('callView').hidden = name !== 'call'; $('endedView').hidden = name !== 'ended';
}
$('tabProfile').onclick = () => setTab('profile');
$('tabChat').onclick = () => { setTab('chat'); $('input').focus(); };

// ---------- modes ----------
function buildModes() {
  for (const box of [$('modes'), $('callModes')]) {
    box.textContent = '';
    for (const m of MODES) {
      const b = el('button', '', m); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.mode = m; b.title = MODE_HINT[m];
      b.onclick = () => chooseMode(m);
      box.append(b);
    }
  }
  paintModes();
}
function paintModes() { document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-checked', b.dataset.mode === st.mode)); }
function chooseMode(m) { st.mode = m; paintModes(); st.call?.setMode(m); }

// ---------- chat ----------
const msgs = $('msgs');
function renderEmpty() {
  if (!msgs.children.length) msgs.append(el('p', 'empty', 'Ask anything about Chitraksh’s projects, experience, research or skills.'));
}
function scrollDown(force) {
  const p = $('page');
  if (force || p.scrollHeight - p.scrollTop - p.clientHeight < 140) p.scrollTop = p.scrollHeight;
}
function addMsg(role, text) {
  msgs.querySelector('.empty')?.remove();
  const m = el('div', 'msg ' + role); if (text) renderText(m, text);
  msgs.append(m); scrollDown(true); return m;
}
function setBusy(on) {
  st.busy = on; $('stopBtn').hidden = !on; $('sendBtn').hidden = on; $('input').disabled = false;
  syncSend();
}
function syncSend() { $('sendBtn').disabled = st.busy || !$('input').value.trim(); }
$('input').addEventListener('input', syncSend);
$('stopBtn').onclick = () => st.abort?.abort();

const ACTIVITY = { 'agent.started': 'Thinking…', 'agent.response_started': 'Writing…' };
async function submit(question) {
  question = (question || '').trim().slice(0, 500);
  if (!question || st.busy) return;
  if (st.view !== 'chat') setTab('chat');
  const history = conv.history();
  addMsg('user', question);
  const box = addMsg('assistant');
  const act = el('div', 'act'); const dots = el('span', 'dots'); dots.append(el('i'), el('i'), el('i'));
  const label = el('span', '', 'Thinking…'); act.append(dots, label); box.append(act);
  $('input').value = ''; st.abort = new AbortController(); setBusy(true);
  let text = '';
  try {
    const done = await ask({
      question, mode: st.mode, history, signal: st.abort.signal,
      onActivity: (e) => {
        if (e.type === 'tool.started') label.textContent = 'Looking things up…';
        else if (ACTIVITY[e.type]) label.textContent = ACTIVITY[e.type];
      },
      onDelta: (d) => { text += d; renderText(box, text); scrollDown(); },
    });
    if (!text && done?.answer) text = done.answer;
    renderText(box, text || 'I could not produce an answer. Please try again.');
    conv.add('user', question); conv.add('assistant', text);
    const srcs = (done?.sources || []).filter((s) => s.title && s.verification === 'verified' && !/[\/\\]|\.(md|txt|pdf)$/i.test(s.title));
    if (srcs.length) {
      const row = el('div', 'srcs'); const seen = new Set();
      for (const s of srcs) if (!seen.has(s.title) && seen.size < 5) { seen.add(s.title); row.append(el('span', '', s.title)); }
      box.append(row);
    }
  } catch (err) {
    if (err.name === 'AbortError') {
      if (text) { conv.add('user', question); conv.add('assistant', text); } else box.remove();
    } else {
      box.classList.add('err'); box.textContent = '';
      box.append(el('p', '', err instanceof AskError ? err.message : 'Something went wrong. Please try again.'));
      if (!(err instanceof AskError && err.limit)) {
        const r = el('button', 'retry', 'Try again'); r.type = 'button';
        r.onclick = () => { box.remove(); submit(question); }; box.append(r);
      }
    }
  } finally { st.abort = null; setBusy(false); scrollDown(); $('input').focus({ preventScroll: true }); }
}
$('composer').addEventListener('submit', (e) => { e.preventDefault(); submit($('input').value); });

// ---------- voice call ----------
let tick = null;
const STATUS = { idle: 'Connected', listening: 'Listening…', thinking: 'Thinking…', speaking: 'Speaking…', interrupted: 'Listening…' };
function fmt(s) { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; }

function startCall() {
  if (st.call || st.busy) { if (st.busy) toast('Wait for the current answer to finish, or stop it first.'); return; }
  if (!navigator.mediaDevices?.getUserMedia) { toast('Voice calls need a secure (https) connection and a microphone.'); return; }
  st.callTurns = []; $('caps').textContent = ''; $('muteBtn').setAttribute('aria-pressed', 'false');
  $('callStatus').textContent = 'Connecting…'; $('timer').textContent = '0:00'; $('left').textContent = '';
  $('prg').style.strokeDashoffset = '0'; document.body.dataset.agent = 'idle'; document.body.dataset.user = 'silent';
  screen('call');
  const t0 = performance.now(); let max = null, interrupted = false;
  const live = {}; // current caption bubble per role
  const call = new VoiceCall({
    getHistory: () => conv.history(),
    onStatus: (s) => { if (!['Connected'].includes(s)) $('callStatus').textContent = s; },
    onAgentState: (s) => { document.body.dataset.agent = s; $('callStatus').textContent = STATUS[s] || ''; },
    onUserSpeaking: (on) => { document.body.dataset.user = on ? 'speaking' : 'silent'; },
    onLevel: (l) => document.documentElement.style.setProperty('--level', l.toFixed(2)),
    onNotice: (m) => toast(m),
    onFeatures: ({ maxSessionS }) => { max = maxSessionS; },
    onMode: (m, ok) => { st.mode = m; paintModes(); if (!ok) toast('That mode is unavailable right now.'); },
    onCaption: (role, text, final, dropped) => {
      const caps = $('caps');
      if (dropped) { live[role]?.remove(); delete live[role]; return; }
      let b = live[role];
      if (!b) { b = el('div', `cap ${role} interim`); caps.append(b); live[role] = b; while (caps.children.length > 8) caps.firstChild.remove(); }
      b.textContent = text; caps.scrollTop = caps.scrollHeight;
      if (final) {
        b.classList.remove('interim'); delete live[role];
        st.callTurns.push({ role, text, node: b }); conv.add(role, text);
      }
    },
    onInterrupted: (heard) => {
      const last = [...st.callTurns].reverse().find((t) => t.role === 'assistant'); if (!last) return;
      const full = last.text; last.text = heard;
      const turn = [...conv.turns].reverse().find((t) => t.role === 'assistant' && t.content.startsWith(full.slice(0, 40)));
      if (!heard) { last.node.remove(); st.callTurns.splice(st.callTurns.indexOf(last), 1); if (turn) conv.turns.splice(conv.turns.indexOf(turn), 1); return; }
      last.node.textContent = heard;
      const rest = full.startsWith(heard) ? full.slice(heard.length) : '';
      if (rest.trim()) last.node.append(el('span', 'cut', rest));
      if (turn) turn.content = heard;
    },
    onEnd: (reason) => { clearInterval(tick); st.call = null; finishCall(reason, (performance.now() - t0) / 1000); },
  });
  st.call = call;
  call.start(st.mode).then(() => {
    tick = setInterval(() => {
      const e = (performance.now() - t0) / 1000; $('timer').textContent = fmt(e);
      if (max) {
        const left = max - e; $('prg').style.strokeDashoffset = String(351.86 * Math.min(1, e / max));
        $('left').textContent = left > 60 ? `${Math.ceil(left / 60)} minutes left` : `${Math.max(0, Math.round(left))}s left`;
      }
    }, 1000);
  }).catch((err) => { st.call = null; screen(null); toast(err.message); });
}
function finishCall(reason, secs) {
  document.body.dataset.agent = 'idle'; document.body.dataset.user = 'silent'; document.documentElement.style.setProperty('--level', '0');
  $('endedNote').textContent = reason || `Call lasted ${fmt(secs)}.`;
  const tr = $('transcript'); tr.textContent = ''; tr.hidden = true;
  for (const t of st.callTurns) { const d = el('div'); d.append(el('b', '', t.role === 'user' ? 'You' : 'Chitraksh’s assistant'), document.createTextNode(t.text)); tr.append(d); }
  $('transcriptBtn').hidden = !st.callTurns.length; $('transcriptBtn').textContent = 'View Transcript';
  // calls become part of the chat history shown in the Chat tab
  for (const t of st.callTurns) addMsg(t.role, t.text);
  screen('ended');
}
$('callBtn').onclick = startCall;
$('again').onclick = startCall;
$('endBtn').onclick = () => st.call?.end();
$('muteBtn').onclick = () => { const on = $('muteBtn').getAttribute('aria-pressed') !== 'true'; $('muteBtn').setAttribute('aria-pressed', on); $('muteBtn').lastChild.textContent = on ? 'Unmute' : 'Mute'; st.call?.setMuted(on); };
$('transcriptBtn').onclick = () => { const tr = $('transcript'); tr.hidden = !tr.hidden; $('transcriptBtn').textContent = tr.hidden ? 'View Transcript' : 'Hide Transcript'; };
$('toChat').onclick = () => { screen(null); setTab('chat'); };
window.addEventListener('pagehide', () => st.call?.end());

// ---------- embed ----------
if (EMBED) {
  const c = $('closeEmbed'); c.hidden = false;
  c.onclick = () => parent.postMessage({ type: 'cs-assistant:close' }, '*');
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && !st.call) c.click(); });
}

// ---------- boot ----------
buildModes(); buildCards([]); syncSend();
Promise.all([getJSON('/api/knowledge/profile'), getJSON('/api/knowledge/projects')]).then(([p, pr]) => {
  if (p) fillProfile(p);
  buildCards(Array.isArray(pr) ? pr : pr?.projects);
});
