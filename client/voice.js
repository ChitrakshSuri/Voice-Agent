// AUDÉ voice page: Ready -> Live -> Ended. Every conversation is its own session; nothing is carried over from the text chat.
import { VoiceCall } from './call.js';
import { DotWave } from './viz.js';
import { $, el, toast, fmt, renderText } from './ui.js';
import { link } from './transition.js';

const st = { call: null, vizState: 'ambient', last: {} };
const AGENT_TEXT = { idle: 'Connected', listening: 'Listening…', thinking: 'Thinking…', speaking: 'Speaking…', interrupted: 'Interrupted' };
const VIZ = { listening: 'listening', interrupted: 'listening', thinking: 'thinking', speaking: 'speaking' };
const READY_HINT = 'AUDÉ listens and answers out loud. Your browser asks for microphone access only after you press Start.';
const msgs = $('msgs');

function setConn(kind, text) { $('conn').dataset.s = kind; $('connText').textContent = text; }
function stage(state, text, hint) {
  st.vizState = VIZ[state] || 'ambient';
  if (text != null) $('stateText').textContent = text;
  if (hint != null) $('stateHint').textContent = hint;
}
function phase(p) {
  document.body.dataset.phase = p;
  $('readyBox').hidden = p !== 'ready'; $('liveBox').hidden = p !== 'live'; $('endedBox').hidden = p !== 'ended';
  $('timer').hidden = p !== 'live'; $('left').hidden = p !== 'live';
}
function syncEmpty() { $('empty').hidden = !!msgs.querySelector('.turn'); }
function clearTranscript() { msgs.textContent = ''; st.last = {}; $('transNote').textContent = ''; syncEmpty(); }
function turn(role) {
  const t = el('article', `turn ${role}`), body = el('div', 'body');
  const follow = nearBottom();
  t.append(el('div', 'who', role === 'user' ? 'You' : 'AUDÉ'), body); msgs.append(t); syncEmpty();
  if (follow) toBottom();
  return { t, body };
}
const flag = (tr, text) => tr.t.append(el('span', 'flag', text));
// the transcript grows down the page; follow it only while the visitor is already at the bottom (so reading earlier lines is never interrupted)
const doc = document.documentElement;
const nearBottom = () => doc.scrollHeight - (window.scrollY + window.innerHeight) < 220;
const toBottom = () => window.scrollTo({ top: doc.scrollHeight, behavior: 'instant' });
const scrollTrans = () => { if (nearBottom()) toBottom(); };

const wave = new DotWave($('wave'), {
  getState: () => st.vizState,
  getLevel: () => (!st.call ? 0 : st.vizState === 'speaking' ? st.call.outLevel() : st.call.micLevel()),   // the real microphone / agent-output level
  gap: 13,
}).start();

async function start() {
  if (st.call) return;
  if (!navigator.mediaDevices?.getUserMedia) { stage('idle', 'Voice is unavailable here', 'Voice needs a secure (https) connection and a browser with microphone support.'); return; }
  clearTranscript();                                              // a new conversation is a new session: nothing from the last one is mixed in
  $('startBtn').disabled = true; $('againBtn').disabled = true;
  setConn('wait', 'Requesting microphone…'); stage('idle', 'Requesting microphone…', 'Allow microphone access in your browser to begin.');
  const t0 = performance.now(); let max = null, muted = false, tick = null;
  const live = {};
  const call = new VoiceCall({
    // no history is passed in: a voice session never inherits a text chat
    onStatus: (s) => { if (s === 'Connected') setConn('on', 'Voice connected'); else setConn('wait', s); },
    onAgentState: (s) => { if (!muted) stage(s, AGENT_TEXT[s] || '', 'You can interrupt anytime.'); },
    onNotice: (m) => toast(m),
    onFeatures: ({ maxSessionS }) => { max = maxSessionS; },
    onCaption: (role, text, final, dropped) => {
      if (dropped) { live[role]?.t.remove(); delete live[role]; syncEmpty(); return; }
      let tr = live[role];
      if (!tr) { tr = turn(role); tr.t.classList.add('interim'); live[role] = tr; }
      const follow = nearBottom(); renderText(tr.body, text); if (follow) toBottom();
      if (final) { tr.t.classList.remove('interim'); delete live[role]; st.last[role] = { tr, text }; }
    },
    onInterrupted: (heard) => {
      const last = st.last.assistant; if (!last) return;
      if (!heard) { last.tr.t.remove(); delete st.last.assistant; syncEmpty(); return; }
      last.tr.body.textContent = heard;
      const rest = last.text.startsWith(heard) ? last.text.slice(heard.length) : '';
      if (rest.trim()) last.tr.body.append(el('span', 'cut', rest));
      wave.pulse(); stage('interrupted', 'Interrupted', 'Go ahead, I’m listening.');
    },
    onEnd: (reason) => {                                          // user pressed End, or a limit / error closed the session
      clearInterval(tick); st.call = null; muted = false;
      // lines still being received are kept, and labelled honestly instead of being dropped or completed
      for (const r of Object.keys(live)) {
        const tr = live[r]; tr.t.classList.remove('interim');
        flag(tr, r === 'user' ? 'Unfinished: the conversation ended before this was complete.' : 'Cut off: the conversation ended while AUDÉ was answering.');
        delete live[r];
      }
      const n = msgs.querySelectorAll('.turn').length;
      $('transNote').textContent = n ? `${n} message${n === 1 ? '' : 's'}` : '';
      $('empty').textContent = 'No speech was transcribed in this conversation.'; syncEmpty();
      phase('ended'); setConn('', 'Conversation ended');
      stage('idle', 'Conversation ended', reason || `It lasted ${fmt((performance.now() - t0) / 1000)}. Your transcript is below and stays here until you leave or start another conversation.`);
      $('againBtn').disabled = false; $('againBtn').focus();
    },
  });
  st.call = call;
  try {
    await call.start('balanced');                                 // the browser's microphone prompt appears here, after the click
  } catch (err) {
    st.call = null; phase('ready'); setConn('', 'Not connected');
    stage('idle', 'Microphone unavailable', err.message); $('startBtn').disabled = false; $('againBtn').disabled = false; return;
  }
  phase('live'); $('empty').textContent = 'Say something to begin. Your conversation appears here as you talk.'; syncEmpty();
  $('muteBtn').setAttribute('aria-pressed', 'false'); $('muteLabel').textContent = 'Mute';
  stage('listening', 'Listening…', 'You can interrupt anytime.');
  $('timer').textContent = '00:00'; $('left').textContent = '';
  $('muteBtn').onclick = () => {
    muted = $('muteBtn').getAttribute('aria-pressed') !== 'true';
    $('muteBtn').setAttribute('aria-pressed', String(muted)); $('muteLabel').textContent = muted ? 'Unmute' : 'Mute'; call.setMuted(muted);
    if (muted) stage('idle', 'Muted', 'Unmute to keep talking.'); else stage('listening', 'Listening…', 'You can interrupt anytime.');
  };
  $('endBtn').onclick = () => call.end();                        // stays on this page: the ended state shows the transcript
  tick = setInterval(() => {
    const e = (performance.now() - t0) / 1000; $('timer').textContent = fmt(e);
    $('left').hidden = !max;
    if (max) { const left = max - e; $('left').textContent = left > 60 ? `${Math.ceil(left / 60)} min left` : `${Math.max(0, Math.round(left))}s left`; }
  }, 1000);
}

$('startBtn').onclick = start;
$('againBtn').onclick = start;
window.addEventListener('pagehide', () => st.call?.end());      // leaving the page closes the session
link($('chatLink'), { dir: 'voice-chat', before: () => st.call?.end() });   // the call is ended first; the animation is only presentation
phase('ready'); setConn('', 'Not connected'); syncEmpty();
