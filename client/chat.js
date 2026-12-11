// Text chat: POST /api/knowledge/ask/stream and read the server-sent events (delta text, agent activity, done, error).
export class AskError extends Error {
  constructor(message, { limit = false, retryAfter = 0 } = {}) { super(message); this.limit = limit; this.retryAfter = retryAfter; }
}

async function failure(res) {
  let msg = '';
  try { const j = await res.json(); msg = typeof j.detail === 'string' ? j.detail : ''; } catch { /* not JSON */ }
  const limit = res.status === 429;
  return new AskError(msg || (limit ? 'Too many requests right now. Please try again shortly.' : 'The assistant is unavailable. Please try again.'),
    { limit, retryAfter: Number(res.headers.get('Retry-After')) || 0 });
}

export async function ask({ question, mode, history, signal, onActivity, onDelta }) {
  const res = await fetch('/api/knowledge/ask/stream', {
    method: 'POST', signal, headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ question, thinking_mode: mode, mode: 'text', history }),
  });
  if (!res.ok || !res.body) throw await failure(res);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '', done = null;
  const handle = (block) => {
    let ev = 'message', data = '';
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) ev = line.slice(6).trim();
      else if (line.startsWith('data:')) data += line.slice(5).trim();
    }
    if (!data) return;
    let j; try { j = JSON.parse(data); } catch { return; }
    if (ev === 'delta' && typeof j.text === 'string') onDelta?.(j.text);
    else if (ev === 'agent') onActivity?.(j);
    else if (ev === 'done') done = j;
    else if (ev === 'error') throw new AskError(j.message || 'The assistant is temporarily unavailable.');
  };
  for (;;) {
    const { value, done: end } = await reader.read();
    if (value) buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n\n')) >= 0) { handle(buf.slice(0, i)); buf = buf.slice(i + 2); }
    if (end) break;
  }
  if (buf.trim()) handle(buf);
  return done;
}

export async function getJSON(path) {
  try { const r = await fetch(path); return r.ok ? await r.json() : null; } catch { return null; }
}
