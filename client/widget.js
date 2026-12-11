/* Floating assistant for chitrakshsuri.in. One line on the page:
 *   <script src="https://ai.chitrakshsuri.in/widget.js" defer></script>
 * It only adds a button and an iframe of the assistant's own /embed page (so the assistant stays one codebase and one origin). */
(function () {
  if (window.__csAssistant) return; window.__csAssistant = true;
  var base = (document.currentScript && new URL(document.currentScript.src).origin) || 'https://ai.chitrakshsuri.in';
  var css = '#csa-b{position:fixed;right:20px;bottom:20px;z-index:2147483000;height:52px;padding:0 22px 0 18px;border-radius:999px;border:0;background:#112a1f;color:#d9f562;cursor:pointer;box-shadow:0 8px 28px rgba(0,0,0,.3);display:flex;align-items:center;gap:10px;font:500 15px/1 system-ui,sans-serif;letter-spacing:.04em;transition:transform .15s}#csa-b i{width:10px;height:10px;border-radius:50%;background:#d9f562;box-shadow:0 0 0 4px rgba(217,245,98,.25)}' +
    '#csa-b:hover{transform:scale(1.07)}#csa-b:focus-visible{outline:3px solid #d9f562;outline-offset:3px}' +
    '#csa-f{position:fixed;right:20px;bottom:92px;z-index:2147483000;width:400px;height:min(640px,calc(100dvh - 120px));border:1px solid rgba(17,42,31,.35);border-radius:14px;background:#f5f2e8;box-shadow:0 20px 60px rgba(0,0,0,.5);overflow:hidden;display:none}' +
    '#csa-f.o{display:block}#csa-f iframe{width:100%;height:100%;border:0;display:block}' +
    '@media(max-width:520px){#csa-f{inset:0;width:100%;height:100%;border-radius:0;border:0}#csa-b.o{display:none}}';
  var s = document.createElement('style'); s.textContent = css; document.head.appendChild(s);
  var b = document.createElement('button'); b.id = 'csa-b'; b.type = 'button'; b.setAttribute('aria-label', 'Open the AI assistant'); b.setAttribute('aria-expanded', 'false'); b.appendChild(document.createElement('i')); b.appendChild(document.createTextNode('Ask AUD\u00C9'));
  var f = document.createElement('div'); f.id = 'csa-f'; f.setAttribute('role', 'dialog'); f.setAttribute('aria-label', 'AI assistant');
  var loaded = false;
  function open(on) {
    if (on && !loaded) {
      var i = document.createElement('iframe'); i.src = base + '/embed'; i.title = 'Chitraksh Suri AI assistant';
      i.referrerPolicy = 'strict-origin'; i.loading = 'lazy'; f.appendChild(i); loaded = true;
    }
    f.classList.toggle('o', on); b.classList.toggle('o', on); b.setAttribute('aria-expanded', String(on));
    if (!on) b.focus();
  }
  b.onclick = function () { open(!f.classList.contains('o')); };
  window.addEventListener('message', function (e) {
    if (e.origin === base && e.data && e.data.type === 'cs-assistant:close') open(false);
  });
  document.body.appendChild(f); document.body.appendChild(b);
})();
