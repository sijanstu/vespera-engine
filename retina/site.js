(() => {
  const nav = document.querySelector('.site-nav');
  const toggle = document.querySelector('.nav-toggle');
  if (nav && toggle) {
    toggle.addEventListener('click', () => {
      const open = nav.classList.toggle('menu-open');
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { nav.classList.remove('menu-open'); toggle.setAttribute('aria-expanded', 'false'); }
    });
    nav.querySelectorAll('.nav-links a').forEach((a) => a.addEventListener('click', () => {
      nav.classList.remove('menu-open'); toggle.setAttribute('aria-expanded', 'false');
    }));
  }

  document.querySelectorAll('[data-tabs]').forEach((root) => {
    const buttons = Array.from(root.querySelectorAll('[data-tab]'));
    const panels = Array.from(root.querySelectorAll('[data-panel]'));
    const select = (name) => {
      buttons.forEach((b) => { const on = b.dataset.tab === name; b.classList.toggle('on', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); });
      panels.forEach((p) => { const on = p.dataset.panel === name; p.classList.toggle('on', on); p.hidden = !on; });
    };
    buttons.forEach((b) => {
      b.setAttribute('role', 'tab');
      b.addEventListener('click', () => select(b.dataset.tab));
      b.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        const i = buttons.indexOf(b);
        const next = buttons[(i + (e.key === 'ArrowRight' ? 1 : buttons.length - 1)) % buttons.length];
        next.focus(); select(next.dataset.tab);
      });
    });
    const first = root.querySelector('[data-tab].on') || buttons[0];
    if (first) select(first.dataset.tab);
  });

  const copyText = async (text) => {
    try { await navigator.clipboard.writeText(text); return true; }
    catch (e) {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (_) {}
      ta.remove(); return ok;
    }
  };
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const sel = btn.dataset.copy;
      let text = '';
      if (sel && sel !== 'self') {
        const el = document.querySelector(sel);
        if (el) text = el.innerText || el.textContent || '';
      } else {
        const scope = btn.closest('.term, .codeblock, .code-card');
        const line = btn.closest('.term-line');
        if (line) text = line.querySelector('code')?.textContent || '';
        else if (scope) text = scope.querySelector('pre code, pre')?.textContent || '';
      }
      const ok = await copyText(text.trim());
      const old = btn.textContent;
      btn.textContent = ok ? 'Copied' : 'Copy failed';
      btn.classList.add('copied');
      setTimeout(() => { btn.textContent = old; btn.classList.remove('copied'); }, 1600);
    });
  });

  const yearEl = document.querySelector('[data-year]');
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());
})();
